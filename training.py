import io
import json
import random
import unicodedata
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
import torch
from peft import LoraConfig, PeftModel, get_peft_model
from rapidfuzz.distance import Levenshtein
from settings import BASE, REV, DATA, DATA_REV, LANGUAGES, CONTROLS, SEED
from rumble import decode, load_base, load_route, prompt_for

ROOT = Path("/cache")
OUT = ROOT / "results"


def norm(text):
    text = unicodedata.normalize("NFC", text).casefold().replace("’", "'")
    return "".join(" " if unicodedata.category(c).startswith("P") and c != "'" else c
                   for c in text).split()


def read_split(locale, split):
    data = pq.read_table(ROOT / "fleurs" / locale / split / "0000.parquet",
                         columns=["path", "audio", "raw_transcription", "num_samples"])
    return data.to_pylist()


def wave(row):
    x, rate = sf.read(io.BytesIO(row["audio"]["bytes"]), dtype="float32")
    if rate != 16000 or x.ndim != 1:
        raise ValueError(f"Unexpected audio for {row['path']}")
    return x


@torch.inference_mode()
def upstream_decode(model, processor, waves, language):
    inputs = processor.apply_transcription_request(audio=waves, language=language,
                                                   padding=True).to(model.device, dtype=model.dtype)
    ids = model.generate(**inputs, do_sample=False, max_new_tokens=512)
    return processor.decode(ids[:, inputs.input_ids.shape[1]:], return_format="transcription_only")


def score(model, processor, rows, language, logfile, decoder=decode):
    errors = words = 0
    ordered = sorted(rows, key=lambda row: row["num_samples"])
    with logfile.open("w") as file:
        for i in range(0, len(ordered), 12):
            batch = ordered[i:i+12]
            outputs = decoder(model, processor, [wave(row) for row in batch], language)
            for row, output in zip(batch, outputs, strict=True):
                reference = row["raw_transcription"]
                reference_words = norm(reference)
                distance = Levenshtein.distance(reference_words, norm(output))
                errors += distance
                words += len(reference_words)
                file.write(json.dumps(dict(path=Path(row["path"]).name, reference=reference,
                                           hypothesis=output, errors=distance, words=len(reference_words)),
                                      ensure_ascii=False) + "\n")
    result = dict(utterances=len(rows), errors=errors, words=words, wer_pct=100*errors/words)
    print(logfile.name, result, flush=True)
    return result


def supervised_batch(model, processor, batch, prompt):
    # The ASR delimiter is a special token. Supervise only the transcript and the end token.
    separator_id = processor.tokenizer.convert_tokens_to_ids("<asr_text>")
    texts = [prompt + row["raw_transcription"].strip() + "<|im_end|>" for row in batch]
    inputs = processor(text=texts, audio=[wave(row) for row in batch], sampling_rate=16000,
                       padding=True, return_tensors="pt").to(model.device, dtype=model.dtype)
    ids = inputs.input_ids
    markers = ids.eq(separator_id)
    if not (markers.sum(1) == 1).all():
        raise ValueError("Transcript delimiter missing or duplicated")
    labels = ids.clone()
    positions = torch.arange(ids.shape[1], device=ids.device)
    labels[positions[None, :] <= markers.long().argmax(1)[:, None]] = -100
    labels[inputs.attention_mask == 0] = -100
    return dict(inputs, labels=labels, use_cache=False)


def train_locale(locale, commit):
    torch.manual_seed(SEED)
    torch.set_num_threads(3)
    rng = random.Random(SEED)
    language = LANGUAGES[locale]
    dest = OUT / locale
    dest.mkdir(parents=True, exist_ok=True)
    rows = read_split(locale, "train")
    validation = read_split(locale, "validation")
    validation = rng.sample(validation, min(72, len(validation)))
    model, processor = load_base(str(ROOT / "base"))
    model = get_peft_model(model, LoraConfig(r=32, lora_alpha=64, lora_dropout=0.05,
        target_modules=r".*language_model\.layers\.\d+\.(self_attn\.(q_proj|k_proj|v_proj|o_proj)|mlp\.(up_proj|down_proj|gate_proj))"))
    model.print_trainable_parameters()
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=0.0002)
    prompt = prompt_for(processor, language)
    best = float("inf")
    history = []
    for epoch in range(2):
        rng.shuffle(rows)
        model.train()
        for i in range(0, len(rows), 8):
            inputs = supervised_batch(model, processor, rows[i:i+8], prompt)
            optimizer.zero_grad(set_to_none=True)
            loss = model(**inputs).loss
            if not torch.isfinite(loss):
                raise ValueError("Non-finite training loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            if i % 256 == 0:
                print(locale, "epoch", epoch+1, "examples", i, "loss", loss.item(), flush=True)
        model.eval()
        val = score(model, processor, validation, language, dest / f"validation-{epoch+1}.jsonl")
        history.append(val)
        if val["wer_pct"] < best:
            best = val["wer_pct"]
            model.peft_config["default"].base_model_name_or_path = BASE
            model.peft_config["default"].revision = REV
            model.save_pretrained(dest / "adapter")
            selected = epoch + 1
        commit()
    del model, optimizer
    model, processor = load_base(str(ROOT / "base"))
    test = read_split(locale, "test")
    baseline = score(model, processor, test, language, dest / "base-test.jsonl")
    candidate = PeftModel.from_pretrained(model, dest / "adapter").eval()
    tuned = score(candidate, processor, test, language, dest / "candidate-test.jsonl")
    report = dict(language=language, base=BASE, revision=REV, dataset=DATA, data_revision=DATA_REV,
                  train_utterances=len(rows), validation=history, selected_epoch=selected,
                  test_baseline=baseline, test_candidate=tuned, passed=tuned["errors"] < baseline["errors"])
    (dest / "metrics.json").write_text(json.dumps(report, indent=2))
    commit()
    return report


def control_check(commit):
    torch.set_num_threads(3)
    dest = OUT / "controls"
    dest.mkdir(parents=True, exist_ok=True)
    original, processor = load_base(str(ROOT / "base"))
    results = {}
    for locale, language in CONTROLS.items():
        rows = random.Random(SEED).sample(read_split(locale, "test"), 32)
        a = score(original, processor, rows, language, dest / f"{locale}-base.jsonl", upstream_decode)
        released = load_route(original, OUT, language)
        b = score(released, processor, rows, language, dest / f"{locale}-release.jsonl")
        identical = ((dest / f"{locale}-base.jsonl").read_bytes() ==
                     (dest / f"{locale}-release.jsonl").read_bytes())
        results[locale] = dict(base=a, release=b, identical_transcripts=identical)
        if not identical:
            raise RuntimeError(f"Regression in {language} route")
    (dest / "metrics.json").write_text(json.dumps(results, indent=2))
    commit()
    return results
