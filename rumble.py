"""Transcribe with the Rumble-2.1 language routes."""
import argparse
from pathlib import Path

import torch
from transformers import AutoModelForMultimodalLM, AutoProcessor
from peft import PeftModel

from settings import BASE, REV


def load_base(location):
    model = AutoModelForMultimodalLM.from_pretrained(
        location, revision=REV, dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
        attn_implementation="sdpa", use_kernels=False)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    processor = AutoProcessor.from_pretrained(location, revision=REV)
    processor.tokenizer.padding_side = "left"
    return model.to(device).eval(), processor


def prompt_for(processor, language):
    conversation = [{"role": "user", "content": [{"type": "audio"}]}]
    return processor.apply_chat_template(conversation, language=language, tokenize=False,
                                         add_generation_prompt=True)


@torch.inference_mode()
def decode(model, processor, waves, language):
    text = [prompt_for(processor, language)] * len(waves)
    inputs = processor(text=text, audio=waves, padding=True, return_tensors="pt",
                       sampling_rate=16000).to(model.device, dtype=model.dtype)
    ids = model.generate(**inputs, do_sample=False, max_new_tokens=512)
    generated = ids[:, inputs.input_ids.shape[1]:]
    return processor.decode(generated, return_format="transcription_only")


def load_route(model, root, language):
    locale = {"welsh": "cy_gb", "swahili": "sw_ke"}.get((language or "").casefold())
    if locale is None:
        return model
    import json
    report = json.loads((root / locale / "metrics.json").read_text())
    if not report["passed"]:
        raise RuntimeError(f"{language} adapter failed its WER evaluation")
    return PeftModel.from_pretrained(model, root / locale / "adapter").eval()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("audio")
    parser.add_argument("--language", help="English language name, cy or sw. Omit for base auto-detection.")
    args = parser.parse_args()
    import librosa
    root = Path(__file__).resolve().parent
    base = root / "base"
    model, processor = load_base(str(base) if base.exists() else BASE)
    value = (args.language or "").strip()
    language = {"cy": "Welsh", "sw": "Swahili"}.get(value.casefold(), value.title() or None)
    model = load_route(model, root / "results", language)
    wave, _ = librosa.load(args.audio, sr=16000, mono=True)
    print(decode(model, processor, [wave], language)[0])


if __name__ == "__main__":
    main()
