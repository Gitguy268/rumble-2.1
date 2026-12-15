<div align="center">

# Rumble-2.1

Rumble-2-Flash speech recognition with Welsh and Swahili adapters.

[![CI](https://github.com/Gitguy268/rumble-2.1/actions/workflows/ci.yml/badge.svg)](https://github.com/Gitguy268/rumble-2.1/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/license-MIT-blue)](LICENSE)
[![Hugging Face](https://img.shields.io/badge/weights-Hugging%20Face-yellow)](https://huggingface.co/Lucasgitguy-co/Rumble-2.1)

</div>

Rumble-2.1 uses Reson8/Rumble-2-Flash and two language-specific decoder LoRA adapters. Select Welsh or Swahili by name or ISO code. Other language selections and automatic detection use the original model. Each new route requires a passing held-out evaluation in its metrics file.

Newer versions (Rumble-2.2 and 2.3) and their code are in [Gitguy268/rumble](https://github.com/Gitguy268/rumble). For Welsh, Rumble-2.3 is now the better model; for Swahili on read speech, 2.1 is still the best.

## Weights

The trained weights are on [Hugging Face](https://huggingface.co/Lucasgitguy-co/Rumble-2.1), with [GGUF](https://huggingface.co/Lucasgitguy-co/Rumble-2.1-GGUF) and [MLX](https://huggingface.co/Lucasgitguy-co/Rumble-2.1-MLX) versions. To put them where the code expects them, run this from the project folder (`pip install huggingface_hub` gives you `hf`):

```sh
hf download Lucasgitguy-co/Rumble-2.1 --include "results/*" --local-dir .
```

## Held-out FLEURS results

| Language | Test recordings | Rumble-2-Flash WER | Rumble-2.1 WER |
|---|---:|---:|---:|
| Welsh | 1,021 | 44.66% | 38.04% |
| Swahili | 487 | 65.86% | 26.65% |
| English | 32 | 3.67% | 3.67% |
| Dutch | 32 | 4.89% | 4.89% |

The English and Dutch checks produced identical transcripts for every recording. Other original languages use the base weights and were outside this evaluation. The new adapters require an explicit language selection. The verified counts, per-utterance predictions, and adapter hashes accompany this release.

## Transcribe a recording

Use Python 3.11 in the project directory. The first run downloads the pinned base revision from Hugging Face. The two adapters are on [Hugging Face](https://huggingface.co/Lucasgitguy-co/Rumble-2.1).

```sh
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python rumble.py recording.wav --language Welsh
python rumble.py recording.wav --language sw
```

Recordings are decoded to mono at 16 kHz. Use utterance-length recordings. CUDA uses BF16. The CPU fallback uses FP32.

## Reproduce the experiment on Modal

Install the Modal client in a Python environment with access to your workspace. From the project directory, run the following commands. The first stages the pinned weights and speech data. The second runs training and evaluation. Both use the volume `rumble-2-1-artifacts`.

```sh
modal run cloud.py::prepare
modal run cloud.py::run
modal volume get rumble-2-1-artifacts results
```

Each adapter trains for two epochs on its language's FLEURS train split. A fixed sample of 72 validation utterances selects the checkpoint with the lower WER. The original model and the selected checkpoint then transcribe the full test split with the same language hint and greedy decoding. Corpus WER is total word edits divided by total reference words. Scoring case-folds Unicode text, normalizes apostrophes, replaces other punctuation with spaces, and tokenizes on whitespace. Each test prediction is recorded in JSONL. English and Dutch use 32 randomly selected test utterances each to check routing. These measurements cover read speech.

The original checkpoint uses the Apache 2.0 license. [Reson8/Rumble-2-Flash](https://huggingface.co/Reson8/Rumble-2-Flash)

Training and evaluation use the FLEURS corpus from Conneau et al., distributed under CC BY 4.0. Pinned revisions appear in `settings.py`. [Google FLEURS](https://huggingface.co/datasets/google/fleurs)
