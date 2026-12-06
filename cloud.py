import modal
from pathlib import Path
from settings import BASE, REV, DATA, DATA_REV, LANGUAGES, CONTROLS

app = modal.App("rumble-2-1")
disk = modal.Volume.from_name("rumble-2-1-artifacts", create_if_missing=True)
stack = (modal.Image.debian_slim(python_version="3.11")
         .apt_install("libsndfile1", "ffmpeg")
         .pip_install("torch==2.9.1", "transformers==5.25.0", "peft==0.22.0",
                      "soundfile", "scipy", "librosa", "pyarrow", "rapidfuzz")
         .env({"HF_HOME": "/cache/hf", "TOKENIZERS_PARALLELISM": "false"}))
image = stack.add_local_python_source("settings")

@app.function(image=image, volumes={"/cache": disk}, timeout=1800)
def prepare():
    from huggingface_hub import hf_hub_download, snapshot_download
    files = snapshot_download(BASE, revision=REV, local_dir="/cache/base",
                              ignore_patterns=["ctc/*", "*.py"])
    for locale in [*LANGUAGES, *CONTROLS]:
        splits = ["train", "validation", "test"] if locale in LANGUAGES else ["test"]
        for split in splits:
            path = f"{locale}/{split}/0000.parquet"
            hf_hub_download(DATA, repo_type="dataset", revision=DATA_REV,
                            filename=path, local_dir="/cache/fleurs")
            print("Downloaded", path, flush=True)
    disk.commit()
    print("Prepared", files)

training_image = stack.env({"USE_HUB_KERNELS": "0", "HF_HUB_OFFLINE": "1"}).add_local_python_source("settings", "rumble", "training")

@app.function(image=training_image, gpu=["L40S", "A100-40GB", "L4"], cpu=4, memory=24576,
              volumes={"/cache": disk}, timeout=5400, max_containers=2)
def train(locale: str):
    from training import train_locale
    return train_locale(locale, disk.commit)

@app.function(image=training_image, gpu=["L40S", "A100-40GB", "L4"], cpu=4, memory=16384,
              volumes={"/cache": disk}, timeout=1200)
def controls():
    from training import control_check
    return control_check(disk.commit)

@app.local_entrypoint()
def run():
    import json
    for metrics in train.map(LANGUAGES.keys()):
        print(json.dumps(metrics, indent=2))
    print(json.dumps(controls.remote(), indent=2))
