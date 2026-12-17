from pathlib import Path

import modal

BASE = "Lucasgitguy-co/Unlimited-Vector"
REV = "1867ee80a6f5f6554b47a7ce79d5b4ccc84a41e1"
app = modal.App("lvw-svg")
volume = modal.Volume.from_name("unlimited-vector-models", create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("libcairo2")
    .pip_install(
        "torch==2.6.0",
        "torchvision==0.21.0",
        "transformers==4.46.3",
        "tokenizers==0.20.3",
        "safetensors==0.5.3",
        "pillow==11.3.0",
        "einops==0.8.1",
        "addict==2.4.0",
        "easydict==1.13",
        "accelerate==1.6.0",
        "huggingface_hub==0.36.0",
        "cairosvg==2.8.2",
        "numpy==1.26.4",
        "scikit-image==0.25.2",
    )
    .env({"HF_HUB_DISABLE_XET": "1", "TOKENIZERS_PARALLELISM": "false"})
)


@app.function(image=image, volumes={"/store": volume}, timeout=1800)
def prepare():
    from huggingface_hub import snapshot_download

    if not Path("/store/release/unlimited-vector/checkpoint/config.json").exists():
        snapshot_download(
            BASE,
            revision=REV,
            local_dir="/store/lvw-svg/base",
            allow_patterns=["checkpoint/*"],
        )
    volume.commit()
    print("Pinned base checkpoint ready.", flush=True)


here = Path(__file__).resolve().parent
worker = image
for source in [
    "engine.py",
    "head.py",
    "train.py",
    "predict.py",
    "confirm.py",
    "design.py",
    "confirmation.jsonl",
    "pairs.jsonl",
    "validation.jsonl",
    "pairs.npy",
    "validation.npy",
    "head.npy",
    "norm.npy",
    "baseline-report.json",
    "frozen.sha256",
]:
    worker = worker.add_local_file(here / source, "/root/" + source)


def workspace():
    import os
    import shutil

    dest = Path("/store/lvw-svg/run")
    dest.mkdir(parents=True, exist_ok=True)
    os.chdir(dest)
    for f in Path("/root").glob("*.jsonl"):
        shutil.copyfile(f, f.name)
    for f in [
        "head.npy",
        "pairs.npy",
        "validation.npy",
        "norm.npy",
        "baseline-report.json",
        "frozen.sha256",
    ]:
        shutil.copyfile("/root/" + f, f)
    base = Path("/store/release/unlimited-vector/checkpoint")
    os.environ["UV_CHECKPOINT"] = str(
        base
        if (base / "config.json").exists()
        else Path("/store/lvw-svg/base/checkpoint")
    )
    return dest


@app.function(image=worker, cpu=4, volumes={"/store": volume}, timeout=1800, retries=0)
def train():
    workspace()
    from train import train as fit

    fit(volume.commit)


@app.function(
    image=worker,
    gpu=["A100-80GB", "H100", "L40S"],
    memory=32768,
    volumes={"/store": volume},
    timeout=3600,
    retries=0,
)
def confirm():
    workspace()
    from confirm import confirm as evaluate

    report = evaluate()
    volume.commit()
    return report["summary"]


@app.function(image=worker, volumes={"/store": volume}, timeout=900, retries=0)
def export_release():
    import json
    import shutil

    from safetensors.torch import load_file

    src = workspace()
    report = json.loads((src / "image-report.json").read_text())
    summary = report["summary"]
    if (
        report["archived_outputs"]
        or summary["text"]["ink_iou"] < summary["base"]["ink_iou"]
    ):
        raise RuntimeError("Fresh image check required")
    dest = Path("/store/lvw-svg/release")
    dest.mkdir(exist_ok=True)
    for f in [
        "adapter.safetensors",
        "catalogue.json",
        "image-report.json",
        "training.json",
    ]:
        shutil.copyfile(src / f, dest / f)
    for k, v in load_file(src / "adapter.safetensors").items():
        if not v.equal(load_file(dest / "adapter.safetensors")[k]):
            raise RuntimeError(k)
    volume.commit()
