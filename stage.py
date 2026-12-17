"""Pack only the named release artifacts. Publication is a separate step."""

import json
import shutil
from pathlib import Path

import numpy as np

from design import compose
from head import logits

formats = {
    "": "adapter.safetensors",
    "-MLX": "head-mlx.safetensors",
    "-GGUF": "head.gguf",
    "-ONNX": "head.onnx",
}
common = "NOTICE LICENSE LICENSE-lucide catalogue.json predict.py design.py head.py decoder.py engine.py requirements.txt requirements-mlx.txt requirements-export.txt".split()
extra = "REPRODUCE.md cloud.py confirm.py cache.py train.py corpus.py selfcheck.py fetch.sh qwen.py eval.py baseline-report.json norm.npy frozen.sha256 run.sh publish.py stage.py cards.py browser.py base_text.py export.py probe.py ablate.py package.json package-lock.json subjects.txt extra.json refine.py refined.json teacher.jsonl pairs.jsonl confirmation.jsonl base-pairs.jsonl heldout.jsonl validation.jsonl head.npy pairs.npy validation.npy heldout.npy training.json image-report.json browser.json".split()
data = list(map(json.loads, open("heldout.jsonl")))
x = np.load("heldout.npy")
ref = logits(x, ".")
cat = json.load(open("catalogue.json"))
preds = [r["text"] for r in map(json.loads, open("candidate.jsonl"))]
report = json.load(open("exports.json"))
for suffix, file in formats.items():
    dest = Path("release", "Unlimited-Vector-Text" + suffix)
    dest.mkdir(exist_ok=True, parents=True)
    for f in [file, *common, *([] if suffix else extra)]:
        shutil.copyfile(f, dest / f)
    if suffix == "-ONNX":
        for variant in ["head-fp16.onnx", "head-int8.onnx"]:
            shutil.copyfile(variant, dest / variant)
    shutil.copytree("licenses", dest / "licenses", dirs_exist_ok=True)
    y = logits(x, dest)
    assert np.allclose(y, ref, rtol=1e-4, atol=1e-4)
    assert [
        compose(cat, r["prompt"], l.tolist()) for r, l in zip(data, y, strict=True)
    ] == preds
    report[file] = dict(
        matched=len(preds),
        bytes=Path(file).stat().st_size,
        max_error=float(abs(y - ref).max()),
    )
    print(
        suffix or "Main",
        file,
        "max error",
        abs(y - ref).max(),
        "300 SVG outputs matched",
    )

Path("exports.json").write_text(json.dumps(report, indent=2))
