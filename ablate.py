"""Measure how much of the result comes from the fixed SVG grammar."""

import json

import numpy as np

from design import compose
from eval import measure
from head import project
from train import read

cat = json.load(open("catalogue.json"))
base = project(
    np.load("heldout.npy"),
    dict(base=np.load("head.npy"), norm=np.load("norm.npy")),
    adapt=False,
)
with open("no-adapter.jsonl", "w") as f:
    for r, l in zip(read("heldout"), base, strict=True):
        print(
            json.dumps(dict(id=r["id"], text=compose(cat, r["prompt"], l.tolist()))),
            file=f,
        )
changed = sum(
    a["text"] != b["text"]
    for a, b in zip(read("no-adapter"), read("candidate"), strict=True)
)
print("different SVGs after training", changed)
measure("no-adapter")
