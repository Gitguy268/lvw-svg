"""Fit LoRA on the last decoder shared expert and the legal vocabulary rows."""

import json
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file

from design import catalogue, compose
from engine import score
from head import project


def read(split):
    return list(map(json.loads, open(split + ".jsonl")))


def fit(down_lr, best, history, commit):
    baseline = json.loads(Path("baseline-report.json").read_text())
    assert baseline["test"] == Path("frozen.sha256").read_text().split()[0]
    torch.manual_seed(73141)
    torch.set_num_threads(3)
    trainrows = read("pairs")
    valid = read("validation")
    cat = catalogue(trainrows)
    names = list(cat)
    y = torch.tensor([names.index(r["id"]) for r in trainrows])
    x, v, w = (
        torch.from_numpy(np.load(n + ".npy")) for n in ("pairs", "validation", "head")
    )
    assert x.shape == (len(y), 3072) and v.shape == (len(valid), 3072)
    a = torch.nn.Parameter(torch.randn(32, 1280) * 0.01)
    b = torch.nn.Parameter(torch.zeros(len(cat), 32))
    down_a = torch.nn.Parameter(torch.randn(32, 1792) * 0.01)
    down_b = torch.nn.Parameter(torch.zeros(1280, 32))
    params = [a, b, down_a, down_b]
    weights = dict(
        lora_A=a,
        lora_B=b,
        down_A=down_a,
        down_B=down_b,
        norm=torch.from_numpy(np.load("norm.npy")),
        base=w,
    )
    opt = torch.optim.AdamW(
        [{"params": [a, b]}, {"params": [down_a, down_b], "lr": down_lr}], lr=0.003
    )
    memo = {}
    for epoch in range(41):
        if epoch % 5 == 0:
            with torch.no_grad():
                logits = project(v, weights)
                scores = []
                for row, l in zip(valid, logits.tolist(), strict=True):
                    svg = compose(cat, row["prompt"], l)
                    key = row["id"], svg
                    if key not in memo:
                        memo[key] = score(svg, row["svg"])
                    scores.append(memo[key])
                metrics = {k: float(np.mean([s[k] for s in scores])) for k in scores[0]}
                render = (metrics["ink_iou"] + metrics["ssim"]) / 2
                history.append(
                    dict(epoch=epoch, down_lr=down_lr, render=render, **metrics)
                )
                print(history[-1], flush=True)
                if render > best:
                    best = render
                    save_file(
                        weights,
                        "adapter.safetensors",
                    )
                    Path("catalogue.json").write_text(json.dumps(cat))
                Path("training.json").write_text(
                    json.dumps(
                        dict(
                            validation=history,
                            selected=max(history, key=lambda r: r["render"]),
                        ),
                        indent=2,
                    )
                )
                commit()
        if epoch == 40:
            break
        for idx in torch.randperm(len(x)).split(64):
            opt.zero_grad()
            loss = torch.nn.functional.cross_entropy(project(x[idx], weights), y[idx])
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite training loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1, error_if_nonfinite=True)
            opt.step()

    return best


def train(commit=lambda: None):
    history = []
    best = -1
    for lr in (0.003, 0.0003, 0.00003):
        best = fit(lr, best, history, commit)


if __name__ == "__main__":
    train()
