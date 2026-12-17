"""Fresh image check on CUDA, or a fresh CPU chart pass over saved decoder outputs."""

import json
import os
import statistics
from pathlib import Path

import torch

from engine import DECODE_LIMIT, generate, load, render, score
from predict import image_prompt


def confirm(archive=None):
    if archive:
        torch.set_num_threads(4)
    model, tok = load(device="cpu" if archive else "cuda")
    if archive:
        for module in (
            model.model.sam_model,
            model.model.vision_model,
            model.model.projector,
            model.chart_head,
        ):
            module.float()
        model.model.image_newline.data = model.model.image_newline.float()
    results = []
    for r in map(json.loads, open("confirmation.jsonl")):
        im = render(r["svg"], 512)
        if archive:
            original = (Path(archive) / f"base-{r['id']}.txt").read_text()
            baseline = (Path(archive) / f"unlimited-vector-{r['id']}.txt").read_text()
        else:
            (original,) = generate(model, tok, [im], DECODE_LIMIT)
            baseline = model.select_svg(im, original)
        raw = model.select_svg(im, original)
        svg = image_prompt(
            raw, "Preserve the shapes and original colours of this " + r["family"]
        )
        results.append(
            dict(
                id=r["id"],
                base=score(baseline, r["svg"]),
                text=score(svg, r["svg"]),
                matches=svg == baseline.strip(),
            )
        )
        print(r["id"], results[-1]["matches"], flush=True)
    assert len(results) == len(set(r["id"] for r in results)) == 32
    summary = {
        name: {
            k: statistics.mean(x[name][k] for x in results) for k in results[0][name]
        }
        for name in ["base", "text"]
    }
    print(summary)
    report = dict(
        summary=summary,
        archived_outputs=bool(archive),
        fresh_chart_head=True,
        samples=results,
    )
    Path("image-report.json").write_text(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    confirm(os.environ.get("UV_ARCHIVE"))
