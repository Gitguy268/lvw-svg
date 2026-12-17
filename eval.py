import hashlib
import json
import re
import statistics
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from transformers import CLIPModel, CLIPProcessor

from design import compose
from engine import render, safe, score
from head import logits
from train import read

torch.set_num_threads(4)


def generate():
    data = read("heldout")
    cat = json.load(open("catalogue.json"))
    scores = logits(np.load("heldout.npy"), ".")
    with open("candidate.jsonl", "w") as f:
        for r, l in zip(data, scores, strict=True):
            print(
                json.dumps(
                    dict(id=r["id"], text=compose(cat, r["prompt"], l.tolist()))
                ),
                file=f,
            )


def roundtrip(svgs):
    script = """const {optimize}=require('svgo');
const data=JSON.parse(require('node:fs').readFileSync(0,'utf8'));
console.log(JSON.stringify(data.map(s=>{
  if (!s) return "";
  try {return optimize(s,{multipass:true}).data} catch {return ""}
})))"""
    result = subprocess.run(
        ["node", "-e", script],
        input=json.dumps(svgs),
        text=True,
        capture_output=True,
        check=True,
    )
    return json.loads(result.stdout)


def vector(text):
    found = re.search(r"<svg\b.*?</svg\s*>", text, re.S)
    if found:
        try:
            s = found.group()
            root = safe(s)
            im = render(s, 256)
            if np.asarray(im).min() < 225:
                return im, len(root.findall(".//{*}path"))
        except Exception:
            pass
    return None, 0


@torch.inference_mode()
def measure(name):
    data = read("heldout")
    results = read(name)
    outputs = {r["id"]: r["text"] for r in results}
    assert len(data) == len(outputs) == len(results) == 300 and set(outputs) == {
        r["id"] for r in data
    }
    texts = [outputs[r["id"]] for r in data]
    stats = []
    vectors = []
    for text in texts:
        match = re.search(r"<svg\b.*?</svg\s*>", text, re.S)
        try:
            safe(match[0] if match else "")
            vectors.append(match[0])
        except Exception:
            vectors.append("")
    optimized = roundtrip(vectors)
    assert len(optimized) == 300
    model = CLIPModel.from_pretrained("clip").eval()
    proc = CLIPProcessor.from_pretrained("clip")
    for start in range(0, len(data), 12):
        batch = data[start : start + 12]
        imgs = [vector(texts[start + j]) for j in range(len(batch))]
        args = proc(
            images=[im or Image.new("RGB", (256, 256), "white") for im, _ in imgs],
            text=[r["prompt"] for r in batch],
            return_tensors="pt",
            padding=True,
        )
        out = model(**args)
        cos = (out.image_embeds * out.text_embeds).sum(-1)
        for j, (im, paths) in enumerate(imgs):
            i = start + j
            record = dict(
                id=data[i]["id"],
                valid=im is not None,
                paths=paths,
                clip=cos[j].item() if im else 0.0,
            )
            record.update(
                score(vectors[i], data[i]["svg"])
                if im
                else dict(renderable_vector=0, ssim=0.0, ink_iou=0.0)
            )
            record["roundtrip_ssim"] = (
                score(optimized[i], vectors[i])["ssim"] if im else 0.0
            )
            stats.append(record)
        if start % 60 == 0:
            print(name, start, flush=True)
    means = {k: statistics.mean(r[k] for r in stats) for k in stats[0] if k != "id"}
    means["median_paths"] = statistics.median(r["paths"] for r in stats)
    valid = [r["clip"] for r in stats if r["valid"]]
    means["conditional_clip"] = statistics.mean(valid) if valid else None
    means["min_roundtrip_ssim"] = min(r["roundtrip_ssim"] for r in stats)
    means["svgo_pass"] = sum(r["roundtrip_ssim"] >= 0.99 for r in stats)
    Path(name + "-scores.json").write_text(
        json.dumps(dict(summary=means, results=stats), indent=2)
    )
    print(means, flush=True)


def sheet():
    data = read("heldout")
    cols = ["qwen-full", "base-text", "candidate"]
    outputs = [{r["id"]: r["text"] for r in read(k)} for k in cols]
    page = Image.new("RGB", (1800, 1900), "#f4f3ef")
    d = ImageDraw.Draw(page)

    def font(n, b=False):
        return ImageFont.truetype(
            "/System/Library/Fonts/Supplemental/Arial"
            + (" Bold" if b else "")
            + ".ttf",
            n,
        )

    d.text(
        (40, 26),
        "LvW-SVG    /    Text to editable icons",
        font=font(40, True),
        fill="#162942",
    )
    d.text(
        (40, 86),
        "Every tenth held-out prompt   •   512-token zero-shot budget   •   A dash means no complete, safe, visible SVG",
        font=font(22),
        fill="#41536c",
    )
    for i, r in enumerate(data[::10]):
        x = 34 + (i // 10) * 585
        y = 177 + (i % 10) * 170
        if i % 10 == 0:
            for j, label in enumerate(["Reference", "Qwen BF16", "UV base", "LvW-SVG"]):
                d.text(
                    (x + 74 + 137 * j, 148),
                    label,
                    font=font(19, True),
                    anchor="mm",
                    fill="#176960" if j == 3 else "#41536c",
                )
        d.rounded_rectangle((x, y, x + 560, y + 160), 12, "white")
        d.text(
            (x + 16, y + 9),
            f"{i * 10 + 1:03}    {r['prompt']}",
            font=font(19, True),
            fill="#182c47",
        )
        for j, svg in enumerate([r["svg"]] + [o[r["id"]] for o in outputs]):
            im, _ = vector(svg)
            if im:
                page.paste(
                    im.resize((106, 106), Image.Resampling.LANCZOS),
                    (x + 21 + 137 * j, y + 42),
                )
            else:
                d.text(
                    (x + 74 + 137 * j, y + 92),
                    "—",
                    font=font(26),
                    anchor="mm",
                    fill="#98a3b5",
                )
    page.save("contact-sheet.png")


def baseline():
    reports = {
        n: json.load(open(n + "-scores.json"))["summary"]
        for n in ("qwen-full", "base-text")
    }
    reports["test"] = hashlib.sha256(Path("heldout.jsonl").read_bytes()).hexdigest()
    reports["minimum_clip"] = max(
        reports["qwen-full"]["clip"] + 0.03, reports["base-text"]["clip"]
    )
    reports["image"] = json.load(open("image-report.json"))["summary"]["base"]
    for k in ("qwen-full", "base-text"):
        r = reports[k]
        r["checks"] = dict(
            valid=r["valid"] >= 0.97,
            paths=r["median_paths"] <= 12,
            svgo=r["min_roundtrip_ssim"] >= 0.99,
            clip=r["clip"] >= reports["minimum_clip"],
        )
    Path("baseline-report.json").write_text(json.dumps(reports, indent=2))
    print(reports)


def gate():
    c, q, b = [
        json.load(open(k + "-scores.json"))["summary"]
        for k in ("candidate", "qwen-full", "base-text")
    ]
    img = json.load(open("image-report.json"))
    check = dict(
        valid=c["valid"] >= 0.97,
        clip=c["clip"] >= max(q["clip"] + 0.03, b["clip"]),
        paths=c["median_paths"] <= 12,
        svgo=c["min_roundtrip_ssim"] >= 0.99,
        image=img["summary"]["text"]["ink_iou"] >= img["summary"]["base"]["ink_iou"],
    )
    sheet()
    Path("gate.json").write_text(
        json.dumps(
            dict(
                checks=check,
                candidate=c,
                qwen=q,
                base=b,
                image=img["summary"],
                replay=img["archived_outputs"],
            ),
            indent=2,
        )
    )
    print(check)
    if not all(check.values()):
        print("Gate failed. Publish with failure disclosure.")


if __name__ == "__main__":
    for a in sys.argv[1:]:
        if a == "candidate":
            generate()
        if a == "baseline":
            baseline()
        elif a == "gate":
            gate()
        else:
            measure(a)
