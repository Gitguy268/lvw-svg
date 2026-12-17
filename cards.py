"""Generate cards only from the selected checkpoint and completed measurements."""

import json
import shutil
from collections import Counter
from pathlib import Path

from safetensors.numpy import load_file


def read(name):
    return json.loads(Path(name + ".json").read_text())


def rows(name):
    return list(map(json.loads, open(name + ".jsonl")))


g = read("gate")
training = read("training")
stats = read("exports")
report = read("image-report")
pairs = rows("pairs")
counts = Counter(r["source"] for r in pairs)
cat = read("catalogue")
w = load_file("adapter.safetensors")
trained = sum(v.size for k, v in w.items() if k not in ("norm", "base"))
n = len(rows("heldout"))
assert g["qwen"] == read("qwen-full-scores")["summary"]
assert g["base"] == read("base-text-scores")["summary"]
assert g["candidate"] == read("candidate-scores")["summary"]
assert len(report["samples"]) == 32
changed = sum(
    a["text"] != b["text"]
    for a, b in zip(rows("no-adapter"), rows("candidate"), strict=True)
)
c, q, b = g["candidate"], g["qwen"], g["base"]
a = read("no-adapter-scores")["summary"]
model = "Lucasgitguy-co/Unlimited-Vector-Text"
hub = "https://huggingface.co/" + model
forms = {
    "": "adapter.safetensors",
    "-MLX": "head-mlx.safetensors",
    "-GGUF": "head.gguf",
    "-ONNX": "head.onnx",
}
failed = [k for k, ok in g["checks"].items() if not ok]
verdict = (
    "Failed " + ", ".join(failed) + "." if failed else "Passed the measured checks."
)
if g["replay"]:
    verdict += (
        " Image preservation used replay. A fresh end-to-end CUDA pass is unverified."
    )
image = g["image"]
matches = sum(r["matches"] for r in report["samples"])
image_method = (
    "Replayed published decoder outputs through a fresh CPU chart encoder and selector."
    if g["replay"]
    else "Regenerated image candidates on CUDA."
)
formats = []
for suffix, file in forms.items():
    formats.append(
        f"| [{suffix[1:] or 'Main'}]({hub + suffix}) | {file} | {stats[file]['matched']}/{n} |"
    )
for kind in ("fp16", "int8"):
    file = f"head-{kind}.onnx"
    formats.append(
        f"| [ONNX {kind}]({hub}-ONNX) | {file} | {stats[file]['matched']}/{n} |"
    )
systems = []
for name, s in [
    ("LvW-SVG", c),
    ("Same rules without LoRA", a),
    ("Qwen3.5-2B BF16", q),
    ("Unlimited-Vector raw text", b),
]:
    systems.append(
        f"| {name} | {round(n * s['valid'])}/{n} | {s['clip']:.5f} | {s['ink_iou']:.5f} | {s['ssim']:.5f} |"
    )
for suffix, file in forms.items():
    repo = model + suffix
    dest = Path("release", repo.split("/")[1])
    text = f"""---
license: mit
base_model: Lucasgitguy-co/Unlimited-Vector
tags:
- svg
- text-to-svg
- icons
- {suffix[1:].lower() or "safetensors"}
---

# Unlimited-Vector-Text{suffix} · LvW-SVG

Draft editable icons and geometric wordmarks from short English prompts. This package contains `{file}` and requires [Unlimited-Vector](https://huggingface.co/Lucasgitguy-co/Unlimited-Vector). [Source and CI](https://github.com/Gitguy268/lvw-svg) · [Reproduction guide]({hub}/blob/main/REPRODUCE.md)

The decoder chooses among {len(cat) - len({r["id"] for r in pairs if r["source"] == "synthetic"})} icon subjects and {len({r["id"] for r in pairs if r["source"] == "synthetic"})} marks. It predicts a group ID that expands into existing editable artwork. A matching subject name gets a score boost. Explicit rules handle badges, colors, shapes and quoted text. Unknown subjects can produce unrelated symbols. The [contact sheet](contact-sheet.png) shows both outcomes. The model composed a flag with a flame, but the horse prompt returned a croissant and the beach bag prompt returned a lamp.

## Install

On Apple Silicon, use Python 3.12, uv and the Hugging Face CLI. Start in an empty directory.

```sh
hf download {repo} --local-dir lvw-svg
hf download Lucasgitguy-co/Unlimited-Vector --revision 1867ee80a6f5f6554b47a7ce79d5b4ccc84a41e1 --include 'checkpoint/*' --local-dir uv-base
export UV_CHECKPOINT="$PWD/uv-base/checkpoint"
cd lvw-svg
uv venv --python 3.12 .mlx
uv pip install --python .mlx/bin/python -r requirements-mlx.txt
.mlx/bin/python predict.py "red and teal lamp" lamp.svg
.mlx/bin/python predict.py 'teal orbit logo "Nuviro"' mark.svg
```

For dark centered sketches, install Cairo and add `--sketch sketch.png`. On Homebrew set `DYLD_FALLBACK_LIBRARY_PATH=/opt/homebrew/lib:/usr/lib`. For raster images use a separate CUDA environment with requirements.txt and run `python predict.py "blue" output.svg --image input.png`. That path runs trusted custom code from the pinned base and can recolor its output. It does not interpret arbitrary geometric edits.

## Gate

{verdict}

The {n} test prompts are real Tabler icon names with spaces. Complete names and artwork masks were excluded from fine-tuning. Individual words can recur. Base pretraining overlap is unknown. The test measures short icon queries. Longer descriptions, logos, sketch matching and the separate Convert word-vote tool are outside this gate.

| System | Visible safe SVGs | CLIP cosine | Foreground IoU | RGB SSIM |
| --- | ---: | ---: | ---: | ---: |
{chr(10).join(systems)}

CLIP ViT-B/32 uses a white background. Invalid or blank SVGs score zero. Both raw baselines had a 512-token budget. Qwen's mean on valid outputs alone was {q["conditional_clip"] or 0:.5f}. Most of the all-prompt improvement over Qwen came from returning more valid SVGs. The required all-prompt cosine was {max(q["clip"] + 0.03, b["clip"]):.5f}. The validity threshold was 97%. LoRA changed {changed} outputs relative to the same grammar without either update. The mean CLIP change from LoRA was {c["clip"] - a["clip"]:+.5f}.

The median path count was {c["median_paths"]:g} against a limit of 12. Multipass SVGO retained at least 0.99 RGB SSIM for {c["svgo_pass"]}/{n} outputs. Minimum SSIM was {c["min_roundtrip_ssim"]:.5f}.

{image_method} The preserve-colors prompt matched {matches}/{len(report["samples"])} base SVGs. Foreground IoU was {image["text"]["ink_iou"]:.5f} against {image["base"]["ink_iou"]:.5f} for the base. [Per-prompt scores]({hub}/blob/main/candidate-scores.json) · [Image report]({hub}/blob/main/image-report.json)

![Every tenth frozen search prompt](contact-sheet.png)

## Formats

| Package | Decoder tail | Identical SVGs using cached features |
| --- | --- | ---: |
{chr(10).join(formats)}

All formats use the frozen MLX decoder and Python composer in this release. GGUF stores custom tensors and needs head.py. Standard llama.cpp cannot load it as a standalone model. ONNX takes float32 features of width {w["base"].shape[1] + w["down_A"].shape[1]} and returns {len(cat)} scores. FP16 and INT8 compress the matrix weights with float32 computation. Use head.onnx for full precision. The compact files can change close decisions.

## Training and licences

The [base](https://huggingface.co/Lucasgitguy-co/Unlimited-Vector) and adapter use MIT. The frozen decoder uses 8-bit MLX weights. Rank-{w["lora_A"].shape[0]} LoRA updates the final shared expert's down projection and constrained output rows, with {trained:,} trainable parameters. Epoch {training["selected"]["epoch"]} with a shared-expert learning rate of {training["selected"]["down_lr"]:g} won solely on the mean of foreground IoU and RGB SSIM at 256 px across {len(rows("validation"))} development prompts. Its score was {training["selected"]["render"]:.5f}.

[Training manifest]({hub}/blob/main/pairs.jsonl) with {len(pairs):,} pairs. Qwen3.5-2B (Apache-2.0) supplied captions, including paraphrases of reviewed hints. Names, categories and available Tabler tags supplied additional context. The artwork uses a 24-unit viewBox, stroke or fill and two-color variants. The allowlist excludes brand logos.

| Source | Licence | Pairs |
| --- | --- | ---: |
| Lucide, including Feather derivatives | ISC and MIT | {counts["lucide"]} |
| Tabler | MIT | {counts["tabler"]} |
| Heroicons | MIT | {counts["heroicons"]} |
| Phosphor | MIT | {counts["ph"]} |
| Iconoir | MIT | {counts["iconoir"]} |
| Generated abstract marks and wordmarks | MIT | {counts["synthetic"]} |

See [NOTICE](NOTICE) and the bundled licences. Retain applicable notices when sharing derived artwork.
"""
    (dest / "README.md").write_text(text)
    if not suffix:
        Path("README.md").write_text(text)
    evidence = ["gate.json", "contact-sheet.png", "stage.log", "exports.json"]
    if not suffix:
        evidence.extend(
            [
                "candidate.jsonl",
                "candidate-scores.json",
                "qwen-full-scores.json",
                "base-text-scores.json",
                "no-adapter-scores.json",
            ]
        )
    for f in evidence:
        shutil.copyfile(f, dest / f)
