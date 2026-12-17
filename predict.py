"""Generate an icon or logo. Image inputs use the original chart-aware UV path."""

import argparse
import json
import re
from pathlib import Path

import numpy as np

from design import colors, compose
from head import logits

HOME = Path(__file__).resolve().parent


def sketch_scores(path, cat):
    import io

    from cairosvg import svg2png
    from PIL import Image, ImageOps

    with Image.open(path) as src:
        im = ImageOps.exif_transpose(src).convert("RGBA")
    white = Image.new("RGB", im.size, "white")
    white.paste(im, mask=im.getchannel("A"))
    ink = np.asarray(ImageOps.pad(white, (64, 64), color="white")).min(2) < 225
    if not ink.any():
        raise ValueError("No dark strokes in sketch")
    ranks = []
    for variants in cat.values():
        png = svg2png(
            bytestring=variants["line"].encode(),
            output_width=64,
            output_height=64,
            background_color="white",
        )
        other = np.asarray(Image.open(io.BytesIO(png)).convert("RGB")).min(2) < 225
        ranks.append((ink & other).sum() / (ink | other).sum())
    return np.array(ranks)


def predict(prompt, sketch=None):
    from decoder import load, states

    cat = json.loads((HOME / "catalogue.json").read_text())
    model, t = load()
    x = np.asarray(states(model, t, [prompt]))
    scores = logits(x, HOME)[0]
    if sketch:
        scores = scores + 24 * sketch_scores(sketch, cat)
    return compose(cat, prompt, scores.tolist())


def image_prompt(raw, prompt):
    from engine import safe

    result = re.search(r"<svg\b.*?</svg\s*>", raw, re.S)
    if not result:
        raise ValueError("Incomplete vector")
    svg = result.group()
    safe(svg)
    palette = colors(prompt)
    if palette:
        ink = re.compile(r'(?<=["\'])#(?!ffffff)[0-9a-f]{6}(?=["\'])', re.I)
        mapping = dict.fromkeys(ink.findall(svg))
        for i, k in enumerate(mapping):
            mapping[k] = palette[min(i, len(palette) - 1)]
        svg = ink.sub(lambda m: mapping[m[0]], svg)
    return svg


def from_image(file, prompt):
    from PIL import Image

    from engine import BASE, DECODE_LIMIT, generate, load

    model, tok = load(BASE)
    with Image.open(file) as im:
        (original,) = generate(model, tok, [im], DECODE_LIMIT)
        return image_prompt(model.select_svg(im, original), prompt)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("prompt")
    p.add_argument("output", type=Path)
    image = p.add_mutually_exclusive_group()
    image.add_argument(
        "--image",
        type=Path,
        help="Vectorize with the full CUDA model and apply prompt colors",
    )
    image.add_argument(
        "--sketch",
        type=Path,
        help="Use silhouette overlap to guide icon selection on Apple Silicon",
    )
    a = p.parse_args()
    if not 0 < len(a.prompt.strip()) <= 512:
        p.error("Prompt must contain 1–512 characters")
    if a.output.exists():
        p.error("Output already exists")
    result = from_image(a.image, a.prompt) if a.image else predict(a.prompt, a.sketch)
    with a.output.open("x") as f:
        f.write(result + "\n")
