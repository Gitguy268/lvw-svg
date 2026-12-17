"""Small release checks for split leakage, safety, and the 256-pixel scorer."""

import hashlib
import json
import re
from collections import Counter

import numpy as np

from design import catalogue, compose
from engine import render, safe, score
from head import project
from predict import image_prompt
from train import read


def ink(svg):
    return hashlib.sha256(
        (np.asarray(render(svg, 256)).min(2) < 225).tobytes()
    ).digest()


def check_tail():
    rng = np.random.default_rng(42)
    x = rng.normal(size=(2, 3072))
    w = {
        k: rng.normal(size=shape)
        for k, shape in dict(
            base=(5, 1280),
            norm=(1280,),
            down_A=(2, 1792),
            down_B=(1280, 2),
            lora_A=(2, 1280),
            lora_B=(5, 2),
        ).items()
    }
    # A fused projection must match the two low-rank updates in the cached path.
    h = x[:, :1280] + x[:, 1280:] @ (w["down_B"] @ w["down_A"]).T
    h *= w["norm"] / np.sqrt((h * h).mean(1, keepdims=True) + 1e-6)
    expected = h @ w["base"].T + h @ w["lora_A"].T @ w["lora_B"].T
    np.testing.assert_allclose(project(x, w), expected, atol=1e-9)
    w["down_B"].fill(0)
    w["lora_B"].fill(0)
    np.testing.assert_allclose(project(x, w), project(x, w, adapt=False))


def check():
    check_tail()
    train = read("pairs")
    valid = read("validation")
    test = read("heldout")
    from corpus import icon

    metadata = json.load(open("node_modules/@tabler/icons/icons.json"))
    for r in test:
        source = metadata[r["id"]]
        assert source["category"] != "Brand"
        assert r["prompt"] == source["name"].replace("-", " ")
        assert r["svg"] == icon("tabler", r["id"])
    assert not {r["id"] for r in test}.intersection(
        r["id"].removeprefix("icon-") for r in read("base-pairs")
    )
    names = {r["id"] for r in test + valid}
    assert len(test) == 300 and len(names) == 320
    assert not names.intersection(r["id"] for r in train)
    assert not names.intersection(
        r["id"][5:] for r in read("confirmation") if r["family"] == "icon"
    )
    pattern = re.compile(
        r"\b(?:" + "|".join(n.replace("-", "[ -]") for n in names) + r")\b", re.I
    )
    assert not any(pattern.search(r["prompt"]) for r in train)
    assert all(3 <= v <= 5 for v in Counter(r["id"] for r in train).values())
    assert len({(r["prompt"], r["id"]) for r in train}) == len(train)
    train_ink = {ink(s) for s in {r["svg"] for r in train}}
    overlap = [r["id"] for r in test + valid if ink(r["svg"]) in train_ink]
    assert not overlap, overlap
    cat = catalogue(train)
    prompt = 'blue orbit logo "A & <B>"'
    logo = compose(cat, prompt, [0] * len(cat))
    assert "A &amp; &lt;B&gt;" in logo and "#2454d8" in logo
    assert score(logo, logo)["ink_iou"] == 1
    assert "#dc3434" in image_prompt(logo, "red")
    for s in [
        "<image/>",
        "<script/>",
        "<foreignObject/>",
        '<path onload="bad"/>',
        '<path fill="url(https://example.org)"/>',
        "<g>",
    ]:
        assert not any(score("<svg>" + s + "</svg>", logo).values())
    for r in train + test + valid:
        root = safe(r["svg"])
        assert (
            root.get("viewBox") == "0 0 24 24" and len(root.findall(".//{*}path")) <= 12
        )
    print(
        len(train),
        "training pairs,",
        len(names),
        "reserved names, no matching foreground masks",
    )


if __name__ == "__main__":
    check()
