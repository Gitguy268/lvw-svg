"""Image inference and render scoring adapted from Gitguy268/unlimited-vector."""

import contextlib
import io
import os
import re
from pathlib import Path

import cairosvg
import numpy as np
import torch
from defusedxml import ElementTree
from PIL import Image, ImageOps
from safetensors import safe_open
from safetensors.torch import load_file
from skimage.metrics import structural_similarity
from transformers import AutoModel, AutoTokenizer

BASE = Path(
    os.environ.get(
        "UV_CHECKPOINT",
        Path(__file__).resolve().parent / "../../unlimited-vector/checkpoint",
    )
).resolve()
IMAGE_TOKEN = 128815
IMAGE_LENGTH = 32 * 33 + 1
DECODE_LIMIT = 1536


def load(base=BASE, device="cuda"):
    tok = AutoTokenizer.from_pretrained(base, trust_remote_code=True)
    weights = list(Path(base).glob("model*.safetensors"))
    opts = {"low_cpu_mem_usage": True}
    if len(weights) == 1:
        with safe_open(weights[0], framework="pt", device="cpu") as f:
            if f.metadata() is None:
                opts = {"low_cpu_mem_usage": False, "state_dict": load_file(weights[0])}
    model = AutoModel.from_pretrained(
        base,
        trust_remote_code=True,
        use_safetensors=True,
        torch_dtype=torch.bfloat16,
        attn_implementation="eager",
        **opts,
    )
    return model.eval().to(device), tok


def render(svg, size):
    png = cairosvg.svg2png(
        bytestring=svg.encode(),
        output_width=size,
        output_height=size,
        background_color="white",
    )
    return Image.open(io.BytesIO(png)).convert("RGB")


def inputs(tok, image):
    rgba = ImageOps.exif_transpose(image).convert("RGBA")
    rgb = Image.new("RGB", rgba.size, "white")
    rgb.paste(rgba, mask=rgba.getchannel("A"))
    rgb = ImageOps.pad(
        rgb, (2048, 2048), method=Image.Resampling.BICUBIC, color=(127, 127, 127)
    )
    px = torch.from_numpy(np.array(rgb)).permute(2, 0, 1).float().div_(127.5).sub_(1)
    px = px.to(device="cuda", dtype=torch.bfloat16).unsqueeze(0)
    prefix = (
        [0]
        + [IMAGE_TOKEN] * IMAGE_LENGTH
        + tok.encode(" SVG:", add_special_tokens=False)
    )
    ids = torch.tensor([prefix], device="cuda")
    mask = torch.zeros_like(ids, dtype=torch.bool)
    mask[:, 1 : 1 + IMAGE_LENGTH] = True
    args = dict(
        input_ids=ids,
        attention_mask=torch.ones_like(ids),
        images_seq_mask=mask,
        images=[(px.new_zeros(1), px)],
        images_spatial_crop=torch.tensor([[1, 1]]),
    )
    return args


@torch.inference_mode()
def generate(model, tok, images, limit):
    rows = [inputs(tok, image) for image in images]
    args = {
        k: torch.cat([r[k] for r in rows])
        for k in (
            "input_ids",
            "attention_mask",
            "images_seq_mask",
            "images_spatial_crop",
        )
    }
    args["images"] = [r["images"][0] for r in rows]
    with (
        contextlib.redirect_stdout(io.StringIO()),
        torch.autocast("cuda", dtype=torch.bfloat16),
    ):
        output = model.generate(
            **args,
            max_new_tokens=limit,
            do_sample=False,
            use_cache=True,
            repetition_penalty=1.0,
            no_repeat_ngram_size=0,
            pad_token_id=tok.eos_token_id,
            eos_token_id=tok.eos_token_id,
        )
    return tok.batch_decode(
        output[:, args["input_ids"].shape[1] :], skip_special_tokens=True
    )


def score(text, ref):
    found = re.search(r"<svg\b.*?</svg\s*>", text, re.S)
    bad = {"renderable_vector": 0, "ssim": 0.0, "ink_iou": 0.0}
    if not found:
        return bad
    try:
        svg = found.group()
        safe(svg)
        pred = np.array(render(svg, 256))
    except Exception:
        return bad
    target = np.array(render(ref, 256))
    ink = pred.min(2) < 225
    true = target.min(2) < 225
    return {
        "renderable_vector": 1,
        "ssim": float(
            structural_similarity(target, pred, channel_axis=2, data_range=255)
        ),
        "ink_iou": float((ink & true).sum() / max(1, (ink | true).sum())),
    }


def safe(svg):
    if len(svg) > 65536 or "<!" in svg.replace("<!--", "") or "<?" in svg:
        raise ValueError("Unsupported markup")
    root = ElementTree.fromstring(svg)
    if root.tag not in ("svg", "{http://www.w3.org/2000/svg}svg"):
        raise ValueError("Expected SVG")
    for el in root.iter():
        if (
            el.tag.split("}")[-1]
            not in "svg g path circle rect ellipse line polyline polygon title desc text tspan defs linearGradient radialGradient stop clipPath mask marker symbol filter feGaussianBlur feComposite feMerge feMergeNode feFlood feOffset feColorMatrix".split()
        ):
            raise ValueError("Unsupported element")
        for key, value in el.attrib.items():
            if key.lower().split("}")[-1].startswith(
                ("on", "href", "src", "style", "base")
            ) or re.search(r"url\s*\(\s*(?!#[\w.-]+\))|@|\\|/\*", value, re.I):
                raise ValueError("Unsafe attribute")
    return root
