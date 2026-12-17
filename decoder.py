"""Unlimited-Vector decoder. A zero image skips the entire vision branch."""

import json
import os
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
from mlx_lm.models.deepseek import Model, ModelArgs, create_attention_mask, swiglu
from tokenizers import Tokenizer

BASE = Path(
    os.environ.get(
        "UV_CHECKPOINT",
        str(Path(__file__).resolve().parent / "../../unlimited-vector/checkpoint"),
    )
)


def load():
    mx.set_cache_limit(128 * 1024**2)
    cfg = json.loads((BASE / "config.json").read_text())
    m = Model(ModelArgs.from_dict(cfg))
    vocab = Tokenizer.from_file(str(BASE / "tokenizer.json"))
    weights = {}
    for f in sorted(BASE.glob("model-*.safetensors")):
        weights.update(
            {
                k: v
                for k, v in mx.load(str(f)).items()
                if k.startswith(
                    ("model.layers.", "model.norm.", "model.embed_tokens.", "lm_head.")
                )
            }
        )
    m.load_weights(list(m.sanitize(weights).items()))
    nn.quantize(m, bits=8, group_size=64)
    for layer in [m.model.embed_tokens, *m.layers, m.lm_head]:
        mx.eval(layer.parameters())
    m.eval()
    return m, vocab


def tokens(t, s):
    return t.encode(s, add_special_tokens=False).ids


def inputs(t, p):
    return [0] + tokens(t, p + " SVG:")


# Constrain the next token to an SVG group id. Each id expands to editable geometry.
def states(m, t, prompts):
    batch = [inputs(t, p) + tokens(t, '<svg><g id="s') for p in prompts]
    n = max(map(len, batch))
    ids = mx.array([x + [1] * (n - len(x)) for x in batch])
    h = m.model.embed_tokens(ids)
    mask = create_attention_mask(h)
    for layer in m.layers[:-1]:
        h = layer(h, mask)
    last = m.layers[-1]
    h = h + last.self_attn(last.input_layernorm(h), mask)
    h = h[mx.arange(len(batch)), mx.array([len(x) - 1 for x in batch])][:, None, :]
    u = last.post_attention_layernorm(h)
    shared = last.mlp.shared_experts
    z = swiglu(shared.gate_proj(u), shared.up_proj(u))
    # Only the last token's down projection has a trainable residual.
    return mx.concatenate([h + last.mlp(u), z], axis=-1)[:, 0].astype(mx.float32)


def projection(m, t, n):
    ids = [tokens(t, str(i)) for i in range(n)]
    assert all(len(i) == 1 for i in ids)
    head = m.lm_head
    return mx.dequantize(head.weight, head.scales, head.biases, group_size=64, bits=8)[
        mx.array(ids).flatten()
    ].astype(mx.float32)
