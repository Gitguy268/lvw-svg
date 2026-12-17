"""Ask the teacher to rephrase the reviewed hints for subjects with duplicate captions."""

import json
from pathlib import Path

import mlx.core as mx
from mlx_lm import batch_generate, load

mx.set_cache_limit(128 * 1024**2)
model, tok = load("qwen")
hints = json.load(open("extra.json"))
out = {}
for i in range(3):
    prompts = [
        tok.apply_chat_template(
            [
                dict(
                    role="user",
                    content=f"Describe a {name} icon. Rephrase this visual hint in 5 to 9 words: {lines[i]}. Only output one short caption. No explanation.",
                )
            ],
            tokenize=True,
            enable_thinking=False,
            add_generation_prompt=True,
        )
        for name, lines in hints.items()
    ]
    batch = batch_generate(model, tok, prompts, max_tokens=28)
    for k, s in zip(hints, batch.texts, strict=True):
        out.setdefault(k, []).append(s.strip().splitlines()[0].strip(' "'))
assert all(len(set(v)) == 3 and all(len(c) > 8 for c in v) for v in out.values())
Path("refined.json").write_text(json.dumps(out, indent=2))
