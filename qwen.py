import json
import sys
import time
from pathlib import Path

import mlx.core as mx
from mlx_lm import batch_generate, load

mx.set_cache_limit(128 * 1024**2)
full = sys.argv[1] == "qwen-full"
model, tok = load("qwen-bf16" if full else "qwen")
teacher = sys.argv[1] == "teacher"
if teacher:
    tasks = {
        n: f"Give 4 different short concrete captions for a {n.replace('-', ' ')} icon in the {cat} category. Include shape details or functional synonyms. No brands. Only 4 short lines, no bullets."
        for cat, *names in map(str.split, open("subjects.txt"))
        for n in names
    }
else:
    tasks = {
        r["id"]: (
            "Return only a single minified SVG, viewBox 0 0 24 24. Use simple flat shapes and at most 12 paths. No comments, groups, filters, scripts, images, markdown, or explanation. Keep it under 300 tokens. "
            if full
            else 'Write only a complete clean editable SVG with viewBox="0 0 24 24", no scripts or images, at most 12 paths. '
        )
        + r["prompt"]
        for r in map(json.loads, open("heldout.jsonl"))
    }
out = Path(sys.argv[1] + ".jsonl")
done = {r["id"] for r in map(json.loads, out.open())} if out.exists() else set()
keys = [k for k in tasks if k not in done]
for i in range(0, len(keys), 24):
    chunk = keys[i : i + 24]
    inputs = [
        tok.apply_chat_template(
            [dict(role="user", content=tasks[k])],
            tokenize=True,
            enable_thinking=False,
            add_generation_prompt=True,
        )
        for k in chunk
    ]
    t = time.time()
    batch = batch_generate(model, tok, inputs, max_tokens=96 if teacher else 512)
    with out.open("a") as f:
        for k, s in zip(chunk, batch.texts, strict=True):
            print(json.dumps(dict(id=k, text=s)), file=f)
    print(i, len(chunk), time.time() - t, batch.texts[0], flush=True)
