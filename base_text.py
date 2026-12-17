"""Greedy raw SVG decoding from the base. Discard impossible XML prefixes early."""

import json
from itertools import groupby
from xml.parsers.expat import ExpatError, ParserCreate

import mlx.core as mx
from mlx_lm import batch_generate
from mlx_lm.models.cache import KVCache

from decoder import inputs, load


def possible(s):
    if not ("<svg".startswith(s) or s.startswith("<svg")):
        return False
    if "<!" in s and "<!--" not in s:
        return False
    if 'xmlns="' in s and not (
        s.split('xmlns="')[1].startswith('http://www.w3.org/2000/svg"')
        or 'http://www.w3.org/2000/svg"'.startswith(s.split('xmlns="')[1])
    ):
        return False
    try:
        ParserCreate().Parse(s, False)
    except ExpatError:
        return False
    return True


m, t = load()
rows = list(map(json.loads, open("heldout.jsonl")))
rows.sort(key=lambda r: len(inputs(t, r["prompt"])))
todo = []
with open("base-text.jsonl", "w") as f:
    for size, group in groupby(rows, lambda r: len(inputs(t, r["prompt"]))):
        part = list(group)
        x = mx.array([inputs(t, r["prompt"]) for r in part])
        cache = [KVCache() for _ in m.layers]
        ids = [[] for _ in part]
        for step in range(24):
            x = m(x, cache=cache)[:, -1].argmax(-1)[:, None]
            keep = []
            for i, (token,) in enumerate(x.tolist()):
                ids[i].append(token)
                s = t.decode(ids[i]).strip()
                if token == 1 or "</svg>" in s or not possible(s):
                    print(
                        json.dumps(dict(id=part[i]["id"], text=s)), file=f, flush=True
                    )
                else:
                    keep.append(i)
            if not keep:
                part = []
                break
            if len(keep) != len(part):
                part = [part[i] for i in keep]
                ids = [ids[i] for i in keep]
                idx = mx.array(keep)
                x = x[idx]
                for c in cache:
                    c.keys, c.values = c.keys[idx], c.values[idx]
        todo.extend(part)
        print(size, len(todo), flush=True)
    if todo:

        class Tokenizer:
            eos_token_ids = {1}

            def decode(self, ids):
                return t.decode(ids)

        batch = batch_generate(
            m, Tokenizer(), [inputs(t, r["prompt"]) for r in todo], max_tokens=512
        )
        for r, s in zip(todo, batch.texts, strict=True):
            print(json.dumps(dict(id=r["id"], text=s)), file=f)
