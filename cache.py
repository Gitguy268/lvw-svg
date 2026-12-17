import json
import time

import mlx.core as mx
import numpy as np

from decoder import inputs, load, projection, states, tokens
from head import project


def cache(split):
    rows = list(map(json.loads, open(split + ".jsonl")))
    order = sorted(range(len(rows)), key=lambda i: len(rows[i]["prompt"]))
    data = np.zeros((len(rows), 3072), dtype="float32")
    for i in range(0, len(order), 24):
        idx = order[i : i + 24]
        data[idx] = np.asarray(states(m, t, [rows[j]["prompt"] for j in idx]))
        if i % 96 == 0:
            print(split, i, round(time.time() - start), flush=True)
    np.save(split + ".npy", data)
    if split == "pairs":
        np.save("norm.npy", np.asarray(m.model.norm.weight.astype(mx.float32)))
        np.save(
            "head.npy", np.asarray(projection(m, t, len(set(r["id"] for r in rows))))
        )


if __name__ == "__main__":
    import sys

    start = time.time()
    m, t = load()
    prompt = "a simple lamp"
    ids = inputs(t, prompt) + tokens(t, '<svg><g id="s')
    exact = m.model(mx.array([ids]))[:, -1].astype(mx.float32)
    norm = np.asarray(m.model.norm.weight.astype(mx.float32))
    w = np.asarray(projection(m, t, 3))
    cached = project(
        np.asarray(states(m, t, [prompt])), {"norm": norm, "base": w}, adapt=False
    )
    np.testing.assert_allclose(cached, np.asarray(exact) @ w.T, atol=0.1, rtol=0.01)
    for split in sys.argv[1:]:
        cache(split)
