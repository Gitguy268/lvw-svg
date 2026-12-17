"""Small offline student for Convert. Estimate word votes from UV decoder logits."""

import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

from design import COLORS, MARKS, aliases, badges
from head import logits

cat = json.load(open("catalogue.json"))
scores = logits(np.load("pairs.npy"), ".")
words = defaultdict(list)
for r, x in zip(map(json.loads, open("pairs.jsonl")), scores, strict=True):
    for word in set(re.findall("[a-z]{3,}", r["prompt"].lower())):
        words[word].append(x)
votes = {}
for word, examples in sorted(words.items()):
    if len(examples) > 24 or word in COLORS:
        continue
    s = np.mean(examples, axis=0) - scores.mean(axis=0)
    votes[word] = [list(cat)[i] for i in np.argsort(-s)[:3]]
model = dict(
    icons={k: v for k, v in cat.items() if k not in MARKS},
    votes=votes,
    colors=COLORS,
    marks=MARKS,
    badges=badges,
    aliases=aliases,
)
Path("browser.json").write_text(json.dumps(model, separators=(",", ":")))
