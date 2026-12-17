import re
from html import escape

OPEN = '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">'
COLORS = {
    "blue": "#2454d8",
    "red": "#dc3434",
    "green": "#068660",
    "purple": "#7037bc",
    "orange": "#ef681f",
    "black": "#111111",
    "teal": "#00857e",
    "gold": "#db950e",
    "pink": "#dc467b",
}
MARKS = {
    "orbit": '<circle cx="12" cy="12" r="6"/><ellipse cx="12" cy="12" rx="11" ry="3" transform="rotate(-35 12 12)" fill="none" stroke="#f77942" stroke-width="2"/>',
    "peaks": '<path d="M1 20 10 3 19 20Z"/><path fill="#f77942" d="M9 20 16 7 23 20Z"/>',
    "tiles": '<rect x="2" y="2" width="14" height="14" rx="4"/><rect x="8" y="8" width="14" height="14" rx="4" fill="#f77942"/>',
    "rings": '<path fill="none" stroke="#172033" stroke-width="3" d="M16 12a7 7 0 1 1-14 0 7 7 0 1 1 14 0"/><circle cx="15" cy="12" r="7" stroke="#f77942" stroke-width="3" fill="none"/>',
}


def colors(prompt):
    return [
        COLORS.get(w, w)
        for w in re.findall(
            r"#[a-f0-9]{6}\b|\b(?:" + "|".join(COLORS) + r")\b", prompt.lower()
        )
    ]


def logo(shape, word=""):
    body = f'<g fill="#172033">{MARKS[shape]}</g>'
    if word:
        body = f'<g transform="translate(4 0) scale(.67)">{body}</g><text x="12" y="21" font-size="{min(4, 30 / len(word)):.2f}" text-anchor="middle" font-family="sans-serif" fill="#172033">{escape(word)}</text>'
    return OPEN + body + "</svg>"


def paint(svg, prompt):
    c = colors(prompt)
    if c:
        svg = svg.replace("#172033", c[0])
    if len(c) > 1:
        svg = svg.replace("#f77942", c[1])
    return svg


def catalogue(rows):
    out = {}
    for r in rows:
        mode = (
            "duo"
            if "#ffdfaa" in r["svg"]
            else "fill"
            if r["prompt"].startswith("filled ")
            else "line"
        )
        out.setdefault(r["id"], {}).setdefault(mode, r["svg"])
    return out


badges = {
    "bolt": "M14 2 4 14h7l-1 8 10-12h-7Z",
    "check": "M3 12l6 6L21 6",
    "cancel": "M5 5l14 14M5 19 19 5",
    "plus": "M3 12h18M12 3v18",
    "minus": "M3 12h18",
    "question": "M5 8a7 6 0 1 1 7 6v2m0 4v1",
    "warning": "M12 3v11m0 6v1",
    "up": "M12 21V3m-8 8 8-8 8 8",
    "down": "M12 3v18m-8-8 8 8 8-8",
    "left": "M21 12H3m8-8-8 8 8 8",
    "right": "M3 12h18m-8-8 8 8-8 8",
    "dollar": "M19 6H9a3 3 0 0 0 0 6h6a3 3 0 0 1 0 6H5M12 2v20",
}
aliases = {
    "x": "cancel",
    "exclamation": "warning",
    "cog": "settings",
    "slash": "off",
    "add": "plus",
    "remove": "minus",
    "edit": "pencil",
    "closed": "off",
}


def compose(cat, prompt, logits):
    if (
        not prompt.strip()
        or len(prompt) > 512
        or any(ord(c) < 32 and c not in "\r\n\t" for c in prompt)
    ):
        raise ValueError("Enter a short description (1 to 512 characters)")
    words = re.findall("[a-z]+", prompt.lower())
    phrase = " " + " ".join(words) + " "
    names = list(cat)
    matches = [n for n in names if " " + n.replace("-", " ") + " " in phrase]
    matches.sort(key=lambda k: (phrase.index(" " + k.replace("-", " ") + " "), -len(k)))
    if set(words) & {"logo", "mark", "wordmark"}:
        shape = next((k for k in MARKS if k in words), None)
        if not shape:
            shape = max(MARKS, key=lambda n: logits[names.index(n)])
        word = re.search(r'["“]([^"”]+)["”]', prompt)
        if word and len(word[1]) > 32:
            raise ValueError("Wordmark exceeds 32 characters")
        return paint(logo(shape, word[1] if word else ""), prompt)
    scores = list(logits)
    if matches:
        scores[names.index(matches[0])] += 12
    i = max(range(len(names)), key=scores.__getitem__)
    name = names[i]
    choices = cat[name]
    c = colors(prompt)
    mode = (
        "duo"
        if len(c) > 1 or "duotone" in words
        else "fill"
        if set(words) & {"solid", "fill", "filled"}
        else "line"
    )
    svg = choices.get(mode, choices["line"])
    body = svg[len(OPEN) : -6]
    if len(c) > 1:
        body = body.replace("#2454d8", "#172033").replace("#ffdfaa", c[1])
    other = [aliases.get(w, w) for w in words if w not in name.split("-")]
    if "off" in other:
        body += '<path stroke="white" stroke-width="4" d="M2 2L22 22"/><path stroke="#172033" stroke-width="2" d="M2 2L22 22"/>'
    else:
        for w in other:
            if w in badges:
                small = f'<path fill="none" stroke="#172033" stroke-width="3" stroke-linecap="round" stroke-linejoin="round" d="{badges[w]}"/>'
            elif w in cat and w not in MARKS:
                small = cat[w]["line"][len(OPEN) : -6]
            else:
                continue
            body = f'<g transform="scale(.82)">{body}</g><circle cx="18" cy="18" r="6" fill="white"/><g transform="translate(12 12) scale(.5)">{small}</g>'
            break
    return paint(OPEN + f'<g id="s{i}">' + body + "</g></svg>", prompt)
