import json
import re
from pathlib import Path

from defusedxml.ElementTree import fromstring

sets = {
    p: json.load(
        open(
            Path("data", p + ".json")
            if Path("data", p + ".json").exists()
            else Path("node_modules/@iconify-json", p, "icons.json")
        )
    )
    for p in ["lucide", "tabler", "heroicons", "ph", "iconoir"]
}
subjects = {
    n: category
    for category, *names in map(str.split, open("subjects.txt"))
    for n in names
}


def rows(path):
    return list(map(json.loads, open(path)))


def write(name, items):
    Path(name + ".jsonl").write_text("".join(json.dumps(x) + "\n" for x in items))


def icon(p, name):
    s = sets[p]
    entry = s["icons"][name]
    body = entry["body"].replace("currentColor", "#172033")
    w = entry.get("width", s["width"])
    assert w == entry.get("height", s["height"])
    if w != 24:
        body = f'<g transform="scale({24 / w})">{body}</g>'
    svg = f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">{body}</svg>'
    root = fromstring(svg)
    assert all(
        n.tag.split("}")[-1]
        in "svg g path circle rect ellipse line polyline polygon".split()
        for n in root.iter()
    )
    assert len(root.findall(".//{*}path")) <= 12
    return svg


def training():
    from design import MARKS, logo

    teacher = {r["id"]: r["text"] for r in rows("teacher.jsonl")}
    metadata = json.load(open("node_modules/@tabler/icons/icons.json"))
    extra = json.load(open("refined.json"))
    banned = (
        rows("heldout.jsonl") + rows("validation.jsonl") + rows("confirmation.jsonl")
    )
    reserved = {r["id"].removeprefix("icon-") for r in banned}
    forbidden = re.compile(
        r"\b(?:" + "|".join(n.replace("-", "[ -]") for n in reserved) + r")\b", re.I
    )
    art = {r["svg"] for r in banned}
    pairs = []
    for i, (name, cat) in enumerate(subjects.items()):
        if name in reserved:
            continue
        captions = teacher[name].splitlines()
        tags = [
            t.replace("-", " ")
            for t in metadata.get(name, {}).get("tags", [])[:2]
            if t not in {name, "vespa"}
        ]
        captions = list(
            dict.fromkeys(
                re.sub(r"^[^a-zA-Z]+", "", x).strip()
                for x in captions
                if len(x) > 8 and not forbidden.search(x)
            )
        )[:4]
        if len(captions) < 3:
            captions = extra.get(name, [])
        if len(captions) < 3:
            continue
        options = []
        for p, s in sets.items():
            for suffix in ["", "-solid", "-filled", "-fill"]:
                k = name + suffix
                if k in s["icons"]:
                    svg = icon(p, k)
                    if svg not in art:
                        options.append((p, k, svg))
        if not options:
            continue
        options.sort(key=lambda x: x[1] != name)
        line = [o for o in options if o[1] == name]
        fill = [o for o in options if o[1] != name]
        base = line[i % len(line)] if line else options[0]
        for j, c in enumerate(captions):
            p, k, svg = fill[i % len(fill)] if j == 1 and fill else base
            style = "filled" if k != name else "rounded" if "round" in svg else "simple"
            if j == 2:
                svg = svg.replace("#172033", "#2454d8").replace(
                    'viewBox="0 0 24 24">',
                    'viewBox="0 0 24 24"><circle cx="12" cy="12" r="12" fill="#ffdfaa"/>',
                )
                style = "blue on a peach background"
            title = name.replace("-", " ")
            prompt = [
                f"{title} icon. {c}",
                f"{style} {title} symbol. {c}",
                f"{title}, {style}. {c}",
                f"{cat} pictogram. {c}",
            ][j]
            if j == 3 and tags:
                prompt += " " + ", ".join(tags)
            if not forbidden.search(prompt) and k not in reserved:
                pairs.append(
                    dict(
                        id=name,
                        source=p,
                        original=k,
                        category=cat,
                        prompt=prompt,
                        svg=svg,
                    )
                )
    from collections import Counter

    counts = Counter(r["id"] for r in pairs)
    pairs = [r for r in pairs if counts[r["id"]] >= 3]
    for shape in MARKS:
        for word in ["", "Nuviro", "Veluni", "Toravi"]:
            pairs.append(
                dict(
                    id=shape,
                    source="synthetic",
                    category="mark",
                    prompt=f"Abstract {shape} logo"
                    + (f' with wordmark "{word}"' if word else ""),
                    svg=logo(shape, word),
                )
            )
    assert not any(
        r["id"] in reserved or r["svg"] in art or forbidden.search(r["prompt"])
        for r in pairs
    )
    print(
        len(pairs),
        len(set(r["id"] for r in pairs)),
        Counter(r["source"] for r in pairs),
    )
    write("pairs", pairs)
    return pairs


if __name__ == "__main__":
    # Frozen test and validation rows are independent inputs.
    training()
