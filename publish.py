"""Publish the four gate-checked directories and verify them against the Hub."""

import hashlib
import json
from pathlib import Path

from huggingface_hub import HfApi

api = HfApi()
account = "Lucasgitguy-co"
assert api.whoami()["name"] == account
assert (
    json.load(open("gate.json"))["qwen"]
    == json.load(open("qwen-full-scores.json"))["summary"]
)
assert json.load(open("training.json"))["selected"]["render"] == max(
    r["render"] for r in json.load(open("training.json"))["validation"]
)
for suffix in ("", "-MLX", "-GGUF", "-ONNX"):
    name = "Unlimited-Vector-Text" + suffix
    d = Path("release", name)
    assert "Lucasgitguy-co/Unlimited-Vector" in (d / "README.md").read_text()
    assert (d / "gate.json").read_bytes() == Path("gate.json").read_bytes()
    repo = account + "/" + name
    if not api.repo_exists(repo):
        api.create_repo(repo, private=False)
    before = api.model_info(repo)
    info = api.upload_folder(
        repo_id=repo,
        folder_path=d,
        parent_commit=before.sha,
        delete_patterns=["gate.py"] if not suffix else None,
        ignore_patterns=["**/__pycache__/*", "*.pyc", ".DS_Store", "._*", "**/._*"],
        commit_message="Update LvW-SVG decoder, frozen evaluation, export checks and notices",
    )
    print(info.commit_url, flush=True)
    remote = api.model_info(repo, files_metadata=True)
    files = {f.rfilename: f for f in remote.siblings}
    for path in d.rglob("*"):
        if not path.is_file() or path.suffix == ".pyc" or path.name.startswith("."):
            continue
        r = files[str(path.relative_to(d))]
        content = path.read_bytes()
        assert r.size == len(content), path
        if r.lfs:
            assert r.lfs.sha256 == hashlib.sha256(content).hexdigest(), path
        else:
            assert (
                r.blob_id
                == hashlib.sha1(f"blob {len(content)}\0".encode() + content).hexdigest()
            ), path
    print("Verified", repo, remote.sha, len(files), flush=True)
