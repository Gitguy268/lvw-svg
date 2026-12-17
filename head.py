"""Last shared expert and constrained token projection, shared by training and inference."""

from pathlib import Path

import numpy as np


def project(x, w, adapt=True):
    # The frozen residual already includes the base shared expert's contribution.
    h = x[:, :1280]
    weight = w["base"]
    if adapt:
        h = h + (x[:, 1280:] @ w["down_A"].T) @ w["down_B"].T
        weight = weight + w["lora_B"] @ w["lora_A"]
    h = h / ((h * h).mean(1, keepdims=True) + 1e-6) ** 0.5
    return (h * w["norm"]) @ weight.T


def logits(hidden, folder):
    folder = Path(folder)
    if (folder / "adapter.safetensors").exists():
        from safetensors.numpy import load_file

        w = load_file(folder / "adapter.safetensors")
    elif (folder / "head-mlx.safetensors").exists():
        import mlx.core as mx

        w = mx.load(str(folder / "head-mlx.safetensors"))
        return np.asarray(project(mx.array(hidden), w))
    elif (folder / "head.gguf").exists():
        from gguf import GGUFReader

        w = {t.name: t.data for t in GGUFReader(folder / "head.gguf").tensors}
    else:
        from onnxruntime import InferenceSession

        session = InferenceSession(
            str(folder / "head.onnx"), providers=["CPUExecutionProvider"]
        )
        return session.run(None, {"hidden": hidden})[0]
    return project(hidden, w)
