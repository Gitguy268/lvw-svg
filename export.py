"""Export the decoder tail and check the rendered output decisions on the frozen set."""

import json
from pathlib import Path

import gguf
import numpy as np
import onnx
import onnxruntime as ort
import torch
from onnx import helper, numpy_helper
from safetensors.torch import load_file, save_file

from design import compose
from head import project

w = load_file("adapter.safetensors")
x = np.load("heldout.npy")
expected = project(torch.from_numpy(x), w).numpy()
save_file(w, "head-mlx.safetensors")
g = gguf.GGUFWriter("head.gguf", "unlimited-vector-text")
for k, v in w.items():
    g.add_tensor(k, v.numpy())
g.write_header_to_file()
g.write_kv_data_to_file()
g.write_tensors_to_file()
g.close()
restored = {t.name: t.data for t in gguf.GGUFReader("head.gguf").tensors}
assert set(restored) == set(w) and all(
    np.array_equal(v.numpy(), restored[k]) for k, v in w.items()
)


class Tail(torch.nn.Module):
    def __init__(self):
        super().__init__()
        for k, v in w.items():
            self.register_buffer(k, v)

    def forward(self, hidden):
        return project(hidden, self._buffers)


torch.onnx.export(
    Tail(),
    torch.from_numpy(x[:1]),
    "head.onnx",
    input_names=["hidden"],
    output_names=["logits"],
    dynamic_axes={"hidden": {0: "batch"}, "logits": {0: "batch"}},
    opset_version=17,
)


def compact(kind):
    model = onnx.load("head.onnx")
    graph = model.graph
    matrices = [t for t in graph.initializer if len(t.dims) == 2]
    assert len(matrices) == 5
    for t in matrices:
        a, key = numpy_helper.to_array(t), t.name
        graph.initializer.remove(t)
        if kind == "fp16":
            graph.initializer.append(
                numpy_helper.from_array(a.astype(np.float16), key + "_half")
            )
            op = helper.make_node(
                "Cast", [key + "_half"], [key], to=onnx.TensorProto.FLOAT
            )
            graph.node.insert(0, op)
            continue
        # The exporter transposes the two down-projection factors before MatMul.
        transposed = key not in w
        matrix = a.T if transposed else a
        block = matrix.reshape(-1, 64 if key == "base" else 16)
        bias = block.min(1, keepdims=True)
        scale = np.maximum(block.max(1, keepdims=True) - bias, 1e-12) / 255
        q = (np.round((block - bias) / scale) - 128).clip(-128, 127).astype(np.int8)
        for label, value in [
            ("_q", q),
            ("_s", scale),
            ("_b", bias + 128 * scale),
            ("_shape", np.array(matrix.shape, dtype=np.int64)),
        ]:
            graph.initializer.append(numpy_helper.from_array(value, key + label))
        nodes = [
            helper.make_node(
                "Cast", [key + "_q"], [key + "_float"], to=onnx.TensorProto.FLOAT
            ),
            helper.make_node("Mul", [key + "_float", key + "_s"], [key + "_scaled"]),
            helper.make_node("Add", [key + "_scaled", key + "_b"], [key + "_groups"]),
            helper.make_node(
                "Reshape",
                [key + "_groups", key + "_shape"],
                [key + "_unpacked" if transposed else key],
            ),
        ]
        if transposed:
            nodes.append(helper.make_node("Transpose", [key + "_unpacked"], [key]))
        for node in reversed(nodes):
            graph.node.insert(0, node)
    onnx.save(model, f"head-{kind}.onnx")


compact("fp16")
compact("int8")
cat = json.load(open("catalogue.json"))
rows = list(map(json.loads, open("heldout.jsonl")))
preds = [r["text"] for r in map(json.loads, open("candidate.jsonl"))]
report = {}
for path in ["head.onnx", "head-fp16.onnx", "head-int8.onnx"]:
    onnx.checker.check_model(path)
    session = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    out = session.run(None, {"hidden": x})[0]
    assert np.isfinite(out).all()
    same = sum(
        compose(cat, r["prompt"], l.tolist()) == svg
        for r, l, svg in zip(rows, out, preds, strict=True)
    )
    report[path] = dict(
        matched=same,
        bytes=Path(path).stat().st_size,
        max_error=float(np.abs(out - expected).max()),
    )
    print(path, report[path])
assert report["head.onnx"]["matched"] == len(rows) == 300
Path("exports.json").write_text(json.dumps(report, indent=2))
