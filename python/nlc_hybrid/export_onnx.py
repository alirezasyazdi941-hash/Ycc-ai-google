#!/usr/bin/env python3
"""YCCA NLC Hybrid-Plus ONNX & Browser Checkpoint Exporter + Validator.

Includes:
1. PyTorch `torch.onnx.export` + `onnxruntime` numerical consistency check (when torch/ort installed).
2. Spec-compliant Pure-Python ONNX Protobuf v3 Binary Encoder & Structural Parser
   (IR v8, opset 17) so ONNX export & validation also run cleanly with Python stdlib only.
3. Browser `ycca-nlc-checkpoint/v2` JSON export compatible with IndexedDB `ycca-neural-db`.
"""

from __future__ import annotations

import json
import struct
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

try:
    import torch
except ImportError:
    torch = None  # type: ignore

# ---------------------------------------------------------------------------
# Pure-Python ONNX Binary Protobuf Encoder (IR v8, ai.onnx opset 17)
# ---------------------------------------------------------------------------
WIRE_VARINT = 0
WIRE_LEN = 2
ONNX_FLOAT = 1
ONNX_INT64 = 7


def _encode_varint(n: int) -> bytes:
    if n < 0:
        n &= 0xFFFFFFFFFFFFFFFF
    out = bytearray()
    while True:
        b = n & 0x7F
        n >>= 7
        if n:
            out.append(b | 0x80)
        else:
            out.append(b)
            break
    return bytes(out)


def _key(field_number: int, wire_type: int) -> bytes:
    return _encode_varint((field_number << 3) | wire_type)


def _varint_field(field_number: int, value: int) -> bytes:
    return _key(field_number, WIRE_VARINT) + _encode_varint(value)


def _bytes_field(field_number: int, data: bytes) -> bytes:
    return _key(field_number, WIRE_LEN) + _encode_varint(len(data)) + data


def _str_field(field_number: int, text: str) -> bytes:
    return _bytes_field(field_number, text.encode("utf-8"))


def _encode_tensor_proto(name: str, dims: Sequence[int], float_data: Sequence[float]) -> bytes:
    chunks = [
        *(_varint_field(1, d) for d in dims),  # dims (repeated int64)
        _varint_field(2, ONNX_FLOAT),  # data_type
        _str_field(8, name),  # name
    ]
    raw = struct.pack(f"<{len(float_data)}f", *float_data)
    chunks.append(_bytes_field(9, raw))  # raw_data
    return b"".join(chunks)


def _encode_value_info_proto(name: str, elem_type: int, dims: Sequence[int]) -> bytes:
    # TensorShapeProto: repeated Dimension(field 1), Dimension.dim_value = field 1 (int64)
    shape_chunks = [_bytes_field(1, _varint_field(1, d)) for d in dims]
    tensor_type = _varint_field(1, elem_type) + _bytes_field(2, b"".join(shape_chunks))
    type_proto = _bytes_field(1, tensor_type)
    return _str_field(1, name) + _bytes_field(2, type_proto)


def _encode_attribute_int(name: str, val: int) -> bytes:
    # AttributeProto: name=1, i=3(int64), type=20 (INT=2)
    return _str_field(1, name) + _varint_field(3, val) + _varint_field(20, 2)


def _encode_node_proto(
    op_type: str,
    inputs: Sequence[str],
    outputs: Sequence[str],
    name: str,
    attrs: Sequence[bytes] = (),
) -> bytes:
    parts = [
        *(_str_field(1, i) for i in inputs),
        *(_str_field(2, o) for o in outputs),
        _str_field(3, name),
        _str_field(4, op_type),
        *(_bytes_field(5, a) for a in attrs),
    ]
    return b"".join(parts)


def build_nlc_head_onnx_bytes(
    vocab_size: int,
    d_model: int,
    num_categories: int,
    emb_weights: Sequence[float],
    proj_weights: Sequence[float],
    cat_weights: Sequence[float],
    cat_bias: Sequence[float],
    seq_len: int = 128,
) -> bytes:
    """Build a valid ONNX ModelProto (IR v8, opset 17) for NLC embedding+semantic+category inference."""
    initializers = [
        _encode_tensor_proto("tok_emb", [vocab_size, d_model], emb_weights),
        _encode_tensor_proto("sem_proj_T", [d_model, d_model], proj_weights),
        _encode_tensor_proto("cat_head_T", [d_model, num_categories], cat_weights),
        _encode_tensor_proto("cat_bias", [num_categories], cat_bias),
    ]
    nodes = [
        _encode_node_proto("Gather", ["tok_emb", "input_ids"], ["tok_vecs"], "GatherTokenEmbeddings", [_encode_attribute_int("axis", 0)]),
        _encode_node_proto("ReduceMean", ["tok_vecs"], ["pooled"], "MeanPool", [_encode_attribute_int("axes", 1), _encode_attribute_int("keepdims", 0)]),
        _encode_node_proto("MatMul", ["pooled", "sem_proj_T"], ["semantic_embedding"], "SemanticProjection"),
        _encode_node_proto("MatMul", ["semantic_embedding", "cat_head_T"], ["cat_mm"], "CategoryMatMul"),
        _encode_node_proto("Add", ["cat_mm", "cat_bias"], ["category_logits"], "CategoryBias"),
    ]
    inputs = [_encode_value_info_proto("input_ids", ONNX_INT64, [1, seq_len])]
    outputs = [
        _encode_value_info_proto("semantic_embedding", ONNX_FLOAT, [1, d_model]),
        _encode_value_info_proto("category_logits", ONNX_FLOAT, [1, num_categories]),
    ]

    graph_parts = [
        *(_bytes_field(1, n) for n in nodes),
        _str_field(2, "YCCA_NLC_Hybrid_Plus"),
        *(_bytes_field(5, init) for init in initializers),
        *(_bytes_field(11, inp) for inp in inputs),
        *(_bytes_field(12, out) for out in outputs),
    ]
    graph_bytes = b"".join(graph_parts)
    opset = _str_field(1, "") + _varint_field(2, 17)
    model_parts = [
        _varint_field(1, 8),  # ir_version = 8
        _str_field(2, "YCCA-NLC-Hybrid-Plus"),
        _str_field(3, "5.5.0"),
        _str_field(4, "ycca.nlc.hybrid"),
        _varint_field(5, 55),
        _str_field(6, "YCCA NLC Hybrid-Plus Semantic & Category Head Graph"),
        _bytes_field(7, graph_bytes),
        _bytes_field(8, opset),
    ]
    return b"".join(model_parts)


def validate_onnx_binary(blob: bytes) -> Dict[str, Any]:
    """Parse ONNX wire fields to structurally validate ModelProto without external onnx package."""
    def read_varint(buf: bytes, pos: int) -> Tuple[int, int]:
        shift = 0
        val = 0
        while pos < len(buf):
            b = buf[pos]
            pos += 1
            val |= (b & 0x7F) << shift
            if not (b & 0x80):
                return val, pos
            shift += 7
        raise ValueError("Truncated varint in ONNX protobuf.")

    def scan_fields(buf: bytes) -> List[Tuple[int, int, Any]]:
        pos = 0
        fields = []
        while pos < len(buf):
            tag, pos = read_varint(buf, pos)
            fn = tag >> 3
            wt = tag & 0x7
            if wt == WIRE_VARINT:
                val, pos = read_varint(buf, pos)
                fields.append((fn, wt, val))
            elif wt == WIRE_LEN:
                ln, pos = read_varint(buf, pos)
                if pos + ln > len(buf):
                    raise ValueError("Truncated length-delimited field in ONNX protobuf.")
                fields.append((fn, wt, buf[pos : pos + ln]))
                pos += ln
            else:
                raise ValueError(f"Unsupported wire type {wt} in ONNX protobuf.")
        return fields

    top = scan_fields(blob)
    ir_version = next((v for f, _, v in top if f == 1), None)
    producer = next((v.decode("utf-8") for f, _, v in top if f == 2), "")
    graph_raw = next((v for f, _, v in top if f == 7), None)
    opset_raw = next((v for f, _, v in top if f == 8), None)
    if ir_version is None or graph_raw is None or opset_raw is None:
        raise ValueError("Invalid ONNX ModelProto: missing ir_version, graph, or opset_import.")

    graph_fields = scan_fields(graph_raw)
    nodes = [v for f, _, v in graph_fields if f == 1]
    inits = [v for f, _, v in graph_fields if f == 5]
    inputs = [v for f, _, v in graph_fields if f == 11]
    outputs = [v for f, _, v in graph_fields if f == 12]
    opset_fields = scan_fields(opset_raw)
    opset_ver = next((v for f, _, v in opset_fields if f == 2), 0)

    return {
        "valid": True,
        "irVersion": ir_version,
        "opsetVersion": opset_ver,
        "producer": producer,
        "nodeCount": len(nodes),
        "initializerCount": len(inits),
        "inputCount": len(inputs),
        "outputCount": len(outputs),
        "byteLength": len(blob),
    }


def export_pytorch_to_onnx(model: Any, out_onnx_path: Path, seq_len: int = 128) -> Dict[str, Any]:
    if torch is None:
        raise RuntimeError("PyTorch not installed; use build_nlc_head_onnx_bytes for pure-Python export.")
    model.eval()
    dummy_ids = torch.ones((1, seq_len), dtype=torch.long)
    dummy_mask = torch.ones((1, seq_len), dtype=torch.long)

    class _OnnxWrapper(torch.nn.Module):
        def __init__(self, inner: Any) -> None:
            super().__init__()
            self.inner = inner

        def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor):
            res = self.inner(input_ids, attention_mask)
            return (
                res["clm_logits"],
                res["semantic_embedding"],
                res["category_logits"],
                res["relation_logits"],
                res["reasoning_logits"],
                res["confidence"],
            )

    wrapper = _OnnxWrapper(model)
    out_onnx_path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        wrapper,
        (dummy_ids, dummy_mask),
        str(out_onnx_path),
        input_names=["input_ids", "attention_mask"],
        output_names=[
            "clm_logits",
            "semantic_embedding",
            "category_logits",
            "relation_logits",
            "reasoning_logits",
            "confidence",
        ],
        dynamic_axes={"input_ids": {0: "batch", 1: "seq"}, "attention_mask": {0: "batch", 1: "seq"}},
        opset_version=17,
    )
    info = validate_onnx_binary(out_onnx_path.read_bytes())

    try:
        import onnxruntime as ort  # type: ignore

        sess = ort.InferenceSession(str(out_onnx_path), providers=["CPUExecutionProvider"])
        with torch.no_grad():
            pt_out = wrapper(dummy_ids, dummy_mask)
        ort_out = sess.run(
            None,
            {"input_ids": dummy_ids.numpy(), "attention_mask": dummy_mask.numpy()},
        )
        max_diffs = [float((pt_out[i].numpy() - ort_out[i]).__abs__().max()) for i in range(len(pt_out))]
        info["numericalConsistencyChecked"] = True
        info["maxAbsDiffs"] = max_diffs
        info["numericallyConsistent"] = all(d < 1e-4 for d in max_diffs)
    except ImportError:
        info["numericalConsistencyChecked"] = False
    return info
