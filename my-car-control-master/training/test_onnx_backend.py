"""Verify local ONNX inference using OpenCV DNN (and report onnxruntime status).

Run with no arguments to perform a self-test using an in-memory opset-12 ONNX
Relu model (no external dependencies required)::

    python training/test_onnx_backend.py

Or benchmark an exported YOLO ONNX model::

    python training/test_onnx_backend.py --model best.onnx --imgsz 416 --runs 20 --opencl
"""
from __future__ import annotations

import argparse
import sys
import time

import cv2
import numpy as np


# ---------------------------------------------------------------------------
# Minimal pure-Python ONNX IR v7 / opset 12 protobuf serializer (Relu graph)
# ---------------------------------------------------------------------------

def _varint(value: int) -> bytes:
    """Encode an unsigned integer as a protobuf varint."""
    out = bytearray()
    v = int(value)
    while True:
        byte = v & 0x7F
        v >>= 7
        if v:
            out.append(byte | 0x80)
        else:
            out.append(byte)
            break
    return bytes(out)


def _field_varint(field_num: int, value: int) -> bytes:
    return _varint((field_num << 3) | 0) + _varint(value)


def _field_bytes(field_num: int, data: bytes) -> bytes:
    return _varint((field_num << 3) | 2) + _varint(len(data)) + data


def _field_str(field_num: int, text: str) -> bytes:
    return _field_bytes(field_num, text.encode("utf-8"))


def _tensor_type_proto(elem_type: int, dims: list[int]) -> bytes:
    """Build TypeProto { tensor_type: Tensor { elem_type, shape } }."""
    shape_bytes = b"".join(
        _field_bytes(1, _field_varint(1, d)) for d in dims  # TensorShapeProto.dim -> dim_value
    )
    tensor_proto = _field_varint(1, elem_type) + _field_bytes(2, shape_bytes)
    return _field_bytes(1, tensor_proto)


def _value_info_proto(name: str, elem_type: int, dims: list[int]) -> bytes:
    return _field_str(1, name) + _field_bytes(2, _tensor_type_proto(elem_type, dims))


def _build_minimal_relu_onnx(dims: list[int] | None = None) -> bytes:
    """Return bytes of a valid ONNX IR v7 / opset 12 model computing Relu(x)."""
    if dims is None:
        dims = [1, 3, 16, 16]
    elem_float = 1  # TensorProto.FLOAT

    node = (
        _field_str(1, "input")
        + _field_str(2, "output")
        + _field_str(3, "relu_0")
        + _field_str(4, "Relu")
    )
    graph = (
        _field_bytes(1, node)
        + _field_str(2, "minimal_relu")
        + _field_bytes(11, _value_info_proto("input", elem_float, dims))
        + _field_bytes(12, _value_info_proto("output", elem_float, dims))
    )
    opset = _field_str(1, "") + _field_varint(2, 12)  # ai.onnx opset 12
    model = (
        _field_varint(1, 7)  # ir_version = 7
        + _field_str(2, "test_onnx_backend")
        + _field_bytes(7, graph)
        + _field_bytes(8, opset)
    )
    return model


# ---------------------------------------------------------------------------
# Backend probing & benchmarking
# ---------------------------------------------------------------------------

def _report_environment() -> None:
    print(f"Python: {sys.version.split()[0]}")
    print(f"OpenCV: {cv2.__version__}")
    print(f"OpenCL available: {cv2.ocl.haveOpenCL()}")
    try:
        import onnxruntime as ort  # type: ignore

        print(f"onnxruntime: {ort.__version__} providers={ort.get_available_providers()}")
    except Exception as exc:
        print(f"onnxruntime: NOT available ({exc}) -> using cv2.dnn.readNetFromONNX")


def _run_forward_test(
    net: cv2.dnn.Net,
    x: np.ndarray,
    backend_id: int,
    target_id: int,
    label: str,
    runs: int,
    expected: np.ndarray | None = None,
) -> bool:
    try:
        net.setPreferableBackend(backend_id)
        net.setPreferableTarget(target_id)
        for _ in range(3):
            net.setInput(x)
            out = net.forward()
    except cv2.error as exc:
        print(f"  [{label}] FAILED: {exc}")
        return False

    if expected is not None:
        if not np.allclose(out, expected, atol=1e-5):
            max_err = float(np.max(np.abs(out - expected)))
            print(f"  [{label}] NUMERIC MISMATCH: max_err={max_err:.6g}, out_shape={out.shape}")
            return False

    times_ms: list[float] = []
    for _ in range(max(1, runs)):
        t0 = time.perf_counter()
        net.setInput(x)
        out = net.forward()
        times_ms.append((time.perf_counter() - t0) * 1000.0)

    arr = np.asarray(times_ms, dtype=np.float64)
    avg_ms = float(np.mean(arr))
    p95_ms = float(np.percentile(arr, 95))
    hz = 1000.0 / avg_ms if avg_ms > 0 else 0.0
    extra = " (numerical check OK)" if expected is not None else ""
    print(
        f"  [{label}] OK{extra} | shape={tuple(out.shape)} "
        f"| avg={avg_ms:.2f} ms | p95={p95_ms:.2f} ms | ~{hz:.1f} Hz"
    )
    return True


def main() -> int:
    parser = argparse.ArgumentParser(description="Test OpenCV DNN ONNX backend.")
    parser.add_argument("--model", type=str, default=None, help="Path to an exported .onnx model")
    parser.add_argument("--imgsz", type=int, default=416, help="Input square size (default: 416)")
    parser.add_argument("--runs", type=int, default=20, help="Timed runs after 3 warmups (default: 20)")
    parser.add_argument("--opencl", action="store_true", help="Also test OpenCL and OpenCL FP16 targets")
    args = parser.parse_args()

    _report_environment()

    targets = [("OPENCV/CPU", cv2.dnn.DNN_BACKEND_OPENCV, cv2.dnn.DNN_TARGET_CPU)]
    if args.opencl:
        targets.append(("OPENCV/OPENCL", cv2.dnn.DNN_BACKEND_OPENCV, cv2.dnn.DNN_TARGET_OPENCL))
        targets.append(("OPENCV/OPENCL_FP16", cv2.dnn.DNN_BACKEND_OPENCV, cv2.dnn.DNN_TARGET_OPENCL_FP16))

    if args.model is None:
        print("\nRunning built-in minimal ONNX opset-12 Relu self-test...")
        dims = [1, 3, 16, 16]
        onnx_bytes = _build_minimal_relu_onnx(dims)
        net = cv2.dnn.readNetFromONNX(np.frombuffer(onnx_bytes, dtype=np.uint8))
        rng = np.random.default_rng(42)
        x = rng.uniform(-1.0, 1.0, size=dims).astype(np.float32)
        expected = np.maximum(x, 0.0)
    else:
        print(f"\nLoading ONNX model: {args.model}")
        net = cv2.dnn.readNetFromONNX(args.model)
        rng = np.random.default_rng(42)
        x = rng.uniform(0.0, 1.0, size=(1, 3, args.imgsz, args.imgsz)).astype(np.float32)
        expected = None

    cpu_ok = False
    for idx, (label, backend_id, target_id) in enumerate(targets):
        ok = _run_forward_test(net, x, backend_id, target_id, label, args.runs, expected=expected)
        if idx == 0:
            cpu_ok = ok

    return 0 if cpu_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
