#!/usr/bin/env python3
"""Validate FP32 -> FP16 -> ORT QDQ -> TensorRT segment numerics."""

import argparse
import json
import sys
import tempfile
from datetime import datetime
from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper
# The project environment historically used a user-site CPU ORT. Prefer the
# matching conda-environment GPU wheel when it is present so FP16 QDQ executes
# with the same CUDA semantics as TensorRT.
_env_site = (
    Path(sys.prefix) / "lib" /
    f"python{sys.version_info.major}.{sys.version_info.minor}" /
    "site-packages")
if (_env_site / "onnxruntime/capi/libonnxruntime_providers_cuda.so").exists():
    sys.path.insert(0, str(_env_site))
import onnxruntime as ort
import tensorrt as trt
import torch

from m6_build_quant_engines import (
    ROOT, SEGMENTS, load_f32, sample_paths, trt_dtype_to_torch)


def metrics(reference: np.ndarray, value: np.ndarray) -> dict:
    reference = reference.astype(np.float64, copy=False)
    value = value.astype(np.float64, copy=False)
    difference = value - reference
    denominator = np.sqrt(np.mean(reference * reference)) + 1e-12
    flat_reference = reference.reshape(-1)
    flat_value = value.reshape(-1)
    cosine_denominator = (
        np.linalg.norm(flat_reference) * np.linalg.norm(flat_value) + 1e-12)
    report = {
        "max_abs": float(np.max(np.abs(difference))),
        "relative_rms": float(
            np.sqrt(np.mean(difference * difference)) / denominator),
        "cosine": float(
            np.dot(flat_reference, flat_value) / cosine_denominator),
    }
    if value.ndim >= 2:
        axis = value.ndim - 1
        report["argmax_agreement"] = float(np.mean(
            np.argmax(reference, axis=axis) == np.argmax(value, axis=axis)))
    return report


def create_session(path: Path):
    providers = [
        provider for provider in
        ["CUDAExecutionProvider", "CPUExecutionProvider"]
        if provider in ort.get_available_providers()]
    return ort.InferenceSession(str(path), providers=providers)


def run_ort(session, feed_paths):
    feeds = {
        input_meta.name: load_f32(feed_paths[input_meta.name])
        for input_meta in session.get_inputs()
    }
    values = session.run(None, feeds)
    return {
        output.name: value
        for output, value in zip(session.get_outputs(), values)
    }


def run_trt(engine, feed_paths):
    context = engine.create_execution_context()
    tensors = {}
    stream = torch.cuda.Stream()
    for index in range(engine.num_io_tensors):
        name = engine.get_tensor_name(index)
        dtype = trt_dtype_to_torch(engine.get_tensor_dtype(name))
        shape = tuple(int(value) for value in engine.get_tensor_shape(name))
        if engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT:
            tensor = torch.from_numpy(load_f32(feed_paths[name]).copy()).to(
                device="cuda", dtype=dtype)
        else:
            tensor = torch.empty(shape, device="cuda", dtype=dtype)
        tensors[name] = tensor.contiguous()
        if not context.set_tensor_address(name, tensors[name].data_ptr()):
            raise RuntimeError(f"cannot bind TensorRT tensor {name}")
    if not context.execute_async_v3(stream.cuda_stream):
        raise RuntimeError("TensorRT execution failed")
    stream.synchronize()
    return {
        name: tensor.detach().cpu().numpy()
        for name, tensor in tensors.items()
        if engine.get_tensor_mode(name) == trt.TensorIOMode.OUTPUT
    }


def saturation_report(qdq_path: Path, feed_paths, limit: int) -> dict:
    model = onnx.load(str(qdq_path))
    initializers = {
        initializer.name: initializer
        for initializer in model.graph.initializer}
    candidates = []
    seen = set()
    for node in model.graph.node:
        if node.op_type != "QuantizeLinear" or len(node.input) < 2:
            continue
        tensor_name, scale_name = node.input[:2]
        if tensor_name in initializers or tensor_name in seen:
            continue
        if scale_name not in initializers:
            continue
        seen.add(tensor_name)
        candidates.append((tensor_name, scale_name))
        if len(candidates) == limit:
            break
    existing_outputs = {value.name for value in model.graph.output}
    value_info = {
        value.name: value
        for value in
        list(model.graph.value_info) + list(model.graph.input) +
        list(model.graph.output)}
    for tensor_name, _ in candidates:
        if tensor_name in existing_outputs:
            continue
        if tensor_name in value_info:
            model.graph.output.append(value_info[tensor_name])
        else:
            model.graph.output.append(helper.make_tensor_value_info(
                tensor_name, onnx.TensorProto.FLOAT16, None))
    with tempfile.TemporaryDirectory(prefix="m6_qdq_saturation_") as directory:
        diagnostic_model = Path(directory) / "diagnostic.onnx"
        onnx.save(model, str(diagnostic_model))
        session = create_session(diagnostic_model)
        outputs = run_ort(session, feed_paths)
    report = {}
    for tensor_name, scale_name in candidates:
        value = outputs[tensor_name].astype(np.float32)
        scale = numpy_helper.to_array(initializers[scale_name]).astype(
            np.float32)
        threshold = float(np.max(scale)) * 127.0
        report[tensor_name] = {
            "scale_min": float(np.min(scale)),
            "scale_max": float(np.max(scale)),
            "activation_abs_max": float(np.max(np.abs(value))),
            "saturation_fraction": float(np.mean(np.abs(value) >= threshold)),
        }
    return report


def aggregate(samples):
    return {
        key: max(sample[key] for sample in samples)
        if key != "cosine" else min(sample[key] for sample in samples)
        for key in samples[0]
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--variant", default="int8_minmax_n64")
    parser.add_argument("--samples", type=int, default=4)
    parser.add_argument("--segments", nargs="+",
                        default=[segment.name for segment in SEGMENTS])
    parser.add_argument("--quant-root",
                        default=str(ROOT / "export/m6_quant"))
    parser.add_argument("--engines-root",
                        default=str(ROOT / "export/engines"))
    parser.add_argument("--artifacts",
                        default=str(ROOT / "export/artifacts"))
    parser.add_argument("--max-scale-tensors", type=int, default=32)
    parser.add_argument("--min-cosine", type=float, default=0.98)
    parser.add_argument("--max-saturation", type=float, default=0.05)
    parser.add_argument(
        "--out", default=str(ROOT / "evidence/M6/qdq_diagnostics.json"))
    args = parser.parse_args()

    quant_root = Path(args.quant_root)
    engines_root = Path(args.engines_root)
    artifacts = Path(args.artifacts)
    logger = trt.Logger(trt.Logger.WARNING)
    report = {
        "stamp": datetime.now().isoformat(),
        "manifest": args.manifest,
        "variant": args.variant,
        "ort_available_providers": ort.get_available_providers(),
        "segments": {},
    }
    for segment in SEGMENTS:
        if segment.name not in args.segments:
            continue
        fp32_path = artifacts / segment.onnx
        fp16_path = quant_root / "fp16_base" / segment.onnx
        qdq_path = (
            quant_root / args.variant /
            segment.onnx.replace(".onnx", f"_{args.variant}.onnx"))
        engine_path = engines_root / args.variant / segment.engine
        for path in (fp32_path, fp16_path, qdq_path, engine_path):
            if not path.exists():
                raise FileNotFoundError(path)
        feeds = sample_paths(
            Path(args.manifest), segment, args.samples, require_train=False)
        fp32_session = create_session(fp32_path)
        fp16_session = create_session(fp16_path)
        qdq_session = create_session(qdq_path)
        engine_blob = engine_path.read_bytes()
        engine = trt.Runtime(logger).deserialize_cuda_engine(engine_blob)
        inspector_text = engine.create_engine_inspector().get_engine_information(
            trt.LayerInformationFormat.JSON)
        inspector_path = (
            Path(args.out).parent /
            f"inspector_{args.variant}_{segment.name}.json")
        inspector_path.parent.mkdir(parents=True, exist_ok=True)
        inspector_path.write_text(inspector_text)
        inspector_payload = json.loads(inspector_text)
        inspector_layers = (
            inspector_payload.get("Layers", [])
            if isinstance(inspector_payload, dict) else inspector_payload)
        compute_layers = [
            layer for layer in inspector_layers
            if any(
                keyword in str(layer.get("LayerType", "")).lower()
                for keyword in ("conv", "gemm", "matrix"))]
        int8_compute_layers = [
            layer for layer in compute_layers
            if "int8" in json.dumps(layer).lower()]
        stages = {
            "fp32_to_fp16": {},
            "fp32_to_ort_qdq": {},
            "fp32_to_trt": {},
            "ort_qdq_to_trt": {},
        }
        for feed in feeds:
            fp32_outputs = run_ort(fp32_session, feed)
            fp16_outputs = run_ort(fp16_session, feed)
            qdq_outputs = run_ort(qdq_session, feed)
            trt_outputs = run_trt(engine, feed)
            for output_name in fp32_outputs:
                stages["fp32_to_fp16"].setdefault(
                    output_name, []).append(metrics(
                        fp32_outputs[output_name],
                        fp16_outputs[output_name]))
                stages["fp32_to_ort_qdq"].setdefault(
                    output_name, []).append(metrics(
                        fp32_outputs[output_name],
                        qdq_outputs[output_name]))
                stages["fp32_to_trt"].setdefault(
                    output_name, []).append(metrics(
                        fp32_outputs[output_name],
                        trt_outputs[output_name]))
                stages["ort_qdq_to_trt"].setdefault(
                    output_name, []).append(metrics(
                        qdq_outputs[output_name],
                        trt_outputs[output_name]))
        output_stages = {
            stage_name: {
                output_name: aggregate(values)
                for output_name, values in outputs.items()}
            for stage_name, outputs in stages.items()}
        flat_stages = {
            stage_name: aggregate([
                value
                for values in outputs.values()
                for value in values])
            for stage_name, outputs in stages.items()}
        segment_report = {
            "stages": flat_stages,
            "outputs": output_stages,
            "saturation": saturation_report(
                qdq_path, feeds[0], args.max_scale_tensors),
            "inspector": str(inspector_path),
            "inspector_int8_mentions": inspector_text.lower().count("int8"),
            "inspected_layers": len(inspector_layers),
            "compute_layers": len(compute_layers),
            "int8_compute_layers": len(int8_compute_layers),
            "int8_compute_layer_ratio": (
                len(int8_compute_layers) / len(compute_layers)
                if compute_layers else 0.0),
            "engine_bytes": len(engine_blob),
            "device_memory_bytes": int(engine.device_memory_size_v2),
        }
        report["segments"][segment.name] = segment_report
        print(
            f"[{segment.name}] QDQ rel-RMS="
            f"{segment_report['stages']['fp32_to_ort_qdq']['relative_rms']:.6g} "
            f"TRT rel-RMS="
            f"{segment_report['stages']['ort_qdq_to_trt']['relative_rms']:.6g}")
    report["thresholds"] = {
        "min_cosine": args.min_cosine,
        "max_saturation": args.max_saturation,
    }
    report["pass"] = all(
        all(
            segment["stages"][stage]["cosine"] >= args.min_cosine
            for stage in (
                "fp32_to_ort_qdq", "fp32_to_trt", "ort_qdq_to_trt"))
        and all(
            value["saturation_fraction"] <= args.max_saturation
            for value in segment["saturation"].values())
        and segment["int8_compute_layers"] > 0
        for segment in report["segments"].values())
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2))
    return 0 if report["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
