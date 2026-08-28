#!/usr/bin/env python3
"""Build M6 FP16 and explicit-Q/DQ PTQ TensorRT engine variants."""
from __future__ import annotations

import argparse
import json
import shutil
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterable, Iterator, List

import numpy as np
import onnx
import onnxruntime as ort
import tensorrt as trt
import torch
from onnxruntime.quantization import (
    CalibrationDataReader,
    CalibrationMethod,
    QuantFormat,
    QuantType,
    quantize_static,
)
from onnxruntime.quantization.base_quantizer import BaseQuantizer
from onnxruntime.quantization.calibrate import TensorData
from onnxruntime.quantization.shape_inference import quant_pre_process
from onnxruntime.transformers.float16 import convert_float_to_float16
from onnx import numpy_helper

ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class Segment:
    name: str
    onnx: str
    engine: str
    groups: tuple
    inputs: tuple


SEGMENTS = (
    Segment(
        "main_encoder",
        "seg_img_encoder_stereo_main_fp32.onnx",
        "seg_img_encoder_stereo_main_fp32.engine",
        ("main_0", "main_1"),
        ("images",),
    ),
    Segment(
        "stereo_ref",
        "seg_stereo_ref_fp32.onnx",
        "seg_stereo_ref_fp32.engine",
        ("stereo_ref",),
        ("images",),
    ),
    Segment(
        "depthnet",
        "seg_depthnet_stereo_deploy_fp32.onnx",
        "seg_depthnet_stereo_deploy_fp32.engine",
        ("depthnet_adj0", "depthnet_key"),
        ("img_feat", "mlp_input", "cost_volume"),
    ),
    Segment(
        "preprocess",
        "seg_pre_process_fp32.onnx",
        "seg_pre_process_fp32.engine",
        ("preprocess_adj0", "preprocess_key"),
        ("bev_pool",),
    ),
    Segment(
        "bev_occ",
        "seg_bev_encoder_occ.onnx",
        "seg_bev_encoder_occ_fp32.engine",
        ("bev",),
        ("bev_feat",),
    ),
)
QUANT_EXCLUSIONS = {
    # TensorRT 11.2 has no INT8 tactic for the stem Conv+ReLU+MaxPool fusion.
    # Keeping the image stem in floating point is also a standard accuracy
    # safeguard for deployment PTQ.
    "main_encoder": ["Conv_1"],
    "stereo_ref": ["Conv_1"],
}


def install_ort_softmax_range_guard():
    """Guard an ORT 1.19 bug when an uncollected Softmax output is assigned."""
    if getattr(BaseQuantizer, "_occudeploy_softmax_guard", False):
        return

    def guarded_adjust(self):
        if self.tensors_range is None:
            return
        consumers = self.model.input_name_to_nodes()
        for node in self.model.nodes():
            if node.op_type in ["Clip", "Relu"]:
                if self.is_activation_symmetric:
                    continue
                if not self.should_quantize_node(node):
                    continue
                if len(consumers[node.input[0]]) != 1:
                    continue
                if (node.input[0] not in self.tensors_range or
                        node.output[0] not in self.tensors_range):
                    continue
                tensor_data = self.tensors_range[node.output[0]]
                if not isinstance(tensor_data, TensorData):
                    raise TypeError(
                        f"Unexpected type {type(tensor_data)} "
                        f"for {node.output[0]!r}")
                self.tensors_range[node.input[0]] = tensor_data
            elif (node.op_type == "Softmax" and
                  node.output[0] in self.tensors_range):
                self.tensors_range[node.output[0]] = TensorData(
                    lowest=np.float32(0.0), highest=np.float32(1.0))

    BaseQuantizer.adjust_tensor_ranges = guarded_adjust
    BaseQuantizer._occudeploy_softmax_guard = True


def load_f32(path: Path) -> np.ndarray:
    shape = tuple(
        int(value) for value in
        path.with_suffix(".shape.txt").read_text().split(","))
    dtype_path = path.with_suffix(".dtype.txt")
    storage = dtype_path.read_text().strip() if dtype_path.exists() else "f32"
    dtype = "<f2" if storage == "f16" else "<f4"
    return np.fromfile(path, dtype=dtype).reshape(shape).astype(
        np.float32, copy=False)


def sample_paths(manifest_path: Path, segment: Segment,
                 limit: int, require_train: bool = True) -> List[Dict[str, Path]]:
    manifest = json.loads(manifest_path.read_text())
    if require_train and manifest.get("split") != "train":
        raise RuntimeError("PTQ calibration manifest must use split=train")
    root = manifest_path.parent
    feeds: List[Dict[str, Path]] = []
    for sample in manifest["samples"][:limit]:
        frame = root / f"sample_{sample['dataset_index']:06d}"
        for group in segment.groups:
            feeds.append({
                name: frame / group / f"{name}.bin"
                for name in segment.inputs
            })
    if not feeds:
        raise RuntimeError(f"no calibration feeds for {segment.name}")
    return feeds


class RawDataReader(CalibrationDataReader):
    def __init__(self, feeds: Iterable[Dict[str, Path]]):
        self._feeds = list(feeds)
        self._start = 0
        self._end = len(self._feeds)
        self._iterator: Iterator[Dict[str, Path]] = iter(
            self._feeds[self._start:self._end])

    def __len__(self):
        return self._end - self._start

    def get_next(self):
        try:
            paths = next(self._iterator)
        except StopIteration:
            return None
        return {name: load_f32(path) for name, path in paths.items()}

    def rewind(self):
        self._iterator = iter(self._feeds[self._start:self._end])

    def set_range(self, start_index: int, end_index: int):
        if not 0 <= start_index <= end_index <= len(self._feeds):
            raise ValueError(
                f"invalid calibration range [{start_index}, {end_index})")
        self._start = start_index
        self._end = end_index
        self.rewind()


def topologically_sort_graph(model):
    """Repair converters that append input Cast nodes after their consumers."""
    available = {
        value.name for value in model.graph.input
    } | {
        value.name for value in model.graph.initializer
    }
    pending = list(model.graph.node)
    ordered = []
    while pending:
        progress = False
        deferred = []
        for node in pending:
            if all(not name or name in available for name in node.input):
                ordered.append(node)
                available.update(name for name in node.output if name)
                progress = True
            else:
                deferred.append(node)
        if not progress:
            missing = sorted({
                name for node in deferred for name in node.input
                if name and name not in available
            })
            raise RuntimeError(
                f"cannot topologically sort ONNX graph; missing={missing[:8]}")
        pending = deferred
    del model.graph.node[:]
    model.graph.node.extend(ordered)
    return model


def fold_int32_dequantize(model):
    """Fold ORT's INT32 bias DQ because TensorRT 11 rejects INT32 DQ inputs."""
    initializers = {
        initializer.name: initializer
        for initializer in model.graph.initializer
    }
    removed = []
    additions = []
    for node in model.graph.node:
        if node.op_type != "DequantizeLinear" or not node.input:
            continue
        quantized = initializers.get(node.input[0])
        scale = initializers.get(node.input[1]) if len(node.input) > 1 else None
        if (quantized is None or scale is None or
                quantized.data_type != onnx.TensorProto.INT32):
            continue
        values = numpy_helper.to_array(quantized).astype(np.float32)
        scales = numpy_helper.to_array(scale).astype(np.float32)
        if len(node.input) > 2 and node.input[2] in initializers:
            zero_point = numpy_helper.to_array(
                initializers[node.input[2]]).astype(np.float32)
        else:
            zero_point = 0.0
        axis = 1
        for attribute in node.attribute:
            if attribute.name == "axis":
                axis = int(attribute.i)
        if np.ndim(scales) == 1 and values.ndim > 1:
            shape = [1] * values.ndim
            shape[axis] = scales.shape[0]
            scales = scales.reshape(shape)
            if np.ndim(zero_point) == 1:
                zero_point = zero_point.reshape(shape)
        dequantized = (values - zero_point) * scales
        additions.append(numpy_helper.from_array(
            dequantized.astype(np.float32), node.output[0]))
        removed.append(node)
    for node in removed:
        model.graph.node.remove(node)
    model.graph.initializer.extend(additions)
    return len(removed)


def convert_fp16(source: Path, destination: Path) -> dict:
    model = onnx.load(str(source))
    converted = convert_float_to_float16(
        model,
        keep_io_types=True,
        disable_shape_infer=False,
    )
    converted = topologically_sort_graph(converted)
    destination.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(converted, str(destination))
    onnx.checker.check_model(str(destination))
    return {
        "onnx_bytes": destination.stat().st_size,
        "qdq_nodes": sum(
            node.op_type in {"QuantizeLinear", "DequantizeLinear"}
            for node in converted.graph.node),
    }


def preprocess_onnx(source: Path, destination: Path, reuse: bool) -> Path:
    if reuse and destination.exists():
        return destination
    destination.parent.mkdir(parents=True, exist_ok=True)
    quant_pre_process(
        input_model=source,
        output_model_path=destination,
        skip_optimization=True,
        skip_onnx_shape=False,
        skip_symbolic_shape=False,
        auto_merge=True,
    )
    onnx.checker.check_model(str(destination))
    return destination


def validate_qdq_model(model, reference: Path) -> dict:
    initializers = {
        initializer.name: initializer
        for initializer in model.graph.initializer
    }
    scales = []
    zero_points = []
    for node in model.graph.node:
        if node.op_type not in {"QuantizeLinear", "DequantizeLinear"}:
            continue
        if len(node.input) > 1 and node.input[1] in initializers:
            scales.append(numpy_helper.to_array(
                initializers[node.input[1]]).astype(np.float64))
        if len(node.input) > 2 and node.input[2] in initializers:
            zero_points.append(numpy_helper.to_array(
                initializers[node.input[2]]))
    if not scales:
        raise RuntimeError("QDQ model contains no initializer scales")
    if any(not np.isfinite(scale).all() or np.any(scale <= 0)
           for scale in scales):
        raise RuntimeError("QDQ model contains non-finite/non-positive scale")
    if any(np.any(zero_point != 0) for zero_point in zero_points):
        raise RuntimeError("QDQ model contains asymmetric zero-point")
    reference_model = onnx.load(str(reference))
    reference_inputs = [
        (value.name, value.type.SerializeToString())
        for value in reference_model.graph.input]
    quant_inputs = [
        (value.name, value.type.SerializeToString())
        for value in model.graph.input]
    reference_outputs = [
        (value.name, value.type.SerializeToString())
        for value in reference_model.graph.output]
    quant_outputs = [
        (value.name, value.type.SerializeToString())
        for value in model.graph.output]
    if reference_inputs != quant_inputs or reference_outputs != quant_outputs:
        raise RuntimeError("QDQ model changed external I/O contract")
    return {
        "scale_tensors": len(scales),
        "scale_min": float(min(scale.min() for scale in scales)),
        "scale_max": float(max(scale.max() for scale in scales)),
        "zero_point_tensors": len(zero_points),
        "all_zero_points_zero": True,
        "io_contract_preserved": True,
    }


def validate_node_selection(source: Path, included, excluded):
    names = {
        node.name for node in onnx.load(str(source)).graph.node
        if node.name}
    included = set(included or [])
    excluded = set(excluded or [])
    unknown = (included | excluded) - names
    if unknown:
        raise RuntimeError(
            "quantization config references missing nodes: "
            f"{sorted(unknown)}")
    overlap = included & excluded
    if overlap:
        raise RuntimeError(
            f"nodes cannot be included and excluded: {sorted(overlap)}")


def quantize_qdq(source: Path, destination: Path,
                 reader: CalibrationDataReader,
                 method: CalibrationMethod,
                 nodes_to_exclude=None,
                 nodes_to_include=None) -> dict:
    destination.parent.mkdir(parents=True, exist_ok=True)
    validate_node_selection(source, nodes_to_include, nodes_to_exclude)
    install_ort_softmax_range_guard()
    quantize_static(
        model_input=str(source),
        model_output=str(destination),
        calibration_data_reader=reader,
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QInt8,
        weight_type=QuantType.QInt8,
        per_channel=True,
        calibrate_method=method,
        op_types_to_quantize=["Conv", "ConvTranspose", "Gemm", "MatMul"],
        nodes_to_exclude=nodes_to_exclude or [],
        nodes_to_quantize=nodes_to_include or [],
        extra_options={
            "ActivationSymmetric": True,
            "WeightSymmetric": True,
            "CalibTensorRangeSymmetric": True,
            "QDQKeepRemovableActivations": True,
            # TensorRT 11.2 rejects ORT's INT32 bias DequantizeLinear.
            # Bias remains FP32 while activations/weights use explicit Q/DQ.
            "QuantizeBias": False,
        },
    )
    model = onnx.load(str(destination))
    folded_bias_dq = fold_int32_dequantize(model)
    sanitize_qdq_scales_to_fp32(model)
    # QuantizeLinear/DequantizeLinear accept FP16 data/scales from opset 19.
    # Keeping opset 13 makes the FP16-base QDQ graph TensorRT-only and prevents
    # the required ORT-QDQ diagnostic stage from loading it.
    for opset in model.opset_import:
        if opset.domain == "" and opset.version < 19:
            opset.version = 19
    model = topologically_sort_graph(model)
    onnx.save(model, str(destination))
    onnx.checker.check_model(model)
    validation = validate_qdq_model(model, source)
    q_nodes = sum(
        node.op_type == "QuantizeLinear" for node in model.graph.node)
    dq_nodes = sum(
        node.op_type == "DequantizeLinear" for node in model.graph.node)
    if not q_nodes or not dq_nodes:
        raise RuntimeError(f"{destination} contains no Q/DQ nodes")
    return {
        "onnx_bytes": destination.stat().st_size,
        "quantize_nodes": q_nodes,
        "dequantize_nodes": dq_nodes,
        "folded_int32_bias_dq": folded_bias_dq,
        "default_opset": next(
            opset.version for opset in model.opset_import
            if opset.domain == ""),
        **validation,
    }


def sanitize_qdq_scales_to_fp32(model) -> int:
    """TRT 10.x QDQ kernels expect FP32 scales; ORT/opset19 may emit FP16."""
    scale_names = {
        node.input[1]
        for node in model.graph.node
        if node.op_type in {"QuantizeLinear", "DequantizeLinear"}
        and len(node.input) > 1
    }
    converted = 0
    for initializer in model.graph.initializer:
        if initializer.name not in scale_names:
            continue
        if initializer.data_type != onnx.TensorProto.FLOAT16:
            continue
        values = numpy_helper.to_array(initializer).astype(np.float32)
        initializer.CopyFrom(numpy_helper.from_array(values, initializer.name))
        converted += 1
    return converted


def trt_major_minor():
    parts = trt.__version__.split(".")
    return int(parts[0]), int(parts[1]) if len(parts) > 1 else 0


def trt_dtype_to_torch(dtype):
    mapping = {
        trt.float32: torch.float32,
        trt.float16: torch.float16,
        trt.int8: torch.int8,
        trt.int32: torch.int32,
        trt.int64: torch.int64,
        trt.bool: torch.bool,
    }
    if dtype not in mapping:
        raise TypeError(f"unsupported TensorRT dtype {dtype}")
    return mapping[dtype]


def build_engine(onnx_path: Path, engine_path: Path,
                 workspace: int, logger, int8: bool = False) -> tuple:
    builder = trt.Builder(logger)
    major, _minor = trt_major_minor()
    # TRT 11 strongly-typed FP16-QDQ is the desktop path. TRT 10.7 on Jetson
    # asserts in weightsPtr when the same graph is strongly typed.
    use_strongly = major >= 11 or not int8
    if use_strongly and hasattr(
            trt.NetworkDefinitionCreationFlag, "STRONGLY_TYPED"):
        flags = 1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED)
    else:
        flags = 1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
    network = builder.create_network(flags)
    parser = trt.OnnxParser(network, logger)
    if not parser.parse(onnx_path.read_bytes()):
        errors = [
            str(parser.get_error(index))
            for index in range(parser.num_errors)
        ]
        raise RuntimeError(
            f"parse failed for {onnx_path}:\n" + "\n".join(errors))
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, workspace)
    config.clear_flag(trt.BuilderFlag.TF32)
    if not use_strongly:
        config.set_flag(trt.BuilderFlag.FP16)
        if int8:
            config.set_flag(trt.BuilderFlag.INT8)
    config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
    plan = builder.build_serialized_network(network, config)
    if plan is None:
        raise RuntimeError(f"TensorRT build failed for {onnx_path}")
    blob = bytes(plan)
    engine_path.parent.mkdir(parents=True, exist_ok=True)
    engine_path.write_bytes(blob)
    engine = trt.Runtime(logger).deserialize_cuda_engine(blob)
    if engine is None:
        raise RuntimeError(f"deserialize failed for {engine_path}")
    return engine, blob


def benchmark_engine(engine, feed_paths: Dict[str, Path],
                     warmup: int, iterations: int) -> dict:
    context = engine.create_execution_context()
    tensors = {}
    io = []
    for index in range(engine.num_io_tensors):
        name = engine.get_tensor_name(index)
        mode = engine.get_tensor_mode(name)
        dtype = engine.get_tensor_dtype(name)
        shape = tuple(int(value) for value in engine.get_tensor_shape(name))
        if any(value < 0 for value in shape):
            raise RuntimeError(f"dynamic tensor unsupported in M6: {name} {shape}")
        if mode == trt.TensorIOMode.INPUT:
            array = load_f32(feed_paths[name])
            tensor = torch.from_numpy(array.copy()).to(
                device="cuda", dtype=trt_dtype_to_torch(dtype))
        else:
            tensor = torch.empty(
                shape, device="cuda", dtype=trt_dtype_to_torch(dtype))
        tensors[name] = tensor.contiguous()
        if not context.set_tensor_address(name, tensors[name].data_ptr()):
            raise RuntimeError(f"set_tensor_address failed for {name}")
        io.append({
            "name": name,
            "mode": str(mode),
            "dtype": str(dtype),
            "shape": list(shape),
        })

    stream = torch.cuda.Stream()
    for _ in range(warmup):
        if not context.execute_async_v3(stream.cuda_stream):
            raise RuntimeError("TensorRT warmup failed")
    stream.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    stop = torch.cuda.Event(enable_timing=True)
    samples = []
    for _ in range(iterations):
        start.record(stream)
        if not context.execute_async_v3(stream.cuda_stream):
            raise RuntimeError("TensorRT enqueue failed")
        stop.record(stream)
        stop.synchronize()
        samples.append(start.elapsed_time(stop))
    values = np.asarray(samples, dtype=np.float64)
    return {
        "latency_ms": {
            "p50": float(np.percentile(values, 50)),
            "p95": float(np.percentile(values, 95)),
            "p99": float(np.percentile(values, 99)),
            "mean": float(values.mean()),
            "iterations": iterations,
        },
        "device_memory_bytes": int(engine.device_memory_size_v2),
        "io": io,
    }


def ensure_runtime_assets(engine_dir: Path, fp32_dir: Path):
    for name in ("voxel_pool_dynamic_fp32.engine",
                 "voxel_pool_dynamic_fp32.meta.json"):
        source = fp32_dir / name
        if not source.exists():
            source = ROOT / "export/engines" / name
        if source.exists():
            shutil.copy2(source, engine_dir / name)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--artifacts", default=str(ROOT / "export/artifacts"))
    parser.add_argument(
        "--calib-manifest",
        default=str(ROOT / "export/m6_calib/train/manifest.json"))
    parser.add_argument(
        "--quant-root", default=str(ROOT / "export/m6_quant"))
    parser.add_argument(
        "--engines-root", default=str(ROOT / "export/engines"))
    parser.add_argument(
        "--evidence",
        default=str(ROOT / "evidence/M6/engine_build.json"))
    parser.add_argument(
        "--variants", nargs="+",
        default=["fp32", "fp16", "minmax", "entropy"],
        choices=["fp32", "fp16", "minmax", "entropy", "percentile"])
    parser.add_argument("--calib-samples", type=int, default=8)
    parser.add_argument(
        "--quant-base", choices=["fp16", "fp32"], default="fp16")
    parser.add_argument(
        "--nodes-config",
        help="JSON mapping segments to nodes_to_quantize/nodes_to_exclude")
    parser.add_argument("--profile-name")
    parser.add_argument(
        "--variant-tag",
        help="Suffix INT8 artifact/engine directory for node-profile builds")
    parser.add_argument(
        "--segments", nargs="+",
        default=[segment.name for segment in SEGMENTS],
        choices=[segment.name for segment in SEGMENTS])
    parser.add_argument("--workspace-gib", type=float, default=3.0)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iterations", type=int, default=20)
    parser.add_argument("--reuse", action="store_true")
    args = parser.parse_args()

    artifacts = Path(args.artifacts)
    manifest = Path(args.calib_manifest)
    quant_root = Path(args.quant_root)
    engines_root = Path(args.engines_root)
    logger = trt.Logger(trt.Logger.WARNING)
    methods = {
        "minmax": CalibrationMethod.MinMax,
        "entropy": CalibrationMethod.Entropy,
        "percentile": CalibrationMethod.Percentile,
    }
    nodes_config = {}
    if args.nodes_config:
        config_payload = json.loads(Path(args.nodes_config).read_text())
        if args.profile_name:
            nodes_config = config_payload["profiles"][
                args.profile_name]["segments"]
        else:
            nodes_config = config_payload.get("segments", config_payload)
    report = {
        "stamp": datetime.now().isoformat(),
        "tensorrt": trt.__version__,
        "onnxruntime": ort.__version__,
        "calibration_manifest": str(manifest),
        "calibration_samples": args.calib_samples,
        "quant_base": args.quant_base,
        "nodes_config": args.nodes_config,
        "profile_name": args.profile_name,
        "variants": {},
    }

    for variant in args.variants:
        variant_name = (
            variant if variant in {"fp32", "fp16"}
            else f"int8_{variant}_n{args.calib_samples}")
        if variant not in {"fp32", "fp16"} and args.variant_tag:
            variant_name += f"_{args.variant_tag}"
        onnx_dir = (
            artifacts if variant == "fp32"
            else quant_root / variant_name)
        engine_dir = (
            engines_root if variant == "fp32"
            else engines_root / variant_name)
        onnx_dir.mkdir(parents=True, exist_ok=True)
        engine_dir.mkdir(parents=True, exist_ok=True)
        if variant != "fp32":
            ensure_runtime_assets(engine_dir, engines_root)
        variant_report = {"segments": {}}
        for segment in SEGMENTS:
            if segment.name not in args.segments:
                continue
            source = artifacts / segment.onnx
            if not source.exists():
                raise FileNotFoundError(source)
            destination = (
                source if variant == "fp32"
                else onnx_dir / segment.onnx.replace(
                    ".onnx", f"_{variant_name}.onnx"))
            engine_path = engine_dir / segment.engine
            feeds = sample_paths(
                manifest, segment, args.calib_samples)
            started = time.perf_counter()
            if variant == "fp32":
                conversion = {
                    "onnx_bytes": source.stat().st_size,
                    "reused_onnx": True,
                }
            elif args.reuse and destination.exists() and variant == "fp16":
                conversion = {
                    "onnx_bytes": destination.stat().st_size,
                    "reused_onnx": True,
                }
            elif variant == "fp16":
                conversion = convert_fp16(source, destination)
                conversion["reused_onnx"] = False
            else:
                quant_source = source
                fp16_base = quant_root / "fp16_base" / segment.onnx
                if args.quant_base == "fp16":
                    if not (args.reuse and fp16_base.exists()):
                        convert_fp16(source, fp16_base)
                    quant_source = fp16_base
                preprocessed = (
                    quant_root / "preprocessed" / args.quant_base /
                    segment.onnx)
                quant_source = preprocess_onnx(
                    quant_source, preprocessed, args.reuse)
                segment_config = nodes_config.get(segment.name, {})
                configured_exclusions = segment_config.get(
                    "nodes_to_exclude",
                    QUANT_EXCLUSIONS.get(segment.name, []))
                configured_inclusions = segment_config.get(
                    "nodes_to_quantize")
                conversion = quantize_qdq(
                    quant_source,
                    destination,
                    RawDataReader(feeds),
                    methods[variant],
                    configured_exclusions,
                    configured_inclusions)
                conversion["graph_strategy"] = (
                    "FP16 base + explicit signed-symmetric QDQ"
                    if args.quant_base == "fp16" else "FP32 QDQ")
                conversion["quant_base"] = args.quant_base
                conversion["preprocessed_source"] = str(quant_source)
                conversion["nodes_to_exclude"] = configured_exclusions
                conversion["nodes_to_quantize"] = configured_inclusions or []
                conversion["reused_onnx"] = False
            if (variant == "fp32" or
                    (args.reuse and variant == "fp16")) and \
                    engine_path.exists():
                blob = engine_path.read_bytes()
                engine = trt.Runtime(logger).deserialize_cuda_engine(blob)
                if engine is None:
                    raise RuntimeError(f"cannot reuse {engine_path}")
                reused_engine = True
            else:
                engine, blob = build_engine(
                    destination,
                    engine_path,
                    int(args.workspace_gib * (1 << 30)),
                    logger,
                    int8=(variant not in {"fp32", "fp16"}))
                reused_engine = False
            benchmark = benchmark_engine(
                engine, feeds[0], args.warmup, args.iterations)
            variant_report["segments"][segment.name] = {
                **conversion,
                "onnx": str(destination),
                "engine": str(engine_path),
                "engine_bytes": len(blob),
                "reused_engine": reused_engine,
                "build_and_benchmark_seconds":
                    time.perf_counter() - started,
                **benchmark,
            }
            print(
                f"[{variant_name}] {segment.name}: "
                f"{benchmark['latency_ms']['p50']:.3f} ms, "
                f"{len(blob)} bytes")
        variant_report["pass"] = True
        report["variants"][variant_name] = variant_report

    report["pass"] = all(
        variant["pass"] for variant in report["variants"].values())
    evidence = Path(args.evidence)
    evidence.parent.mkdir(parents=True, exist_ok=True)
    evidence.write_text(json.dumps(report, indent=2))
    print(json.dumps({
        "variants": list(report["variants"]),
        "pass": report["pass"],
        "evidence": str(evidence),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
