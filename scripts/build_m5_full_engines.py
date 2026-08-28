#!/usr/bin/env python3
"""Build all fixed-shape TensorRT engines used by full C++ M5."""
from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

import tensorrt as trt

ROOT = Path(__file__).resolve().parents[1]


def build(onnx_path: Path, engine_path: Path, workspace: int, logger):
    builder = trt.Builder(logger)
    network = builder.create_network(0)
    parser = trt.OnnxParser(network, logger)
    if not parser.parse(onnx_path.read_bytes()):
        raise RuntimeError(
            f"{onnx_path} parse failed:\n" +
            "\n".join(str(parser.get_error(i))
                      for i in range(parser.num_errors)))
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, workspace)
    # The acceptance reference is strict FP32 PyTorch.  TensorRT enables TF32
    # by default on Ada; disable it so "fp32" engines do not silently use
    # reduced-mantissa convolutions.
    config.clear_flag(trt.BuilderFlag.TF32)
    plan = builder.build_serialized_network(network, config)
    if plan is None:
        raise RuntimeError(f"build failed: {onnx_path}")
    blob = bytes(plan)
    engine_path.parent.mkdir(parents=True, exist_ok=True)
    engine_path.write_bytes(blob)
    engine = trt.Runtime(logger).deserialize_cuda_engine(blob)
    if engine is None:
        raise RuntimeError(f"deserialize failed: {engine_path}")
    tensors = []
    for i in range(engine.num_io_tensors):
        name = engine.get_tensor_name(i)
        tensors.append({
            "name": name,
            "mode": str(engine.get_tensor_mode(name)),
            "dtype": str(engine.get_tensor_dtype(name)),
            "shape": list(engine.get_tensor_shape(name)),
        })
    return {"bytes": len(blob), "tensors": tensors}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifacts", default=str(ROOT / "export/artifacts"))
    ap.add_argument("--engines", default=str(ROOT / "export/engines"))
    ap.add_argument("--workspace-gib", type=float, default=3.0)
    ap.add_argument("--reuse", action="store_true")
    ap.add_argument(
        "--evidence",
        default=str(ROOT / "evidence/M5/full_engine_build.json"))
    args = ap.parse_args()
    artifacts, engines = Path(args.artifacts), Path(args.engines)
    contracts = [
        ("seg_img_encoder_stereo_main_fp32.onnx",
         "seg_img_encoder_stereo_main_fp32.engine"),
        ("seg_stereo_ref_fp32.onnx", "seg_stereo_ref_fp32.engine"),
        ("seg_depthnet_stereo_deploy_fp32.onnx",
         "seg_depthnet_stereo_deploy_fp32.engine"),
        ("seg_pre_process_fp32.onnx", "seg_pre_process_fp32.engine"),
        ("seg_bev_encoder_occ.onnx", "seg_bev_encoder_occ_fp32.engine"),
    ]
    logger = trt.Logger(trt.Logger.WARNING)
    records = {}
    for onnx_name, engine_name in contracts:
        onnx_path, engine_path = artifacts / onnx_name, engines / engine_name
        if not onnx_path.exists():
            raise FileNotFoundError(onnx_path)
        if args.reuse and engine_path.exists():
            engine = trt.Runtime(logger).deserialize_cuda_engine(
                engine_path.read_bytes())
            if engine is None:
                raise RuntimeError(f"deserialize failed: {engine_path}")
            records[engine_name] = {
                "bytes": engine_path.stat().st_size, "reused": True}
        else:
            records[engine_name] = build(
                onnx_path, engine_path,
                int(args.workspace_gib * (1 << 30)), logger)
            records[engine_name]["reused"] = False
        print(f"[engine] {engine_name}: {records[engine_name]['bytes']}")
    report = {
        "stamp": datetime.now().isoformat(),
        "tensorrt": trt.__version__,
        "engines": records,
        "pass": True,
    }
    evidence = Path(args.evidence)
    evidence.parent.mkdir(parents=True, exist_ok=True)
    evidence.write_text(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
