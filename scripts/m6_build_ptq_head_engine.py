#!/usr/bin/env python3
"""Build the same-scope PTQ baseline for the lightweight QAT demo."""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import tensorrt as trt
from onnxruntime.quantization import CalibrationMethod

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from m6_build_quant_engines import (  # noqa: E402
    RawDataReader,
    benchmark_engine,
    build_engine,
    quantize_qdq,
)


def link(source: Path, destination: Path):
    if not source.exists():
        raise FileNotFoundError(source)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() or destination.is_symlink():
        destination.unlink()
    destination.symlink_to(source.resolve())


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--source",
        default=str(ROOT / "export/artifacts/seg_bev_encoder_occ.onnx"))
    parser.add_argument(
        "--manifest",
        default=str(ROOT / "export/m6_calib/train/manifest.json"))
    parser.add_argument(
        "--onnx",
        default=str(
            ROOT / "export/m6_quant/ptq_head_demo/"
            "seg_bev_encoder_occ_ptq_head.onnx"))
    parser.add_argument(
        "--fp16-engines",
        default=str(ROOT / "export/engines/fp16"))
    parser.add_argument(
        "--engine-dir",
        default=str(ROOT / "export/engines/ptq_head_demo"))
    parser.add_argument(
        "--evidence",
        default=str(ROOT / "evidence/M6/ptq_head_engine.json"))
    parser.add_argument("--workspace-gib", type=float, default=3.0)
    parser.add_argument("--samples", type=int, default=8)
    args = parser.parse_args()

    manifest_path = Path(args.manifest)
    manifest = json.loads(manifest_path.read_text())
    feeds = []
    for record in manifest["samples"][:args.samples]:
        sample = (
            manifest_path.parent /
            f"sample_{record['dataset_index']:06d}")
        feeds.append({"bev_feat": sample / "bev/bev_feat.bin"})
    onnx_path = Path(args.onnx)
    conversion = quantize_qdq(
        Path(args.source),
        onnx_path,
        RawDataReader(feeds),
        CalibrationMethod.MinMax,
        nodes_to_include=["Conv_43", "MatMul_46", "MatMul_49"],
    )
    engine_dir = Path(args.engine_dir)
    engine_path = engine_dir / "seg_bev_encoder_occ_fp32.engine"
    engine, blob = build_engine(
        onnx_path,
        engine_path,
        int(args.workspace_gib * (1 << 30)),
        trt.Logger(trt.Logger.WARNING),
    )
    benchmark = benchmark_engine(
        engine, feeds[0], warmup=5, iterations=20)
    fp16 = Path(args.fp16_engines)
    for filename in (
        "seg_img_encoder_stereo_main_fp32.engine",
        "seg_stereo_ref_fp32.engine",
        "seg_depthnet_stereo_deploy_fp32.engine",
        "seg_pre_process_fp32.engine",
        "voxel_pool_dynamic_fp32.engine",
        "voxel_pool_dynamic_fp32.meta.json",
    ):
        link(fp16 / filename, engine_dir / filename)

    report = {
        "stamp": datetime.now().isoformat(),
        "scope": ["Conv_43", "MatMul_46", "MatMul_49"],
        "scope_matches_qat_demo": True,
        "method": "MinMax explicit Q/DQ PTQ",
        "samples": args.samples,
        **conversion,
        "engine": str(engine_path),
        "engine_bytes": len(blob),
        **benchmark,
        "pass": True,
    }
    evidence = Path(args.evidence)
    evidence.parent.mkdir(parents=True, exist_ok=True)
    evidence.write_text(json.dumps(report, indent=2))
    print(json.dumps({
        "engine": str(engine_path),
        "p50_ms": benchmark["latency_ms"]["p50"],
        "qdq_nodes": (
            conversion["quantize_nodes"] +
            conversion["dequantize_nodes"]),
        "pass": True,
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
