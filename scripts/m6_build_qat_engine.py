#!/usr/bin/env python3
"""Build and benchmark the lightweight QAT BEV/Occ TensorRT engine."""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import tensorrt as trt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from m6_build_quant_engines import (  # noqa: E402
    benchmark_engine,
    build_engine,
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
        "--onnx",
        default=str(
            ROOT / "export/m6_quant/qat_demo/"
            "seg_bev_encoder_occ_qat.onnx"))
    parser.add_argument(
        "--manifest",
        default=str(ROOT / "export/m6_calib/train/manifest.json"))
    parser.add_argument(
        "--fp16-engines",
        default=str(ROOT / "export/engines/fp16"))
    parser.add_argument(
        "--engine-dir",
        default=str(ROOT / "export/engines/qat_demo"))
    parser.add_argument(
        "--evidence",
        default=str(ROOT / "evidence/M6/qat_engine.json"))
    parser.add_argument("--workspace-gib", type=float, default=3.0)
    parser.add_argument("--iterations", type=int, default=20)
    args = parser.parse_args()

    onnx_path = Path(args.onnx)
    manifest_path = Path(args.manifest)
    manifest = json.loads(manifest_path.read_text())
    first = manifest["samples"][0]
    sample_dir = (
        manifest_path.parent / f"sample_{first['dataset_index']:06d}")
    feed = {"bev_feat": sample_dir / "bev/bev_feat.bin"}
    engine_dir = Path(args.engine_dir)
    engine_path = engine_dir / "seg_bev_encoder_occ_fp32.engine"
    logger = trt.Logger(trt.Logger.WARNING)
    engine, blob = build_engine(
        onnx_path,
        engine_path,
        int(args.workspace_gib * (1 << 30)),
        logger)
    benchmark = benchmark_engine(
        engine, feed, warmup=5, iterations=args.iterations)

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
        "scope": "BEV/Occ head; QAT final_conv and predictor",
        "onnx": str(onnx_path),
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
        "engine_bytes": len(blob),
        "p50_ms": benchmark["latency_ms"]["p50"],
        "pass": True,
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
