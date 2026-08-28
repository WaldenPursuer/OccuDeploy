#!/usr/bin/env python3
"""Validate the exported M5 model and three-frame golden contract."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import onnx

ROOT = Path(__file__).resolve().parents[1]


def io_names(path: Path):
    model = onnx.load(str(path))
    onnx.checker.check_model(model)
    return (
        [value.name for value in model.graph.input],
        [value.name for value in model.graph.output],
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifacts", default=str(ROOT / "export/artifacts"))
    ap.add_argument("--dump-dir", default=str(ROOT / "export/hybrid_io"))
    ap.add_argument(
        "--evidence",
        default=str(ROOT / "evidence/M5/full_contract.json"))
    ap.add_argument("--min-frames", type=int, default=9)
    args = ap.parse_args()
    artifacts = Path(args.artifacts)
    expected = {
        "seg_img_encoder_stereo_main_fp32.onnx":
            (["images"], ["img_feat", "stereo_feat"]),
        "seg_stereo_ref_fp32.onnx": (["images"], ["stereo_feat"]),
        "seg_depthnet_stereo_deploy_fp32.onnx":
            (["img_feat", "mlp_input", "cost_volume"],
             ["depth", "feat_bnhwc"]),
    }
    models = {}
    for name, contract in expected.items():
        path = artifacts / name
        actual = io_names(path)
        models[name] = {
            "inputs": actual[0],
            "outputs": actual[1],
            "bytes": path.stat().st_size,
            "pass": actual == contract,
        }
    required = [
        "inputs/images_frame_0.bin",
        "inputs/images_frame_1.bin",
        "inputs/images_frame_2.bin",
        "inputs/sensor2keyego_frame_0.bin",
        "inputs/curr2adjsensor_frame_0.bin",
        "inputs/cv_frustum.bin",
        "inputs/frustum.bin",
        "inputs/camera_contract.json",
        "inputs/jpeg_paths.txt",
        "depthnet_key/cost_volume.bin",
        "pool_key/ranks_bev.bin",
        "pool_key/interval_lengths.bin",
        "occ_logits_torch.bin",
    ]
    frames = []
    for frame in sorted(Path(args.dump_dir).glob("frame_*")):
        missing = [name for name in required if not (frame / name).exists()]
        frames.append({
            "frame": frame.name, "missing": missing, "pass": not missing})
    report = {
        "models": models,
        "frames": frames,
        "frame_count": len(frames),
        "pass": (
            all(item["pass"] for item in models.values())
            and len(frames) >= args.min_frames
            and all(item["pass"] for item in frames)
        ),
    }
    evidence = Path(args.evidence)
    evidence.parent.mkdir(parents=True, exist_ok=True)
    evidence.write_text(json.dumps(report, indent=2))
    print(json.dumps({
        "frame_count": report["frame_count"],
        "models": models,
        "pass": report["pass"],
    }, indent=2))
    return 0 if report["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
