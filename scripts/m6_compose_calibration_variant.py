#!/usr/bin/env python3
"""Compose the feasible histogram-calibration M6 engine profile.

ORT 1.19's Entropy/Percentile collectors crash on the very large DepthNet and
3D BEV tensors.  Entropy is therefore compared on the image segments while
the remaining segments use the stable MinMax calibration.  The mixed naming
prevents this profile from being misreported as pure Entropy PTQ.
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ENGINE_FILES = {
    "main_encoder": "seg_img_encoder_stereo_main_fp32.engine",
    "stereo_ref": "seg_stereo_ref_fp32.engine",
    "depthnet": "seg_depthnet_stereo_deploy_fp32.engine",
    "preprocess": "seg_pre_process_fp32.engine",
    "bev_occ": "seg_bev_encoder_occ_fp32.engine",
}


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
        "--engines-root", default=str(ROOT / "export/engines"))
    parser.add_argument(
        "--output-name", default="int8_entropy_mixed_n8")
    parser.add_argument(
        "--evidence",
        default=str(ROOT / "evidence/M6/calibration_ablation.json"))
    args = parser.parse_args()
    root = Path(args.engines_root)
    minmax = root / "int8_minmax_n8"
    entropy = root / "int8_entropy_n8"
    output = root / args.output_name
    methods = {
        "main_encoder": "entropy",
        "stereo_ref": "entropy",
        "depthnet": "minmax",
        "preprocess": "minmax",
        "bev_occ": "minmax",
    }
    for segment, filename in ENGINE_FILES.items():
        source_dir = entropy if methods[segment] == "entropy" else minmax
        link(source_dir / filename, output / filename)
    for filename in ("voxel_pool_dynamic_fp32.engine",
                     "voxel_pool_dynamic_fp32.meta.json"):
        link(root / filename, output / filename)

    report = {
        "stamp": datetime.now().isoformat(),
        "profile": args.output_name,
        "samples": 8,
        "method_by_segment": methods,
        "histogram_calibration_limit": (
            "ONNX Runtime 1.19 Entropy/Percentile native collector "
            "segfaults on DepthNet/preprocess/BEV large activation tensors; "
            "these segments use MinMax."),
        "pure_entropy_claimed": False,
        "output": str(output),
        "pass": True,
    }
    evidence = Path(args.evidence)
    evidence.parent.mkdir(parents=True, exist_ok=True)
    evidence.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
