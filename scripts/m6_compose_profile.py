#!/usr/bin/env python3
"""Compose a reproducible FP16 + selected INT8 runtime profile."""

import argparse
import json
from datetime import datetime
from pathlib import Path

from m6_build_quant_engines import ROOT, SEGMENTS


def link(source: Path, destination: Path):
    if not source.exists():
        raise FileNotFoundError(source)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() or destination.is_symlink():
        destination.unlink()
    destination.symlink_to(source.resolve())


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--engines-root",
                        default=str(ROOT / "export/engines_rework"))
    parser.add_argument("--fp16-name", default="fp16")
    parser.add_argument("--int8-name", required=True)
    parser.add_argument(
        "--segment-source", action="append", default=[],
        help="Override INT8 source directory as SEGMENT=NAME")
    parser.add_argument("--profile-name", required=True)
    parser.add_argument("--profile-config",
                        default=str(ROOT / "quantization/m6_profiles.json"))
    parser.add_argument("--out-root",
                        default=str(ROOT / "export/engines_rework"))
    parser.add_argument("--evidence", required=True)
    args = parser.parse_args()

    payload = json.loads(Path(args.profile_config).read_text())
    profile = payload["profiles"][args.profile_name]
    int8_segments = set(profile["int8_segments"])
    segment_sources = {}
    for item in args.segment_source:
        segment, separator, source_name = item.partition("=")
        if not separator:
            raise ValueError(f"invalid --segment-source {item!r}")
        segment_sources[segment] = source_name
    source_root = Path(args.engines_root)
    output = Path(args.out_root) / args.profile_name
    methods = {}
    for segment in SEGMENTS:
        source_name = (
            segment_sources.get(segment.name, args.int8_name)
            if segment.name in int8_segments
            else args.fp16_name)
        link(
            source_root / source_name / segment.engine,
            output / segment.engine)
        methods[segment.name] = (
            "int8" if segment.name in int8_segments else "fp16")
    voxel_candidates = [
        source_root / args.fp16_name / "voxel_pool_dynamic_fp32.engine",
        ROOT / "export/engines/voxel_pool_dynamic_fp32.engine",
    ]
    voxel = next(
        (candidate for candidate in voxel_candidates if candidate.exists()),
        None)
    if voxel is None:
        raise FileNotFoundError("voxel_pool_dynamic_fp32.engine")
    link(voxel, output / voxel.name)
    meta = voxel.with_suffix(".meta.json")
    if meta.exists():
        link(meta, output / meta.name)
    report = {
        "stamp": datetime.now().isoformat(),
        "profile_name": args.profile_name,
        "profile_config": str(Path(args.profile_config).resolve()),
        "fp16_source": args.fp16_name,
        "int8_source": args.int8_name,
        "segment_sources": segment_sources,
        "precision_by_segment": methods,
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
