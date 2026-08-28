#!/usr/bin/env python3
"""Summarize scene-stratified N=8/16/32/64 calibration ablation."""

import argparse
import json
from datetime import datetime
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--report-pattern", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    manifest = json.loads(Path(args.manifest).read_text())
    reports = {}
    for count in (8, 16, 32, 64):
        path = Path(args.report_pattern.format(n=count))
        payload = json.loads(path.read_text())
        variant = payload["variants"][f"int8_minmax_n{count}"]
        reports[str(count)] = {
            "path": str(path),
            "segments": {
                name: {
                    key: segment.get(key)
                    for key in (
                        "quantize_nodes", "dequantize_nodes",
                        "scale_min", "scale_max", "engine_bytes",
                        "device_memory_bytes", "latency_ms")
                }
                for name, segment in variant["segments"].items()
            },
        }
    samples = manifest["samples"]
    scene_tokens = [
        sample["scene_token"] for sample in samples
        if sample.get("scene_token")]
    report = {
        "stamp": datetime.now().isoformat(),
        "protocol": "deterministic scene-stratified nested calibration",
        "manifest": args.manifest,
        "split": manifest["split"],
        "storage_dtype": manifest["storage_dtype"],
        "sample_count": manifest["sample_count"],
        "unique_scene_count": len(set(scene_tokens)),
        "all_samples_have_scene": len(scene_tokens) == len(samples),
        "nested_counts": [8, 16, 32, 64],
        "checkpoint_sha256": manifest["checkpoint_sha256"],
        "config_sha256": manifest["config_sha256"],
        "reports": reports,
    }
    report["pass"] = (
        report["split"] == "train" and
        manifest["calibration_validation_separated"] and
        report["sample_count"] >= 64 and
        report["unique_scene_count"] >= 32 and
        set(reports) == {"8", "16", "32", "64"})
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2))
    print(json.dumps({
        "sample_count": report["sample_count"],
        "unique_scene_count": report["unique_scene_count"],
        "pass": report["pass"],
        "output": str(output),
    }, indent=2))
    return 0 if report["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
