#!/usr/bin/env python3
"""Apply full-validation accuracy/performance gates and write the M6 result.

The PyTorch FP32 baseline mIoU is a local evaluation record. Pass it with
`--m3-miou` from evidence on the machine that ran M3; do not hard-code it.
"""

import argparse
import json
from datetime import datetime
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dev-pareto", required=True)
    parser.add_argument("--fp16-precision", required=True)
    parser.add_argument("--fp16-runtime", required=True)
    parser.add_argument("--int8-precision", required=True)
    parser.add_argument("--int8-runtime", required=True)
    parser.add_argument(
        "--m3-miou",
        type=float,
        required=True,
        help="Local PyTorch FP32 mIoU from evidence/M3; not stored in this repo.",
    )
    parser.add_argument("--max-miou-drop", type=float, default=1.0)
    parser.add_argument("--min-latency-gain", type=float, default=3.0)
    parser.add_argument("--min-memory-gain", type=float, default=10.0)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    dev = json.loads(Path(args.dev_pareto).read_text())
    fp16_precision = json.loads(Path(args.fp16_precision).read_text())
    int8_precision = json.loads(Path(args.int8_precision).read_text())
    fp16_runtime = json.loads(Path(args.fp16_runtime).read_text())
    int8_runtime = json.loads(Path(args.int8_runtime).read_text())
    winner = dev["winner"]
    if winner is None:
        raise RuntimeError("development Pareto has no winning INT8 profile")
    winner_dev = dev["profiles"][winner]
    fp16_dev = dev["profiles"]["fp16"]
    miou_drop = fp16_precision["miou"] - int8_precision["miou"]
    latency_gain = 100.0 * (
        fp16_runtime["l0_ms"]["p50"] - int8_runtime["l0_ms"]["p50"]
    ) / fp16_runtime["l0_ms"]["p50"]
    memory_gain = 100.0 * (
        fp16_dev["summed_engine_device_memory_bytes"] -
        winner_dev["summed_engine_device_memory_bytes"]
    ) / fp16_dev["summed_engine_device_memory_bytes"]
    accuracy_pass = miou_drop <= args.max_miou_drop
    performance_pass = (
        latency_gain >= args.min_latency_gain or
        memory_gain >= args.min_memory_gain)
    report = {
        "stamp": datetime.now().isoformat(),
        "validation_samples": fp16_precision["sample_count"],
        "winner": winner,
        "fp16_miou": fp16_precision["miou"],
        "int8_miou": int8_precision["miou"],
        "fp16_to_int8_miou_drop": miou_drop,
        "m3_fp32_miou": args.m3_miou,
        "fp16_absolute_delta_from_m3": (
            fp16_precision["miou"] - args.m3_miou),
        "int8_absolute_delta_from_m3": (
            int8_precision["miou"] - args.m3_miou),
        "fp16_l0_p50_ms": fp16_runtime["l0_ms"]["p50"],
        "int8_l0_p50_ms": int8_runtime["l0_ms"]["p50"],
        "latency_gain_percent": latency_gain,
        "device_memory_gain_percent": memory_gain,
        "max_miou_drop": args.max_miou_drop,
        "min_latency_gain_percent": args.min_latency_gain,
        "min_memory_gain_percent": args.min_memory_gain,
        "accuracy_pass": accuracy_pass,
        "performance_pass": performance_pass,
        "int8_tactic_pass": winner_dev["int8_tactic_present"],
        "production_int8_pass": (
            accuracy_pass and performance_pass and
            winner_dev["int8_tactic_present"]),
        "per_class_iou": {
            "fp16": fp16_precision["per_class_iou"],
            "int8": int8_precision["per_class_iou"],
        },
        "evidence": {
            "dev_pareto": args.dev_pareto,
            "fp16_precision": args.fp16_precision,
            "fp16_runtime": args.fp16_runtime,
            "int8_precision": args.int8_precision,
            "int8_runtime": args.int8_runtime,
        },
    }
    report["pass"] = report["production_int8_pass"]
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2))
    print(json.dumps({
        "winner": winner,
        "samples": report["validation_samples"],
        "miou_drop": miou_drop,
        "latency_gain_percent": latency_gain,
        "memory_gain_percent": memory_gain,
        "production_int8_pass": report["production_int8_pass"],
        "output": str(output),
    }, indent=2))
    return 0 if report["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
