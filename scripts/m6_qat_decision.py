#!/usr/bin/env python3
"""Apply the M6 conditional-QAT gate to the 256-frame PTQ results."""

import argparse
import json
from datetime import datetime
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pareto", required=True)
    parser.add_argument("--qat-result")
    parser.add_argument("--max-miou-drop", type=float, default=1.0)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    pareto = json.loads(Path(args.pareto).read_text())
    ptq = [
        profile for name, profile in pareto["profiles"].items()
        if name != "fp16"]
    if not ptq:
        raise RuntimeError("no PTQ candidate in Pareto report")
    best = min(ptq, key=lambda profile: profile["miou_drop"])
    triggered = best["miou_drop"] > args.max_miou_drop
    qat_result = None
    if triggered and args.qat_result:
        qat_result = json.loads(Path(args.qat_result).read_text())
    report = {
        "stamp": datetime.now().isoformat(),
        "policy": (
            "Run candidate-scoped QAT only when the best selective PTQ "
            "profile exceeds the 256-frame mIoU-drop gate."),
        "best_ptq_profile": best["name"],
        "best_ptq_miou_drop": best["miou_drop"],
        "max_miou_drop": args.max_miou_drop,
        "qat_triggered": triggered,
        "qat_result": qat_result,
        "reason": (
            "PTQ accuracy gate met; production-unrelated QAT is skipped."
            if not triggered else
            "PTQ accuracy gate missed; candidate-scoped QAT is required."),
        "pass": (not triggered) or qat_result is not None,
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    return 0 if report["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
