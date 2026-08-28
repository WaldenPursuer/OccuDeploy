#!/usr/bin/env python3
"""Convert tegrastats text output into a stable M9 CSV schema."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

from m9_platform import parse_tegrastats_line


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()

    rows = []
    for sample, line in enumerate(
        args.input.read_text(encoding="utf-8", errors="replace").splitlines()
    ):
        parsed = parse_tegrastats_line(line)
        ram = parsed["ram"] or {}
        power = parsed["power_mw"]
        temperatures = parsed["temperatures_c"]
        total_current = sum(item["current"] for item in power.values())
        rows.append(
            {
                "sample": sample,
                "ram_used_mb": ram.get("used_mb", ""),
                "ram_total_mb": ram.get("total_mb", ""),
                "module_power_mw": power.get("VDD_IN", {}).get(
                    "current", total_current or ""
                ),
                "module_power_avg_mw": power.get("VDD_IN", {}).get(
                    "average", ""
                ),
                "max_temp_c": max(temperatures.values()) if temperatures else "",
                "raw": parsed["raw"],
            }
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=[
                "sample",
                "ram_used_mb",
                "ram_total_mb",
                "module_power_mw",
                "module_power_avg_mw",
                "max_temp_c",
                "raw",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)
    print(f"M9_TEGRASTATS_CSV samples={len(rows)} output={args.output}")
    return 0 if rows else 1


if __name__ == "__main__":
    raise SystemExit(main())
