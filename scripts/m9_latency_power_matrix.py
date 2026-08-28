#!/usr/bin/env python3
"""Run the Orin precision/power matrix and merge runtime + tegrastats data."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import signal
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean

from m9_platform import detect_platform

ROOT = Path(__file__).resolve().parents[1]


def parse_mode(value: str) -> tuple[str, int]:
    name, separator, mode_id = value.partition("=")
    if not separator or not name or not mode_id.isdigit():
        raise argparse.ArgumentTypeError("mode must be LABEL=NVP_ID, e.g. 25W=2")
    return name, int(mode_id)


def summarize_power(csv_path: Path) -> dict[str, float | int | None]:
    with csv_path.open(encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))

    def values(key: str) -> list[float]:
        return [float(row[key]) for row in rows if row.get(key)]

    power = values("module_power_mw")
    ram = values("ram_used_mb")
    temperature = values("max_temp_c")
    return {
        "samples": len(rows),
        "module_power_mean_w": mean(power) / 1000.0 if power else None,
        "module_power_peak_w": max(power) / 1000.0 if power else None,
        "ram_peak_mb": max(ram) if ram else None,
        "temperature_peak_c": max(temperature) if temperature else None,
    }


def switch_mode(mode_id: int) -> None:
    command = ["nvpmodel", "-m", str(mode_id)]
    if os.geteuid() != 0:
        command = ["sudo", "-n", *command]
    result = subprocess.run(command, check=False, text=True, capture_output=True)
    if result.returncode:
        raise RuntimeError(
            f"nvpmodel switch failed ({' '.join(command)}): {result.stderr.strip()}"
        )
    time.sleep(5)


def validate_provenance(
    provenance_path: Path,
    profile_name: str,
    engines_dir: Path,
    platform: dict,
) -> None:
    payload = json.loads(provenance_path.read_text(encoding="utf-8"))
    built_platform = payload.get("platform", {})
    if (
        payload.get("engine_policy") != "built_on_target"
        or not built_platform.get("is_jetson")
        or built_platform.get("model") != platform.get("model")
    ):
        raise SystemExit(f"engine provenance does not match this Jetson: {provenance_path}")
    records = payload.get("engines", {}).get(profile_name, {})
    if not records:
        raise SystemExit(f"profile missing from engine provenance: {profile_name}")
    for name, record in records.items():
        path = engines_dir / name
        if not path.is_file():
            raise SystemExit(f"provenance engine missing: {path}")
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != record.get("sha256"):
            raise SystemExit(f"engine hash differs from provenance: {path}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", action="append", type=parse_mode, required=True)
    parser.add_argument(
        "--profile",
        action="append",
        required=True,
        help="NAME=engine-directory",
    )
    parser.add_argument("--dump-dir", type=Path, default=ROOT / "export/hybrid_io")
    parser.add_argument(
        "--binary",
        type=Path,
        default=ROOT / "build/jetson-release/runtime/occu_infer_e2e",
    )
    parser.add_argument(
        "--plugin",
        type=Path,
        default=ROOT
        / "build/jetson-release/plugins/voxel_pool_v3/libvoxel_pool_v3_plugin.so",
    )
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--skip-agreement",
        action="store_true",
        help=(
            "Skip dump logits check (compact dumps only). Do not use on "
            "hybrid_io: 2026-08-27 max_abs=inf was a real failure, not a "
            "threshold bug. Latency with this flag is not M9-valid."
        ),
    )
    args = parser.parse_args()

    profiles: list[tuple[str, Path]] = []
    for value in args.profile:
        name, separator, directory = value.partition("=")
        if not separator:
            parser.error("profile must be NAME=DIR")
        profiles.append((name, Path(directory)))

    platform = detect_platform()
    plan = {
        "schema_version": 1,
        "board_measured": False,
        "planned_only": True,
        "modes": [{"label": label, "nvpmodel_id": mode} for label, mode in args.mode],
        "profiles": [{"name": name, "engines_dir": str(path)} for name, path in profiles],
    }
    if args.dry_run:
        text = json.dumps(plan, indent=2) + "\n"
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")
        print(text, end="")
        return 0
    if not platform["is_jetson"]:
        raise SystemExit("REFUSE: latency/power matrix must run on Jetson")
    if not args.binary.is_file() or not args.plugin.is_file():
        raise SystemExit("missing jetson-release runtime binary or plugin")
    if not args.dump_dir.is_dir():
        raise SystemExit(f"missing dump directory: {args.dump_dir}")
    if not Path("/usr/bin/tegrastats").is_file() and not shutil.which("tegrastats"):
        raise SystemExit("tegrastats not found")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    run_dir = args.output.parent / f"matrix_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    run_dir.mkdir(parents=True, exist_ok=True)
    results = []

    for mode_label, mode_id in args.mode:
        switch_mode(mode_id)
        for profile_name, engines_dir in profiles:
            provenance = engines_dir.parent / "M9_ENGINE_PROVENANCE.json"
            if not provenance.is_file():
                raise SystemExit(f"missing target-build provenance: {provenance}")
            validate_provenance(provenance, profile_name, engines_dir, platform)
            prefix = run_dir / f"{mode_label}_{profile_name}"
            raw = prefix.with_suffix(".tegrastats.log")
            csv_path = prefix.with_suffix(".power.csv")
            runtime_json = prefix.with_suffix(".runtime.json")

            raw_stream = raw.open("w", encoding="utf-8")
            sampler = subprocess.Popen(
                ["tegrastats", "--interval", "1000"],
                stdout=raw_stream,
                stderr=subprocess.STDOUT,
                text=True,
            )
            try:
                command = [
                    str(args.binary),
                    "--dump-dir",
                    str(args.dump_dir),
                    "--engines-dir",
                    str(engines_dir),
                    "--plugin",
                    str(args.plugin),
                    "--start-frame",
                    "1",
                    "--frames",
                    "8",
                    "--iterations",
                    str(args.iterations),
                    "--input-iterations",
                    "10",
                    "--json",
                    str(runtime_json),
                ]
                if args.skip_agreement:
                    print(
                        "WARNING: --skip-agreement disables dump logits check; "
                        "L0 is not an M9-valid occupancy latency.",
                        file=sys.stderr,
                        flush=True,
                    )
                    command.extend(
                        [
                            "--prediction-only",
                            "--max-abs-tol",
                            "1e9",
                            "--agreement-tol",
                            "0",
                        ]
                    )
                subprocess.run(command, check=True, cwd=ROOT)
            finally:
                sampler.send_signal(signal.SIGINT)
                try:
                    sampler.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    sampler.kill()
                raw_stream.close()
            subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "scripts/m9_tegrastats_to_csv.py"),
                    str(raw),
                    str(csv_path),
                ],
                check=True,
            )
            results.append(
                {
                    "mode": mode_label,
                    "nvpmodel_id": mode_id,
                    "profile": profile_name,
                    "runtime": json.loads(runtime_json.read_text()),
                    "power": summarize_power(csv_path),
                    "artifacts": {
                        "runtime_json": str(runtime_json),
                        "power_csv": str(csv_path),
                        "tegrastats_raw": str(raw),
                    },
                }
            )

    payload = {
        "schema_version": 1,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "board_measured": True,
        "platform": platform,
        "results": results,
    }
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"M9_LATENCY_POWER_MATRIX_PASS output={args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
