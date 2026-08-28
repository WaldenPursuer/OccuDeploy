#!/usr/bin/env python3
"""Jetson platform detection and tegrastats parsing for M9 tooling."""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path
from typing import Any

JETSON_MODEL = Path("/proc/device-tree/model")
TEGRA_RELEASE = Path("/etc/nv_tegra_release")


def _read_text(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8", errors="replace").strip("\x00\n ")
    except OSError:
        return ""


def _run_text(command: list[str]) -> str:
    try:
        return subprocess.run(
            command,
            check=False,
            capture_output=True,
            text=True,
            timeout=5,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def detect_platform(
    model_path: Path = JETSON_MODEL,
    tegra_release_path: Path = TEGRA_RELEASE,
) -> dict[str, Any]:
    model = _read_text(model_path)
    tegra_release = _read_text(tegra_release_path)
    is_jetson = bool(tegra_release) or "jetson" in model.lower()
    nvpmodel = _run_text(["nvpmodel", "-q"]) if is_jetson else ""
    return {
        "platform": "jetson" if is_jetson else "desktop",
        "is_jetson": is_jetson,
        "model": model or "unknown",
        "tegra_release": tegra_release or None,
        "nvpmodel": nvpmodel or None,
        "machine": _run_text(["uname", "-m"]) or "unknown",
        "kernel": _run_text(["uname", "-r"]) or "unknown",
        "board_measured": is_jetson,
    }


_RAM_RE = re.compile(r"RAM\s+(?P<used>\d+)/(?P<total>\d+)MB")
_TEMP_RE = re.compile(r"(?P<name>[A-Za-z0-9_]+)@(?P<value>-?\d+(?:\.\d+)?)C")
_POWER_RE = re.compile(
    r"(?P<rail>VDD_[A-Za-z0-9_]+)\s+(?P<current>\d+)mW/(?P<average>\d+)mW"
)


def parse_tegrastats_line(line: str) -> dict[str, Any]:
    """Parse stable RAM/temperature/power fields from one tegrastats line."""
    result: dict[str, Any] = {
        "raw": line.rstrip(),
        "ram": None,
        "temperatures_c": {},
        "power_mw": {},
    }
    ram = _RAM_RE.search(line)
    if ram:
        result["ram"] = {
            "used_mb": int(ram.group("used")),
            "total_mb": int(ram.group("total")),
        }
    result["temperatures_c"] = {
        match.group("name"): float(match.group("value"))
        for match in _TEMP_RE.finditer(line)
    }
    result["power_mw"] = {
        match.group("rail"): {
            "current": int(match.group("current")),
            "average": int(match.group("average")),
        }
        for match in _POWER_RE.finditer(line)
    }
    return result


def json_dump(payload: dict[str, Any]) -> str:
    return json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True)
