#!/usr/bin/env python3
"""Print an M9 platform manifest as JSON."""

from __future__ import annotations

import argparse
from pathlib import Path

from m9_platform import detect_platform, json_dump


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    payload = detect_platform()
    text = json_dump(payload) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")
    print(text, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
