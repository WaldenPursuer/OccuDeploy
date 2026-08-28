from __future__ import annotations

import csv
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from m9_platform import parse_tegrastats_line  # noqa: E402

SAMPLE = (
    "08-06-2026 16:30:00 RAM 2201/15692MB (lfb 2118x4MB) "
    "CPU [12%@1190,off,10%@1190,off,8%@1190,off,5%@1190,off] "
    "GR3D_FREQ 72% cpu@45.5C soc2@44C gpu@48.0C "
    "VDD_IN 14234mW/13000mW VDD_CPU_GPU_CV 9000mW/8000mW"
)


class TegrastatsParserTest(unittest.TestCase):
    def test_parse_ram_temperature_and_power(self) -> None:
        parsed = parse_tegrastats_line(SAMPLE)
        self.assertEqual(parsed["ram"], {"used_mb": 2201, "total_mb": 15692})
        self.assertEqual(parsed["temperatures_c"]["gpu"], 48.0)
        self.assertEqual(parsed["power_mw"]["VDD_IN"]["current"], 14234)
        self.assertEqual(
            parsed["power_mw"]["VDD_CPU_GPU_CV"]["average"], 8000
        )

    def test_missing_fields_remain_explicit(self) -> None:
        parsed = parse_tegrastats_line("CPU [off,off] GR3D_FREQ 0%")
        self.assertIsNone(parsed["ram"])
        self.assertEqual(parsed["temperatures_c"], {})
        self.assertEqual(parsed["power_mw"], {})

    def test_csv_conversion_schema(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "tegrastats.log"
            output = root / "samples.csv"
            source.write_text(SAMPLE + "\n", encoding="utf-8")
            subprocess.run(
                [
                    sys.executable,
                    "scripts/m9_tegrastats_to_csv.py",
                    str(source),
                    str(output),
                ],
                cwd=ROOT,
                check=True,
            )
            with output.open(encoding="utf-8") as stream:
                rows = list(csv.DictReader(stream))
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["ram_used_mb"], "2201")
        self.assertEqual(rows[0]["module_power_mw"], "14234")
        self.assertEqual(rows[0]["max_temp_c"], "48.0")


if __name__ == "__main__":
    unittest.main()
