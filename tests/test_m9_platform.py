from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from m9_platform import detect_platform  # noqa: E402
from m9_latency_power_matrix import validate_provenance  # noqa: E402


class M9PlatformTest(unittest.TestCase):
    def test_desktop_detection_with_missing_tegra_files(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            platform = detect_platform(root / "model", root / "release")
        self.assertFalse(platform["is_jetson"])
        self.assertEqual(platform["platform"], "desktop")
        self.assertFalse(platform["board_measured"])

    def test_jetson_detection_from_fixture(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "model").write_bytes(b"NVIDIA Jetson Orin NX\x00")
            (root / "release").write_text("# R36 (release), REVISION: 4.3")
            platform = detect_platform(root / "model", root / "release")
        self.assertTrue(platform["is_jetson"])
        self.assertEqual(platform["model"], "NVIDIA Jetson Orin NX")
        self.assertTrue(platform["board_measured"])

    def test_kpi_configuration_is_planned_not_measured(self) -> None:
        config = json.loads(
            (ROOT / "configs/jetson_orin_nx_16gb_super.json").read_text()
        )
        self.assertEqual(config["target"]["module_memory_gib"], 16)
        self.assertEqual(config["target"]["cuda_architecture"], 87)
        self.assertFalse(config["planned_kpi"]["measured"])
        primary = config["planned_kpi"]["primary"]
        self.assertEqual(primary["l0_p50_max_ms"], 300.0)
        self.assertEqual(primary["peak_unified_memory_max_gib"], 12.0)

    def test_rebuild_dry_run_has_target_build_steps(self) -> None:
        result = subprocess.run(
            ["bash", "scripts/m9_rebuild_engines.sh", "--dry-run"],
            cwd=ROOT,
            check=True,
            capture_output=True,
            text=True,
        )
        self.assertIn("build_dynamic_voxel_pool.py", result.stdout)
        self.assertIn("build/jetson-release", result.stdout)
        self.assertIn("m6_build_quant_engines.py", result.stdout)
        self.assertIn("main_ref_depthnet", result.stdout)
        self.assertNotIn("cp ", result.stdout)

    def test_desktop_rebuild_is_refused(self) -> None:
        if detect_platform()["is_jetson"]:
            self.skipTest("desktop-only refusal test")
        result = subprocess.run(
            ["bash", "scripts/m9_rebuild_engines.sh"],
            cwd=ROOT,
            check=False,
            capture_output=True,
            text=True,
        )
        self.assertEqual(result.returncode, 3)
        self.assertIn("must be built on a Jetson", result.stderr)

    def test_cross_device_engine_provenance_is_refused(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            provenance = root / "M9_ENGINE_PROVENANCE.json"
            provenance.write_text(
                json.dumps(
                    {
                        "engine_policy": "built_on_target",
                        "platform": {
                            "is_jetson": True,
                            "model": "NVIDIA Jetson AGX Orin",
                        },
                        "engines": {"main_ref_depthnet": {"x.engine": {}}},
                    }
                )
            )
            with self.assertRaises(SystemExit):
                validate_provenance(
                    provenance,
                    "main_ref_depthnet",
                    root,
                    {"is_jetson": True, "model": "NVIDIA Jetson Orin NX"},
                )


if __name__ == "__main__":
    unittest.main()
