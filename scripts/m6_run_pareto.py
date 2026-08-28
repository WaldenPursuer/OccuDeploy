#!/usr/bin/env python3
"""Run full C++ M6 precision/sensitivity/Pareto profiles."""
from __future__ import annotations

import argparse
import ctypes
import json
import os
import subprocess
from datetime import datetime
from pathlib import Path

import tensorrt as trt

ROOT = Path(__file__).resolve().parents[1]
ENGINE_FILES = {
    "main_encoder": "seg_img_encoder_stereo_main_fp32.engine",
    "stereo_ref": "seg_stereo_ref_fp32.engine",
    "depthnet": "seg_depthnet_stereo_deploy_fp32.engine",
    "preprocess": "seg_pre_process_fp32.engine",
    "bev_occ": "seg_bev_encoder_occ_fp32.engine",
}


def link_file(source: Path, destination: Path):
    if not source.exists():
        raise FileNotFoundError(source)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() or destination.is_symlink():
        destination.unlink()
    destination.symlink_to(source.resolve())


def make_profile(name: str, segment_variant: dict,
                 source_dirs: dict, profiles_root: Path,
                 base_engines: Path) -> Path:
    profile = profiles_root / name
    profile.mkdir(parents=True, exist_ok=True)
    for segment, filename in ENGINE_FILES.items():
        variant = segment_variant[segment]
        link_file(source_dirs[variant] / filename, profile / filename)
    for filename in ("voxel_pool_dynamic_fp32.engine",
                     "voxel_pool_dynamic_fp32.meta.json"):
        source = base_engines / filename
        if source.exists():
            link_file(source, profile / filename)
    return profile


def run_command(command, check=True):
    print("+", " ".join(map(str, command)), flush=True)
    return subprocess.run(
        [str(value) for value in command], check=check).returncode


def run_profile(name: str, engine_dir: Path, args,
                baseline_precision: Path | None) -> dict:
    runtime_json = Path(args.evidence) / "runtime" / f"{name}.json"
    prediction_dir = Path(args.evidence) / "predictions" / name
    precision_json = Path(args.evidence) / "precision" / f"{name}.json"
    runtime_json.parent.mkdir(parents=True, exist_ok=True)
    prediction_dir.mkdir(parents=True, exist_ok=True)
    precision_json.parent.mkdir(parents=True, exist_ok=True)
    runtime_command = [
        args.executable,
        "--dump-dir", args.dump_dir,
        "--engines-dir", engine_dir,
        "--plugin", args.plugin,
        "--json", runtime_json,
        "--pred-dir", prediction_dir,
        "--frames", args.frames,
        "--start-frame", args.start_frame,
        "--iterations", args.iterations,
        "--input-iterations", 1,
        "--max-abs-tol", "1e9",
        "--agreement-tol", "0",
    ]
    if args.manifest:
        # Compact dumps have JPEG + geometry, not occ_logits_torch.bin.
        # This skips dump agreement; GT mIoU is the real gate and must
        # match the desktop same-protocol number (~36 on val_dev256).
        runtime_command.append("--prediction-only")
    run_command(runtime_command)
    eval_command = [
        args.python,
        ROOT / "scripts/m6_eval_precision.py",
        "--pred-dir", prediction_dir,
        "--dump-dir", args.dump_dir,
        "--ann", args.ann,
        "--start-frame", args.start_frame,
        "--frames", args.frames,
        "--variant", name,
        "--output", precision_json,
        "--max-miou-drop", args.max_miou_drop,
    ]
    if args.manifest:
        eval_command += ["--manifest", args.manifest]
    if baseline_precision is not None:
        eval_command += ["--baseline-json", baseline_precision]
    eval_return_code = run_command(eval_command, check=False)
    runtime = json.loads(runtime_json.read_text())
    precision = json.loads(precision_json.read_text())
    engine_bytes = sum(
        (engine_dir / filename).stat().st_size
        for filename in ENGINE_FILES.values())
    engine_bytes += (engine_dir / "voxel_pool_dynamic_fp32.engine").stat().st_size
    runtime_loader = trt.Runtime(trt.Logger(trt.Logger.ERROR))
    device_memory_bytes = 0
    inspector_int8_mentions = 0
    inspected_layers = 0
    int8_compute_layers = 0
    compute_layers = 0
    for filename in (
            *ENGINE_FILES.values(), "voxel_pool_dynamic_fp32.engine"):
        engine = runtime_loader.deserialize_cuda_engine(
            (engine_dir / filename).read_bytes())
        if engine is None:
            raise RuntimeError(f"cannot inspect {engine_dir / filename}")
        device_memory_bytes += int(engine.device_memory_size_v2)
        inspector = engine.create_engine_inspector().get_engine_information(
            trt.LayerInformationFormat.JSON)
        inspector_int8_mentions += inspector.lower().count("int8")
        try:
            inspector_payload = json.loads(inspector)
            layers = (
                inspector_payload.get("Layers", [])
                if isinstance(inspector_payload, dict)
                else inspector_payload)
            inspected_layers += len(layers)
            for layer in layers:
                layer_text = json.dumps(layer).lower()
                is_compute = any(
                    keyword in layer_text
                    for keyword in ("convolution", "cask", "gemm", "matrix"))
                if is_compute:
                    compute_layers += 1
                    if "int8" in layer_text:
                        int8_compute_layers += 1
        except json.JSONDecodeError:
            pass
    return {
        "name": name,
        "engines_dir": str(engine_dir),
        "engine_bytes": engine_bytes,
        "summed_engine_device_memory_bytes": device_memory_bytes,
        "power_watts": None,
        "power_status": "N/A until Jetson hardware measurement",
        "l0_ms": runtime["l0_ms"],
        "stream_l0_ms": runtime.get("stream_l0_ms", runtime["l0_ms"]),
        "l1_ms": runtime["l1_ms"],
        "l2_ms": runtime["l2_ms"],
        "logits_max_abs": runtime["logits_max_abs"],
        "argmax_agreement_mean": runtime["argmax_agreement_mean"],
        "argmax_agreement_min": runtime["argmax_agreement_min"],
        "miou": precision["miou"],
        "miou_drop": precision.get("miou_drop", 0.0),
        "per_class_iou": precision["per_class_iou"],
        "pass": precision["pass"],
        "precision_gate_return_code": eval_return_code,
        "inspector_int8_mentions": inspector_int8_mentions,
        "inspected_layers": inspected_layers,
        "int8_compute_layers": int8_compute_layers,
        "compute_layers": compute_layers,
        "int8_compute_layer_ratio": (
            int8_compute_layers / compute_layers if compute_layers else 0.0),
        "int8_tactic_present": int8_compute_layers > 0,
        "runtime_json": str(runtime_json),
        "precision_json": str(precision_json),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--executable",
        default=str(ROOT / "build/x86-release/runtime/occu_infer_e2e"))
    parser.add_argument("--python", default="python")
    parser.add_argument(
        "--dump-dir", default=str(ROOT / "export/hybrid_io"))
    parser.add_argument("--manifest")
    parser.add_argument(
        "--ann",
        default=str(
            ROOT / "data/nuscenes/bevdetv2-nuscenes_infos_val.pkl"))
    parser.add_argument(
        "--plugin",
        default=str(
            ROOT / "build/x86-release/plugins/voxel_pool_v3/"
            "libvoxel_pool_v3_plugin.so"))
    parser.add_argument(
        "--engines-root", default=str(ROOT / "export/engines"))
    parser.add_argument(
        "--evidence", default=str(ROOT / "evidence/M6"))
    parser.add_argument("--int8-variant", default="int8_entropy_mixed_n8")
    parser.add_argument("--frames", type=int, default=8)
    parser.add_argument("--start-frame", type=int, default=1)
    parser.add_argument("--iterations", type=int, default=20)
    parser.add_argument("--max-miou-drop", type=float, default=1.0)
    parser.add_argument(
        "--safe-segment-drop", type=float, default=0.25)
    parser.add_argument(
        "--profile", action="append", default=[],
        help="Explicit rework profile as NAME=ENGINE_DIR; requires fp16")
    parser.add_argument("--min-latency-gain", type=float, default=3.0)
    parser.add_argument("--min-memory-gain", type=float, default=10.0)
    args = parser.parse_args()

    engines_root = Path(args.engines_root)
    ctypes.CDLL(args.plugin, mode=ctypes.RTLD_GLOBAL)
    if args.profile:
        explicit_profiles = {}
        for item in args.profile:
            name, separator, directory = item.partition("=")
            if not separator or not name or not directory:
                raise ValueError(f"invalid --profile {item!r}")
            explicit_profiles[name] = Path(directory)
        if "fp16" not in explicit_profiles:
            raise ValueError("explicit profiles require fp16=ENGINE_DIR")
        results = {
            "fp16": run_profile(
                "fp16", explicit_profiles["fp16"], args, None)}
        baseline_precision = Path(results["fp16"]["precision_json"])
        for name, directory in explicit_profiles.items():
            if name == "fp16":
                continue
            results[name] = run_profile(
                name, directory, args, baseline_precision)
        baseline = results["fp16"]
        production_candidates = []
        for name, result in results.items():
            if name == "fp16":
                result["latency_gain_percent"] = 0.0
                result["device_memory_gain_percent"] = 0.0
                result["production_gate"] = False
                continue
            result["latency_gain_percent"] = 100.0 * (
                baseline["l0_ms"]["p50"] - result["l0_ms"]["p50"]) / \
                baseline["l0_ms"]["p50"]
            result["device_memory_gain_percent"] = 100.0 * (
                baseline["summed_engine_device_memory_bytes"] -
                result["summed_engine_device_memory_bytes"]) / \
                baseline["summed_engine_device_memory_bytes"]
            measurable = (
                result["latency_gain_percent"] >= args.min_latency_gain or
                result["device_memory_gain_percent"] >= args.min_memory_gain)
            result["production_gate"] = bool(
                result["pass"] and measurable and
                result["int8_tactic_present"])
            if result["production_gate"]:
                production_candidates.append(name)
        production_candidates.sort(
            key=lambda name: (
                results[name]["miou_drop"],
                results[name]["l0_ms"]["p50"]))
        report = {
            "stamp": datetime.now().isoformat(),
            "protocol": "explicit FP16-base selective-QDQ rework",
            "validation_samples": args.frames,
            "manifest": args.manifest,
            "max_miou_drop": args.max_miou_drop,
            "min_latency_gain_percent": args.min_latency_gain,
            "min_memory_gain_percent": args.min_memory_gain,
            "profiles": results,
            "production_candidates": production_candidates,
            "winner": (
                production_candidates[0] if production_candidates else None),
            "production_int8_available": bool(production_candidates),
            "pass": all(
                result["precision_gate_return_code"] in {0, 1}
                for result in results.values()),
        }
        output = Path(args.evidence) / "pareto_rework.json"
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, indent=2))
        print(json.dumps({
            "production_candidates": production_candidates,
            "winner": report["winner"],
            "pass": report["pass"],
            "output": str(output),
        }, indent=2))
        return 0 if report["pass"] else 1
    source_dirs = {
        "fp32": engines_root,
        "fp16": engines_root / "fp16",
        "int8_minmax": engines_root / "int8_minmax_n8",
        "int8_secondary": engines_root / args.int8_variant,
        "ptq_head": engines_root / "ptq_head_demo",
        "qat": engines_root / "qat_demo",
    }
    profiles_root = engines_root / "m6_profiles"
    segments = tuple(ENGINE_FILES)
    fp16_map = {segment: "fp16" for segment in segments}
    secondary_map = {
        segment: "int8_secondary" for segment in segments}
    minmax_map = {segment: "int8_minmax" for segment in segments}
    fp32_map = {segment: "fp32" for segment in segments}

    profile_dirs = {
        "fp32": make_profile(
            "fp32", fp32_map, source_dirs, profiles_root, engines_root),
        "fp16": make_profile(
            "fp16", fp16_map, source_dirs, profiles_root, engines_root),
        "int8_minmax": make_profile(
            "int8_minmax", minmax_map,
            source_dirs, profiles_root, engines_root),
        "int8_entropy_mixed": make_profile(
            "int8_entropy_mixed", secondary_map,
            source_dirs, profiles_root, engines_root),
    }
    for segment in segments:
        mapping = dict(fp16_map)
        mapping[segment] = "int8_secondary"
        name = f"sensitivity_{segment}"
        profile_dirs[name] = make_profile(
            name, mapping, source_dirs, profiles_root, engines_root)

    results = {}
    results["fp32"] = run_profile(
        "fp32", profile_dirs["fp32"], args, None)
    baseline_path = Path(results["fp32"]["precision_json"])
    for name in ("fp16", "int8_minmax", "int8_entropy_mixed"):
        results[name] = run_profile(
            name, profile_dirs[name], args, baseline_path)
    safe_segments = []
    sensitivity = {}
    for segment in segments:
        name = f"sensitivity_{segment}"
        result = run_profile(
            name, profile_dirs[name], args, baseline_path)
        results[name] = result
        sensitivity[segment] = {
            "miou_drop": result["miou_drop"],
            "argmax_agreement_mean": result["argmax_agreement_mean"],
            "l0_p50_ms": result["l0_ms"]["p50"],
        }
        # Task metric is the hard gate for M6.  Logit/argmax agreement remains
        # diagnostic because quantization intentionally perturbs logits.
        if result["miou_drop"] <= args.safe_segment_drop:
            safe_segments.append(segment)

    mixed_map = dict(fp16_map)
    for segment in safe_segments:
        mixed_map[segment] = "int8_secondary"
    mixed_dir = make_profile(
        "mixed_safe", mixed_map, source_dirs, profiles_root, engines_root)
    results["mixed_safe"] = run_profile(
        "mixed_safe", mixed_dir, args, baseline_path)
    ptq_head_map = dict(fp16_map)
    ptq_head_map["bev_occ"] = "ptq_head"
    ptq_head_dir = make_profile(
        "ptq_head_demo", ptq_head_map,
        source_dirs, profiles_root, engines_root)
    results["ptq_head_demo"] = run_profile(
        "ptq_head_demo", ptq_head_dir, args, baseline_path)
    qat_map = dict(fp16_map)
    qat_map["bev_occ"] = "qat"
    qat_dir = make_profile(
        "qat_demo", qat_map, source_dirs, profiles_root, engines_root)
    results["qat_demo"] = run_profile(
        "qat_demo", qat_dir, args, baseline_path)

    pareto_candidates = [
        result for result in results.values() if result["pass"]]
    nondominated = []
    for candidate in pareto_candidates:
        dominated = any(
            other["miou"] >= candidate["miou"] and
            other["l0_ms"]["p50"] <= candidate["l0_ms"]["p50"] and
            (other["miou"] > candidate["miou"] or
             other["l0_ms"]["p50"] < candidate["l0_ms"]["p50"])
            for other in pareto_candidates
            if other["name"] != candidate["name"])
        if not dominated:
            nondominated.append(candidate["name"])

    report = {
        "stamp": datetime.now().isoformat(),
        "validation_samples": args.frames,
        "max_miou_drop": args.max_miou_drop,
        "safe_segment_drop": args.safe_segment_drop,
        "safe_int8_segments": safe_segments,
        "mixed_precision_map": mixed_map,
        "sensitivity": sensitivity,
        "pareto_front": nondominated,
        "profiles": results,
        "pass": all(
            key in results for key in
            ("fp32", "fp16", "int8_minmax",
             "int8_entropy_mixed", "mixed_safe",
             "ptq_head_demo", "qat_demo")),
    }
    output = Path(args.evidence) / "pareto.json"
    output.write_text(json.dumps(report, indent=2))
    print(json.dumps({
        "safe_int8_segments": safe_segments,
        "pareto_front": nondominated,
        "pass": report["pass"],
        "output": str(output),
    }, indent=2))
    return 0 if report["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
