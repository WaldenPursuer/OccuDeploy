#!/usr/bin/env python3
"""Evaluate M6 C++ predictions against Occ3D labels."""
from __future__ import annotations

import argparse
import json
import pickle
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CLASS_NAMES = [
    "others", "barrier", "bicycle", "bus", "car",
    "construction_vehicle", "motorcycle", "pedestrian", "traffic_cone",
    "trailer", "truck", "driveable_surface", "other_flat", "sidewalk",
    "terrain", "manmade", "vegetation", "free",
]


def resolve_path(value: str, ann_path: Path) -> Path:
    path = Path(value)
    if path.is_absolute():
        return path
    candidates = [
        ROOT / path,
        ann_path.parent / path,
        ROOT / "third_party/BEVDet" / path,
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate.resolve()
    return candidates[0].resolve()


def load_infos(path: Path):
    with path.open("rb") as stream:
        value = pickle.load(stream)
    return value["infos"] if isinstance(value, dict) else value


def confusion(prediction: np.ndarray, target: np.ndarray,
              mask: np.ndarray) -> np.ndarray:
    pred = prediction[mask].astype(np.int64)
    gt = target[mask].astype(np.int64)
    valid = (gt >= 0) & (gt < len(CLASS_NAMES))
    return np.bincount(
        len(CLASS_NAMES) * gt[valid] + pred[valid],
        minlength=len(CLASS_NAMES) ** 2,
    ).reshape(len(CLASS_NAMES), len(CLASS_NAMES))


def metrics(histogram: np.ndarray) -> dict:
    denominator = (
        histogram.sum(1) + histogram.sum(0) - np.diag(histogram))
    iou = np.divide(
        np.diag(histogram),
        denominator,
        out=np.full(len(CLASS_NAMES), np.nan, dtype=np.float64),
        where=denominator != 0)
    return {
        "miou": float(np.nanmean(iou[:-1]) * 100.0),
        "per_class_iou": {
            name: (None if np.isnan(value) else float(value * 100.0))
            for name, value in zip(CLASS_NAMES, iou)
        },
        "histogram": histogram.astype(int).tolist(),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--pred-dir", required=True)
    parser.add_argument(
        "--dump-dir", default=str(ROOT / "export/hybrid_io"))
    parser.add_argument(
        "--manifest",
        help="Compact input manifest; predictions are addressed by token")
    parser.add_argument(
        "--ann",
        default=str(
            ROOT / "data/nuscenes/bevdetv2-nuscenes_infos_val.pkl"))
    parser.add_argument("--start-frame", type=int, default=1)
    parser.add_argument("--frames", type=int, default=8)
    parser.add_argument("--variant", required=True)
    parser.add_argument("--baseline-json")
    parser.add_argument("--max-miou-drop", type=float, default=1.0)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    prediction_dir = Path(args.pred_dir)
    dump_dir = Path(args.dump_dir)
    ann_path = Path(args.ann)
    infos = load_infos(ann_path)
    by_token = {info["token"]: info for info in infos}
    if args.manifest:
        compact = json.loads(Path(args.manifest).read_text())
        selected = compact["records"][
            args.start_frame:args.start_frame + args.frames]
        frames = [{
            "frame": f"frame_{record['selection_rank']:06d}",
            "token": record["token"],
            "prediction_name": record.get(
                "prediction_name", f"{record['token']}.bin"),
        } for record in selected]
    else:
        paths = sorted(
            path for path in dump_dir.glob("frame_*") if path.is_dir())
        paths = paths[args.start_frame:args.start_frame + args.frames]
        frames = []
        for path in paths:
            meta = json.loads((path / "frame_meta.json").read_text())
            frames.append({
                "frame": path.name,
                "token": meta["token"],
                "prediction_name": f"{path.name}.bin",
            })
    histogram = np.zeros(
        (len(CLASS_NAMES), len(CLASS_NAMES)), dtype=np.int64)
    records = []
    for frame in frames:
        token = frame["token"]
        if token not in by_token:
            raise KeyError(f"token not found in validation infos: {token}")
        prediction_path = prediction_dir / frame["prediction_name"]
        prediction = np.fromfile(prediction_path, dtype=np.uint8)
        if prediction.size != 200 * 200 * 16:
            raise RuntimeError(
                f"invalid prediction size {prediction.size}: "
                f"{prediction_path}")
        prediction = prediction.reshape(200, 200, 16)
        info = by_token[token]
        label_path = resolve_path(info["occ_path"], ann_path) / "labels.npz"
        labels = np.load(label_path)
        semantics = labels["semantics"]
        camera_mask = labels["mask_camera"].astype(bool)
        frame_histogram = confusion(
            prediction, semantics, camera_mask)
        histogram += frame_histogram
        records.append({
            "frame": frame["frame"],
            "token": token,
            "label": str(label_path),
            "camera_mask_voxels": int(camera_mask.sum()),
            "miou": metrics(frame_histogram)["miou"],
        })

    result = {
        "stamp": datetime.now().isoformat(),
        "variant": args.variant,
        "sample_count": len(records),
        "protocol": "Occ3D camera mask; mIoU excludes free class",
        **metrics(histogram),
        "records": records,
    }
    if args.baseline_json:
        baseline = json.loads(Path(args.baseline_json).read_text())
        result["baseline_variant"] = baseline["variant"]
        result["baseline_miou"] = baseline["miou"]
        result["miou_drop"] = baseline["miou"] - result["miou"]
        result["max_miou_drop"] = args.max_miou_drop
        result["pass"] = result["miou_drop"] <= args.max_miou_drop
    else:
        result["pass"] = True

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2))
    print(json.dumps({
        "variant": result["variant"],
        "samples": result["sample_count"],
        "miou": result["miou"],
        "miou_drop": result.get("miou_drop"),
        "pass": result["pass"],
        "output": str(output),
    }, indent=2))
    return 0 if result["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
