#!/usr/bin/env python3
"""Export compact raw-image + calibration inputs for streaming C++ evaluation."""

import argparse
import json
import os
import random
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from mmcv import Config

ROOT = Path(__file__).resolve().parents[1]
BEVDET_ROOT = ROOT / "third_party/BEVDet"


def dump_f32(path: Path, tensor):
    path.parent.mkdir(parents=True, exist_ok=True)
    array = np.ascontiguousarray(
        tensor.detach().float().cpu().numpy(), dtype="<f4")
    path.write_bytes(array.tobytes())


def select_scene_stratified(infos, count, seed):
    groups = defaultdict(list)
    for index, info in enumerate(infos):
        groups[info.get("scene_token") or info["token"]].append(index)
    rng = random.Random(seed)
    scenes = sorted(groups)
    rng.shuffle(scenes)
    for indices in groups.values():
        rng.shuffle(indices)
    selected = []
    round_index = 0
    while len(selected) < count:
        added = False
        for scene in scenes:
            if round_index < len(groups[scene]):
                selected.append(groups[scene][round_index])
                added = True
                if len(selected) == count:
                    break
        if not added:
            break
        round_index += 1
    return selected


class IndexedSubset:
    def __init__(self, dataset, indices):
        self.dataset = dataset
        self.indices = list(indices)
        if hasattr(dataset, "flag"):
            self.flag = np.asarray(dataset.flag)[self.indices]

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        return self.dataset[self.indices[index]]

    def __getattr__(self, name):
        return getattr(self.dataset, name)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        default=(
            "configs/bevdet_occ/"
            "bevdet-occ-r50-4d-stereo-24e_384704_camonly.py"))
    parser.add_argument(
        "--ann", default="data/nuscenes/bevdetv2-nuscenes_infos_val.pkl")
    parser.add_argument("--num", type=int, default=256,
                        help="0 exports all samples")
    parser.add_argument(
        "--sampling", choices=["scene-stratified", "sequential"],
        default="scene-stratified")
    parser.add_argument("--seed", type=int, default=20260805)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument(
        "--out", default=str(ROOT / "export/m6_compact/val_dev256"))
    args = parser.parse_args()

    sys.path.insert(0, str(BEVDET_ROOT))
    os.chdir(BEVDET_ROOT)
    from mmdet3d.datasets import build_dataloader, build_dataset
    from mmdet3d.models import build_model

    cfg = Config.fromfile(args.config)
    cfg.model.pretrained = None
    cfg.data.test.ann_file = args.ann
    cfg.data.test.test_mode = True
    dataset = build_dataset(cfg.data.test)
    count = len(dataset) if args.num == 0 else min(args.num, len(dataset))
    indices = (
        select_scene_stratified(dataset.data_infos, count, args.seed)
        if args.sampling == "scene-stratified"
        else list(range(count)))
    loader = build_dataloader(
        IndexedSubset(dataset, indices), samples_per_gpu=1,
        workers_per_gpu=args.workers, dist=False, shuffle=False)
    model = build_model(cfg.model, test_cfg=cfg.get("test_cfg")).cuda().eval()
    transformer = model.img_view_transformer
    output = Path(args.out)
    output.mkdir(parents=True, exist_ok=True)
    shared = output / "shared"
    dump_f32(shared / "frustum.bin", transformer.frustum)
    dump_f32(shared / "cv_frustum.bin", transformer.cv_frustum)
    camera_order = list(cfg.data_config["cams"])
    records = []
    with torch.no_grad():
        for rank, data in enumerate(loader):
            dataset_index = indices[rank]
            tensors = [
                tensor.cuda(non_blocking=True)
                for tensor in data["img_inputs"][0]]
            prepared = model.prepare_inputs(tensors, stereo=True)
            _, sensor2keyegos, ego2globals, intrins, post_rots, \
                post_trans, bda, curr2adjsensor = prepared
            frame = output / f"frame_{rank:06d}"
            inputs = frame / "inputs"
            for frame_id in range(model.num_frame):
                dump_f32(
                    inputs / f"sensor2keyego_frame_{frame_id}.bin",
                    sensor2keyegos[frame_id])
                dump_f32(
                    inputs / f"intrinsics_frame_{frame_id}.bin",
                    intrins[frame_id])
                dump_f32(
                    inputs / f"post_rots_frame_{frame_id}.bin",
                    post_rots[frame_id])
                dump_f32(
                    inputs / f"post_trans_frame_{frame_id}.bin",
                    post_trans[frame_id])
                mlp = transformer.get_mlp_input(
                    sensor2keyegos[0], ego2globals[0], intrins[frame_id],
                    post_rots[frame_id], post_trans[frame_id], bda)
                dump_f32(
                    inputs / f"mlp_input_frame_{frame_id}.bin", mlp)
                if frame_id < model.num_frame - 1:
                    dump_f32(
                        inputs /
                        f"curr2adjsensor_frame_{frame_id}.bin",
                        curr2adjsensor[frame_id])
            dump_f32(inputs / "bda.bin", bda)
            info = dataset.data_infos[dataset_index]
            data_info = dataset.get_data_info(dataset_index)
            jpeg_records = [data_info["curr"]]
            jpeg_records.extend(data_info.get("adjacent", []))
            jpeg_paths = []
            for record in jpeg_records[:model.num_frame]:
                for camera_name in camera_order:
                    path = Path(record["cams"][camera_name]["data_path"])
                    if not path.is_absolute():
                        path = (BEVDET_ROOT / path).resolve()
                    jpeg_paths.append(str(path))
            if len(jpeg_paths) != model.num_frame * len(camera_order):
                raise RuntimeError(
                    f"sample {dataset_index} has {len(jpeg_paths)} images")
            inputs.mkdir(parents=True, exist_ok=True)
            (inputs / "jpeg_paths.txt").write_text(
                "\n".join(jpeg_paths) + "\n")
            token = info["token"]
            (frame / "token.txt").write_text(token + "\n")
            meta = {
                "frame": rank,
                "dataset_index": dataset_index,
                "selection_rank": rank,
                "token": token,
                "scene_token": info.get("scene_token"),
                "occ_path": info["occ_path"],
                "prediction_name": f"{token}.bin",
            }
            (frame / "frame_meta.json").write_text(
                json.dumps(meta, indent=2))
            records.append(meta)
            print(
                f"[{rank + 1}/{len(indices)}] index={dataset_index} "
                f"token={token}")
    manifest = {
        "stamp": datetime.now().isoformat(),
        "split": "val",
        "ann": str(Path(args.ann).resolve()),
        "sampling": args.sampling,
        "seed": args.seed,
        "sample_count": len(records),
        "shared": str(shared),
        "records": records,
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps({
        "out": str(output),
        "sample_count": len(records),
        "compact_bytes": sum(
            path.stat().st_size for path in output.rglob("*")
            if path.is_file()),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
