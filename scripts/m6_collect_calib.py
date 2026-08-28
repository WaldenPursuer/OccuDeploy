#!/usr/bin/env python3
"""Collect real segment inputs for M6 PTQ/QAT.

Run in the legacy ``bevdet`` environment from ``third_party/BEVDet``.  The
collector deliberately uses the inference pipeline for both train and val
infos so calibration and validation share the exact deployment transforms.
Only segment boundaries are dumped; raw images, ranks and other M5 diagnostic
artifacts are omitted.
"""
from __future__ import annotations

import argparse
import hashlib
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
from mmcv.parallel import MMDataParallel
from mmcv.runner import load_checkpoint

ROOT = Path(__file__).resolve().parents[1]
BEVDET_ROOT = Path(
    os.environ.get("BEVDET_ROOT", ROOT / "third_party" / "BEVDet"))
sys.path.insert(0, str(ROOT / "scripts"))

from m5_hybrid_occ_pipeline import pool_torch  # noqa: E402

_STORAGE_DTYPE = "f32"


def dump_f32(path: Path, tensor: torch.Tensor) -> dict:
    path.parent.mkdir(parents=True, exist_ok=True)
    array = np.ascontiguousarray(tensor.detach().float().cpu().numpy())
    dtype = "<f2" if _STORAGE_DTYPE == "f16" else "<f4"
    path.write_bytes(array.astype(dtype).tobytes())
    shape = list(array.shape)
    path.with_suffix(".shape.txt").write_text(",".join(map(str, shape)))
    path.with_suffix(".dtype.txt").write_text(_STORAGE_DTYPE)
    return {
        "path": str(path),
        "shape": shape,
        "storage_dtype": _STORAGE_DTYPE,
        "bytes": path.stat().st_size,
    }


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def scene_stratified_indices(infos, count: int, seed: int):
    """Return a deterministic nested order spread across scenes."""
    by_scene = defaultdict(list)
    for index, info in enumerate(infos):
        scene = info.get("scene_token") or info["token"]
        by_scene[scene].append(index)
    rng = random.Random(seed)
    scenes = sorted(by_scene)
    rng.shuffle(scenes)
    for indices in by_scene.values():
        rng.shuffle(indices)
    selected = []
    round_index = 0
    while len(selected) < count:
        added = False
        for scene in scenes:
            indices = by_scene[scene]
            if round_index < len(indices):
                selected.append(indices[round_index])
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


def resolve_occ_path(value: str) -> Path:
    path = Path(value)
    if path.is_absolute():
        return path
    candidates = [BEVDET_ROOT / path, ROOT / path]
    for candidate in candidates:
        if candidate.exists():
            return candidate.resolve()
    return candidates[0].resolve()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        default="configs/bevdet_occ/"
        "bevdet-occ-r50-4d-stereo-24e_384704_camonly.py")
    parser.add_argument(
        "--ckpt",
        default=str(
            ROOT / "data/checkpoints/bevdet_occ/"
            "bevdet-occ-r50-4d-stereo_384704-24e.pth"))
    parser.add_argument(
        "--ann",
        default="data/nuscenes/bevdetv2-nuscenes_infos_train.pkl")
    parser.add_argument("--split", choices=["train", "val"], default="train")
    parser.add_argument("--num", type=int, default=8)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument(
        "--sampling",
        choices=["scene-stratified", "sequential"],
        default="scene-stratified")
    parser.add_argument("--seed", type=int, default=20260805)
    parser.add_argument(
        "--storage-dtype", choices=["f16", "f32"], default="f16")
    parser.add_argument(
        "--segments", nargs="+",
        choices=[
            "main_encoder", "stereo_ref", "depthnet",
            "preprocess", "bev_occ"],
        default=[
            "main_encoder", "stereo_ref", "depthnet",
            "preprocess", "bev_occ"])
    parser.add_argument(
        "--out", default=str(ROOT / "export/m6_calib/train"))
    args = parser.parse_args()
    if args.num <= 0 or args.start < 0 or args.stride <= 0:
        raise ValueError("num/stride must be positive and start non-negative")
    global _STORAGE_DTYPE
    _STORAGE_DTYPE = args.storage_dtype

    sys.path.insert(0, str(BEVDET_ROOT))
    os.chdir(BEVDET_ROOT)
    from mmdet3d.datasets import build_dataloader, build_dataset
    from mmdet3d.models import build_model
    from mmdet3d.models.necks.view_transformer import LSSViewTransformer
    from mmdet3d.ops.bev_pool_v2.bev_pool import bev_pool_v2

    import m5_hybrid_occ_pipeline as m5
    m5._BEV_POOL_V2 = bev_pool_v2

    cfg = Config.fromfile(args.config)
    cfg.model.pretrained = None
    cfg.data.test.ann_file = args.ann
    cfg.data.test.test_mode = True
    dataset = build_dataset(cfg.data.test)
    if args.sampling == "scene-stratified":
        selected_order = scene_stratified_indices(
            dataset.data_infos, args.num, args.seed)
    else:
        selected_order = [
            args.start + args.stride * offset for offset in range(args.num)]
    if not selected_order or max(selected_order) >= len(dataset):
        raise RuntimeError(
            f"selection exceeds dataset: max={max(selected_order, default=-1)} "
            f"len={len(dataset)}")
    selected_dataset = IndexedSubset(dataset, selected_order)
    loader = build_dataloader(
        selected_dataset,
        samples_per_gpu=1,
        workers_per_gpu=0,
        dist=False,
        shuffle=False)

    model = build_model(cfg.model, test_cfg=cfg.get("test_cfg"))
    load_checkpoint(model, args.ckpt, map_location="cpu")
    model = MMDataParallel(model, device_ids=[0]).eval()
    module = model.module
    view_transformer = module.img_view_transformer
    view_transformer.accelerate = False
    z = int(view_transformer.grid_size[2])
    y = int(view_transformer.grid_size[1])
    x = int(view_transformer.grid_size[0])
    keep_frames = module.num_frame - module.extra_ref_frames

    pool_captures = []
    depth_captures = []
    original_pool = LSSViewTransformer.voxel_pooling_v2
    depth_net = view_transformer.depth_net
    original_cost = depth_net.calculate_cost_volumn
    active_cost = {"value": None}

    def hooked_pool(self, coordinates, depth, feature):
        ranks = self.voxel_pooling_prepare_v2(coordinates)
        pool_captures.append({
            "depth": depth.detach(),
            "feature": feature.detach(),
            "ranks": ranks,
        })
        return original_pool(self, coordinates, depth, feature)

    def depth_pre_hook(_module, _inputs):
        active_cost["value"] = None

    def hooked_cost(stereo_metas):
        value = original_cost(stereo_metas)
        active_cost["value"] = value.detach()
        return value

    def depth_post_hook(_module, inputs, _output):
        img_feat, mlp_input, stereo_metas = inputs
        if stereo_metas is None or active_cost["value"] is None:
            return
        depth_captures.append({
            "img_feat": img_feat.detach(),
            "mlp_input": mlp_input.detach(),
            "cost_volume": active_cost["value"],
        })

    LSSViewTransformer.voxel_pooling_v2 = hooked_pool
    depth_net.calculate_cost_volumn = hooked_cost
    pre_handle = depth_net.register_forward_pre_hook(depth_pre_hook)
    post_handle = depth_net.register_forward_hook(depth_post_hook)

    output = Path(args.out)
    output.mkdir(parents=True, exist_ok=True)
    samples = []
    selection_rank = {
        dataset_index: rank
        for rank, dataset_index in enumerate(selected_order)
    }
    try:
        with torch.no_grad():
            for selected_index, data in enumerate(loader):
                dataset_index = selected_order[selected_index]
                pool_captures.clear()
                depth_captures.clear()
                batch_inputs = [
                    tensor.cuda(non_blocking=True)
                    for tensor in data["img_inputs"][0]
                ]
                prepared = module.prepare_inputs(batch_inputs, stereo=True)
                images = prepared[0]
                _ = model(return_loss=False, rescale=True, **data)
                torch.cuda.synchronize()
                if len(pool_captures) < keep_frames:
                    raise RuntimeError(
                        f"index {dataset_index}: missing pool captures")
                if len(depth_captures) < keep_frames:
                    raise RuntimeError(
                        f"index {dataset_index}: missing depth captures")

                pools = pool_captures[-keep_frames:]
                depths = depth_captures[-keep_frames:]
                frame_dir = output / f"sample_{dataset_index:06d}"
                frame_dir.mkdir(parents=True, exist_ok=True)
                files = {}
                if "main_encoder" in args.segments:
                    for frame_id in range(keep_frames):
                        files[f"main_{frame_id}"] = {
                            "images": dump_f32(
                                frame_dir / f"main_{frame_id}/images.bin",
                                images[frame_id])
                        }
                if "stereo_ref" in args.segments:
                    files["stereo_ref"] = {
                        "images": dump_f32(
                            frame_dir / "stereo_ref/images.bin", images[-1])
                    }

                bev_features = []
                for frame_id, (pool, depth) in enumerate(zip(pools, depths)):
                    tag = "key" if frame_id == keep_frames - 1 \
                        else f"adj{frame_id}"
                    if "depthnet" in args.segments:
                        depth_dir = frame_dir / f"depthnet_{tag}"
                        files[f"depthnet_{tag}"] = {
                            "img_feat": dump_f32(
                                depth_dir / "img_feat.bin",
                                depth["img_feat"]),
                            "mlp_input": dump_f32(
                                depth_dir / "mlp_input.bin",
                                depth["mlp_input"]),
                            "cost_volume": dump_f32(
                                depth_dir / "cost_volume.bin",
                                depth["cost_volume"]),
                        }
                    bev_pool = pool_torch(
                        pool["depth"], pool["feature"], pool["ranks"],
                        z, y, x)
                    if "preprocess" in args.segments:
                        preprocess_dir = frame_dir / f"preprocess_{tag}"
                        files[f"preprocess_{tag}"] = {
                            "bev_pool": dump_f32(
                                preprocess_dir / "bev_pool.bin", bev_pool)
                        }
                    bev_preprocessed = (
                        module.pre_process_net(bev_pool)[0]
                        if module.pre_process else bev_pool)
                    bev_features.append(bev_preprocessed)

                bev_pack = torch.cat(bev_features, dim=1)
                if "bev_occ" in args.segments:
                    encoded = module.bev_encoder(bev_pack)
                    logits = module.final_conv(encoded).permute(
                        0, 4, 3, 2, 1)
                    if module.predicter is not None:
                        logits = module.predicter(logits)
                    files["bev"] = {
                        "bev_feat": dump_f32(
                            frame_dir / "bev/bev_feat.bin", bev_pack),
                        "teacher_logits": dump_f32(
                            frame_dir / "bev/teacher_logits.bin", logits),
                    }

                info = dataset.data_infos[dataset_index]
                record = {
                    "dataset_index": dataset_index,
                    "selection_rank": selection_rank[dataset_index],
                    "token": info["token"],
                    "scene_token": info.get("scene_token"),
                    "occ_path": str(resolve_occ_path(info["occ_path"])),
                    "files": files,
                }
                (frame_dir / "sample.json").write_text(
                    json.dumps(record, indent=2))
                samples.append(record)
                print(
                    f"[m6-calib] {len(samples)}/{args.num} "
                    f"index={dataset_index} token={info['token']}")
    finally:
        pre_handle.remove()
        post_handle.remove()
        depth_net.calculate_cost_volumn = original_cost
        LSSViewTransformer.voxel_pooling_v2 = original_pool

    samples.sort(key=lambda record: record["selection_rank"])
    config_path = Path(args.config).resolve()
    checkpoint_path = Path(args.ckpt).resolve()
    manifest = {
        "stamp": datetime.now().isoformat(),
        "split": args.split,
        "ann": args.ann,
        "config": str(config_path),
        "config_sha256": sha256(config_path),
        "checkpoint": str(checkpoint_path),
        "checkpoint_sha256": sha256(checkpoint_path),
        "sample_count": len(samples),
        "start": args.start,
        "stride": args.stride,
        "sampling": args.sampling,
        "seed": args.seed,
        "storage_dtype": args.storage_dtype,
        "segments": args.segments,
        "selected_indices": selected_order,
        "calibration_validation_separated": args.split == "train",
        "samples": samples,
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps({
        "split": args.split,
        "sample_count": len(samples),
        "out": str(output),
    }, indent=2))
    return 0 if len(samples) == args.num else 1


if __name__ == "__main__":
    raise SystemExit(main())
