#!/usr/bin/env python3
"""Camera-only BEVDet info pkl generator for OccuDeploy.

Official ``tools/create_data_bevdet.py`` requires trainval LiDAR blobs.
OccuDeploy uses Occ3D camera images + trainval meta + gts only. This script
monkeypatches LiDAR existence checks so infos keep the LiDAR coordinate frame
(paths recorded) without requiring ``.pcd.bin`` files on disk.

Usage:
  conda activate bevdet
  cd /home/q/test/OccuDeploy/third_party/BEVDet
  python ../../scripts/m3_create_data_camonly.py
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import mmcv

OCCU_ROOT = Path(__file__).resolve().parents[1]
BEVDET_ROOT = Path(os.environ.get("BEVDET_ROOT", OCCU_ROOT / "third_party" / "BEVDet"))
sys.path.insert(0, str(BEVDET_ROOT))
os.chdir(BEVDET_ROOT)

from tools.data_converter import nuscenes_converter as nuscenes_converter  # noqa: E402
from tools.create_data_bevdet import add_ann_adj_info, nuscenes_data_prep  # noqa: E402


def _get_available_scenes_camonly(nusc):
    """Scene is available if CAM_FRONT keyframe image exists."""
    available_scenes = []
    print("total scene num: {}".format(len(nusc.scene)))
    for scene in nusc.scene:
        scene_rec = nusc.get("scene", scene["token"])
        sample_rec = nusc.get("sample", scene_rec["first_sample_token"])
        cam_token = sample_rec["data"]["CAM_FRONT"]
        cam_path, _, _ = nusc.get_sample_data(cam_token)
        cam_path = str(cam_path)
        if os.getcwd() in cam_path:
            cam_path = cam_path.split(f"{os.getcwd()}/")[-1]
        if not mmcv.is_filepath(cam_path):
            continue
        available_scenes.append(scene)
    print("exist scene num (cam-only): {}".format(len(available_scenes)))
    return available_scenes


def main():
    _orig_check = mmcv.check_file_exist

    def _check_file_exist_camonly(filename, backend_args=None):
        path = str(filename)
        if "LIDAR_TOP" in path or path.endswith(".pcd.bin"):
            return
        return _orig_check(filename)

    mmcv.check_file_exist = _check_file_exist_camonly
    nuscenes_converter.get_available_scenes = _get_available_scenes_camonly

    extra_tag = "bevdetv2-nuscenes"
    root_path = "./data/nuscenes"
    print("=== cam-only create_nuscenes_infos (v1.0-trainval) ===")
    nuscenes_data_prep(
        root_path=root_path,
        info_prefix=extra_tag,
        version="v1.0-trainval",
        max_sweeps=0,
    )
    print("=== add_ann_adj_info ===")
    add_ann_adj_info(extra_tag)
    for split in ("train", "val"):
        pkl = Path(root_path) / f"{extra_tag}_infos_{split}.pkl"
        print("DONE", pkl.resolve(), "bytes", pkl.stat().st_size)


if __name__ == "__main__":
    main()
