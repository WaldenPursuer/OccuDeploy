#!/usr/bin/env python3
"""B6: dump real BEVPoolV2 geometry goldens from BEVDet-Occ val frames.

Captures depth/feat/ranks/intervals from the live view transformer on the
camera-only Occ pipeline, writes M1-compatible golden directories, then
optionally runs bevpool_test for atomic vs segment rebench.

Usage (bevdet env)::

  conda activate bevdet
  cd /home/q/test/OccuDeploy/third_party/BEVDet
  python ../../scripts/m3_b6_dump_real_geometry.py --num 32 --bench
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from mmcv import Config
from mmcv.parallel import MMDataParallel
from mmcv.runner import load_checkpoint

OCCU_ROOT = Path(__file__).resolve().parents[1]
BEVDET_ROOT = Path(os.environ.get("BEVDET_ROOT", OCCU_ROOT / "third_party" / "BEVDet"))
sys.path.insert(0, str(BEVDET_ROOT))
os.chdir(BEVDET_ROOT)

from mmdet3d.datasets import build_dataloader, build_dataset  # noqa: E402
from mmdet3d.models import build_model  # noqa: E402
from mmdet3d.models.necks.view_transformer import LSSViewTransformer  # noqa: E402


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    h.update(path.read_bytes())
    return h.hexdigest()


def write_golden(dst: Path, depth, feat, ranks_depth, ranks_feat, ranks_bev,
                 interval_starts, interval_lengths, out_ref, meta_vals, cfg_note):
    dst.mkdir(parents=True, exist_ok=True)
    tensors = {
        "depth_fp32.bin": depth.astype("<f4"),
        "feat_fp32.bin": feat.astype("<f4"),
        "depth_fp16.bin": depth.astype("<f2"),
        "feat_fp16.bin": feat.astype("<f2"),
        "ranks_depth_i32.bin": ranks_depth.astype("<i4"),
        "ranks_feat_i32.bin": ranks_feat.astype("<i4"),
        "ranks_bev_i32.bin": ranks_bev.astype("<i4"),
        "interval_starts_i32.bin": interval_starts.astype("<i4"),
        "interval_lengths_i32.bin": interval_lengths.astype("<i4"),
        "out_ref_fp32.bin": out_ref.astype("<f4"),
    }
    for name, arr in tensors.items():
        (dst / name).write_bytes(arr.tobytes())
    (dst / "meta.txt").write_text(" ".join(str(v) for v in meta_vals) + "\n")
    manifest = {
        "case": dst.name,
        "source": "real_val_geometry",
        "note": cfg_note,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "torch": torch.__version__,
        "files": {f: sha256(dst / f) for f in list(tensors) + ["meta.txt"]},
        "semantics": "out[rb[p],:] += depth.flat[rd[p]] * feat.flat2d[rf[p],:]",
        "reference_accumulation": "float64 np.add.reduceat over sorted segments",
    }
    (dst / "manifest.json").write_text(json.dumps(manifest, indent=2))


def ref_out(depth, feat, rd, rf, rb, starts, lengths, out_shape):
    B, Dz, Dy, Dx, C = out_shape
    d = depth.reshape(-1).astype(np.float64)[rd]
    f = feat.reshape(-1, C).astype(np.float64)[rf]
    contrib = f * d[:, None]
    seg = np.add.reduceat(contrib, starts, axis=0)
    out = np.zeros((B * Dz * Dy * Dx, C), np.float64)
    out[rb[starts]] = seg
    return out.reshape(out_shape).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/bevdet_occ/bevdet-occ-r50-4d-stereo-24e_384704_camonly.py")
    ap.add_argument("--ckpt", default=str(OCCU_ROOT / "data/checkpoints/bevdet_occ/bevdet-occ-r50-4d-stereo_384704-24e.pth"))
    ap.add_argument("--ann", default="data/nuscenes/bevdetv2-nuscenes_infos_val.pkl")
    ap.add_argument("--num", type=int, default=32, help="number of val frames to dump")
    ap.add_argument("--out-root", default=str(OCCU_ROOT / "tests/golden"))
    ap.add_argument("--evidence", default=str(OCCU_ROOT / "evidence/M3"))
    ap.add_argument("--bench", action="store_true")
    ap.add_argument("--bench-case", default="real_val_median",
                    help="which dumped case name to bench (or real_val_median)")
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--iters", type=int, default=500)
    args = ap.parse_args()

    cfg = Config.fromfile(args.config)
    cfg.model.pretrained = None
    cfg.data.test.ann_file = args.ann
    cfg.data.test.test_mode = True
    cfg.data.samples_per_gpu = 1
    cfg.data.workers_per_gpu = 0

    dataset = build_dataset(cfg.data.test)
    loader = build_dataloader(
        dataset,
        samples_per_gpu=1,
        workers_per_gpu=0,
        dist=False,
        shuffle=False,
    )
    model = build_model(cfg.model, test_cfg=cfg.get("test_cfg"))
    load_checkpoint(model, args.ckpt, map_location="cpu")
    model = MMDataParallel(model, device_ids=[0])
    model.eval()
    vt = model.module.img_view_transformer
    # force per-frame geometry (no accelerate cache)
    vt.accelerate = False

    captures = []
    orig = LSSViewTransformer.voxel_pooling_v2

    def hooked(self, coor, depth, feat):
        ranks_bev, ranks_depth, ranks_feat, interval_starts, interval_lengths = \
            self.voxel_pooling_prepare_v2(coor)
        if ranks_feat is None:
            return orig(self, coor, depth, feat)
        feat_cl = feat.permute(0, 1, 3, 4, 2).contiguous()
        captures.append({
            "depth": depth.detach().float().cpu().numpy(),
            "feat": feat_cl.detach().float().cpu().numpy(),
            "ranks_depth": ranks_depth.detach().cpu().numpy().astype(np.int32),
            "ranks_feat": ranks_feat.detach().cpu().numpy().astype(np.int32),
            "ranks_bev": ranks_bev.detach().cpu().numpy().astype(np.int32),
            "interval_starts": interval_starts.detach().cpu().numpy().astype(np.int32),
            "interval_lengths": interval_lengths.detach().cpu().numpy().astype(np.int32),
            "Dz": int(self.grid_size[2]),
            "Dy": int(self.grid_size[1]),
            "Dx": int(self.grid_size[0]),
        })
        return orig(self, coor, depth, feat)

    LSSViewTransformer.voxel_pooling_v2 = hooked

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_root = Path(args.out_root)
    evidence = Path(args.evidence)
    evidence.mkdir(parents=True, exist_ok=True)
    index = []

    with torch.no_grad():
        for i, data in enumerate(loader):
            if i >= args.num:
                break
            captures.clear()
            _ = model(return_loss=False, rescale=True, **data)
            if not captures:
                print(f"[skip] frame {i}: no capture")
                continue
            # extract_img_feat iterates frames reverse; key frame (fid==0) is last
            cap = captures[-1]
            depth, feat = cap["depth"], cap["feat"]
            B, N, D, fH, fW = depth.shape
            C = feat.shape[-1]
            Dz, Dy, Dx = cap["Dz"], cap["Dy"], cap["Dx"]
            rd, rf, rb = cap["ranks_depth"], cap["ranks_feat"], cap["ranks_bev"]
            starts, lengths = cap["interval_starts"], cap["interval_lengths"]
            out_shape = (B, Dz, Dy, Dx, C)
            out_ref = ref_out(depth, feat, rd, rf, rb, starts, lengths, out_shape)
            name = f"real_val_{i:04d}"
            dst = out_root / name
            meta = [B, N, D, fH, fW, C, Dz, Dy, Dx, len(rb), len(starts), i]
            write_golden(dst, depth, feat, rd, rf, rb, starts, lengths, out_ref,
                         meta, "bevdet-occ-r50-4d-stereo_384704 camera-only val")
            index.append({
                "name": name,
                "token": dataset.data_infos[i]["token"],
                "P": int(len(rb)),
                "I": int(len(starts)),
                "B": B, "N": N, "D": D, "fH": fH, "fW": fW, "C": C,
                "Dz": Dz, "Dy": Dy, "Dx": Dx,
                "depth_mean": float(depth.mean()),
                "feat_std": float(feat.std()),
            })
            print(f"[dump] {name} P={len(rb)} I={len(starts)} shape={out_shape}")

    LSSViewTransformer.voxel_pooling_v2 = orig

    # pick median-P case as representative for bench
    index_sorted = sorted(index, key=lambda x: x["P"])
    median = index_sorted[len(index_sorted) // 2]
    median_src = out_root / median["name"]
    median_dst = out_root / "real_val_median"
    if median_dst.exists() or median_dst.is_symlink():
        if median_dst.is_symlink() or median_dst.is_file():
            median_dst.unlink()
        else:
            import shutil
            shutil.rmtree(median_dst)
    # copy as concrete directory (bevpool_test needs files)
    import shutil
    shutil.copytree(median_src, median_dst)
    # rewrite case name in manifest
    man = json.loads((median_dst / "manifest.json").read_text())
    man["case"] = "real_val_median"
    man["source_frame"] = median["name"]
    (median_dst / "manifest.json").write_text(json.dumps(man, indent=2))

    summary = {
        "stamp": stamp,
        "num_dumped": len(index),
        "median_case": median,
        "P_stats": {
            "min": min(x["P"] for x in index),
            "max": max(x["P"] for x in index),
            "median": median["P"],
            "mean": float(np.mean([x["P"] for x in index])),
        },
        "frames": index,
    }
    (evidence / f"b6_geometry_index_{stamp}.json").write_text(
        json.dumps(summary, indent=2))
    (evidence / "b6_geometry_index.json").write_text(json.dumps(summary, indent=2))
    print(f"[index] dumped {len(index)} cases; median P={median['P']} -> {median_dst}")

    if args.bench:
        bench_name = args.bench_case
        golden = out_root / bench_name
        binary = OCCU_ROOT / "build/x86-release/plugins/voxel_pool_v3/bevpool_test"
        json_out = evidence / f"b6_bench_real_{stamp}.json"
        log_out = evidence / f"b6_bench_real_{stamp}.log"
        cmd = [
            str(binary), "--golden", str(golden), "--bench",
            "--warmup", str(args.warmup), "--iters", str(args.iters),
            "--json", str(json_out),
        ]
        print("[bench]", " ".join(cmd))
        with open(log_out, "w") as f:
            rc = subprocess.call(cmd, stdout=f, stderr=subprocess.STDOUT)
        print(f"[bench] rc={rc} log={log_out} json={json_out}")
        if json_out.exists():
            # also stable name
            stable = evidence / "b6_bench_real.json"
            stable.write_text(json_out.read_text())
            data = json.loads(json_out.read_text())
            print(json.dumps(data.get("variants", data), indent=2)[:2000])
        if rc != 0:
            sys.exit(rc)

    print("B6_DONE")


if __name__ == "__main__":
    main()
