"""生成 BEVPoolV2 golden tensor 与 manifest（确定性、可审计）。

用法：
    python python/occudeploy/gen_golden.py --config configs/bevpool_small.json \
        --out tests/golden

输出目录 <out>/<case_name>/ 下：
    meta.txt        维度与种子（C++ 测试直接读取）
    *.bin           小端 raw 张量
    manifest.json   每个文件的 SHA256 与生成环境信息
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import platform
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from occudeploy.bevpool_reference import (  # noqa: E402
    bevpool_forward_reference, bevpool_forward_torch, make_case)


def sha256(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    h.update(path.read_bytes())
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--skip-torch-check", action="store_true")
    args = ap.parse_args()

    cfg = json.loads(pathlib.Path(args.config).read_text())
    case = make_case(cfg, cfg["seed"])
    out_ref = bevpool_forward_reference(case)

    if not args.skip_torch_check:
        out_torch = bevpool_forward_torch(case)
        err = np.abs(out_ref - out_torch).max()
        assert err < 1e-4, f"reference/torch 交叉验证失败 max_abs_err={err}"
        print(f"[check] numpy(f64) vs torch(f32) max_abs_err = {err:.3e}")

    name = cfg["name"]
    dst = pathlib.Path(args.out) / name
    dst.mkdir(parents=True, exist_ok=True)

    tensors = {
        "depth_fp32.bin": case.depth.astype("<f4"),
        "feat_fp32.bin": case.feat.astype("<f4"),
        "depth_fp16.bin": case.depth.astype("<f2"),
        "feat_fp16.bin": case.feat.astype("<f2"),
        "ranks_depth_i32.bin": case.ranks_depth.astype("<i4"),
        "ranks_feat_i32.bin": case.ranks_feat.astype("<i4"),
        "ranks_bev_i32.bin": case.ranks_bev.astype("<i4"),
        "interval_starts_i32.bin": case.interval_starts.astype("<i4"),
        "interval_lengths_i32.bin": case.interval_lengths.astype("<i4"),
        "out_ref_fp32.bin": out_ref.astype("<f4"),
    }
    for fname, arr in tensors.items():
        (dst / fname).write_bytes(arr.tobytes())

    B, Dz, Dy, Dx, C = case.out_shape
    meta = [cfg["B"], cfg["N"], cfg["D"], cfg["fH"], cfg["fW"], C,
            Dz, Dy, Dx, len(case.ranks_bev), len(case.interval_starts),
            cfg["seed"]]
    (dst / "meta.txt").write_text(" ".join(str(v) for v in meta) + "\n")

    manifest = {
        "case": name,
        "config": cfg,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "files": {f: sha256(dst / f) for f in list(tensors) + ["meta.txt"]},
        "semantics": "out[rb[p],:] += depth.flat[rd[p]] * feat.flat2d[rf[p],:]",
        "reference_accumulation": "float64 np.add.reduceat over sorted segments",
    }
    (dst / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"[done] {name}: P={len(case.ranks_bev)} I={len(case.interval_starts)}"
          f" out={case.out_shape} -> {dst}")


if __name__ == "__main__":
    main()
