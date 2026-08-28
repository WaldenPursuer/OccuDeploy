"""BEVPoolV2 参考实现的不变量单测（numpy 即可运行，torch 可选）。

运行：python tests/test_reference.py
"""

from __future__ import annotations

import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "python"))
from occudeploy.bevpool_reference import (  # noqa: E402
    bevpool_forward_reference, make_case)

CFG = {
    "name": "unit", "seed": 7,
    "B": 1, "N": 2, "D": 4, "fH": 4, "fW": 6, "C": 8,
    "Dz": 1, "Dy": 8, "Dx": 8,
    "num_points": 500, "num_voxels": 40,
}


def test_matches_naive_scatter():
    case = make_case(CFG, CFG["seed"])
    ref = bevpool_forward_reference(case)
    C = CFG["C"]
    d = case.depth.reshape(-1).astype(np.float64)[case.ranks_depth]
    f = case.feat.reshape(-1, C).astype(np.float64)[case.ranks_feat]
    naive = np.zeros((ref.size // C, C), np.float64)
    np.add.at(naive, case.ranks_bev, f * d[:, None])
    err = np.abs(naive.reshape(ref.shape).astype(np.float32) - ref).max()
    assert err < 1e-5, err


def test_intervals_partition_points():
    case = make_case(CFG, CFG["seed"])
    assert case.interval_lengths.sum() == len(case.ranks_bev)
    assert (case.interval_lengths > 0).all()
    ends = case.interval_starts + case.interval_lengths
    assert (case.interval_starts[1:] == ends[:-1]).all()
    assert (np.diff(case.ranks_bev) >= 0).all(), "ranks_bev 必须升序"


def test_deterministic():
    a = bevpool_forward_reference(make_case(CFG, CFG["seed"]))
    b = bevpool_forward_reference(make_case(CFG, CFG["seed"]))
    assert np.array_equal(a, b)


def test_torch_consistency():
    try:
        import torch  # noqa: F401
    except ImportError:
        print("  (torch 不可用，跳过交叉验证)")
        return
    from occudeploy.bevpool_reference import bevpool_forward_torch
    case = make_case(CFG, CFG["seed"])
    err = np.abs(bevpool_forward_reference(case) -
                 bevpool_forward_torch(case)).max()
    assert err < 1e-4, err


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"[pass] {name}")
    print("all reference tests passed")
