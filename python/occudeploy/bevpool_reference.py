"""BEVPoolV2 参考实现与确定性测试用例生成。

语义与 BEVDet 的 BEVPoolV2 对齐：
    out[ranks_bev[p], :] += depth.flat[ranks_depth[p]] * feat.flat2d[ranks_feat[p], :]

- depth:  (B, N, D, fH, fW)          深度分布得分
- feat:   (B, N, fH, fW, C)          图像特征（channel-last，与上游一致）
- ranks_depth: (P,) int32            depth 展平索引
- ranks_feat:  (P,) int32            feat 空间展平索引（不含 C）
- ranks_bev:   (P,) int32            输出 voxel 展平索引，升序
- interval_starts/lengths: (I,)      按 ranks_bev 分段
- out:    (B, Dz, Dy, Dx, C)

参考实现使用 float64 累加、按分段顺序归约（np.add.reduceat），
作为 CUDA kernel（fp32/fp16 输入、fp32 累加）的数值上界基准。
"""

from __future__ import annotations

import dataclasses
import numpy as np


@dataclasses.dataclass(frozen=True)
class BevPoolCase:
    depth: np.ndarray            # (B,N,D,fH,fW) fp32
    feat: np.ndarray             # (B,N,fH,fW,C) fp32
    ranks_depth: np.ndarray      # (P,) i32
    ranks_feat: np.ndarray       # (P,) i32
    ranks_bev: np.ndarray        # (P,) i32, 升序
    interval_starts: np.ndarray  # (I,) i32
    interval_lengths: np.ndarray # (I,) i32
    out_shape: tuple             # (B,Dz,Dy,Dx,C)


def make_case(cfg: dict, seed: int) -> BevPoolCase:
    """按配置生成确定性随机用例。

    随机 rank 覆盖与真实投影同类的访存模式（乱序 gather + 分段 scatter），
    但不替代真实标定——真实几何在 M3 接入 nuScenes 后由投影预计算产生。
    """
    rng = np.random.default_rng(seed)
    B, N, D = cfg["B"], cfg["N"], cfg["D"]
    fH, fW, C = cfg["fH"], cfg["fW"], cfg["C"]
    Dz, Dy, Dx = cfg["Dz"], cfg["Dy"], cfg["Dx"]
    P = cfg["num_points"]

    n_depth = B * N * D * fH * fW
    n_feat = B * N * fH * fW
    n_bev = B * Dz * Dy * Dx

    ranks_depth = rng.integers(0, n_depth, P).astype(np.int32)
    ranks_feat = rng.integers(0, n_feat, P).astype(np.int32)
    # 控制非空 voxel 数量，制造真实的分段长度分布（多数段很短、少数段较长）
    occupied = rng.choice(n_bev, size=min(cfg["num_voxels"], n_bev), replace=False)
    ranks_bev = rng.choice(occupied, size=P, replace=True).astype(np.int32)

    order = np.argsort(ranks_bev, kind="stable")
    ranks_depth, ranks_feat, ranks_bev = (
        ranks_depth[order], ranks_feat[order], ranks_bev[order])

    change = np.flatnonzero(np.diff(ranks_bev, prepend=ranks_bev[0] - 1))
    interval_starts = change.astype(np.int32)
    interval_lengths = np.diff(np.append(change, P)).astype(np.int32)

    # depth 模拟 softmax 后的得分幅值（0~1/量级），feat 为标准正态
    depth = (rng.random((B, N, D, fH, fW), dtype=np.float32) / np.float32(D))
    feat = rng.standard_normal((B, N, fH, fW, C), dtype=np.float32)

    return BevPoolCase(depth, feat, ranks_depth, ranks_feat, ranks_bev,
                       interval_starts, interval_lengths, (B, Dz, Dy, Dx, C))


def bevpool_forward_reference(case: BevPoolCase) -> np.ndarray:
    """float64 分段归约参考前向，返回 fp32 输出。"""
    B, Dz, Dy, Dx, C = case.out_shape
    d = case.depth.reshape(-1).astype(np.float64)[case.ranks_depth]
    f = case.feat.reshape(-1, C).astype(np.float64)[case.ranks_feat]
    contrib = f * d[:, None]                                  # (P, C)
    seg_sum = np.add.reduceat(contrib, case.interval_starts, axis=0)
    out = np.zeros((B * Dz * Dy * Dx, C), np.float64)
    out[case.ranks_bev[case.interval_starts]] = seg_sum
    return out.reshape(case.out_shape).astype(np.float32)


def bevpool_forward_torch(case: BevPoolCase, device: str = "cpu",
                          dtype=None) -> np.ndarray:
    """PyTorch index_add_ 版本，用于交叉验证与后续 ONNX 导出对齐。"""
    import torch
    dtype = dtype or torch.float32
    B, Dz, Dy, Dx, C = case.out_shape
    depth = torch.from_numpy(case.depth).to(device, dtype).reshape(-1)
    feat = torch.from_numpy(case.feat).to(device, dtype).reshape(-1, C)
    rd = torch.from_numpy(case.ranks_depth).to(device).long()
    rf = torch.from_numpy(case.ranks_feat).to(device).long()
    rb = torch.from_numpy(case.ranks_bev).to(device).long()
    contrib = feat[rf] * depth[rd].unsqueeze(1)
    out = torch.zeros(B * Dz * Dy * Dx, C, device=device, dtype=torch.float32)
    out.index_add_(0, rb, contrib.float())
    return out.reshape(case.out_shape).cpu().numpy()
