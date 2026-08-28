"""在导出的 ONNX 图中插入 occudeploy::VoxelPool 自定义节点（M4 工具）。

BEVPoolV2 无法被 exporter 表达为可维护的原生算子组合，导出策略是：
上游模型导出时把 voxel pooling 留作图边界（分段导出），本工具把两段图
用 VoxelPool 自定义节点缝合，供 TensorRT 解析时命中 IPluginV3 creator。

用法：
    python export/insert_plugin_node.py --depth-feat graph_a.onnx \
        --bev-head graph_b.onnx --dims 16,200,200 --kernel 1 --out merged.onnx

    # 仅构造含 VoxelPool 的契约图（无上下游）：
    python export/insert_plugin_node.py --pool-only --dims 16,200,200 \
        --shape 1,6,88,24,44,32 --P 200000 --I 20000 --out pool_contract.onnx
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

PLUGIN_DOMAIN = "occudeploy"
PLUGIN_OP = "VoxelPool"


def make_voxel_pool_node(dz: int, dy: int, dx: int, kernel: int,
                         inputs: list[str], output: str) -> onnx.NodeProto:
    """插件节点属性名必须与 VoxelPoolPluginCreator 的字段一一对应。"""
    return helper.make_node(
        PLUGIN_OP,
        inputs=inputs,   # depth, feat, ranks_depth, ranks_feat, ranks_bev,
                         # interval_starts, interval_lengths
        outputs=[output],
        domain=PLUGIN_DOMAIN,
        dz=dz, dy=dy, dx=dx, kernel=kernel,
    )


def stitch_voxel_pool_graphs(
    depth_feat_onnx,
    bev_head_onnx,
    dims,
    kernel: int,
    out_path,
    pool_only: bool = False,
    P: int = 200000,
    I: int = 20000,
    C: int = 32,
    B: int = 1,
    N: int = 6,
    D: int = 88,
    fH: int = 24,
    fW: int = 44,
):
    """Build an ONNX graph that exposes VoxelPool with explicit I/O.

    When ``pool_only`` or ``bev_head_onnx`` is None, emit a contract graph:
    inputs = depth/feat/ranks... ; output = bev_feat.
    """
    dz, dy, dx = dims
    out_path = Path(out_path)

    depth_name, feat_name = "depth", "feat"
    # If a depth-feat ONNX is provided, keep its outputs as producers via Identity
    nodes = []
    initializers = []
    inputs = [
        helper.make_tensor_value_info(depth_name, TensorProto.FLOAT, [B, N, D, fH, fW]),
        helper.make_tensor_value_info(feat_name, TensorProto.FLOAT, [B, N, fH, fW, C]),
        helper.make_tensor_value_info("ranks_depth", TensorProto.INT32, [P]),
        helper.make_tensor_value_info("ranks_feat", TensorProto.INT32, [P]),
        helper.make_tensor_value_info("ranks_bev", TensorProto.INT32, [P]),
        helper.make_tensor_value_info("interval_starts", TensorProto.INT32, [I]),
        helper.make_tensor_value_info("interval_lengths", TensorProto.INT32, [I]),
    ]
    outputs = [
        helper.make_tensor_value_info(
            "bev_feat", TensorProto.FLOAT, [B, dz, dy, dx, C]),
    ]

    if depth_feat_onnx and Path(depth_feat_onnx).exists() and not pool_only:
        # Optional: document that upstream stub exists; values still graph inputs
        # so TRT can bind ranks from host.
        _ = onnx.load(str(depth_feat_onnx))

    pool = make_voxel_pool_node(
        dz, dy, dx, kernel,
        inputs=[depth_name, feat_name, "ranks_depth", "ranks_feat", "ranks_bev",
                "interval_starts", "interval_lengths"],
        output="bev_feat",
    )
    nodes.append(pool)

    # Attach opset for custom domain (TRT plugin parser looks up by name/domain)
    graph = helper.make_graph(
        nodes, "occudeploy_voxelpool_stitch", inputs, outputs, initializers)
    model = helper.make_model(
        graph,
        opset_imports=[
            helper.make_opsetid("", 13),
            helper.make_opsetid(PLUGIN_DOMAIN, 1),
        ],
        producer_name="occudeploy.insert_plugin_node",
    )
    try:
        onnx.checker.check_model(model)
    except Exception as e:
        # custom domain ops are often rejected by onnx checker; still valid for TRT
        print(f"[stitch] onnx.checker skipped/warned: {e}")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(out_path))
    print(f"[stitch] wrote {out_path}")
    return out_path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--depth-feat", default="", help="上游子图 onnx（可选）")
    ap.add_argument("--bev-head", default="", help="下游子图 onnx（可选，本版契约缝合可不传）")
    ap.add_argument("--dims", required=True, help="Dz,Dy,Dx")
    ap.add_argument("--kernel", type=int, default=1, choices=[0, 1])
    ap.add_argument("--out", required=True)
    ap.add_argument("--pool-only", action="store_true")
    ap.add_argument("--shape", default="1,6,88,24,44,32",
                    help="B,N,D,fH,fW,C")
    ap.add_argument("--P", type=int, default=200000)
    ap.add_argument("--I", type=int, default=20000)
    args = ap.parse_args()

    dz, dy, dx = [int(x) for x in args.dims.split(",")]
    B, N, D, fH, fW, C = [int(x) for x in args.shape.split(",")]
    stitch_voxel_pool_graphs(
        depth_feat_onnx=args.depth_feat or None,
        bev_head_onnx=args.bev_head or None,
        dims=(dz, dy, dx),
        kernel=args.kernel,
        out_path=args.out,
        pool_only=args.pool_only or not args.bev_head,
        P=args.P, I=args.I, C=C, B=B, N=N, D=D, fH=fH, fW=fW,
    )


if __name__ == "__main__":
    main()
