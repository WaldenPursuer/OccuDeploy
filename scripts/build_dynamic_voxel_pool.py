#!/usr/bin/env python3
"""Build and validate the single dynamic-P/I M5 VoxelPool engine."""
from __future__ import annotations

import argparse
import ctypes
import json
import statistics
from datetime import datetime
from pathlib import Path

import numpy as np
import tensorrt as trt
import torch

ROOT = Path(__file__).resolve().parents[1]


def load(path: Path, dtype):
    shape = tuple(
        int(v) for v in path.with_suffix(".shape.txt").read_text().split(","))
    return np.frombuffer(path.read_bytes(), dtype=dtype).reshape(shape).copy()


def build(meta, opt_p, opt_i, max_points, kernel, logger):
    builder = trt.Builder(logger)
    network = builder.create_network(0)
    b, n, d = meta["B"], meta["N"], meta["D"]
    fh, fw, c = meta["fH"], meta["fW"], meta["C"]
    z, y, x = meta["Z"], meta["Y"], meta["X"]
    tensors = [
        network.add_input("depth", trt.float32, (b, n, d, fh, fw)),
        network.add_input("feat", trt.float32, (b, n, fh, fw, c)),
        network.add_input("ranks_depth", trt.int32, (-1,)),
        network.add_input("ranks_feat", trt.int32, (-1,)),
        network.add_input("ranks_bev", trt.int32, (-1,)),
        network.add_input("interval_starts", trt.int32, (-1,)),
        network.add_input("interval_lengths", trt.int32, (-1,)),
    ]
    creator = trt.get_plugin_registry().get_creator(
        "VoxelPool", "1", "occudeploy")
    if creator is None:
        raise RuntimeError("VoxelPool creator not registered")
    fields = trt.PluginFieldCollection([
        trt.PluginField(
            "dz", np.array([z], np.int32), trt.PluginFieldType.INT32),
        trt.PluginField(
            "dy", np.array([y], np.int32), trt.PluginFieldType.INT32),
        trt.PluginField(
            "dx", np.array([x], np.int32), trt.PluginFieldType.INT32),
        trt.PluginField(
            "kernel", np.array([kernel], np.int32),
            trt.PluginFieldType.INT32),
    ])
    plugin = creator.create_plugin(
        "voxel_pool_dynamic", fields, trt.TensorRTPhase.BUILD)
    layer = network.add_plugin_v3(tensors, [], plugin)
    out = layer.get_output(0)
    out.name = "bev_feat"
    network.mark_output(out)

    profile = builder.create_optimization_profile()
    for name in ("ranks_depth", "ranks_feat", "ranks_bev"):
        profile.set_shape(name, (1,), (opt_p,), (max_points,))
    for name in ("interval_starts", "interval_lengths"):
        profile.set_shape(name, (1,), (opt_i,), (max_points,))
    config = builder.create_builder_config()
    config.add_optimization_profile(profile)
    config.set_memory_pool_limit(
        trt.MemoryPoolType.WORKSPACE, 1 << 30)
    plan = builder.build_serialized_network(network, config)
    if plan is None:
        raise RuntimeError("dynamic VoxelPool engine build failed")
    return bytes(plan)


def run_case(engine, pdir, meta):
    device = "cuda"
    depth = torch.from_numpy(load(pdir / "depth.bin", "<f4")).to(device)
    feat = torch.from_numpy(load(pdir / "feat_bnhwc.bin", "<f4")).to(device)
    ranks = {
        name: torch.from_numpy(load(pdir / f"{name}.bin", "<i4")).to(device)
        for name in (
            "ranks_depth", "ranks_feat", "ranks_bev",
            "interval_starts", "interval_lengths")
    }
    ref = load(pdir / "bev_after_pool_bzyxc.bin", "<f4")
    out = torch.zeros(ref.shape, dtype=torch.float32, device=device)
    ctx = engine.create_execution_context()
    p, intervals = meta["P"], meta["I"]
    for name in ("ranks_depth", "ranks_feat", "ranks_bev"):
        if not ctx.set_input_shape(name, (p,)):
            raise RuntimeError(f"set_input_shape failed: {name}={p}")
    for name in ("interval_starts", "interval_lengths"):
        if not ctx.set_input_shape(name, (intervals,)):
            raise RuntimeError(
                f"set_input_shape failed: {name}={intervals}")
    addresses = {
        "depth": depth, "feat": feat, **ranks, "bev_feat": out,
    }
    for name, tensor in addresses.items():
        if not ctx.set_tensor_address(name, tensor.data_ptr()):
            raise RuntimeError(f"set_tensor_address failed: {name}")
    if not ctx.execute_async_v3(torch.cuda.current_stream().cuda_stream):
        raise RuntimeError("dynamic VoxelPool enqueue failed")
    torch.cuda.synchronize()
    got = out.cpu().numpy()
    return float(np.max(np.abs(got.astype(np.float64) - ref)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--dump-dir", default=str(ROOT / "export/hybrid_io"))
    ap.add_argument(
        "--plugin",
        default=str(ROOT / "build/x86-release/plugins/voxel_pool_v3/"
                    "libvoxel_pool_v3_plugin.so"))
    ap.add_argument(
        "--engine",
        default=str(ROOT / "export/engines/"
                    "voxel_pool_dynamic_fp32.engine"))
    ap.add_argument(
        "--evidence",
        default=str(ROOT / "evidence/M5/dynamic_voxel_pool.json"))
    ap.add_argument("--max-points", type=int, default=557568)
    ap.add_argument("--kernel", type=int, default=1, choices=(0, 1))
    ap.add_argument("--tol", type=float, default=5e-3)
    args = ap.parse_args()

    ctypes.CDLL(args.plugin, mode=ctypes.RTLD_GLOBAL)
    cases = []
    for pdir in sorted(Path(args.dump_dir).glob("frame_*/pool_*")):
        cases.append((pdir, json.loads((pdir / "meta.json").read_text())))
    if not cases:
        raise RuntimeError(f"no pool golden cases under {args.dump_dir}")
    p_values = [meta["P"] for _, meta in cases]
    i_values = [meta["I"] for _, meta in cases]
    opt_p = int(statistics.median(p_values))
    opt_i = int(statistics.median(i_values))
    logger = trt.Logger(trt.Logger.WARNING)
    blob = build(
        cases[0][1], opt_p, opt_i, args.max_points, args.kernel, logger)
    engine_path = Path(args.engine)
    engine_path.parent.mkdir(parents=True, exist_ok=True)
    engine_path.write_bytes(blob)
    engine = trt.Runtime(logger).deserialize_cuda_engine(blob)
    if engine is None:
        raise RuntimeError("dynamic engine deserialize failed")

    records = []
    for pdir, meta in cases:
        err = run_case(engine, pdir, meta)
        records.append({
            "case": str(pdir.relative_to(Path(args.dump_dir))),
            "P": meta["P"], "I": meta["I"], "max_abs": err,
            "pass": err <= args.tol,
        })
        print(records[-1])
    report = {
        "stamp": datetime.now().isoformat(),
        "engine": str(engine_path),
        "engine_bytes": len(blob),
        "profile": {
            "P": {"min": 1, "opt": opt_p, "max": args.max_points},
            "I": {"min": 1, "opt": opt_i, "max": args.max_points},
        },
        "unique_shapes": len(set(zip(p_values, i_values))),
        "cases": records,
        "max_abs": max(record["max_abs"] for record in records),
        "pass": all(record["pass"] for record in records),
    }
    evidence = Path(args.evidence)
    evidence.parent.mkdir(parents=True, exist_ok=True)
    evidence.write_text(json.dumps(report, indent=2))
    meta_path = engine_path.with_suffix(".meta.json")
    meta_path.write_text(json.dumps(report["profile"], indent=2))
    print(json.dumps({k: v for k, v in report.items() if k != "cases"},
                     indent=2))
    return 0 if report["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
