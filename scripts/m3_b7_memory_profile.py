#!/usr/bin/env python3
"""B7: peak GPU memory + TRT VoxelPool workspace probe on RTX 4090.

Reports numbers that feed the Jetson purchase decision tree in LOG/规划.md.

Usage::

  # PyTorch Occ peak (bevdet env)
  conda activate bevdet
  cd third_party/BEVDet
  python ../../scripts/m3_b7_memory_profile.py --pytorch

  # TRT plugin workspace probe (occudeploy env, needs tensorrt)
  conda activate occudeploy
  python scripts/m3_b7_memory_profile.py --trt
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime
from pathlib import Path

OCCU_ROOT = Path(__file__).resolve().parents[1]


def profile_pytorch(args):
    import torch
    from mmcv import Config
    from mmcv.parallel import MMDataParallel
    from mmcv.runner import load_checkpoint

    bevdet = OCCU_ROOT / "third_party" / "BEVDet"
    sys.path.insert(0, str(bevdet))
    os.chdir(bevdet)

    from mmdet3d.datasets import build_dataloader, build_dataset
    from mmdet3d.models import build_model

    cfg = Config.fromfile(args.config)
    cfg.model.pretrained = None
    cfg.data.test.ann_file = args.ann
    cfg.data.test.test_mode = True
    dataset = build_dataset(cfg.data.test)
    loader = build_dataloader(dataset, samples_per_gpu=1, workers_per_gpu=0,
                              dist=False, shuffle=False)
    model = build_model(cfg.model, test_cfg=cfg.get("test_cfg"))
    load_checkpoint(model, args.ckpt, map_location="cpu")
    model = MMDataParallel(model, device_ids=[0])
    model.eval()

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    mem_after_load = torch.cuda.memory_allocated()

    with torch.no_grad():
        for i, data in enumerate(loader):
            if i >= args.num:
                break
            _ = model(return_loss=False, rescale=True, **data)
            torch.cuda.synchronize()

    peak_alloc = torch.cuda.max_memory_allocated()
    peak_reserved = torch.cuda.max_memory_reserved()
    return {
        "mode": "pytorch_occ_fp32",
        "device": torch.cuda.get_device_name(0),
        "num_frames": args.num,
        "mem_after_load_bytes": int(mem_after_load),
        "peak_allocated_bytes": int(peak_alloc),
        "peak_reserved_bytes": int(peak_reserved),
        "peak_allocated_gb": round(peak_alloc / (1024 ** 3), 3),
        "peak_reserved_gb": round(peak_reserved / (1024 ** 3), 3),
        "mem_after_load_gb": round(mem_after_load / (1024 ** 3), 3),
    }


def profile_trt(args):
    """Build VoxelPool engine at several workspace budgets (TRT 11 API)."""
    import ctypes
    import numpy as np

    try:
        import tensorrt as trt
    except ImportError as e:
        return {"mode": "trt_voxelpool", "error": f"tensorrt import failed: {e}"}

    golden = Path(args.golden)
    meta = list(map(int, (golden / "meta.txt").read_text().split()[:11]))
    B, N, D, fH, fW, C, Dz, Dy, Dx, P, I = meta
    plugin_path = OCCU_ROOT / "build/x86-release/plugins/voxel_pool_v3/libvoxel_pool_v3_plugin.so"
    if not plugin_path.exists():
        return {"mode": "trt_voxelpool", "error": f"missing plugin {plugin_path}"}

    logger = trt.Logger(trt.Logger.WARNING)
    ctypes.CDLL(str(plugin_path))
    creator = trt.get_plugin_registry().get_creator("VoxelPool", "1", "occudeploy")
    if creator is None:
        return {"mode": "trt_voxelpool", "error": "VoxelPool creator not registered"}

    def build_with_workspace(workspace_bytes: int, fp16: bool):
        builder = trt.Builder(logger)
        flags = 0
        if fp16:
            flags = 1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED)
        network = builder.create_network(flags)
        in_dtype = trt.float16 if fp16 else trt.float32
        tensors = [
            network.add_input("depth", in_dtype, (B, N, D, fH, fW)),
            network.add_input("feat", in_dtype, (B, N, fH, fW, C)),
            network.add_input("ranks_depth", trt.int32, (P,)),
            network.add_input("ranks_feat", trt.int32, (P,)),
            network.add_input("ranks_bev", trt.int32, (P,)),
            network.add_input("interval_starts", trt.int32, (I,)),
            network.add_input("interval_lengths", trt.int32, (I,)),
        ]
        fc = trt.PluginFieldCollection([
            trt.PluginField("dz", np.array([Dz], np.int32), trt.PluginFieldType.INT32),
            trt.PluginField("dy", np.array([Dy], np.int32), trt.PluginFieldType.INT32),
            trt.PluginField("dx", np.array([Dx], np.int32), trt.PluginFieldType.INT32),
            trt.PluginField("kernel", np.array([1], np.int32), trt.PluginFieldType.INT32),
        ])
        plugin = creator.create_plugin("voxel_pool", fc, trt.TensorRTPhase.BUILD)
        layer = network.add_plugin_v3(tensors, [], plugin)
        out = layer.get_output(0)
        out.name = "bev_feat"
        network.mark_output(out)
        config = builder.create_builder_config()
        if hasattr(config, "set_memory_pool_limit"):
            config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, workspace_bytes)
        try:
            plan = builder.build_serialized_network(network, config)
            ok = plan is not None
            nbytes = 0
            if ok:
                nbytes = int(getattr(plan, "nbytes", 0) or getattr(plan, "size", 0) or len(bytearray(plan)))
            return {"ok": bool(ok), "engine_bytes": nbytes}
        except Exception as e:
            return {"ok": False, "error": str(e)}

    budgets_mb = [64, 128, 256, 512, 1024]
    results = []
    for mb in budgets_mb:
        for fp16 in (False, True):
            r = build_with_workspace(mb * 1024 * 1024, fp16)
            r.update({"workspace_mb": mb, "fp16": fp16})
            results.append(r)
            print(f"[trt] workspace={mb}MB fp16={fp16} -> {r}")

    min_ok = {}
    for fp16 in (False, True):
        ok_list = [r["workspace_mb"] for r in results if r.get("ok") and r["fp16"] == fp16]
        min_ok[f"fp16_{fp16}"] = min(ok_list) if ok_list else None

    return {
        "mode": "trt_voxelpool",
        "golden": str(golden),
        "meta": {"B": B, "N": N, "D": D, "fH": fH, "fW": fW, "C": C,
                 "Dz": Dz, "Dy": Dy, "Dx": Dx, "P": P, "I": I},
        "trials": results,
        "min_workspace_mb_ok": min_ok,
        "tensorrt": getattr(trt, "__version__", "unknown"),
    }


def decide(pytorch: dict, trt: dict | None) -> dict:
    """Decision tree from 规划.md section 六."""
    w = pytorch.get("peak_allocated_gb", 99)
    # full Occ FP32 peak is the binding constraint for board choice;
    # VoxelPool alone is tiny — report both.
    trt_ws = None
    if trt and trt.get("min_workspace_mb_ok"):
        trt_ws = trt["min_workspace_mb_ok"].get("fp16_True") or trt["min_workspace_mb_ok"].get("fp16_False")
    s_gb = (trt_ws or 1024) / 1024.0
    # INT8 not measured yet — note as future headroom
    total = w + s_gb
    if w <= 6:
        rec = "Orin Nano Super 8GB（推荐默认）"
        reason = f"PyTorch peak {w}GB ≤ 6GB；INT8/TRT 后通常更低"
    elif w <= 12:
        rec = "考虑 Orin NX 16GB，或 Nano + 降分辨率/分段"
        reason = f"PyTorch peak {w}GB 在 6–12GB；完整 384×704 FP32 偏紧"
    else:
        rec = "先 Nano 做移植叙事；完整模型留 4090 对照；或 NX 16GB"
        reason = f"PyTorch peak {w}GB > 12GB"
    return {
        "pytorch_peak_gb": w,
        "trt_voxelpool_min_workspace_gb": round(s_gb, 3),
        "rough_sum_gb": round(total, 3),
        "recommendation": rec,
        "reason": reason,
        "note": "当前 peak 为 PyTorch FP32 全模；板端以 TRT FP16/INT8 重建 engine 为准，本数字只供采购下界参考。",
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pytorch", action="store_true")
    ap.add_argument("--trt", action="store_true")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--config", default="configs/bevdet_occ/bevdet-occ-r50-4d-stereo-24e_384704_camonly.py")
    ap.add_argument("--ckpt", default=str(OCCU_ROOT / "data/checkpoints/bevdet_occ/bevdet-occ-r50-4d-stereo_384704-24e.pth"))
    ap.add_argument("--ann", default="data/nuscenes/bevdetv2-nuscenes_infos_val.pkl")
    ap.add_argument("--num", type=int, default=8)
    ap.add_argument("--golden", default=str(OCCU_ROOT / "tests/golden/real_val_median"))
    ap.add_argument("--out", default=str(OCCU_ROOT / "evidence/M3/b7_memory.json"))
    args = ap.parse_args()
    if args.all:
        args.pytorch = args.trt = True
    if not args.pytorch and not args.trt:
        args.pytorch = True

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    report = {"stamp": stamp}
    if args.pytorch:
        report["pytorch"] = profile_pytorch(args)
        print(json.dumps(report["pytorch"], indent=2))
    if args.trt:
        report["trt"] = profile_trt(args)
        print(json.dumps(report["trt"], indent=2))
    if "pytorch" in report:
        report["decision"] = decide(report["pytorch"], report.get("trt"))
        print(json.dumps(report["decision"], indent=2))

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2))
    (out.parent / f"b7_memory_{stamp}.json").write_text(json.dumps(report, indent=2))
    # human summary
    md = out.parent / "B7_MEMORY.md"
    d = report.get("decision", {})
    md.write_text(
        f"# B7 显存 / workspace 粗测\n\n"
        f"- stamp: {stamp}\n"
        f"- PyTorch peak allocated: **{report.get('pytorch', {}).get('peak_allocated_gb')} GB**\n"
        f"- PyTorch peak reserved: {report.get('pytorch', {}).get('peak_reserved_gb')} GB\n"
        f"- TRT VoxelPool min workspace: {d.get('trt_voxelpool_min_workspace_gb')} GB\n"
        f"- **采购建议**: {d.get('recommendation')}\n"
        f"- 理由: {d.get('reason')}\n"
        f"- 备注: {d.get('note')}\n"
        f"- 原始 JSON: `{out.name}`\n"
    )
    print("B7_DONE", out)


if __name__ == "__main__":
    main()
