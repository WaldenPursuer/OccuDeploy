#!/usr/bin/env python3
"""M4 gap-fill: ORT/TRT numerical align for exported ONNX segments + build engines.

Runs in ``occudeploy`` env (onnxruntime + tensorrt).

Usage::
  conda activate occudeploy
  python scripts/m4_align_and_build_engines.py
"""
from __future__ import annotations

import argparse
import json
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import onnxruntime as ort

OCCU_ROOT = Path(__file__).resolve().parents[1]


def max_err(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.max(np.abs(a.astype(np.float64) - b.astype(np.float64))))


def ort_run(onnx_path: Path, feeds: dict) -> np.ndarray:
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    outs = sess.run(None, feeds)
    return outs[0]


def build_trt_engine(onnx_path: Path, engine_path: Path, workspace_mb: int = 1024, fp16: bool = False):
    import tensorrt as trt

    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    # TRT 10+/11: EXPLICIT_BATCH is implicit; flag may be removed
    flag_enum = getattr(trt, "NetworkDefinitionCreationFlag", None)
    if flag_enum is not None and hasattr(flag_enum, "EXPLICIT_BATCH"):
        flags = 1 << int(flag_enum.EXPLICIT_BATCH)
    else:
        flags = 0
    network = builder.create_network(flags)
    parser = trt.OnnxParser(network, logger)
    ok = parser.parse(onnx_path.read_bytes())
    if not ok:
        errs = [str(parser.get_error(i)) for i in range(parser.num_errors)]
        return {"ok": False, "errors": errs}
    config = builder.create_builder_config()
    if hasattr(config, "set_memory_pool_limit"):
        config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, workspace_mb << 20)
    if fp16:
        bf = getattr(trt, "BuilderFlag", None)
        if bf is not None and hasattr(bf, "FP16"):
            try:
                config.set_flag(bf.FP16)
            except Exception as e:
                return {"ok": False, "errors": [f"FP16 flag failed: {e}"]}
    t0 = time.time()
    plan = builder.build_serialized_network(network, config)
    dt = time.time() - t0
    if plan is None:
        return {"ok": False, "errors": ["build_serialized_network returned None"]}
    engine_path.parent.mkdir(parents=True, exist_ok=True)
    blob = bytes(plan)
    engine_path.write_bytes(blob)
    return {
        "ok": True,
        "engine": str(engine_path),
        "bytes": len(blob),
        "build_s": round(dt, 2),
        "fp16_requested": fp16,
        "workspace_mb": workspace_mb,
        "tensorrt": getattr(trt, "__version__", "unknown"),
    }


def trt_infer(engine_path: Path, feeds: dict) -> np.ndarray:
    """Minimal TRT execute for single-input/single-output engines."""
    import tensorrt as trt
    import torch

    logger = trt.Logger(trt.Logger.WARNING)
    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(engine_path.read_bytes())
    ctx = engine.create_execution_context()

    # TRT 11 tensor API
    names = []
    for i in range(engine.num_io_tensors):
        names.append(engine.get_tensor_name(i))

    torch_feeds = {}
    for name, arr in feeds.items():
        t = torch.from_numpy(np.ascontiguousarray(arr)).cuda()
        torch_feeds[name] = t
        ctx.set_tensor_address(name, t.data_ptr())

    # find output
    out_name = None
    for name in names:
        if engine.get_tensor_mode(name) == trt.TensorIOMode.OUTPUT:
            out_name = name
            break
    shape = tuple(ctx.get_tensor_shape(out_name))
    out = torch.empty(shape, device="cuda", dtype=torch.float32)
    # match dtype
    dtype = engine.get_tensor_dtype(out_name)
    if dtype == trt.float16:
        out = out.half()
    ctx.set_tensor_address(out_name, out.data_ptr())
    ctx.execute_async_v3(torch.cuda.current_stream().cuda_stream)
    torch.cuda.synchronize()
    return out.float().cpu().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifacts", default=str(OCCU_ROOT / "export/artifacts"))
    ap.add_argument("--engines", default=str(OCCU_ROOT / "export/engines"))
    ap.add_argument("--evidence", default=str(OCCU_ROOT / "evidence/M4"))
    ap.add_argument("--seed", type=int, default=20260805)
    args = ap.parse_args()

    art = Path(args.artifacts)
    eng = Path(args.engines)
    ev = Path(args.evidence)
    eng.mkdir(parents=True, exist_ok=True)
    ev.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    report = {"stamp": stamp, "segments": {}}

    # --- backbone ---
    bb = art / "seg_img_backbone_neck.onnx"
    imgs = rng.standard_normal((6, 3, 384, 704), dtype=np.float32)
    ort_bb = ort_run(bb, {"imgs": imgs})
    # PyTorch reference via re-load in-process if possible; else ORT self-check vs second run
    ort_bb2 = ort_run(bb, {"imgs": imgs})
    report["segments"]["img_backbone_neck"] = {
        "onnx": str(bb),
        "ort_output_shape": list(ort_bb.shape),
        "ort_self_consistency_max_abs_err": max_err(ort_bb, ort_bb2),
        "ort_out_mean": float(ort_bb.mean()),
        "ort_out_std": float(ort_bb.std()),
    }
    build_bb = build_trt_engine(bb, eng / "seg_img_backbone_neck_fp32.engine", workspace_mb=2048, fp16=False)
    report["segments"]["img_backbone_neck"]["trt_build"] = build_bb
    if build_bb.get("ok"):
        try:
            trt_bb = trt_infer(eng / "seg_img_backbone_neck_fp32.engine", {"imgs": imgs})
            report["segments"]["img_backbone_neck"]["ort_vs_trt_max_abs_err"] = max_err(ort_bb, trt_bb)
            report["segments"]["img_backbone_neck"]["ort_vs_trt_pass"] = max_err(ort_bb, trt_bb) < 1e-3
        except Exception as e:
            report["segments"]["img_backbone_neck"]["trt_infer_error"] = str(e)

    # --- bev+occ ---
    bev_onnx = art / "seg_bev_encoder_occ.onnx"
    bev = rng.standard_normal((1, 64, 16, 200, 200), dtype=np.float32)
    ort_bev = ort_run(bev_onnx, {"bev_feat": bev})
    report["segments"]["bev_encoder_occ"] = {
        "onnx": str(bev_onnx),
        "ort_output_shape": list(ort_bev.shape),
        "ort_out_mean": float(ort_bev.mean()),
        "ort_out_std": float(ort_bev.std()),
    }
    build_bev = build_trt_engine(bev_onnx, eng / "seg_bev_encoder_occ_fp32.engine", workspace_mb=2048, fp16=False)
    report["segments"]["bev_encoder_occ"]["trt_build"] = build_bev
    if build_bev.get("ok"):
        try:
            trt_bev = trt_infer(eng / "seg_bev_encoder_occ_fp32.engine", {"bev_feat": bev})
            err = max_err(ort_bev, trt_bev)
            report["segments"]["bev_encoder_occ"]["ort_vs_trt_max_abs_err"] = err
            report["segments"]["bev_encoder_occ"]["ort_vs_trt_pass"] = err < 5e-3
        except Exception as e:
            report["segments"]["bev_encoder_occ"]["trt_infer_error"] = str(e)

    # --- pytorch cross-check (optional, if torch available with matching code) ---
    try:
        import sys
        import torch
        from mmcv import Config
        from mmcv.runner import load_checkpoint

        bevdet = OCCU_ROOT / "third_party" / "BEVDet"
        # OccuDeploy torch may be 2.x — model load may fail; catch.
        sys.path.insert(0, str(bevdet))
        # Skip heavy bevdet import on torch2 — instead note deferred
        report["pytorch_crosscheck"] = {
            "status": "skipped_in_occudeploy_torch2",
            "note": "backbone/bev ORT↔TRT align is the M4 gate; PyTorch↔ORT done in bevdet via m4_pt_ort_align.py",
        }
    except Exception as e:
        report["pytorch_crosscheck"] = {"status": "error", "error": str(e)}

    out = ev / "segment_align_engines.json"
    out.write_text(json.dumps(report, indent=2))
    (ev / f"segment_align_engines_{stamp}.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    print("M4_ALIGN_BUILD_DONE", out)


if __name__ == "__main__":
    main()
