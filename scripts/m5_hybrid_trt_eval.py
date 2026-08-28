#!/usr/bin/env python3
"""M5 hybrid Occ chain — phase B (occudeploy env).

Consumes dumps from ``m5_hybrid_occ_pipeline.py``:

  - ONNX/TensorRT Stereo DepthNet CNN vs PyTorch (host cost volume boundary)
  - TRT VoxelPool plugin vs torch pool golden (per-frame P/I static engine)
  - TRT seg_bev_encoder_occ vs dumped torch occ logits

Usage::
  conda activate occudeploy
  python scripts/m5_hybrid_trt_eval.py
"""
from __future__ import annotations

import argparse
import ctypes
import json
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import onnxruntime as ort
import tensorrt as trt
import torch

OCCU_ROOT = Path(__file__).resolve().parents[1]
_TRT_STREAM = None


def trt_stream():
    global _TRT_STREAM
    if _TRT_STREAM is None:
        _TRT_STREAM = torch.cuda.Stream()
    return _TRT_STREAM


def max_err(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.max(np.abs(a.astype(np.float64) - b.astype(np.float64))))


def relative_rms(a: np.ndarray, b: np.ndarray) -> float:
    ref = a.astype(np.float64)
    diff = b.astype(np.float64) - ref
    denom = np.sqrt(np.mean(ref * ref))
    return float(np.sqrt(np.mean(diff * diff)) / max(denom, 1e-12))


def load_f32(path: Path) -> np.ndarray:
    shape = tuple(int(x) for x in path.with_suffix(".shape.txt").read_text().split(","))
    return np.frombuffer(path.read_bytes(), dtype="<f4").reshape(shape).copy()


def load_i32(path: Path) -> np.ndarray:
    shape = tuple(int(x) for x in path.with_suffix(".shape.txt").read_text().split(","))
    return np.frombuffer(path.read_bytes(), dtype="<i4").reshape(shape).copy()


def cuda_time_ms(fn, warmup=5, iters=30):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) * 1000.0 / iters


def build_onnx_engine(onnx_path: Path, engine_path: Path, logger):
    builder = trt.Builder(logger)
    network = builder.create_network(0)
    parser = trt.OnnxParser(network, logger)
    if not parser.parse(onnx_path.read_bytes()):
        errors = [str(parser.get_error(i)) for i in range(parser.num_errors)]
        raise RuntimeError("DepthNet ONNX parse failed:\n" + "\n".join(errors))
    config = builder.create_builder_config()
    if hasattr(config, "set_memory_pool_limit"):
        config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 2 << 30)
    plan = builder.build_serialized_network(network, config)
    if plan is None:
        raise RuntimeError("DepthNet engine build failed")
    blob = bytes(plan)
    engine_path.parent.mkdir(parents=True, exist_ok=True)
    engine_path.write_bytes(blob)
    engine = trt.Runtime(logger).deserialize_cuda_engine(blob)
    return engine, len(blob)


def run_depthnet(engine, img_feat, mlp_input, cost_volume, out_shape):
    torch.cuda.nvtx.range_push("depthnet_cnn_trt")
    ctx = engine.create_execution_context()
    out = torch.empty(out_shape, device=img_feat.device, dtype=torch.float32)
    ctx.set_tensor_address("img_feat", img_feat.contiguous().data_ptr())
    ctx.set_tensor_address("mlp_input", mlp_input.contiguous().data_ptr())
    ctx.set_tensor_address("cost_volume", cost_volume.contiguous().data_ptr())
    ctx.set_tensor_address("depth_context", out.data_ptr())
    stream = trt_stream()
    stream.wait_stream(torch.cuda.current_stream())
    assert ctx.execute_async_v3(stream.cuda_stream)
    stream.synchronize()
    torch.cuda.nvtx.range_pop()
    return out


def run_preprocess(engine, bev_pool):
    torch.cuda.nvtx.range_push("pre_process_trt")
    ctx = engine.create_execution_context()
    out = torch.empty_like(bev_pool)
    ctx.set_tensor_address(
        "bev_pool", bev_pool.contiguous().data_ptr())
    ctx.set_tensor_address("bev_preprocessed", out.data_ptr())
    stream = trt_stream()
    stream.wait_stream(torch.cuda.current_stream())
    assert ctx.execute_async_v3(stream.cuda_stream)
    stream.synchronize()
    torch.cuda.nvtx.range_pop()
    return out


def build_pool_engine(meta: dict, kernel: int, logger):
    B, N, D = meta["B"], meta["N"], meta["D"]
    fH, fW, C = meta["fH"], meta["fW"], meta["C"]
    Z, Y, X = meta["Z"], meta["Y"], meta["X"]
    P, I = meta["P"], meta["I"]

    builder = trt.Builder(logger)
    network = builder.create_network(0)
    tensors = [
        network.add_input("depth", trt.float32, (B, N, D, fH, fW)),
        network.add_input("feat", trt.float32, (B, N, fH, fW, C)),
        network.add_input("ranks_depth", trt.int32, (P,)),
        network.add_input("ranks_feat", trt.int32, (P,)),
        network.add_input("ranks_bev", trt.int32, (P,)),
        network.add_input("interval_starts", trt.int32, (I,)),
        network.add_input("interval_lengths", trt.int32, (I,)),
    ]
    creator = trt.get_plugin_registry().get_creator("VoxelPool", "1", "occudeploy")
    if creator is None:
        raise RuntimeError("VoxelPool creator not registered")
    fc = trt.PluginFieldCollection([
        trt.PluginField("dz", np.array([Z], np.int32), trt.PluginFieldType.INT32),
        trt.PluginField("dy", np.array([Y], np.int32), trt.PluginFieldType.INT32),
        trt.PluginField("dx", np.array([X], np.int32), trt.PluginFieldType.INT32),
        trt.PluginField("kernel", np.array([kernel], np.int32), trt.PluginFieldType.INT32),
    ])
    plugin = creator.create_plugin("voxel_pool", fc, trt.TensorRTPhase.BUILD)
    layer = network.add_plugin_v3(tensors, [], plugin)
    out = layer.get_output(0)
    out.name = "bev_feat"
    network.mark_output(out)
    config = builder.create_builder_config()
    if hasattr(config, "set_memory_pool_limit"):
        config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 << 30)
    plan = builder.build_serialized_network(network, config)
    if plan is None:
        raise RuntimeError(f"VoxelPool engine build failed for P={P} I={I}")
    blob = bytes(plan)
    eng = trt.Runtime(logger).deserialize_cuda_engine(blob)
    return eng, blob


def pool_profile_key(meta):
    return (
        meta["B"], meta["N"], meta["D"], meta["fH"], meta["fW"],
        meta["C"], meta["Z"], meta["Y"], meta["X"], meta["P"], meta["I"])


def run_pool(engine, depth, feat_bnhwc, ranks, out_bzyxc):
    torch.cuda.nvtx.range_push("voxel_pool_trt")
    ctx = engine.create_execution_context()
    bufs = {
        "depth": depth,
        "feat": feat_bnhwc,
        "ranks_depth": ranks["ranks_depth"],
        "ranks_feat": ranks["ranks_feat"],
        "ranks_bev": ranks["ranks_bev"],
        "interval_starts": ranks["interval_starts"],
        "interval_lengths": ranks["interval_lengths"],
        "bev_feat": out_bzyxc,
    }
    for k, t in bufs.items():
        ctx.set_tensor_address(k, t.data_ptr())
    stream = trt_stream()
    stream.wait_stream(torch.cuda.current_stream())
    assert ctx.execute_async_v3(stream.cuda_stream)
    stream.synchronize()
    torch.cuda.nvtx.range_pop()
    return out_bzyxc


def run_bev(engine, bev_pack):
    torch.cuda.nvtx.range_push("bev_occ_trt")
    ctx = engine.create_execution_context()
    out = torch.empty((1, 200, 200, 16, 18), device=bev_pack.device, dtype=torch.float32)
    ctx.set_tensor_address("bev_feat", bev_pack.contiguous().float().data_ptr())
    ctx.set_tensor_address("occ_logits", out.data_ptr())
    stream = trt_stream()
    stream.wait_stream(torch.cuda.current_stream())
    assert ctx.execute_async_v3(stream.cuda_stream)
    stream.synchronize()
    torch.cuda.nvtx.range_pop()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump-dir", default=str(OCCU_ROOT / "export/hybrid_io"))
    ap.add_argument("--engines-dir", default=str(OCCU_ROOT / "export/engines"))
    ap.add_argument("--plugin", default=str(
        OCCU_ROOT / "build/x86-release/plugins/voxel_pool_v3/libvoxel_pool_v3_plugin.so"))
    ap.add_argument("--evidence", default=str(OCCU_ROOT / "evidence/M5"))
    ap.add_argument("--output-stem", default="hybrid_occ_pipeline")
    ap.add_argument("--depthnet-onnx", default=str(
        OCCU_ROOT / "export/artifacts/seg_depthnet_stereo_cnn_fp32.onnx"))
    ap.add_argument("--depthnet-engine", default=str(
        OCCU_ROOT / "export/engines/seg_depthnet_stereo_cnn_fp32.engine"))
    ap.add_argument("--preprocess-onnx", default=str(
        OCCU_ROOT / "export/artifacts/seg_pre_process_fp32.onnx"))
    ap.add_argument("--preprocess-engine", default=str(
        OCCU_ROOT / "export/engines/seg_pre_process_fp32.engine"))
    ap.add_argument("--depthnet-tol", type=float, default=5e-2)
    ap.add_argument("--depthnet-rel-rms-tol", type=float, default=5e-4)
    ap.add_argument("--ort-frames", type=int, default=2)
    ap.add_argument("--max-frames", type=int, default=0,
                    help="0 means all dumped frames")
    ap.add_argument("--reuse-engines", action="store_true",
                    help="deserialize existing DepthNet/preprocess engines")
    ap.add_argument("--kernel", type=int, default=1, choices=[0, 1])
    ap.add_argument("--pool-tol", type=float, default=5e-3)
    # M4 ORT↔TRT bev ~1e-2; hybrid torch↔TRT ~3e-2. Semantic gate = argmax agree.
    ap.add_argument("--occ-tol", type=float, default=1e-1)
    ap.add_argument("--agree-tol", type=float, default=0.998)
    args = ap.parse_args()

    dump_root = Path(args.dump_dir)
    assert dump_root.exists(), dump_root
    ctypes.CDLL(args.plugin, mode=ctypes.RTLD_GLOBAL)
    logger = trt.Logger(trt.Logger.WARNING)

    depthnet_onnx = Path(args.depthnet_onnx)
    assert depthnet_onnx.exists(), depthnet_onnx
    preprocess_onnx = Path(args.preprocess_onnx)
    assert preprocess_onnx.exists(), preprocess_onnx
    if args.reuse_engines:
        depth_path = Path(args.depthnet_engine)
        preprocess_path = Path(args.preprocess_engine)
        assert depth_path.exists(), depth_path
        assert preprocess_path.exists(), preprocess_path
        runtime = trt.Runtime(logger)
        depthnet_engine = runtime.deserialize_cuda_engine(
            depth_path.read_bytes())
        preprocess_engine = runtime.deserialize_cuda_engine(
            preprocess_path.read_bytes())
        depthnet_engine_bytes = depth_path.stat().st_size
        preprocess_engine_bytes = preprocess_path.stat().st_size
    else:
        depthnet_engine, depthnet_engine_bytes = build_onnx_engine(
            depthnet_onnx, Path(args.depthnet_engine), logger)
        preprocess_engine, preprocess_engine_bytes = build_onnx_engine(
            preprocess_onnx, Path(args.preprocess_engine), logger)
    ort_session = None
    if args.ort_frames > 0:
        ort_session = ort.InferenceSession(
            str(depthnet_onnx), providers=["CPUExecutionProvider"])
    print(
        f"[engine] wrote {args.depthnet_engine} "
        f"({depthnet_engine_bytes} bytes)")
    print(
        f"[engine] wrote {args.preprocess_engine} "
        f"({preprocess_engine_bytes} bytes)")

    bev_path = Path(args.engines_dir) / "seg_bev_encoder_occ_fp32.engine"
    assert bev_path.exists(), bev_path
    bev_engine = trt.Runtime(logger).deserialize_cuda_engine(bev_path.read_bytes())

    frame_dirs = sorted(dump_root.glob("frame_*"))
    assert frame_dirs, f"no frames in {dump_root}"
    if args.max_frames > 0:
        frame_dirs = frame_dirs[:args.max_frames]

    results = []
    engine_cache = {}  # (P,I,C,...) -> engine
    saved_engine = False
    if args.reuse_engines and args.kernel == 1:
        pool_path = (
            Path(args.engines_dir) / "voxel_pool_hybrid_fp32.engine")
        pool_meta_path = (
            Path(args.engines_dir) / "voxel_pool_hybrid_fp32.meta.json")
        if pool_path.exists() and pool_meta_path.exists():
            pool_meta = json.loads(pool_meta_path.read_text())
            pool_engine = trt.Runtime(logger).deserialize_cuda_engine(
                pool_path.read_bytes())
            engine_cache[pool_profile_key(pool_meta)] = (
                pool_engine, pool_path.read_bytes())
            saved_engine = True
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    for fdir in frame_dirs:
        fmeta = json.loads((fdir / "frame_meta.json").read_text())
        occ_torch = load_f32(fdir / "occ_logits_torch.bin")

        pool_recs = []
        depthnet_recs = []
        preprocessed = []
        preprocess_ms = []
        for pdir in sorted(fdir.glob("pool_*")):
            meta = json.loads((pdir / "meta.json").read_text())
            ddir = fdir / f"depthnet_{meta['tag']}"
            assert ddir.exists(), ddir
            img_np = load_f32(ddir / "img_feat.bin")
            mlp_np = load_f32(ddir / "mlp_input.bin")
            cost_np = load_f32(ddir / "cost_volume.bin")
            depth_context_ref = load_f32(
                ddir / "depth_context_torch.bin")
            img = torch.from_numpy(img_np).cuda()
            mlp = torch.from_numpy(mlp_np).cuda()
            cost = torch.from_numpy(cost_np).cuda()
            out_shape = tuple(depth_context_ref.shape)
            t_depthnet = cuda_time_ms(
                lambda: run_depthnet(
                    depthnet_engine, img, mlp, cost, out_shape),
                3, 20)
            depth_context_trt = run_depthnet(
                depthnet_engine, img, mlp, cost, out_shape)
            depth_context_np = depth_context_trt.cpu().numpy()
            depth_trt_err = max_err(
                depth_context_ref, depth_context_np)
            depth_trt_rel_rms = relative_rms(
                depth_context_ref, depth_context_np)

            ort_err = None
            ort_rel_rms = None
            if len(depthnet_recs) + 2 * len(results) < args.ort_frames:
                assert ort_session is not None
                ort_out = ort_session.run(None, {
                    "img_feat": img_np,
                    "mlp_input": mlp_np,
                    "cost_volume": cost_np,
                })[0]
                ort_err = max_err(depth_context_ref, ort_out)
                ort_rel_rms = relative_rms(
                    depth_context_ref, ort_out)

            D, C = meta["D"], meta["C"]
            B, N, fH, fW = (
                meta["B"], meta["N"], meta["fH"], meta["fW"])
            depth_from_trt = depth_context_trt[:, :D].softmax(dim=1)
            feat_from_trt = depth_context_trt[:, D:D + C]
            depth_from_trt = depth_from_trt.view(B, N, D, fH, fW)
            feat_from_trt = feat_from_trt.view(B, N, C, fH, fW)

            key = pool_profile_key(meta)
            if key not in engine_cache:
                eng, blob = build_pool_engine(meta, args.kernel, logger)
                engine_cache[key] = (eng, blob)
                if not saved_engine:
                    out_eng = (
                        Path(args.engines_dir)
                        / f"voxel_pool_hybrid_k{args.kernel}_fp32.engine")
                    out_eng.write_bytes(blob)
                    (
                        Path(args.engines_dir)
                        / f"voxel_pool_hybrid_k{args.kernel}_fp32.meta.json"
                    ).write_text(
                        json.dumps(meta, indent=2))
                    if args.kernel == 1:
                        # Stable default used by OccPipeline.
                        (
                            Path(args.engines_dir)
                            / "voxel_pool_hybrid_fp32.engine"
                        ).write_bytes(blob)
                        (
                            Path(args.engines_dir)
                            / "voxel_pool_hybrid_fp32.meta.json"
                        ).write_text(json.dumps(meta, indent=2))
                    print(f"[engine] wrote {out_eng} P={meta['P']} I={meta['I']}")
                    saved_engine = True

            eng = engine_cache[key][0]
            # Actual hybrid path: TRT DepthNet output feeds TRT VoxelPool.
            depth = depth_from_trt
            feat = feat_from_trt.permute(0, 1, 3, 4, 2).contiguous()
            ranks = {
                "ranks_depth": torch.from_numpy(load_i32(pdir / "ranks_depth.bin")).cuda(),
                "ranks_feat": torch.from_numpy(load_i32(pdir / "ranks_feat.bin")).cuda(),
                "ranks_bev": torch.from_numpy(load_i32(pdir / "ranks_bev.bin")).cuda(),
                "interval_starts": torch.from_numpy(load_i32(pdir / "interval_starts.bin")).cuda(),
                "interval_lengths": torch.from_numpy(load_i32(pdir / "interval_lengths.bin")).cuda(),
            }
            ref = load_f32(pdir / "bev_after_pool_bzyxc.bin")
            out = torch.zeros_like(torch.from_numpy(ref)).cuda()
            t_pool = cuda_time_ms(
                lambda: run_pool(eng, depth, feat, ranks, out), 3, 20)
            got_t = run_pool(eng, depth, feat, ranks, out)
            got = got_t.cpu().numpy()
            err_pool = max_err(ref, got)
            bev_pool_bczyx = got_t.permute(
                0, 4, 1, 2, 3).contiguous()
            t_preprocess = cuda_time_ms(
                lambda: run_preprocess(
                    preprocess_engine, bev_pool_bczyx),
                3, 20)
            preprocessed.append(
                run_preprocess(preprocess_engine, bev_pool_bczyx))
            preprocess_ms.append(t_preprocess)
            pool_recs.append({
                "tag": meta["tag"],
                "P": meta["P"], "I": meta["I"],
                "pool_trt_ms": t_pool,
                "max_abs_err": err_pool,
                "pass": err_pool <= args.pool_tol,
                "preprocess_trt_ms": t_preprocess,
            })
            depthnet_recs.append({
                "tag": meta["tag"],
                "trt_ms": t_depthnet,
                "pt_vs_trt_max_abs_err": depth_trt_err,
                "pt_vs_trt_relative_rms": depth_trt_rel_rms,
                "pt_vs_ort_max_abs_err": ort_err,
                "pt_vs_ort_relative_rms": ort_rel_rms,
                "pass": (
                    depth_trt_err <= args.depthnet_tol
                    and depth_trt_rel_rms
                    <= args.depthnet_rel_rms_tol
                    and (ort_err is None
                         or (ort_err <= args.depthnet_tol
                             and ort_rel_rms
                             <= args.depthnet_rel_rms_tol))
                ),
            })

        bev = torch.cat(preprocessed, dim=1)
        t_bev = cuda_time_ms(
            lambda: run_bev(bev_engine, bev), 5, 50)
        occ_trt = run_bev(bev_engine, bev).cpu().numpy()
        err_occ = max_err(occ_torch, occ_trt)
        pred_t = occ_torch.argmax(-1)
        pred_r = occ_trt.argmax(-1)
        agree = float((pred_t == pred_r).mean())

        hybrid_core = (
            float(np.mean([d["trt_ms"] for d in depthnet_recs]))
            * len(depthnet_recs)
            +
            float(np.mean([p["pool_trt_ms"] for p in pool_recs])) * len(pool_recs)
            + float(np.sum(preprocess_ms))
            + t_bev
        )
        rec = {
            "frame": fmeta["frame"],
            "token": fmeta["token"],
            "bev_occ_trt_ms": t_bev,
            "occ_logits_max_abs_err": err_occ,
            "occ_argmax_agree": agree,
            "occ_pass": err_occ <= args.occ_tol and agree >= args.agree_tol,
            "pool": pool_recs,
            "depthnet": depthnet_recs,
            "depthnet_all_pass": all(d["pass"] for d in depthnet_recs),
            "pool_all_pass": all(p["pass"] for p in pool_recs),
            "hybrid_core_ms": hybrid_core,
            "torch_e2e_ms": fmeta.get("torch_e2e_ms"),
            "preprocess_trt_ms_sum": float(np.sum(preprocess_ms)),
            "note": "hybrid_core = sum(depthnet_trt)+sum(pool_trt)+sum(preprocess_trt)+bev_trt; excludes backbone/cost-volume/ranks",
        }
        results.append(rec)
        print(f"[frame {fmeta['frame']}] occ_err={err_occ:.3e} agree={agree:.4f} "
              f"bev_trt={t_bev:.2f}ms hybrid_core≈{hybrid_core:.2f}ms "
              f"depthnet_pass={rec['depthnet_all_pass']} "
              f"pool_pass={rec['pool_all_pass']}")

    summary = {
        "stamp": stamp,
        "phase": "B_trt_eval",
        "tensorrt": trt.__version__,
        "num_frames": len(results),
        "e2e_occupancy_approx": True,
        "e2e_occupancy_full_cpp": False,
        "chain": (
            "torch(backbone+stereo cost-volume+ranks) -> TRT DepthNet CNN "
            "-> TRT VoxelPool -> TRT pre_process+pack -> TRT(bev+occ)"
        ),
        "depthnet_boundary":
            "host pose/grid_sample cost-volume; TRT CNN after explicit cost-volume input",
        "depthnet_engine": args.depthnet_engine,
        "mean_depthnet_trt_ms": float(np.mean([
            d["trt_ms"] for r in results for d in r["depthnet"]])),
        "mean_depthnet_pt_vs_trt_max_abs_err": float(np.mean([
            d["pt_vs_trt_max_abs_err"]
            for r in results for d in r["depthnet"]])),
        "mean_depthnet_pt_vs_trt_relative_rms": float(np.mean([
            d["pt_vs_trt_relative_rms"]
            for r in results for d in r["depthnet"]])),
        "mean_occ_logits_max_abs_err": float(np.mean([r["occ_logits_max_abs_err"] for r in results])),
        "mean_argmax_agree": float(np.mean([r["occ_argmax_agree"] for r in results])),
        "mean_bev_occ_trt_ms": float(np.mean([r["bev_occ_trt_ms"] for r in results])),
        "mean_hybrid_core_ms": float(np.mean([r["hybrid_core_ms"] for r in results])),
        "all_occ_pass": all(r["occ_pass"] for r in results),
        "all_pool_pass": all(r["pool_all_pass"] for r in results),
        "all_depthnet_pass": all(r["depthnet_all_pass"] for r in results),
        "unique_pool_profiles": len(engine_cache),
        "frames": results,
    }
    ev = Path(args.evidence)
    ev.mkdir(parents=True, exist_ok=True)
    out = ev / f"{args.output_stem}.json"
    out.write_text(json.dumps(summary, indent=2))
    (ev / f"{args.output_stem}_{stamp}.json").write_text(
        json.dumps(summary, indent=2))
    # merge phase A timing if present
    phase_a = ev / "hybrid_phase_a.json"
    if phase_a.exists():
        a = json.loads(phase_a.read_text())
        summary["phase_a_mean_torch_e2e_ms"] = a.get("mean_torch_e2e_ms")
        out.write_text(json.dumps(summary, indent=2))

    print(json.dumps({k: summary[k] for k in summary if k != "frames"}, indent=2))
    print("HYBRID_PHASE_B_DONE", out)
    if not (summary["all_occ_pass"] and summary["all_pool_pass"]
            and summary["all_depthnet_pass"]):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
