#!/usr/bin/env python3
"""Locate the first TRT segment that produces NaN/Inf vs hybrid_io dump.

  python scripts/m9_bisect_nan.py \
    --engines-dir export/engines_m9/fp16 \
    --frame export/hybrid_io/frame_0001 \
    --plugin build/jetson-release/plugins/voxel_pool_v3/libvoxel_pool_v3_plugin.so \
    --stages voxel,preprocess,bev
"""
from __future__ import annotations

import argparse
import ctypes
import json
from pathlib import Path

import numpy as np
import tensorrt as trt
import torch


def load_f32(path: Path) -> np.ndarray:
    shape = tuple(
        int(part) for part in path.with_suffix(".shape.txt").read_text().split(",")
    )
    return np.frombuffer(path.read_bytes(), dtype="<f4").reshape(shape).copy()


def load_i32(path: Path) -> np.ndarray:
    shape = tuple(
        int(part) for part in path.with_suffix(".shape.txt").read_text().split(",")
    )
    return np.frombuffer(path.read_bytes(), dtype="<i4").reshape(shape).copy()


def report(name: str, got: np.ndarray, ref: np.ndarray | None) -> dict:
    flat = got.astype(np.float32).reshape(-1)
    finite = bool(np.isfinite(flat).all())
    payload = {
        "name": name,
        "finite": finite,
        "nan": int(np.isnan(flat).sum()),
        "inf": int(np.isinf(flat).sum()),
        "abs_max": None if not finite else float(np.max(np.abs(flat))),
        "max_abs_vs_dump": None,
    }
    if ref is not None and finite and ref.size == got.size:
        payload["max_abs_vs_dump"] = float(
            np.max(np.abs(got.astype(np.float64) - ref.astype(np.float64)))
        )
    print(json.dumps(payload, indent=2), flush=True)
    return payload


def trt_dtype_to_torch(dtype):
    mapping = {
        trt.float32: torch.float32,
        trt.float16: torch.float16,
        trt.int8: torch.int8,
        trt.int32: torch.int32,
        trt.int64: torch.int64,
    }
    if dtype not in mapping:
        raise TypeError(f"unsupported TensorRT dtype {dtype}")
    return mapping[dtype]


def load_plugin(plugin: Path) -> None:
    ctypes.CDLL(str(plugin), mode=ctypes.RTLD_GLOBAL)


def run_engine(
    engine_path: Path,
    feeds: dict[str, np.ndarray],
) -> dict[str, np.ndarray]:
    logger = trt.Logger(trt.Logger.WARNING)
    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(engine_path.read_bytes())
    if engine is None:
        raise RuntimeError(f"cannot deserialize {engine_path}")
    context = engine.create_execution_context()
    if context is None:
        raise RuntimeError(f"createExecutionContext failed: {engine_path}")
    for name, array in feeds.items():
        shape = tuple(int(dim) for dim in array.shape)
        if any(int(dim) < 0 for dim in context.get_tensor_shape(name)):
            if not context.set_input_shape(name, shape):
                raise RuntimeError(f"set_input_shape failed: {name}={shape}")
    tensors = {}
    stream = torch.cuda.Stream()
    for index in range(engine.num_io_tensors):
        name = engine.get_tensor_name(index)
        dtype = trt_dtype_to_torch(engine.get_tensor_dtype(name))
        mode = engine.get_tensor_mode(name)
        if mode == trt.TensorIOMode.INPUT:
            tensor = torch.from_numpy(np.ascontiguousarray(feeds[name])).to(
                device="cuda", dtype=dtype
            )
        else:
            shape = tuple(int(dim) for dim in context.get_tensor_shape(name))
            if any(dim < 0 for dim in shape):
                raise RuntimeError(f"unresolved output shape {name}={shape}")
            tensor = torch.empty(shape, device="cuda", dtype=dtype)
        tensors[name] = tensor.contiguous()
        if not context.set_tensor_address(name, tensors[name].data_ptr()):
            raise RuntimeError(f"cannot bind {name}")
    if not context.execute_async_v3(stream.cuda_stream):
        raise RuntimeError(f"enqueue failed: {engine_path}")
    stream.synchronize()
    outputs = {}
    for name, tensor in tensors.items():
        if engine.get_tensor_mode(name) == trt.TensorIOMode.OUTPUT:
            outputs[name] = tensor.detach().float().cpu().numpy()
    return outputs


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--engines-dir", type=Path, required=True)
    parser.add_argument("--frame", type=Path, required=True)
    parser.add_argument(
        "--plugin",
        type=Path,
        default=Path(
            "build/jetson-release/plugins/voxel_pool_v3/libvoxel_pool_v3_plugin.so"
        ),
    )
    parser.add_argument(
        "--stages",
        default="voxel,preprocess,bev",
        help="comma list: encoder,stereo_ref,depthnet,voxel,preprocess,bev",
    )
    args = parser.parse_args()
    stages = {item.strip() for item in args.stages.split(",") if item.strip()}
    frame = args.frame
    engines = args.engines_dir
    inputs = frame / "inputs"
    pool = frame / "pool_key"

    if stages & {"voxel", "preprocess", "bev"}:
        load_plugin(args.plugin)

    if "encoder" in stages:
        encoder = run_engine(
            engines / "seg_img_encoder_stereo_main_fp32.engine",
            {"images": load_f32(inputs / "images_frame_1.bin")},
        )
        report(
            "encoder.img_feat",
            encoder["img_feat"],
            load_f32(inputs / "img_feat_frame_1.bin"),
        )
        report(
            "encoder.stereo_feat",
            encoder["stereo_feat"],
            load_f32(inputs / "stereo_feat_frame_1.bin"),
        )
        del encoder
        torch.cuda.empty_cache()

    if "stereo_ref" in stages:
        ref = run_engine(
            engines / "seg_stereo_ref_fp32.engine",
            {"images": load_f32(inputs / "images_frame_2.bin")},
        )
        report(
            "stereo_ref.stereo_feat",
            ref["stereo_feat"],
            load_f32(inputs / "stereo_feat_frame_2.bin"),
        )
        del ref
        torch.cuda.empty_cache()

    if "depthnet" in stages:
        depth = run_engine(
            engines / "seg_depthnet_stereo_deploy_fp32.engine",
            {
                "img_feat": load_f32(frame / "depthnet_key/img_feat.bin"),
                "mlp_input": load_f32(frame / "depthnet_key/mlp_input.bin"),
                "cost_volume": load_f32(frame / "depthnet_key/cost_volume.bin"),
            },
        )
        report("depthnet.depth", depth["depth"], load_f32(pool / "depth.bin"))
        feat_name = "feat_bnhwc" if "feat_bnhwc" in depth else next(
            name for name in depth if name != "depth"
        )
        feat_ref = pool / "feat_bnhwc.bin"
        report(
            f"depthnet.{feat_name}",
            depth[feat_name],
            load_f32(feat_ref) if feat_ref.is_file() else None,
        )
        del depth
        torch.cuda.empty_cache()

    if "voxel" in stages:
        voxel = run_engine(
            engines / "voxel_pool_dynamic_fp32.engine",
            {
                "depth": load_f32(pool / "depth.bin"),
                "feat": load_f32(pool / "feat_bnhwc.bin"),
                "ranks_depth": load_i32(pool / "ranks_depth.bin"),
                "ranks_feat": load_i32(pool / "ranks_feat.bin"),
                "ranks_bev": load_i32(pool / "ranks_bev.bin"),
                "interval_starts": load_i32(pool / "interval_starts.bin"),
                "interval_lengths": load_i32(pool / "interval_lengths.bin"),
            },
        )
        report(
            "voxel.bev_feat",
            voxel["bev_feat"],
            load_f32(pool / "bev_after_pool_bzyxc.bin"),
        )
        del voxel
        torch.cuda.empty_cache()

    if "preprocess" in stages:
        pre = run_engine(
            engines / "seg_pre_process_fp32.engine",
            {"bev_pool": load_f32(pool / "bev_after_pool_bczyx.bin")},
        )
        out_name = (
            "bev_preprocessed"
            if "bev_preprocessed" in pre
            else next(iter(pre))
        )
        report(
            f"preprocess.{out_name}",
            pre[out_name],
            load_f32(pool / "bev_after_preprocess_bczyx.bin"),
        )
        del pre
        torch.cuda.empty_cache()

    if "bev" in stages:
        bev = run_engine(
            engines / "seg_bev_encoder_occ_fp32.engine",
            {"bev_feat": load_f32(frame / "bev_pack.bin")},
        )
        out_name = "occ_logits" if "occ_logits" in bev else next(iter(bev))
        report(
            f"bev.{out_name}",
            bev[out_name],
            load_f32(frame / "occ_logits_torch.bin"),
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
