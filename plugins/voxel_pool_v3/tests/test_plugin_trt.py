"""VoxelPool IPluginV3 插件的 TensorRT 集成测试。

构建一个只含该插件的 engine，馈入 golden 输入，与参考输出对照。

用法：
    python plugins/voxel_pool_v3/tests/test_plugin_trt.py \
        --plugin build/x86-release/plugins/voxel_pool_v3/libvoxel_pool_v3_plugin.so \
        --golden tests/golden/bevpool_small [--fp16] [--kernel 0|1]

退出码：0 通过，1 失败。
"""

from __future__ import annotations

import argparse
import ctypes
import json
import pathlib
import sys

import numpy as np
import tensorrt as trt
import torch


def load_case(golden: pathlib.Path):
    meta = [int(x) for x in (golden / "meta.txt").read_text().split()]
    B, N, D, fH, fW, C, Dz, Dy, Dx, P, I, _seed = meta

    def rd(name, dtype, shape):
        a = np.frombuffer((golden / name).read_bytes(), dtype=dtype)
        return a.reshape(shape).copy()

    return {
        "dims": dict(B=B, N=N, D=D, fH=fH, fW=fW, C=C, Dz=Dz, Dy=Dy, Dx=Dx,
                     P=P, I=I),
        "depth": rd("depth_fp32.bin", "<f4", (B, N, D, fH, fW)),
        "feat": rd("feat_fp32.bin", "<f4", (B, N, fH, fW, C)),
        "ranks_depth": rd("ranks_depth_i32.bin", "<i4", (P,)),
        "ranks_feat": rd("ranks_feat_i32.bin", "<i4", (P,)),
        "ranks_bev": rd("ranks_bev_i32.bin", "<i4", (P,)),
        "interval_starts": rd("interval_starts_i32.bin", "<i4", (I,)),
        "interval_lengths": rd("interval_lengths_i32.bin", "<i4", (I,)),
        "out_ref": rd("out_ref_fp32.bin", "<f4", (B, Dz, Dy, Dx, C)),
    }


def build_engine(case, fp16: bool, kernel: int, logger) -> trt.ICudaEngine:
    d = case["dims"]
    builder = trt.Builder(logger)
    # TensorRT 11 移除 BuilderFlag.FP16：精度由强类型网络的张量 dtype 决定
    flags = 0
    if fp16:
        flags = 1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED)
    network = builder.create_network(flags)

    in_dtype = trt.float16 if fp16 else trt.float32
    tensors = [
        network.add_input("depth", in_dtype,
                          (d["B"], d["N"], d["D"], d["fH"], d["fW"])),
        network.add_input("feat", in_dtype,
                          (d["B"], d["N"], d["fH"], d["fW"], d["C"])),
        network.add_input("ranks_depth", trt.int32, (d["P"],)),
        network.add_input("ranks_feat", trt.int32, (d["P"],)),
        network.add_input("ranks_bev", trt.int32, (d["P"],)),
        network.add_input("interval_starts", trt.int32, (d["I"],)),
        network.add_input("interval_lengths", trt.int32, (d["I"],)),
    ]

    registry = trt.get_plugin_registry()
    creator = registry.get_creator("VoxelPool", "1", "occudeploy")
    assert creator is not None, "VoxelPool creator 未注册（插件库加载失败？）"
    fc = trt.PluginFieldCollection([
        trt.PluginField("dz", np.array([d["Dz"]], np.int32),
                        trt.PluginFieldType.INT32),
        trt.PluginField("dy", np.array([d["Dy"]], np.int32),
                        trt.PluginFieldType.INT32),
        trt.PluginField("dx", np.array([d["Dx"]], np.int32),
                        trt.PluginFieldType.INT32),
        trt.PluginField("kernel", np.array([kernel], np.int32),
                        trt.PluginFieldType.INT32),
    ])
    plugin = creator.create_plugin("voxel_pool", fc, trt.TensorRTPhase.BUILD)
    layer = network.add_plugin_v3(tensors, [], plugin)
    out = layer.get_output(0)
    out.name = "bev_feat"
    network.mark_output(out)

    config = builder.create_builder_config()
    blob = builder.build_serialized_network(network, config)
    assert blob is not None, "engine 构建失败"
    runtime = trt.Runtime(logger)
    return runtime.deserialize_cuda_engine(blob)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--plugin", required=True)
    ap.add_argument("--golden", required=True)
    ap.add_argument("--fp16", action="store_true")
    ap.add_argument("--kernel", type=int, default=1, choices=[0, 1])
    ap.add_argument("--json", default="")
    args = ap.parse_args()

    ctypes.CDLL(args.plugin, mode=ctypes.RTLD_GLOBAL)
    logger = trt.Logger(trt.Logger.WARNING)
    case = load_case(pathlib.Path(args.golden))
    engine = build_engine(case, args.fp16, args.kernel, logger)
    ctx = engine.create_execution_context()

    dt = torch.float16 if args.fp16 else torch.float32
    dev = torch.device("cuda")
    bufs = {
        "depth": torch.from_numpy(case["depth"]).to(dev, dt),
        "feat": torch.from_numpy(case["feat"]).to(dev, dt),
        "ranks_depth": torch.from_numpy(case["ranks_depth"]).to(dev),
        "ranks_feat": torch.from_numpy(case["ranks_feat"]).to(dev),
        "ranks_bev": torch.from_numpy(case["ranks_bev"]).to(dev),
        "interval_starts": torch.from_numpy(case["interval_starts"]).to(dev),
        "interval_lengths": torch.from_numpy(case["interval_lengths"]).to(dev),
        "bev_feat": torch.empty(case["out_ref"].shape, device=dev,
                                dtype=torch.float32),
    }
    for name, t in bufs.items():
        ctx.set_tensor_address(name, t.data_ptr())
    stream = torch.cuda.Stream()
    ok = ctx.execute_async_v3(stream.cuda_stream)
    stream.synchronize()
    assert ok, "enqueue 失败"

    got = bufs["bev_feat"].cpu().numpy()
    err = float(np.abs(got - case["out_ref"]).max())
    tol = 5e-2 if args.fp16 else 1e-4
    passed = err <= tol
    mode = f"fp16={args.fp16} kernel={args.kernel}"
    print(f"[trt-plugin] {mode} max_abs_err={err:.3e} tol={tol:.0e} "
          f"{'PASS' if passed else 'FAIL'} (TensorRT {trt.__version__})")
    if args.json:
        pathlib.Path(args.json).write_text(json.dumps({
            "tensorrt": trt.__version__, "golden": args.golden,
            "fp16": args.fp16, "kernel": args.kernel,
            "max_abs_err": err, "tol": tol, "pass": passed}, indent=2))
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
