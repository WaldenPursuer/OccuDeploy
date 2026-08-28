#!/usr/bin/env python3
"""M5 hybrid Occ chain — phase A (bevdet env).

Phase A runs the reference model in PyTorch and exports the separable Stereo
DepthNet CNN. The pose-dependent cost-volume construction and ranks stay on
host; phase B replaces the CNN with TensorRT.
Per val frame:

  images → torch(backbone + stereo cost volume + ranks)
        → export DepthNet CNN(img_feat, mlp, cost_volume) to ONNX
        → torch CUDA bev_pool_v2  (deployable pool semantics)
        → torch pre_process + channel-pack
        → dump bev_pack / occ_torch / pool IO for TRT phase B

Usage::
  conda activate bevdet
  cd third_party/BEVDet
  python ../../scripts/m5_hybrid_occ_pipeline.py --num 8
  # then: conda activate occudeploy && python scripts/m5_hybrid_trt_eval.py
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from mmcv import Config
from mmcv.parallel import MMDataParallel
from mmcv.runner import load_checkpoint

OCCU_ROOT = Path(__file__).resolve().parents[1]
BEVDET_ROOT = Path(os.environ.get("BEVDET_ROOT", OCCU_ROOT / "third_party" / "BEVDet"))


def cuda_time_ms(fn, warmup=3, iters=10):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) * 1000.0 / iters


def dump_f32(path: Path, tensor: torch.Tensor):
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.ascontiguousarray(tensor.detach().float().cpu().numpy())
    path.write_bytes(arr.astype("<f4").tobytes())
    path.with_suffix(".shape.txt").write_text(",".join(str(x) for x in arr.shape))


def dump_i32(path: Path, tensor: torch.Tensor):
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.ascontiguousarray(tensor.detach().cpu().numpy().astype("<i4"))
    path.write_bytes(arr.tobytes())
    path.with_suffix(".shape.txt").write_text(",".join(str(x) for x in arr.shape))


def pool_torch(depth, feat_bnchw, ranks, Z, Y, X):
    bev_pool_v2 = globals().get("_BEV_POOL_V2")
    if bev_pool_v2 is None:
        from mmdet3d.ops.bev_pool_v2 import bev_pool as _bp
        bev_pool_v2 = _bp.bev_pool_v2
        globals()["_BEV_POOL_V2"] = bev_pool_v2

    ranks_bev, ranks_depth, ranks_feat, starts, lengths = ranks
    feat = feat_bnchw.permute(0, 1, 3, 4, 2).contiguous()
    shape = (depth.shape[0], Z, Y, X, feat.shape[-1])
    # returns (B,C,Z,Y,X)
    return bev_pool_v2(depth, feat, ranks_depth, ranks_feat, ranks_bev,
                       shape, starts, lengths)


class StereoDepthNetCnn(torch.nn.Module):
    """DepthNet without pose/grid_sample cost-volume construction.

    ``cost_volume`` is the raw (BN,D,Hcv,Wcv) tensor returned by
    ``DepthNet.calculate_cost_volumn``. Everything after that boundary,
    including cost_volumn_net and the 344-channel concat, is exported.
    """

    def __init__(self, depth_net):
        super().__init__()
        self.net = depth_net

    def forward(self, img_feat, mlp_input, cost_volume):
        net = self.net
        mlp_input = net.bn(mlp_input.reshape(-1, mlp_input.shape[-1]))
        x = net.reduce_conv(img_feat)
        context_se = net.context_mlp(mlp_input)[..., None, None]
        context = net.context_se(x, context_se)
        context = net.context_conv(context)
        depth_se = net.depth_mlp(mlp_input)[..., None, None]
        depth = net.depth_se(x, depth_se)
        cost_volume = net.cost_volumn_net(cost_volume)
        depth = torch.cat([depth, cost_volume], dim=1)
        depth = net.depth_conv(depth)
        return torch.cat([depth, context], dim=1)


class StereoDepthNetDeploy(torch.nn.Module):
    """DepthNet TRT boundary with plugin-ready outputs.

    Keeping split, depth softmax and context layout conversion in ONNX avoids
    repeating those operations in the C++ runtime.
    """

    def __init__(self, depth_net, depth_channels=88, num_cams=6):
        super().__init__()
        self.cnn = StereoDepthNetCnn(depth_net)
        self.depth_channels = depth_channels
        self.num_cams = num_cams

    def forward(self, img_feat, mlp_input, cost_volume):
        out = self.cnn(img_feat, mlp_input, cost_volume)
        depth = out[:, :self.depth_channels].softmax(dim=1)
        context = out[:, self.depth_channels:]
        h, w = depth.shape[-2:]
        depth = depth.reshape(-1, self.num_cams, self.depth_channels, h, w)
        context = context.reshape(
            -1, self.num_cams, context.shape[1], h, w)
        context = context.permute(0, 1, 3, 4, 2).contiguous()
        return depth, context


class StereoMainEncoder(torch.nn.Module):
    """Regular frame image encoder with both BEV and stereo outputs."""

    def __init__(self, detector):
        super().__init__()
        self.detector = detector

    def forward(self, images):
        img_feat, stereo_feat = self.detector.image_encoder(
            images, stereo=True)
        return img_feat, stereo_feat


class StereoReferenceEncoder(torch.nn.Module):
    """Extra-reference image path; only computes backbone stage 0."""

    def __init__(self, detector):
        super().__init__()
        self.detector = detector

    def forward(self, images):
        return self.detector.extract_stereo_ref_feat(images)


class PreProcessWrapper(torch.nn.Module):
    def __init__(self, pre_process_net):
        super().__init__()
        self.net = pre_process_net

    def forward(self, bev):
        return self.net(bev)[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/bevdet_occ/bevdet-occ-r50-4d-stereo-24e_384704_camonly.py")
    ap.add_argument("--ckpt", default=str(
        OCCU_ROOT / "data/checkpoints/bevdet_occ/bevdet-occ-r50-4d-stereo_384704-24e.pth"))
    ap.add_argument("--ann", default="data/nuscenes/bevdetv2-nuscenes_infos_val.pkl")
    ap.add_argument("--num", type=int, default=8)
    ap.add_argument("--dump-dir", default=str(OCCU_ROOT / "export/hybrid_io"))
    ap.add_argument("--evidence", default=str(OCCU_ROOT / "evidence/M5"))
    ap.add_argument("--depthnet-onnx", default=str(
        OCCU_ROOT / "export/artifacts/seg_depthnet_stereo_cnn_fp32.onnx"))
    ap.add_argument("--depthnet-deploy-onnx", default=str(
        OCCU_ROOT / "export/artifacts/seg_depthnet_stereo_deploy_fp32.onnx"))
    ap.add_argument("--main-encoder-onnx", default=str(
        OCCU_ROOT / "export/artifacts/seg_img_encoder_stereo_main_fp32.onnx"))
    ap.add_argument("--stereo-ref-onnx", default=str(
        OCCU_ROOT / "export/artifacts/seg_stereo_ref_fp32.onnx"))
    ap.add_argument("--preprocess-onnx", default=str(
        OCCU_ROOT / "export/artifacts/seg_pre_process_fp32.onnx"))
    args = ap.parse_args()

    sys.path.insert(0, str(BEVDET_ROOT))
    os.chdir(BEVDET_ROOT)

    from mmdet3d.datasets import build_dataloader, build_dataset
    from mmdet3d.models import build_model
    from mmdet3d.models.necks.view_transformer import LSSViewTransformer
    from mmdet3d.ops.bev_pool_v2.bev_pool import bev_pool_v2 as _bev_pool_v2
    globals()["_BEV_POOL_V2"] = _bev_pool_v2

    cfg = Config.fromfile(args.config)
    cfg.model.pretrained = None
    cfg.data.test.ann_file = args.ann
    cfg.data.test.test_mode = True
    dataset = build_dataset(cfg.data.test)
    loader = build_dataloader(dataset, samples_per_gpu=1, workers_per_gpu=0,
                              dist=False, shuffle=False)
    model = build_model(cfg.model, test_cfg=cfg.get("test_cfg"))
    load_checkpoint(model, args.ckpt, map_location="cpu")
    model = MMDataParallel(model, device_ids=[0]).eval()
    m = model.module
    vt = m.img_view_transformer
    vt.accelerate = False
    Z = int(vt.grid_size[2])
    Y = int(vt.grid_size[1])
    X = int(vt.grid_size[0])
    n_keep = m.num_frame - m.extra_ref_frames

    captures = []
    depth_captures = []
    orig_pool = LSSViewTransformer.voxel_pooling_v2
    depth_net = vt.depth_net
    orig_cost_volume = depth_net.calculate_cost_volumn
    active_depth = {"cost_volume": None}

    def hooked_pool(self, coor, depth, feat):
        ranks = self.voxel_pooling_prepare_v2(coor)
        captures.append({
            "depth": depth.detach(),
            "feat": feat.detach(),
            "ranks": ranks,
        })
        return orig_pool(self, coor, depth, feat)

    def depth_pre_hook(_module, _inputs):
        active_depth["cost_volume"] = None

    def hooked_cost_volume(stereo_metas):
        cost_volume = orig_cost_volume(stereo_metas)
        active_depth["cost_volume"] = cost_volume.detach()
        return cost_volume

    def depth_post_hook(_module, inputs, output):
        img_feat, mlp_input, stereo_metas = inputs
        cost_volume = active_depth["cost_volume"]
        if stereo_metas is None:
            return
        if cost_volume is None:
            # This only occurs when the previous stereo feature is absent.
            # Such an extra reference frame does not proceed to VoxelPool.
            return
        depth_captures.append({
            "img_feat": img_feat.detach(),
            "mlp_input": mlp_input.detach(),
            "cost_volume": cost_volume,
            "depth_context": output.detach(),
        })

    LSSViewTransformer.voxel_pooling_v2 = hooked_pool
    depth_net.calculate_cost_volumn = hooked_cost_volume
    depth_pre_handle = depth_net.register_forward_pre_hook(depth_pre_hook)
    depth_post_handle = depth_net.register_forward_hook(depth_post_hook)

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    dump_root = Path(args.dump_dir)
    if dump_root.exists():
        # keep only this run's frames; wipe stale
        import shutil
        shutil.rmtree(dump_root)
    dump_root.mkdir(parents=True, exist_ok=True)
    ev = Path(args.evidence)
    ev.mkdir(parents=True, exist_ok=True)

    frames = []
    depthnet_exported = False
    preprocess_exported = False
    encoder_exported = False
    with torch.no_grad():
        for i, data in enumerate(loader):
            if i >= args.num:
                break
            captures.clear()
            depth_captures.clear()

            batch_inputs = [
                tensor.cuda(non_blocking=True)
                for tensor in data["img_inputs"][0]
            ]
            prepared = m.prepare_inputs(batch_inputs, stereo=True)
            imgs, sensor2keyegos, ego2globals, intrins, post_rots, \
                post_trans, bda, curr2adjsensor = prepared

            if not encoder_exported:
                artifacts = Path(args.main_encoder_onnx).parent
                artifacts.mkdir(parents=True, exist_ok=True)
                main_wrapper = StereoMainEncoder(m).eval()
                torch.onnx.export(
                    main_wrapper, imgs[0], args.main_encoder_onnx,
                    input_names=["images"],
                    output_names=["img_feat", "stereo_feat"],
                    opset_version=13, do_constant_folding=True)
                ref_wrapper = StereoReferenceEncoder(m).eval()
                torch.onnx.export(
                    ref_wrapper, imgs[-1], args.stereo_ref_onnx,
                    input_names=["images"],
                    output_names=["stereo_feat"],
                    opset_version=13, do_constant_folding=True)
                encoder_exported = True
                print(f"[onnx] wrote {args.main_encoder_onnx}")
                print(f"[onnx] wrote {args.stereo_ref_onnx}")

            t0 = time.perf_counter()
            _ = model(return_loss=False, rescale=True, **data)
            torch.cuda.synchronize()
            t_torch_e2e = (time.perf_counter() - t0) * 1000.0

            if len(captures) < n_keep:
                print(f"[skip] frame {i}: captures={len(captures)} need {n_keep}")
                continue
            if len(depth_captures) < n_keep:
                raise RuntimeError(
                    f"frame {i}: DepthNet captures={len(depth_captures)} need {n_keep}")

            # extract_img_feat: fid from high→low; extra_ref has no pool;
            # append order = [adj..., key] matching torch.cat(bev_feat_list)
            frame_caps = captures[-n_keep:]
            frame_depth_caps = depth_captures[-n_keep:]
            assert len(frame_caps) == n_keep

            fdir = dump_root / f"frame_{i:04d}"
            fdir.mkdir(parents=True, exist_ok=True)

            # Complete L0/L1/L2 input contract.  The seven tensors are the
            # exact data-pipeline result; JPEG paths and unmodified calibration
            # records make the same frame reproducible from disk in C++.
            input_names = [
                "images_all", "sensor2egos_all", "ego2globals_all",
                "intrinsics_all", "post_rots_all", "post_trans_all", "bda",
            ]
            idir = fdir / "inputs"
            for name, tensor in zip(input_names, batch_inputs):
                dump_f32(idir / f"{name}.bin", tensor)
            dump_f32(idir / "cv_frustum.bin", vt.cv_frustum)
            dump_f32(idir / "frustum.bin", vt.frustum)
            grid_contract = {
                "grid_lower_bound":
                    vt.grid_lower_bound.detach().cpu().tolist(),
                "grid_interval": vt.grid_interval.detach().cpu().tolist(),
                "grid_size": vt.grid_size.detach().cpu().int().tolist(),
            }
            (idir / "grid_contract.json").write_text(json.dumps(
                grid_contract, indent=2))
            for fid, image in enumerate(imgs):
                dump_f32(idir / f"images_frame_{fid}.bin", image)
                dump_f32(
                    idir / f"sensor2keyego_frame_{fid}.bin",
                    sensor2keyegos[fid])
                dump_f32(
                    idir / f"ego2global_frame_{fid}.bin",
                    ego2globals[fid])
                dump_f32(
                    idir / f"intrinsics_frame_{fid}.bin", intrins[fid])
                dump_f32(
                    idir / f"post_rots_frame_{fid}.bin", post_rots[fid])
                dump_f32(
                    idir / f"post_trans_frame_{fid}.bin", post_trans[fid])
                if curr2adjsensor[fid] is not None:
                    dump_f32(
                        idir / f"curr2adjsensor_frame_{fid}.bin",
                        curr2adjsensor[fid])
                mlp = vt.get_mlp_input(
                    sensor2keyegos[0], ego2globals[0], intrins[fid],
                    post_rots[fid], post_trans[fid], bda)
                dump_f32(idir / f"mlp_input_frame_{fid}.bin", mlp)
                if fid == m.num_frame - 1:
                    stereo = StereoReferenceEncoder(m).eval()(image)
                    dump_f32(
                        idir / f"stereo_feat_frame_{fid}.bin", stereo)
                else:
                    image_feat, stereo = StereoMainEncoder(m).eval()(image)
                    dump_f32(
                        idir / f"img_feat_frame_{fid}.bin", image_feat)
                    dump_f32(
                        idir / f"stereo_feat_frame_{fid}.bin", stereo)

            data_info = dataset.get_data_info(i)
            jpeg_records = [data_info["curr"]]
            jpeg_records.extend(data_info.get("adjacent", []))
            camera_contract = []
            camera_order = list(cfg.data_config["cams"])
            for fid, record in enumerate(jpeg_records[:m.num_frame]):
                cams = []
                for cam_name in camera_order:
                    cam = record["cams"][cam_name]
                    path = Path(cam["data_path"])
                    if not path.is_absolute():
                        path = (BEVDET_ROOT / path).resolve()
                    cams.append({
                        "name": cam_name,
                        "jpeg": str(path),
                        "timestamp": int(cam["timestamp"]),
                        "sensor2ego_translation":
                            cam["sensor2ego_translation"],
                        "sensor2ego_rotation": cam["sensor2ego_rotation"],
                        "ego2global_translation":
                            cam["ego2global_translation"],
                        "ego2global_rotation": cam["ego2global_rotation"],
                        "cam_intrinsic":
                            np.asarray(cam["cam_intrinsic"]).tolist(),
                    })
                camera_contract.append({
                    "frame_in_pack": fid,
                    "token": record["token"],
                    "cameras": cams,
                })
            (idir / "camera_contract.json").write_text(json.dumps(
                {
                    "order": "key, adjacent, extra_ref",
                    "camera_order": camera_order,
                    "image_tensor_shape": list(batch_inputs[0].shape),
                    "records": camera_contract,
                }, indent=2))
            (idir / "jpeg_paths.txt").write_text(
                "\n".join(
                    camera["jpeg"]
                    for record in camera_contract
                    for camera in record["cameras"]) + "\n")
            bev_list = []
            pool_ms = []
            prep_ms = []
            pool_metas = []

            for fi, cap in enumerate(frame_caps):
                depth = cap["depth"]
                feat = cap["feat"]
                ranks = cap["ranks"]
                if ranks[0] is None:
                    raise RuntimeError(f"empty ranks frame={i} fi={fi}")
                P = int(ranks[0].numel())
                I = int(ranks[3].numel())
                B, N, D, fH, fW = depth.shape
                C = int(feat.shape[2])

                t_pool = cuda_time_ms(
                    lambda: pool_torch(depth, feat, ranks, Z, Y, X), 2, 8)
                bev = pool_torch(depth, feat, ranks, Z, Y, X)
                pool_ms.append(t_pool)

                if m.pre_process and not preprocess_exported:
                    pp_wrapper = PreProcessWrapper(
                        m.pre_process_net).eval()
                    pp_onnx = Path(args.preprocess_onnx)
                    pp_onnx.parent.mkdir(parents=True, exist_ok=True)
                    torch.onnx.export(
                        pp_wrapper,
                        bev,
                        str(pp_onnx),
                        input_names=["bev_pool"],
                        output_names=["bev_preprocessed"],
                        opset_version=13,
                        do_constant_folding=True,
                    )
                    preprocess_exported = True
                    print(
                        f"[onnx] wrote {pp_onnx} "
                        f"({pp_onnx.stat().st_size} bytes)")

                def _pp():
                    return m.pre_process_net(bev)[0] if m.pre_process else bev

                t_pp = cuda_time_ms(_pp, 2, 8)
                bev_pp = _pp()
                prep_ms.append(t_pp)
                bev_list.append(bev_pp)

                # dump per-frame pool IO (key = last)
                tag = "key" if fi == n_keep - 1 else f"adj{fi}"
                pdir = fdir / f"pool_{tag}"
                dcap = frame_depth_caps[fi]
                ddir = fdir / f"depthnet_{tag}"
                dump_f32(ddir / "img_feat.bin", dcap["img_feat"])
                dump_f32(ddir / "mlp_input.bin", dcap["mlp_input"])
                dump_f32(ddir / "cost_volume.bin", dcap["cost_volume"])
                dump_f32(ddir / "depth_context_torch.bin",
                         dcap["depth_context"])

                if not depthnet_exported and tag == "key":
                    wrapper = StereoDepthNetCnn(depth_net).eval()
                    check = wrapper(
                        dcap["img_feat"], dcap["mlp_input"],
                        dcap["cost_volume"])
                    split_err = float(
                        (check - dcap["depth_context"]).abs().max().item())
                    if split_err != 0.0:
                        raise RuntimeError(
                            f"DepthNet split mismatch max_abs={split_err}")
                    onnx_path = Path(args.depthnet_onnx)
                    onnx_path.parent.mkdir(parents=True, exist_ok=True)
                    torch.onnx.export(
                        wrapper,
                        (dcap["img_feat"], dcap["mlp_input"],
                         dcap["cost_volume"]),
                        str(onnx_path),
                        input_names=[
                            "img_feat", "mlp_input", "cost_volume"],
                        output_names=["depth_context"],
                        opset_version=13,
                        do_constant_folding=True,
                    )
                    depthnet_exported = True
                    deploy_wrapper = StereoDepthNetDeploy(depth_net).eval()
                    deploy_depth, deploy_feat = deploy_wrapper(
                        dcap["img_feat"], dcap["mlp_input"],
                        dcap["cost_volume"])
                    if not torch.equal(deploy_depth, cap["depth"]):
                        err = float(
                            (deploy_depth - cap["depth"]).abs().max().item())
                        raise RuntimeError(
                            f"DepthNet deploy depth mismatch max_abs={err}")
                    if not torch.equal(
                            deploy_feat,
                            cap["feat"].permute(
                                0, 1, 3, 4, 2).contiguous()):
                        err = float((deploy_feat - cap["feat"].permute(
                            0, 1, 3, 4, 2)).abs().max().item())
                        raise RuntimeError(
                            f"DepthNet deploy feat mismatch max_abs={err}")
                    torch.onnx.export(
                        deploy_wrapper,
                        (dcap["img_feat"], dcap["mlp_input"],
                         dcap["cost_volume"]),
                        args.depthnet_deploy_onnx,
                        input_names=[
                            "img_feat", "mlp_input", "cost_volume"],
                        output_names=["depth", "feat_bnhwc"],
                        opset_version=13,
                        do_constant_folding=True,
                    )
                    print(
                        f"[onnx] wrote {onnx_path} "
                        f"({onnx_path.stat().st_size} bytes), split_err=0")
                    print(f"[onnx] wrote {args.depthnet_deploy_onnx}")
                dump_f32(pdir / "depth.bin", depth)
                dump_f32(pdir / "feat_bnchw.bin", feat)
                # feat layout for TRT plugin: (B,N,fH,fW,C)
                dump_f32(pdir / "feat_bnhwc.bin",
                         feat.permute(0, 1, 3, 4, 2).contiguous())
                for name, t in zip(
                    ["ranks_bev", "ranks_depth", "ranks_feat",
                     "interval_starts", "interval_lengths"],
                    ranks,
                ):
                    dump_i32(pdir / f"{name}.bin", t)
                dump_f32(pdir / "bev_after_pool_bczyx.bin", bev)
                dump_f32(pdir / "bev_after_preprocess_bczyx.bin", bev_pp)
                # also (B,Z,Y,X,C) for TRT plugin golden compare
                dump_f32(pdir / "bev_after_pool_bzyxc.bin",
                         bev.permute(0, 2, 3, 4, 1).contiguous())
                meta = {
                    "B": B, "N": N, "D": D, "fH": fH, "fW": fW, "C": C,
                    "Z": Z, "Y": Y, "X": X, "P": P, "I": I,
                    "tag": tag, "frame_index_in_pack": fi,
                    "depthnet_img_feat_shape":
                        list(dcap["img_feat"].shape),
                    "depthnet_cost_volume_shape":
                        list(dcap["cost_volume"].shape),
                    "depthnet_output_shape":
                        list(dcap["depth_context"].shape),
                }
                (pdir / "meta.json").write_text(json.dumps(meta, indent=2))
                pool_metas.append(meta)

            bev_pack = torch.cat(bev_list, dim=1)

            def torch_occ():
                x = m.bev_encoder(bev_pack)
                occ = m.final_conv(x).permute(0, 4, 3, 2, 1)
                if m.predicter is not None:
                    occ = m.predicter(occ)
                return occ

            t_bev = cuda_time_ms(torch_occ, 2, 8)
            occ = torch_occ()
            dump_f32(fdir / "bev_pack.bin", bev_pack)
            dump_f32(fdir / "occ_logits_torch.bin", occ)

            token = dataset.data_infos[i]["token"]
            rec = {
                "frame": i,
                "token": token,
                "torch_e2e_ms": t_torch_e2e,
                "pool_torch_ms_mean": float(np.mean(pool_ms)),
                "preprocess_ms_mean": float(np.mean(prep_ms)),
                "bev_occ_torch_ms": t_bev,
                "bev_pack_shape": list(bev_pack.shape),
                "occ_shape": list(occ.shape),
                "pool_metas": pool_metas,
            }
            (fdir / "frame_meta.json").write_text(json.dumps(rec, indent=2))
            frames.append(rec)
            print(f"[frame {i}] e2e={t_torch_e2e:.1f}ms pool={rec['pool_torch_ms_mean']:.2f}ms "
                  f"pp={rec['preprocess_ms_mean']:.2f}ms bev={t_bev:.2f}ms "
                  f"P/I={[ (pm['P'], pm['I']) for pm in pool_metas ]}")

    depth_pre_handle.remove()
    depth_post_handle.remove()
    depth_net.calculate_cost_volumn = orig_cost_volume
    LSSViewTransformer.voxel_pooling_v2 = orig_pool

    manifest = {
        "stamp": stamp,
        "phase": "A_bevdet_dump",
        "num_frames": len(frames),
        "n_keep": n_keep,
        "Z": Z, "Y": Y, "X": X,
        "dump_dir": str(dump_root),
        "chain_note": (
            "torch(backbone+cost_volume+ranks) -> exported DepthNet CNN -> "
            "torch bev_pool_v2 -> torch pre_process+pack; TRT DepthNet CNN/"
            "VoxelPool/bev evaluated in m5_hybrid_trt_eval.py"
        ),
        "depthnet_onnx": args.depthnet_onnx,
        "depthnet_deploy_onnx": args.depthnet_deploy_onnx,
        "main_encoder_onnx": args.main_encoder_onnx,
        "stereo_ref_onnx": args.stereo_ref_onnx,
        "preprocess_onnx": args.preprocess_onnx,
        "depthnet_boundary":
            "host cost_volume (grid_sample) -> TRT DepthNet CNN",
        "mean_torch_e2e_ms": float(np.mean([f["torch_e2e_ms"] for f in frames])) if frames else None,
        "mean_pool_torch_ms": float(np.mean([f["pool_torch_ms_mean"] for f in frames])) if frames else None,
        "mean_bev_occ_torch_ms": float(np.mean([f["bev_occ_torch_ms"] for f in frames])) if frames else None,
        "frames": frames,
    }
    out = Path(args.evidence) / "hybrid_phase_a.json"
    out.write_text(json.dumps(manifest, indent=2))
    (Path(args.evidence) / f"hybrid_phase_a_{stamp}.json").write_text(
        json.dumps(manifest, indent=2))
    print(json.dumps({k: manifest[k] for k in manifest if k != "frames"}, indent=2))
    print("HYBRID_PHASE_A_DONE", out)


if __name__ == "__main__":
    main()
