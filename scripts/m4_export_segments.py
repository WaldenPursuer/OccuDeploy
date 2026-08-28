#!/usr/bin/env python3
"""M4-C1/C2: segmented ONNX export + VoxelPool stitch for OccuDeploy.

Exports (bevdet env recommended for weight load; onnx in either env)::

  1) img_backbone+neck  : imgs (B*N,3,H,W) -> feat (B*N,C,h,w)
  2) bev_encoder+occ     : bev (B,C_in,Z,Y,X) -> occ logits

DepthNet+Stereo+BEVPool stay as graph boundary; stitched later via
``export/insert_plugin_node.py`` (occudeploy::VoxelPool).

Usage::

  conda activate bevdet
  cd third_party/BEVDet
  python ../../scripts/m4_export_segments.py --out ../../export/artifacts
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from mmcv import Config
from mmcv.runner import load_checkpoint

OCCU_ROOT = Path(__file__).resolve().parents[1]
BEVDET_ROOT = Path(os.environ.get("BEVDET_ROOT", OCCU_ROOT / "third_party" / "BEVDet"))


class ImgBackboneWrapper(nn.Module):
    """Stereo image_encoder path: drop backbone stage0, feed rest to neck."""

    def __init__(self, model):
        super().__init__()
        self.img_backbone = model.img_backbone
        self.img_neck = model.img_neck

    def forward(self, imgs):
        feats = self.img_backbone(imgs)
        x = self.img_neck(feats[1:])
        if isinstance(x, (list, tuple)):
            x = x[0]
        return x


class BevOccHeadWrapper(nn.Module):
    """BEV encoder + occupancy head. Input is already multi-frame channel-packed."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, bev_feat):
        m = self.model
        x = m.bev_encoder(bev_feat)
        occ_pred = m.final_conv(x).permute(0, 4, 3, 2, 1)
        if getattr(m, "predicter", None) is not None:
            occ_pred = m.predicter(occ_pred)
        return occ_pred


def export_onnx(model, example, path: Path, input_names, output_names, dyn=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    model.eval()
    torch.onnx.export(
        model,
        example,
        str(path),
        input_names=input_names,
        output_names=output_names,
        opset_version=13,
        do_constant_folding=True,
        dynamic_axes=dyn,
    )
    print(f"[onnx] wrote {path} ({path.stat().st_size} bytes)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/bevdet_occ/bevdet-occ-r50-4d-stereo-24e_384704_camonly.py")
    ap.add_argument("--ckpt", default=str(OCCU_ROOT / "data/checkpoints/bevdet_occ/bevdet-occ-r50-4d-stereo_384704-24e.pth"))
    ap.add_argument("--out", default=str(OCCU_ROOT / "export/artifacts"))
    ap.add_argument("--evidence", default=str(OCCU_ROOT / "evidence/M4"))
    args = ap.parse_args()

    sys.path.insert(0, str(BEVDET_ROOT))
    os.chdir(BEVDET_ROOT)
    from mmdet3d.models import build_model

    cfg = Config.fromfile(args.config)
    cfg.model.pretrained = None
    # checkpointing breaks ONNX
    if isinstance(cfg.model.get("img_backbone"), dict):
        cfg.model.img_backbone["with_cp"] = False
    model = build_model(cfg.model, test_cfg=cfg.get("test_cfg"))
    load_checkpoint(model, args.ckpt, map_location="cpu")
    model.eval().cuda()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    evidence = Path(args.evidence)
    evidence.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    H, W = cfg.data_config["input_size"]
    report = {"stamp": stamp, "segments": [], "errors": []}

    # --- segment A: image backbone+neck ---
    try:
        wrap_a = ImgBackboneWrapper(model).cuda().eval()
        # BN/CP friendly: use batch 6 (= one keyframe 6 cams)
        ex_a = torch.randn(6, 3, H, W, device="cuda")
        with torch.no_grad():
            y_a = wrap_a(ex_a)
        path_a = out_dir / "seg_img_backbone_neck.onnx"
        export_onnx(wrap_a.cpu(), ex_a.cpu(), path_a,
                    ["imgs"], ["img_feat"])
        wrap_a.cuda()
        report["segments"].append({
            "name": "img_backbone_neck",
            "path": str(path_a),
            "input_shape": list(ex_a.shape),
            "output_shape": list(y_a.shape),
            "bytes": path_a.stat().st_size,
        })
    except Exception as e:
        report["errors"].append({"segment": "img_backbone_neck", "error": str(e)})
        print("[warn] backbone export failed:", e)

    # --- segment C: BEV encoder + occ head ---
    # Input channels = numC_Trans * num_adj_frames (stereo 4d packs frames on channel)
    try:
        wrap_c = BevOccHeadWrapper(model).cuda().eval()
        # After view transform with collapse_z=False: (B, C, Z, Y, X)
        # After cat frames on channel in extract_img_feat: C *= num frames kept
        vt = model.img_view_transformer
        C0 = vt.out_channels
        Z = int(vt.grid_size[2])
        Y = int(vt.grid_size[1])
        X = int(vt.grid_size[0])
        # num_adj from config multi_adj_frame_id_cfg length + key
        n_pack = C0 * (getattr(model, "num_frame", 2) - getattr(model, "extra_ref_frames", 0))
        # Actually looking at extract: cat bev_feat_list on dim=1 after pre_process each
        # pre_process keeps channels; cat on channel → C0 * len(list)
        n_frames_kept = getattr(model, "num_frame", 2) - getattr(model, "extra_ref_frames", 0)
        cin = C0 * n_frames_kept
        ex_c = torch.randn(1, cin, Z, Y, X, device="cuda")
        with torch.no_grad():
            y_c = wrap_c(ex_c)
        path_c = out_dir / "seg_bev_encoder_occ.onnx"
        # Softplus/Linear in predicter may need opset 13; export on CPU
        export_onnx(wrap_c.cpu(), ex_c.cpu(), path_c,
                    ["bev_feat"], ["occ_logits"])
        report["segments"].append({
            "name": "bev_encoder_occ",
            "path": str(path_c),
            "input_shape": list(ex_c.shape),
            "output_shape": list(y_c.shape),
            "bytes": path_c.stat().st_size,
        })
    except Exception as e:
        report["errors"].append({"segment": "bev_encoder_occ", "error": str(e)})
        print("[warn] bev/occ export failed:", e)

    # --- boundary stub ONNX for depth/feat side of VoxelPool (identity placeholders) ---
    # Real DepthNet+Stereo is deferred (see unsupported_ops.md); we emit shape-contract
    # tensors so insert_plugin_node can be validated end-to-end.
    try:
        class DepthFeatStub(nn.Module):
            def forward(self, depth, feat):
                return depth, feat

        D = int(np.arange(*cfg.grid_config["depth"]).shape[0])
        fH, fW = H // vt.downsample, W // vt.downsample
        C = C0
        depth = torch.randn(1, 6, D, fH, fW)
        feat = torch.randn(1, 6, fH, fW, C)
        stub = DepthFeatStub()
        path_stub = out_dir / "seg_depth_feat_boundary_stub.onnx"
        torch.onnx.export(
            stub, (depth, feat), str(path_stub),
            input_names=["depth", "feat"],
            output_names=["depth_out", "feat_out"],
            opset_version=13,
        )
        report["segments"].append({
            "name": "depth_feat_boundary_stub",
            "path": str(path_stub),
            "note": "identity stub for stitch CI; real DepthNet+Stereo ONNX is unsupported_ops",
            "bytes": path_stub.stat().st_size,
        })
    except Exception as e:
        report["errors"].append({"segment": "depth_feat_stub", "error": str(e)})

    # stitch dry-run via insert_plugin_node helper
    try:
        sys.path.insert(0, str(OCCU_ROOT))
        from export.insert_plugin_node import make_voxel_pool_node, stitch_voxel_pool_graphs
        Z = int(vt.grid_size[2]); Y = int(vt.grid_size[1]); X = int(vt.grid_size[0])
        merged = out_dir / "merged_voxelpool_contract.onnx"
        stitch_voxel_pool_graphs(
            depth_feat_onnx=out_dir / "seg_depth_feat_boundary_stub.onnx",
            bev_head_onnx=None,  # contract-only merge of pool IO
            dims=(Z, Y, X),
            kernel=1,
            out_path=merged,
            pool_only=True,
            P=200000,
            I=20000,
            C=C0,
            B=1, N=6, D=D, fH=fH, fW=fW,
        )
        report["segments"].append({
            "name": "merged_voxelpool_contract",
            "path": str(merged),
            "bytes": merged.stat().st_size if merged.exists() else 0,
        })
    except Exception as e:
        report["errors"].append({"segment": "stitch", "error": str(e)})
        print("[warn] stitch:", e)

    (evidence / "export_report.json").write_text(json.dumps(report, indent=2))
    (evidence / f"export_report_{stamp}.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    print("M4_EXPORT_DONE")


if __name__ == "__main__":
    main()
