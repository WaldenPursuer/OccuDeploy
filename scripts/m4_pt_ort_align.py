#!/usr/bin/env python3
"""M4: PyTorch ↔ ORT numerical align for exported segments (bevdet env)."""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
from mmcv import Config
from mmcv.runner import load_checkpoint

OCCU_ROOT = Path(__file__).resolve().parents[1]
BEVDET_ROOT = OCCU_ROOT / "third_party" / "BEVDet"


def max_err(a, b):
    return float(np.max(np.abs(a.astype(np.float64) - b.astype(np.float64))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifacts", default=str(OCCU_ROOT / "export/artifacts"))
    ap.add_argument("--out", default=str(OCCU_ROOT / "evidence/M4/pt_ort_align.json"))
    ap.add_argument("--seed", type=int, default=20260805)
    args = ap.parse_args()

    try:
        import onnxruntime as ort
    except ImportError:
        os.system(f"{sys.executable} -m pip install onnxruntime -i https://pypi.tuna.tsinghua.edu.cn/simple -q")
        import onnxruntime as ort

    sys.path.insert(0, str(BEVDET_ROOT))
    os.chdir(BEVDET_ROOT)
    from mmdet3d.models import build_model

    cfg = Config.fromfile("configs/bevdet_occ/bevdet-occ-r50-4d-stereo-24e_384704_camonly.py")
    cfg.model.pretrained = None
    cfg.model.img_backbone["with_cp"] = False
    model = build_model(cfg.model, test_cfg=cfg.get("test_cfg"))
    load_checkpoint(
        model,
        str(OCCU_ROOT / "data/checkpoints/bevdet_occ/bevdet-occ-r50-4d-stereo_384704-24e.pth"),
        map_location="cpu",
    )
    model.eval()

    class ImgSeg(torch.nn.Module):
        def __init__(self, m):
            super().__init__()
            self.b = m.img_backbone
            self.n = m.img_neck

        def forward(self, x):
            feats = self.b(x)
            y = self.n(feats[1:])
            return y[0] if isinstance(y, (list, tuple)) else y

    class BevSeg(torch.nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, bev):
            x = self.m.bev_encoder(bev)
            occ = self.m.final_conv(x).permute(0, 4, 3, 2, 1)
            if self.m.predicter is not None:
                occ = self.m.predicter(occ)
            return occ

    rng = np.random.default_rng(args.seed)
    art = Path(args.artifacts)
    report = {}

    imgs_np = rng.standard_normal((6, 3, 384, 704), dtype=np.float32)
    with torch.no_grad():
        pt_bb = ImgSeg(model)(torch.from_numpy(imgs_np)).numpy()
    sess = ort.InferenceSession(str(art / "seg_img_backbone_neck.onnx"), providers=["CPUExecutionProvider"])
    ort_bb = sess.run(None, {"imgs": imgs_np})[0]
    err_bb = max_err(pt_bb, ort_bb)
    report["img_backbone_neck"] = {
        "pt_shape": list(pt_bb.shape),
        "ort_shape": list(ort_bb.shape),
        "max_abs_err": err_bb,
        "pass": err_bb < 1e-4,
        "tol": 1e-4,
    }

    bev_np = rng.standard_normal((1, 64, 16, 200, 200), dtype=np.float32)
    with torch.no_grad():
        pt_bev = BevSeg(model)(torch.from_numpy(bev_np)).numpy()
    sess2 = ort.InferenceSession(str(art / "seg_bev_encoder_occ.onnx"), providers=["CPUExecutionProvider"])
    ort_bev = sess2.run(None, {"bev_feat": bev_np})[0]
    err_bev = max_err(pt_bev, ort_bev)
    report["bev_encoder_occ"] = {
        "pt_shape": list(pt_bev.shape),
        "ort_shape": list(ort_bev.shape),
        "max_abs_err": err_bev,
        "pass": err_bev < 1e-4,
        "tol": 1e-4,
    }

    # DepthNet attempt with stereo_metas=None (architecture may mismatch trained stereo)
    depth_status = {"attempted": True}
    try:
        dn = model.img_view_transformer.depth_net
        # expected: x (BN,C,H,W), mlp (BN,27)
        x = torch.randn(6, 256, 24, 44)
        mlp = torch.randn(6, 27)
        with torch.no_grad():
            # stereo path needs cost volume channels; try None
            y = dn(x, mlp, None)
        depth_status["stereo_none_out_shape"] = list(y.shape)
        # try ONNX export
        class DN(torch.nn.Module):
            def __init__(self, net):
                super().__init__()
                self.net = net

            def forward(self, x, mlp):
                return self.net(x, mlp, None)

        out_onnx = art / "seg_depthnet_mono_attempt.onnx"
        torch.onnx.export(
            DN(dn).eval(),
            (x, mlp),
            str(out_onnx),
            input_names=["img_feat", "mlp_input"],
            output_names=["depth_context"],
            opset_version=13,
        )
        depth_status["onnx"] = str(out_onnx)
        depth_status["bytes"] = out_onnx.stat().st_size
        depth_status["note"] = (
            "Exported DepthNet with stereo_metas=None. Trained Occ weights expect "
            "stereo cost-volume concat; this ONNX is NOT weight-aligned for production. "
            "Kept as attempt artifact; production path remains host DepthNet or mmdeploy."
        )
        depth_status["production_ready"] = False
    except Exception as e:
        depth_status["error"] = str(e)
        depth_status["production_ready"] = False

    report["depthnet_attempt"] = depth_status
    report["all_pt_ort_pass"] = report["img_backbone_neck"]["pass"] and report["bev_encoder_occ"]["pass"]

    Path(args.out).write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    print("PT_ORT_ALIGN_DONE")


if __name__ == "__main__":
    main()
