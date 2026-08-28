#!/usr/bin/env python3
"""Lightweight task-aware QAT for the BEV occupancy head.

The 3D BEV encoder stays frozen.  FakeQuant is inserted into ``final_conv``
and the two occupancy predictor linear layers, then fine-tuned on real train
BEV features and Occ3D labels.  Exported FakeQuant nodes become ONNX Q/DQ.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import onnx
import torch
import torch.nn as nn
import torch.nn.functional as functional
from mmcv import Config
from mmcv.runner import load_checkpoint

ROOT = Path(__file__).resolve().parents[1]
BEVDET_ROOT = Path(
    os.environ.get("BEVDET_ROOT", ROOT / "third_party" / "BEVDet"))


def load_f32(path: Path) -> torch.Tensor:
    shape = tuple(
        int(value) for value in
        path.with_suffix(".shape.txt").read_text().split(","))
    dtype_path = path.with_suffix(".dtype.txt")
    storage = dtype_path.read_text().strip() if dtype_path.exists() else "f32"
    dtype = "<f2" if storage == "f16" else "<f4"
    array = np.fromfile(path, dtype=dtype).reshape(shape).astype(
        np.float32, copy=False).copy()
    return torch.from_numpy(array)


class QuantState:
    def _init_quant_state(self):
        self.register_buffer("input_amax", torch.tensor(0.0))
        self.register_buffer("output_amax", torch.tensor(0.0))
        self.register_buffer("input_scale", torch.tensor(1.0))
        self.register_buffer("output_scale", torch.tensor(1.0))
        self.register_buffer("weight_scale", torch.tensor(1.0))
        self.collecting = True
        self.quant_enabled = False

    def _observe(self, input_tensor, output_tensor, weight):
        self.input_amax.copy_(torch.maximum(
            self.input_amax, input_tensor.detach().abs().max()))
        self.output_amax.copy_(torch.maximum(
            self.output_amax, output_tensor.detach().abs().max()))
        self.weight_scale.copy_(
            torch.clamp(weight.detach().abs().max() / 127.0, min=1e-8))

    def finalize(self):
        self.input_scale.copy_(
            torch.clamp(self.input_amax / 127.0, min=1e-8))
        self.output_scale.copy_(
            torch.clamp(self.output_amax / 127.0, min=1e-8))
        self.collecting = False
        self.quant_enabled = True

    @staticmethod
    def fake_quant(tensor, scale):
        return torch.fake_quantize_per_tensor_affine(
            tensor, scale, 0, -128, 127)


class FakeQuantConv3d(nn.Module, QuantState):
    def __init__(self, source: nn.Conv3d):
        super().__init__()
        self.conv = source
        for parameter in self.conv.parameters():
            parameter.requires_grad_(True)
        self._init_quant_state()

    def forward(self, input_tensor):
        if self.quant_enabled:
            input_tensor = self.fake_quant(input_tensor, self.input_scale)
            weight = self.fake_quant(self.conv.weight, self.weight_scale)
        else:
            weight = self.conv.weight
        output = functional.conv3d(
            input_tensor,
            weight,
            self.conv.bias,
            self.conv.stride,
            self.conv.padding,
            self.conv.dilation,
            self.conv.groups,
        )
        if self.collecting:
            self._observe(input_tensor, output, self.conv.weight)
        if self.quant_enabled:
            output = self.fake_quant(output, self.output_scale)
        return output


class FakeQuantLinear(nn.Module, QuantState):
    def __init__(self, source: nn.Linear):
        super().__init__()
        self.linear = source
        for parameter in self.linear.parameters():
            parameter.requires_grad_(True)
        self._init_quant_state()

    def forward(self, input_tensor):
        if self.quant_enabled:
            input_tensor = self.fake_quant(input_tensor, self.input_scale)
            weight = self.fake_quant(self.linear.weight, self.weight_scale)
        else:
            weight = self.linear.weight
        output = functional.linear(input_tensor, weight, self.linear.bias)
        if self.collecting:
            self._observe(input_tensor, output, self.linear.weight)
        if self.quant_enabled:
            output = self.fake_quant(output, self.output_scale)
        return output


class QatBevOccHead(nn.Module):
    def __init__(self, detector):
        super().__init__()
        self.detector = detector

    def forward(self, bev_feature):
        with torch.no_grad():
            encoded = self.detector.bev_encoder(bev_feature)
        logits = self.detector.final_conv(encoded).permute(0, 4, 3, 2, 1)
        return self.detector.predicter(logits)


class ExportQatBevOccHead(nn.Module):
    def __init__(self, detector):
        super().__init__()
        self.detector = detector

    def forward(self, bev_feature):
        encoded = self.detector.bev_encoder(bev_feature)
        logits = self.detector.final_conv(encoded).permute(0, 4, 3, 2, 1)
        return self.detector.predicter(logits)


def replace_qat_layers(model):
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    final_quant = FakeQuantConv3d(model.final_conv.conv)
    predictor0 = FakeQuantLinear(model.predicter[0])
    predictor2 = FakeQuantLinear(model.predicter[2])
    model.final_conv.conv = final_quant
    model.predicter[0] = predictor0
    model.predicter[2] = predictor2
    return [final_quant, predictor0, predictor2]


def sample_records(manifest_path: Path, limit: int):
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("split") != "train":
        raise RuntimeError("QAT must use a train manifest")
    return manifest["samples"][:limit]


def load_training_sample(manifest_path: Path, record: dict):
    frame = manifest_path.parent / f"sample_{record['dataset_index']:06d}"
    bev = load_f32(frame / "bev/bev_feat.bin")
    labels = np.load(Path(record["occ_path"]) / "labels.npz")
    target = torch.from_numpy(labels["semantics"].astype(np.int64))
    mask = torch.from_numpy(labels["mask_camera"].astype(np.bool_))
    return bev, target, mask


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        default="configs/bevdet_occ/"
        "bevdet-occ-r50-4d-stereo-24e_384704_camonly.py")
    parser.add_argument(
        "--ckpt",
        default=str(
            ROOT / "data/checkpoints/bevdet_occ/"
            "bevdet-occ-r50-4d-stereo_384704-24e.pth"))
    parser.add_argument(
        "--manifest",
        default=str(ROOT / "export/m6_calib/train/manifest.json"))
    parser.add_argument("--samples", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--lr", type=float, default=1e-6)
    parser.add_argument(
        "--onnx",
        default=str(
            ROOT / "export/m6_quant/qat_demo/"
            "seg_bev_encoder_occ_qat.onnx"))
    parser.add_argument(
        "--checkpoint",
        default=str(ROOT / "export/m6_quant/qat_demo/qat_head.pth"))
    parser.add_argument(
        "--evidence",
        default=str(ROOT / "evidence/M6/qat_training.json"))
    args = parser.parse_args()

    sys.path.insert(0, str(BEVDET_ROOT))
    os.chdir(BEVDET_ROOT)
    from mmdet3d.models import build_model

    cfg = Config.fromfile(args.config)
    cfg.model.pretrained = None
    model = build_model(cfg.model, test_cfg=cfg.get("test_cfg"))
    load_checkpoint(model, args.ckpt, map_location="cpu")
    model.cuda().eval()
    quant_layers = replace_qat_layers(model)
    train_model = QatBevOccHead(model).cuda().eval()
    for layer in quant_layers:
        layer.train()
    records = sample_records(Path(args.manifest), args.samples)
    if not records:
        raise RuntimeError("empty QAT dataset")

    # Collect fixed activation scales on real train activations.
    with torch.no_grad():
        for record in records:
            bev, _, _ = load_training_sample(Path(args.manifest), record)
            _ = train_model(bev.cuda(non_blocking=True))
    for layer in quant_layers:
        layer.finalize()

    optimizer = torch.optim.Adam(
        [
            parameter for parameter in train_model.parameters()
            if parameter.requires_grad
        ],
        lr=args.lr,
    )
    losses = []
    for epoch in range(args.epochs):
        for record in records:
            bev, target, mask = load_training_sample(
                Path(args.manifest), record)
            bev = bev.cuda(non_blocking=True)
            target = target.cuda(non_blocking=True)
            mask = mask.cuda(non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            logits = train_model(bev)
            flat_logits = logits.reshape(-1, logits.shape[-1])
            flat_target = target.reshape(-1)
            flat_mask = mask.reshape(-1)
            loss = functional.cross_entropy(
                flat_logits[flat_mask], flat_target[flat_mask])
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
            print(
                f"[qat] epoch={epoch + 1}/{args.epochs} "
                f"index={record['dataset_index']} loss={losses[-1]:.6f}")

    checkpoint = Path(args.checkpoint)
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "model": train_model.state_dict(),
        "samples": [record["token"] for record in records],
        "losses": losses,
    }, checkpoint)

    export_model = ExportQatBevOccHead(model).cuda().eval()
    example = load_training_sample(
        Path(args.manifest), records[0])[0].cuda()
    onnx_path = Path(args.onnx)
    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        export_model,
        example,
        str(onnx_path),
        input_names=["bev_feat"],
        output_names=["occ_logits"],
        opset_version=13,
        do_constant_folding=True,
    )
    exported = onnx.load(str(onnx_path))
    onnx.checker.check_model(exported)
    q_nodes = sum(
        node.op_type == "QuantizeLinear" for node in exported.graph.node)
    dq_nodes = sum(
        node.op_type == "DequantizeLinear" for node in exported.graph.node)
    if q_nodes == 0 or dq_nodes == 0:
        raise RuntimeError("QAT export contains no explicit Q/DQ")

    report = {
        "stamp": datetime.now().isoformat(),
        "scope": [
            "final_conv.conv",
            "predicter.0",
            "predicter.2",
        ],
        "training_type": "task-aware lightweight QAT",
        "full_occ3d_qat": False,
        "samples": len(records),
        "epochs": args.epochs,
        "learning_rate": args.lr,
        "loss_first": losses[0],
        "loss_last": losses[-1],
        "loss_min": min(losses),
        "onnx": str(onnx_path),
        "onnx_bytes": onnx_path.stat().st_size,
        "quantize_nodes": q_nodes,
        "dequantize_nodes": dq_nodes,
        "checkpoint": str(checkpoint),
        "pass": True,
    }
    evidence = Path(args.evidence)
    evidence.parent.mkdir(parents=True, exist_ok=True)
    evidence.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
