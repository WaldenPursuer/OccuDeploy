# Upstream note: camera-only Occ3D occupancy eval (BEVDet)

## Problem

Official `bevdet-occ-r50-4d-stereo-24e_384704` test pipelines call
`LoadPointsFromFile`. Reproducing occupancy mIoU with **Occ3D images +
nuScenes trainval meta only** (without ~400GB LiDAR File blobs) fails at
dataset construction even though occupancy scoring does not need LiDAR.

## Minimal fix

Add a camera-only config that removes `LoadPointsFromFile` from
`test_pipeline` / related loaders. Occupancy GT remains scored by
`NuScenesDatasetOccpancy.evaluate()`.

Suggested path in BEVDet:

`configs/bevdet_occ/bevdet-occ-r50-4d-stereo-24e_384704_camonly.py`

Canonical copy in this repo: `configs/bevdet-occ-r50-4d-stereo-24e_384704_camonly.py`
(drop into BEVDet `configs/bevdet_occ/` and fix `_base_` relative import).

## Evidence

OccuDeploy on RTX 4090 with BEVDet `f71858d` + official Occ checkpoint:

- camera-only val **6019** frames
- mIoU **37.28** (vs paper table 37.3)
- log: `evidence/M3/val_miou_camonly.log`

## Extra export pitfall (DepthNet)

Passing `stereo_metas=None` when exporting Stereo DepthNet yields a
256-channel graph while trained weights expect `256+88=344` channels. This is
an **export shape mistake**, not “TensorRT cannot run DepthNet”. Correct path:
host cost-volume + TRT DepthNet CNN (see OccuDeploy M4/M5 docs).
