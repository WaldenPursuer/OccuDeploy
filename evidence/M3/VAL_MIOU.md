# M3 PyTorch FP32 baseline — 本机实测 mIoU

- 日期：2026-08-05
- 环境：conda `bevdet`（torch 1.10.0+cu113, mmcv-full 1.5.3, mmdet 2.25.1）
- 权重：`bevdet-occ-r50-4d-stereo_384704-24e.pth`
- 配置：`configs/bevdet_occ/bevdet-occ-r50-4d-stereo-24e_384704_camonly.py`（无 LoadPointsFromFile）
- 数据：`bevdetv2-nuscenes_infos_val.pkl`，**6019** 帧
- 原始日志：`evidence/M3/val_miou_camonly.log`
- 耗时：约 2085 s（~35 min，batch=2）

## 本机实测

**mIoU = 37.28**（6019 samples）

与配置文件注释中的官方参考 37.28 对齐（同权重、同 val 设定）；简历可陈述「本机 RTX 4090 实测 mIoU 37.28」，须指向本日志。

### per-class IoU

| class | IoU |
|---|---:|
| others | 8.78 |
| barrier | 45.21 |
| bicycle | 19.08 |
| bus | 43.51 |
| car | 50.24 |
| construction_vehicle | 23.69 |
| motorcycle | 19.76 |
| pedestrian | 22.90 |
| traffic_cone | 20.70 |
| trailer | 31.88 |
| truck | 37.66 |
| driveable_surface | 80.32 |
| other_flat | 37.01 |
| sidewalk | 50.51 |
| terrain | 53.38 |
| manmade | 47.14 |
| vegetation | 41.94 |
