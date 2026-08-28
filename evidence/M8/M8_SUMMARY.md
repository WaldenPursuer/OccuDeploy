# M8 — GitHub / CI / Docker / 上游贡献

日期：2026-08-06

## 范围

| ID | 内容 | 状态 |
|---|---|---|
| G1 | 公开仓库材料（LICENSE/NOTICE/reproduce/忽略规则） | **完成** |
| G2 | Host CI + Docker `cpu-ci` / `runtime` | **完成** |
| G3 | 上游 BEVDet camera-only occupancy 文档/issue | **完成** |
| G4 | 简历要点与 evidence 对齐 | **完成**（本地 `view.md`，不随本仓库发布） |

## 仓库

- GitHub：https://github.com/WaldenPursuer/OccuDeploy
- 上游 issue：见 `upstream_issue_url.txt`
- 不上传：`data/`、`*.engine`、`export/{hybrid_io,engines*,m6_*}`、第三方完整 clone、rosbag `.db3`

## 本地验收

```bash
bash benchmarks/scripts/accept_m8.sh
```

## 表述边界

- CI **不含** GPU/TensorRT/ROS2 full accept（需本机或自托管 runner）
- 上游 PR 是否被 merge 不阻塞 M8；以 issue/PR 链接为完成证据
- 不得因 M8 完成而宣称 Jetson 板端实测；板端结论见 `evidence/M9/M9_SUMMARY.md`
