# M3-B6 真实几何 golden + atomic/segment 复测

- 日期：2026-08-05
- 脚本：`scripts/m3_b6_dump_real_geometry.py`
- 帧数：32（val）
- 代表用例：`tests/golden/real_val_median`（P≈271918，I≈163771）
- Bench：`evidence/M3/b6_bench_real.json`

## 结论（覆盖 M1 合成几何）

| 变体 | 真实几何 mean (ms) | M1 合成 mean (ms) |
|---|---:|---:|
| atomic_fp32 | 0.0605 | 0.0771 |
| segment_fp32 | 0.0597 | 0.0261 |
| atomic_fp16 | 0.0577 | 0.0762 |
| segment_fp16 | 0.0577 | 0.0252 |

**真实投影下 atomic ≈ segment（差距 <2%）；M1 合成上 segment≈3× 更快的结论不成立。**  
原因：真实几何 interval 极多且短（I≈1.6e5 vs 合成 2.6e4），segment kernel 优势被削弱。

正确性：fp32 max_abs_err≈4.8e-7；fp16≈1.5e-3（相对 fp16 累加可接受）。

**讲法**：kernel 选型必须用真实几何实测；插件保留 `kernel` 属性做切换；不应把合成 bench 写成产品结论。
