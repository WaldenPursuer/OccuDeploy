# ORT FP16 Q/DQ provider selection

- ONNX Runtime：1.19.2
- 模型：`int8_minmax_n64`
- 输入：`val_holdout8` 首个样本

同一 opset 19 FP16 Q/DQ 图在 CPU EP 上的 FP32→ORT-QDQ 结果：

- main encoder：relative RMS=`0.7945`，cosine=`0.6677`
- stereo ref：relative RMS=`0.2906`，cosine=`0.9636`

切换到同版本 CUDA EP 后：

- main encoder：relative RMS=`0.1914`，cosine=`0.9816`
- stereo ref：relative RMS=`0.1459`，cosine=`0.9894`

因此 `m6_validate_qdq.py` 会优先加载 `occudeploy` conda 环境中的
`onnxruntime-gpu==1.19.2`，且诊断报告记录 provider 列表。量化校准仍可使用
CPU EP；provider 固定只用于 FP16 Q/DQ 数值闸，避免把 CPU EP 的执行差异误判为
TensorRT parser/tactic 错误。
