# Qwen4-27B Dense on Ascend 910B4

在 vLLM-Ascend 0.34 上部署、诊断并优化 **dense Qwen4-27B 随机初始化模拟权重**的完整记录。

> 权重为随机初始化（26.1085B，bf16，48.63 GiB，50 分片），输出无语言意义，仅用于验证模型结构、加载链路与推理系统性能。

![优化过程](qwen4_27b_optimization_process.jpg)

## 结果概览

| 阶段 | 配置 | 单流 TPOT | 4 并发聚合 | 64k TTFT |
|---|---|---|---|---|
| S0 | TP2 BF16 eager | ~350 ms | 4.43 tok/s | 30.5 s |
| S1 | + P1 向量化 QSA prefill | ~350 ms | — | 30.5 s |
| S2+S3 | + graph-safe decode + ACL Graph | 39–47 ms | ~64 tok/s | ~28 s |
| S4 | TP4 BF16 | 34.2 ms | 80 tok/s | 18.84 s |
| S5 | TP4 + W8A8 | 31.5 ms | 83.8 tok/s | 18.25 s |

TP2 BF16 理论带宽地板 37.6 ms、TP4 BF16 18.8 ms、TP4 W8A8 9.4 ms；20 ms 目标仍需降低 TP 通信或进一步量化。

## 文档

完整记录见 **[Qwen4-27B模拟权重部署与优化.md](Qwen4-27B模拟权重部署与优化.md)**：
权重生成 → 部署与补丁 → 性能诊断与优化（S0–S5）→ 复现、运维与回退，含完整启动脚本与关键代码。

## 代码

| 文件 | 作用 |
|---|---|
| `gen_qwen4_random.py` / `verify_qwen4_random.py` | meta 建模 + 分片生成随机权重；key 级校验 |
| `make_qwen4_27b_vllm_cfg.py` | 生成 vLLM config overlay（映射到 `qwen4_exp`） |
| `patch_qwen4_dense.py` | 为 `qwen4_exp` 增加 dense SwiGLU MLP 分支 |
| `patch_qwen4_qsa256.py` | QSA indexer `head_dim=256` 的 reference 回退 |
| `qsa_select_vec.py` | P1 分块向量化 prefill 选择器 |
| `qsa_select_256.py` | P2 graph-safe decode 选择器（Triton） |
| `patch_qwen4_qsa256_graphsafe.py` | P2 幂等接入 |
| `patch_qwen4_hc5120.py` | HC `hidden_size=5120` 回退 |
| `quantize_qwen4_w8a8.py` | W8A8_DYNAMIC checkpoint 生成 |
| `qwen4_27b_vllm_dense_start.sh` | BF16 启动脚本（TP4，8002） |
| `qwen4_27b_vllm_w8a8_start.sh` | W8A8 启动脚本（TP4，8003） |
| `qwen4_27b_server.py` | 早期 transformers + FastAPI 兜底服务 |

## vllm-ascend 源码修改（本分支）

分支 `qwen4-27b-dense`，基于 `vllm-project/vllm-ascend` 提交
`8ee89da7e8d6ab16da74a69eda70f198c5aa0110`（v0.34.0 backport）。
`vllm_ascend/models/qwen4_exp/` 下为修改后的完整文件，等价的 diff 见
`patches/0001-qwen4-dense-ascend-qsa256-hc5120.patch`（在 vllm-ascend 根目录
`git apply` 即可）。

| 文件 | 修改 |
|---|---|
| `vllm_ascend/models/qwen4_exp/hc_fused.py` | `hidden_size` 不在 [256,4096] 或不能被 256 整除时关闭 CANN `TextGatedResidual`，回退 upstream Triton HC |
| `vllm_ascend/models/qwen4_exp/input_adapter.py` | `_prepare_lightning` 在 `index_head_dim != 128` 时跳过 128-only 的 metadata 调度 |
| `vllm_ascend/models/qwen4_exp/lightning_indexer.py` | 新增 `qsa_select_paged_tokens_reference`（256 维 PyTorch 回退），并导入 P1 向量化实现 |
| `vllm_ascend/models/qwen4_exp/qsa_select_vec.py` | 新增，P1 分块向量化 prefill/decode 选择器 |
| `vllm_ascend/models/qwen4_exp/qsa_select_256.py` | 新增，P2 graph-safe Triton decode 选择器（无 host 同步） |
| `vllm_ascend/models/qwen4_exp/qsa.py` | `_select` 按 `index_head_dim` 分流：128 走原生 `LightningIndexerV2`，否则走 256 选择器 |

> `patch_qwen4_dense.py` 修改的是 vLLM 主干的 `vllm/models/qwen4_exp/amd/model.py`，不属于 vllm-ascend。

## 关键启动参数

```bash
--tensor-parallel-size 4 \
--max-model-len 131072 \
--max-num-seqs 4 \
--max-num-batched-tokens 16384 \
--gpu-memory-utilization 0.90 \
--compilation-config '{"mode":"none","cudagraph_mode":"FULL_DECODE_ONLY"}'
```

`mode=none` 跳过 torch.compile，只保留 ACL Graph capture/replay；前提是 decode 路径已无 host 同步（由 `qsa_select_256.py` 保证）。

## 环境

- 服务器：8 × Ascend 910B4 64GB
- 镜像：vllm-ascend nightly r304（vLLM 0.34.0，CANN 9.3.0）
- Python：3.x + transformers 5.27.1（隔离 venv）

## 说明

文档中包含内部地址与路径，仓库应保持 private。
