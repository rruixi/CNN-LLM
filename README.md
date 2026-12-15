# CNN-LLM: Looped Conv & Hybrid Conv-Attn LLMs (57M → 128M 8K)

在单张消费级显卡 **RTX 5070 Ti (16 GB VRAM, BF16, CUDA 12.8)** 上从零设计、排雷并完整跑通三代架构演进的开源研究仓库：

| 代际 | 模型 | 参数量 | 上下文 | 架构 | HuggingFace 权重 |
|---|---|---:|---:|---|---|
| **v2 旗舰** | **Hybrid-128M-Base** | **128.68M** | **8K** | `2 ins + (4 ins + 1 voc + 10 ins + 1 voc)×3 + (3 ins + 1 voc)` | [rruixi32/Hybrid-128M-Base](https://huggingface.co/rruixi32/Hybrid-128M-Base) |
| v1.5 过渡 | Hybrid-57M (4K 中文) | 57.08M | 4K | 循环多尺度卷积 + 稀疏全局注意力 | 见 `TECHNICAL_REPORT_57M_HYBRID.md` |
| v1 基线 | Looped Pure-CNN-57M | 57.34M | 1K | 100% 纯血因果卷积（0% Attention） | [rruixi32/Looped-Pure-CNN-57M-Base](https://huggingface.co/rruixi32/Looped-Pure-CNN-57M-Base) |

---

## 0. 最新旗舰：Hybrid-128M (8K 中英双语混合架构)

- **核心拓扑 (`model_hybrid_128m.py`)**：`Prelude(2 ins) → Core(4 ins + 1 voc + 10 ins + 1 voc) × K → Coda(3 ins + 1 voc)`。唯一 22 层，`K=3` 展开至 **54 有效层（47 `ins` + 7 `voc`）**；`d_model=640`, `ffn_hidden=1920` (SwiGLU), GQA 5:1 (`10:2`, `head_dim=64`), QK-Norm, RoPE (`theta=100,000`), 32K 双语词表（Weight Tying）。
- **低 KV Cache & 可插拔 Coda**：8K 单序列纯注意力 KV Cache 仅 **28 MiB**（约为同参 23 层纯 Transformer 92 MiB 的 **30.4%**）；19.49M Coda 模块内置 1 层全局 `voc`，支持仅导出 **37.12 MiB** 独立风格卡带并实现 `A → B → A` **100% 比特级无损热切换**（单层 `voc_only` 仅 4.67M / 8.91 MiB 即可取得完整 Coda 49.9% 的风格适配降幅）。
- **训练投入**：Stage 1（4K，2.844B tokens / 2.20 Epochs）+ Stage 2（8K 长程退火，62.91M tokens）+ Stage 3（双轨后训练：12K 差分 LR SFT + Coda-Only DPO + 5K 成组反事实条件执行修复 + Coda-Only 风格卡带）。

### 核心实测成绩（BF16, `K=3`）
- **OOD-48 双语分布外标尺**：Stage 2 Base 均值 BPB **`1.4677`**（中文 BPC `4.7498`），Stage 3A 助手 **`1.4810`**（`K=1→2→3` 曲线：`1.6308 → 1.4913 → 1.4837`）。
- **ARC-Easy 全量（2,376 题, 0-shot）**：S1 `40.45%` / S2 `39.98%` / S3A `38.85%`（同口径高于 MiniMind2 `26.43%`）。
- **8K NIAH MCQ 回归**：`512 / 2048 / 3500` 三档 **100%**，`7500` 档 **8/10 (80%)**。
- **条件执行（全新实体隔离 100 题，20 组 × 5 互斥指令）**：`JSON Parse 100%`、`JSON Exact 86.25%`、`禁 JSON 改纯文本 100%`、`5-Way Group Exact 70.0%`。
- **同预算 23 层标准 Transformer-128M（`128.46M`）4,000 步早期对照**：同 32K 词表与数据流下，Hybrid 在 `Step 2000/3000` 领先、在 `Step 4000` 与 Transformer 呈分域分化（`zh_logic -0.202` / `en_general -0.117` 领先，`code +0.243` / `zh_general +0.271` 落后）。

![Hybrid-128M Benchmark Comparison](figures/stage3a_benchmark_comparison.png)

### 快速推理（Hybrid-128M-Base）
```bash
python generate_128m.py --ckpt best.pt --tokenizer-path tokenizer_bilingual_32k.json --prompt "人工智能正在改变现代医疗，" --max-new-tokens 160
```

---

## 1. 初代基线：Looped Pure-CNN LLM (57.34M, 1K Context)（`model.py`）

为了在不引入任何 Attention 的前提下突破传统 CNN 的有效感受野衰减与深度瓶颈，模型采用 **三段式循环深度拓扑（Recurrent-Depth Pure-CNN）**：

```text
Input IDs (vocab=16384)
  └─▶ Token Embedding (d_model=640, weight-tied with lm_head)
        └─▶ Prelude: 2 independent ConvBlocks (d = 1, 2)
              └─▶ Core: 6 weight-shared ConvBlocks (d = 1, 2, 4, 8, 16, 32) × K loops
                    ├─ Per-step Zero-Init FiLM on conv Pre-Norm
                    └─ Per-step Input Injection: h = h + inject[k] * x0  (init 1/(k+1))
              └─▶ Coda: 2 independent ConvBlocks (d = 1, 1)  [Pluggable Style Cartridge]
                    └─▶ RMSNorm → lm_head + logit_bias
```

### 关键配置与参数账本（57.34M 旗舰版）
- **维度对齐**：`d_model = 640`，`ffn_hidden = 1792`（均为 128 的倍数，吃满 Blackwell Tensor Core）。
- **总参数量**：`57,336,704`（57.34M），其中 `tok_emb` 10.49M（Weight Tying），10 个独立 Block（2 + 6 + 2）。
- **等效深度与感受野**：
  - `K = 2`：16 层等效深度，感受野 **787**
  - `K = 3`（最优甜点）：**22 层等效深度**，感受野 **1,165 ≥ 1,024**
  - `K = 4`：28 层等效深度，感受野 **1,543**
- **单块结构（`ConvBlock`）**：
  - **Pre-Norm (`F.rms_norm`，权重 cast 至输入 BF16 走融合快路径) + 可学习 LayerScale (`1/√(2·L_eff)`) + SwiGLU FFN**。
  - **多尺度门控深度可分离因果卷积（`MultiScaleGatedCausalConv1d`）**：主路 `k=7` 严格左侧填充膨胀卷积 + 并联 `k=3, d=1` 稠密局部分支（消除大膨胀网格空洞）+ 门控支路 `k=3, d=1` 因果卷积调制（Delta 初始化 + `gate_conv` 偏置初始化为 `+1.0`）。

---

## 2. 血泪避坑与红队审计总结（工程经验）

在从 11M 迭代到 57.34M 的过程中，我们通过多轮消融与红队审计踩平了以下关键暗坑：

1. **严防因果泄露（Causal Leakage）**：
   - PyTorch 默认 `padding='same'` 会偷看未来 token；所有 `nn.Conv1d` 必须显式左填充 `(kernel_size - 1) * dilation`。
   - 全局摘要绝不能用 `x.mean(dim=1)`。每次改架构必须过 [test_causality.py](test_causality.py)（前向 `max_diff == 0.0` 且梯度 `future_grad == 0.0`）。
2. **深度卷积初始化与归一化不能打架**：
   - `dw_conv` 用 `std=0.02` 初始化会导致前期卷积分支比 FFN 弱 ~30 倍；改用 **Delta 初始化**（最右 tap 置 `1.0`）+ `gate_conv.bias = 1.0` 彻底解决。
   - **不要同时用 Sandwich Norm 和残差缩小初始化**：`post_norm` 会把缩放强行拉回 RMS≈1，导致 11M v2 比 v1 差 0.13 nats；改用 **Pre-Norm + LayerScale** 完美治本。
3. **`generate()` 必须恢复 `train()` 状态（P0 暗坑）**：
   - 训练中做采样时若 `generate()` 调了 `self.eval()` 却未在 `finally` 中恢复，会导致随机变深度 `K ∈ {2,3,4}` 与 `loop_drop` 在第一次 eval 后静默失效、全程锁死 `K=4`。
4. **优化器与循环细节**：
   - `AdamW` 必须把 `norm / bias / LayerScale / inject / step_film / tok_emb` 放进 `weight_decay = 0.0` 分组，否则长步数会把增益衰减掉。
   - `F.rms_norm` 必须显式 `self.weight.to(x.dtype)`，否则 BF16 下会回退慢路径（修复后单步提速 **1.38×**、省 1.1 GB 显存）。
   - 循环体每轮 `inject` 应按 `1/(k+1)` 初始化，避免 `K=4` 时把 `x0` 叠加放大 4 倍。
5. **分词器与数据管线铁律**：
   - 多域语料训练 BPE 分词器时必须用 **Round-Robin 轮询抽样**，严禁按文件顺序截断导致单一文件吃光词表配额。
   - 全文 BLAKE2b 去重 + 显式 `<|bos|>` / `<|endoftext|>` 包裹 + 分域独立验证集 + `meta.json` 词表一致性断言。
   - 预训练尽量保持通用纯净，将目标专名作为种子放进词表，风格留在后期通过 **Coda 卡带** 注入。

---

## 3. 四阶段训练流水线与实测结果（57.34M）

| 阶段 | 语料与策略 | 关键指标 | 产出权重 |
| :--- | :--- | :--- | :--- |
| **Stage 1<br>通用预训练** | 6.44 亿 unique tokens（34% 知识科普 + 36% 故事网文 + 22% 对话问答 + 8% 代码数学），10,000 步（~1.02 epoch），1K 上下文，BF16 峰值显存 11.25 GB | `val_loss(K=3) = 3.1386`<br>分域：`code_math 1.78` / `story 2.78` / `dialogue 2.82` / `knowledge 4.30` | `checkpoints_64m_deep/best.pt` |
| **Stage 2b<br>文学中训练** | 剔除选择题刷题语料，使用 18,000 章干净网文 + 纯净科普散文 + 轻量角色/故事种子，低 LR (`8e-5 → 1e-5`) 退火 800 步 | `val_loss(K=3) = 3.7979`<br>彻底消除“选择题腔”与维基列表串台 | `checkpoints_57m_lit/best.pt` |
| **Stage 3<br>Coda 风格卡带 SFT** | `--coda-only` 锁死 83.6% 基座参数，仅微调 `Coda + norm_f + logit_bias`（9.38M / 16.4%），注入角色语料 + 通用回放，240 步（~1 分钟） | `val_loss(K=3) = 4.0542`<br>角色对话流畅自然，通用底盘零崩坏 | `checkpoints_57m_sft/best.pt` |
| **Stage 4<br>DPO RLHF 对齐** | 120 组中文偏好对（问答/故事/角色各 40 组），`--coda-only`，`beta=0.1`，`n_loops=3`，80 步 | `val_dpo_loss: 0.6931 → 0.1497`<br>`val_accuracy = 100.0%`，`val_margin = +3.29` | `checkpoints_57m_dpo/best.pt` |

### 架构迭代对比（11.5M 同条件 3000 步消融）
- **v1（8 层直筒）**：`val_loss = 4.5676`
- **v2（Sandwich Norm + `d=64`）**：`val_loss = 4.7020`（机制打架反面教材）
- **v3（Looped Pure-CNN）**：**`val_loss = 4.4768`**（同参数反超，且实证 Test-Time Loop Scaling）

---

## 4. 快速开始

### 环境要求
- Python 3.12+，PyTorch 2.x（RTX 50 系列需 CUDA 12.8）
- 依赖：`numpy`, `tokenizers`, `tqdm`, `pyarrow`, `matplotlib`

### 1) 因果泄露单元测试
```bash
.venv/Scripts/python.exe test_causality.py
```

### 2) 文本生成（加载四阶段最终成品）
```bash
.venv/Scripts/python.exe generate.py \
  --ckpt checkpoints_57m_dpo/best.pt \
  --tokenizer-path tokenizer_750m_16k.json \
  --prompt "丰川祥子：" \
  --max-new-tokens 160 \
  --temperature 0.7
```

### 3) 从零复现训练
```bash
# 1. 下载 0.75B 四桶语料并打包
.venv/Scripts/python.exe download_recipe_750m.py
.venv/Scripts/python.exe prepare_data_750m.py

# 2. Stage 1: 57.34M (1K ctx) 通用预训练
.venv/Scripts/python.exe train.py --preset 64m_deep --data-dir data_750m/processed \
  --tokenizer-path tokenizer_750m_16k.json --ckpt-dir checkpoints_64m_deep \
  --batch-size 8 --grad-accum 8 --seq-len 1024 --max-steps 10000

# 3. Stage 3: Coda 风格卡带 SFT
.venv/Scripts/python.exe train.py --preset 64m_deep --init-from checkpoints_57m_lit/best.pt \
  --coda-only --data-dir data_57m_sft/processed --tokenizer-path tokenizer_750m_16k.json \
  --ckpt-dir checkpoints_57m_sft --max-steps 240 --lr 1.2e-4

# 4. Stage 4: DPO 对齐
.venv/Scripts/python.exe dpo_train.py --init-from checkpoints_57m_sft/best.pt \
  --tokenizer-path tokenizer_750m_16k.json --ckpt-dir checkpoints_57m_dpo \
  --max-steps 80 --lr 3e-5 --n-loops 3
```

---

## 5. 未来演进方向
- **冲榜 `<0.2B` 中文最强**：将语料扩至 3B–5B tokens（单卡 5070 Ti 跑 2–3 天），锁定最优 `K=3` 省去第 4 轮算力，正面挑战 `MiniMind2-104M`。
- **4K–16K 长上下文**：在 `Core` 末层引入多尺度因果 EMA / FFT 长卷积，并为 `generate()` 补上 $O(1)$ 环形卷积缓存（Rolling Conv Cache）。
