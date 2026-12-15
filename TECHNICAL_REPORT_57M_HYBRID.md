# 57.08M 4K Hybrid Looped Conv-Attn LLM (`5 ins + 1 voc`) 技术报告

**日期**：2026-12-12  
**硬件平台**：单卡 NVIDIA GeForce RTX 5070 Ti (16 GB VRAM, BF16, CUDA 12.8)  
**软件栈**：Python 3.13.13 / PyTorch 2.11.0+cu128 / tokenizers 0.23.3 / transformers 5.27.0  
**核心交付物**：[`model_hybrid.py`](model_hybrid.py) · [`train_hybrid.py`](train_hybrid.py) · [`loss_curve_57m_hybrid_4k.png`](loss_curve_57m_hybrid_4k.png) · `checkpoints_57m_hybrid_4k/` · `checkpoints_57m_hybrid_chat_best/`

---

## 1. 摘要与核心结论

本项目在单卡 RTX 5070 Ti (16 GB) 上，从零设计、预训练并完成了 **57.08M 参数、原生 4,096 上下文**的「循环多尺度因果卷积（`ins` 层）+ 稀疏全局分组查询注意力（`voc` 层）」混合大语言模型（Hybrid Looped Conv-Attn LLM）的全流程开发（Stage 1 预训练 → Stage 2 长上下文中训练退火 → Stage 3 双轨后训练与公平擂台赛）。

**五项核心突破**：
1. **以更少参数全面碾压 57.34M 纯血循环 CNN 基线**：在相同 643.75M 唯一中文语料上训练 2.04 Epochs（1.31B tokens），4K `val_loss` 从 `3.1386` 暴降至 **`2.5382`**（`-0.6004`），Stage 2 退火后进一步降至 **`2.4663`**；中文 80 篇短篇 BPC 从 `5.1660` 降至 **`4.7935`**（**BPB `1.5978`**，首次跌破 `1.60`）。
2. **彻底治愈纯卷积模型的“远距实体拷贝盲区”**：仅在循环 Core 中嵌入 **1 层** GQA+RoPE 全局注意力（`voc` 层），4K 大海捞针（Needle-in-a-Haystack）4 选 1 似然准确率从纯 CNN 的 **`0.0%`** 跃升至 512~3500 tokens 全区间 **`100.0%`**，贪心直接抽取率达 **70%~100%**。
3. **单卡 16 GB 极速训练与零泄露安全保障**：前向与梯度因果测试均达 `0.0e+00` 零泄露；`seq_len=4096, K=3` 峰值显存仅 **8.99 GB**（开启梯度检查点可压至 **4.06 GB**），实训吞吐 **45k–51k tok/s**，8.31 小时跑完 1.31B tokens。
4. **Coda-Only 零遗忘后训练（Alignment Tax ≈ 0）**：冻结 `Prelude + Core + tok_emb`，仅微调 `coda.* + norm_f.* + logit_bias`（16.4% 参数）完成 DPO 与 100 有效步 Dynamic-Sampling GRPO 后，ARC-Easy（`29.29% → 28.62%`）与 CMMLU（`28.28% → 28.03%`）几乎零遗忘；代码专项 SFT 在 20 题 Python Pass@1 上最高达 **18/20 (90.0%)**。
5. **反过拟合通用助手越级挑战 6× 大模型**：在严格去重、零刷分的 13,494 条纯净指令上训练的 `Hybrid-57M (Best-SFT)`，在中文语言建模（BPB `1.680`）与中文常识（`19/20`）上**完胜 104M MiniMind2、135M SmolLM2、354M LFM2-350M 与 362M SmolLM2-360M**，常识项与 **8.7× 大的 Qwen2.5-0.5B（`19/20`）打平**。

---

## 2. 架构设计：`5 ins + 1 voc` 循环混合拓扑

### 2.1 命名与宏拓扑
受乐队编排启发，我们将多尺度门控因果卷积块命名为 **`ins`（Instrumental，器乐层）**，负责高效构筑局部与中程节拍特征；将全局因果自注意力块命名为 **`voc`（Vocal，主唱层）**，负责穿透全序列完成长程精确寻址与实体拷贝：

```text
Input IDs (vocab=16,384, T <= 4,096)
  └─> Token Embedding (d=640, Weight Tied with LM Head)
  └─> Prelude: 2 × ins (d=1, 2)
  └─> Core × K (K ∈ {2,3} train, K=3 eval/infer):
        ├─ 5 × ins (Multi-Scale Gated Causal Conv1d, k=7, d=1, 2, 4, 8, 16)
        ├─ 1 × voc (GQA n_heads=10, n_kv_heads=2, head_dim=64, RoPE θ=50000, SDPA)
        └─ Residual Input Injection: h = h + inject[k] * x0   (init 1/(k+1))
  └─> Coda: 2 × ins (d=1, 1)
  └─> RMSNorm + Tied LM Head + Logit Bias
```

### 2.2 参数与工程防坑铁律
| 配置项 | 规格 | 说明 |
|---|---|---|
| **总参数量** | **57,081,344 (57.08M)** | 比纯血 CNN (57.34M) 更轻 0.26M |
| **隐藏维度 / FFN** | `d_model=640` / `ffn_hidden=1792` | SwiGLU FFN + Pre-RMSNorm (`weight.to(x.dtype)`) + LayerScale |
| **循环机制** | `K ∈ {2,3}`, `loop_drop=0.05` | 零初始化 `step_film[k]`，`1/(k+1)` 初始化 `inject[k]` |
| **显存与安全** | 可选 `checkpoint(..., use_reentrant=False)` | `generate()` 强制 `try/finally` 恢复 `self.training` |
| **优化器分组** | `AdamW (β1=0.9, β2=0.95)` | `norm / bias / ls_ / inject / step_film / tok_emb` 严格 `weight_decay=0.0` |

### 2.3 上线前因果泄露与 4K 显存压测（[`test_hybrid.py`](test_hybrid.py)）
- **前向因果测试** (`K=3`)：`max_diff = 0.0e+00`（PASS）
- **梯度因果测试** (`K=3`, `ckpt=False` & `True`)：`future_grad = 0.0e+00`（PASS）
- **RTX 5070 Ti (16 GB, BF16, `seq_len=4096, K=3`) 实测**：
  - `B=2, GA=8, ckpt=False`：峰值显存 **8.99 GB**，吞吐 **38,771 tok/s**（预训练采用方案）
  - `B=2, GA=8, ckpt=True`：峰值显存 **4.06 GB**，吞吐 **31,160 tok/s**
  - `B=4, GA=4, ckpt=True`：峰值显存 **7.16 GB**，吞吐 **30,203 tok/s**

---

## 3. Stage 1：从零预训练（20,000 Steps / 1.31B Tokens）

- **语料**：`E:\cnn-llm\data_750m\processed\train.bin`（643,750,888 unique tokens，四桶纯净去重中文语料，`tokenizer_750m_16k.json`）。
- **超参**：`20,000 steps × 65,536 tok/step = 1.31B tokens (~2.04 Epochs)`，`lr = 4e-4 → 4e-5` Cosine（`warmup=600`），总耗时 **8.31 小时**，全程峰值显存稳锁 **8.99 GB**。
- **训练曲线**：见 [`loss_curve_57m_hybrid_4k.png`](loss_curve_57m_hybrid_4k.png)。

### 3.1 终局基座对比（`step_20000.pt`, K=3 vs 纯血 CNN 57.34M 基线）

| 评测指标 | 纯血 CNN 57.34M (1K) | **Hybrid 57.08M (4K, step 20k)** | 提升 |
|---|---:|---:|---:|
| **确定性验证集 `val_loss` ↓** | 3.1386 | **2.5382** | **-0.6004 ↓** |
| **中文 80 篇短篇 BPC ↓** | 5.1660 | **4.7935** | **-0.3725 ↓** |
| **中文 80 篇短篇 BPB ↓** | 1.7218 | **1.5978** | **-0.1240 ↓** |
| **ARC-Easy (2,376 题) `acc_norm` ↑** | 28.70% | **29.29%** (`acc_raw` 28.96%) | **+0.59% ↑** |
| **CMMLU (11,582 题) `acc_norm` ↑** | 25.20% | **28.28%** (`acc_raw` 25.35%) | **+3.08% ↑** |

- **四桶分域 4K `val_loss` (K=3)**：`knowledge: 3.5886` | `story: 2.2098` | `dialogue: 2.4661` | `code_math: 1.1508`
- **终局 `K=1..4` 深度扫描**：`K=1: 3.0879 | K=2: 2.5491 | K=3: 2.5400 | K=4: 2.5617`（`K=3` 稳居最优）

### 3.2 4K 长上下文大海捞针（Needle-in-a-Haystack / 实体抽取）

| 模型 | 512 tok (MCQ / Gen) | 900–1024 tok (MCQ / Gen) | 2048 tok (MCQ / Gen) | 3500 tok (MCQ / Gen) |
|---|---|---|---|---|
| **纯血 CNN 57.34M (1K)** | 0.0% / 0.0% | 0.0% / 0.0% | — | — |
| **Hybrid 57.08M (4K)** | **100.0% / 100.0%** | **100.0% / 90.0%** *(32-tok: 100%)* | **100.0% / 90.0%** | **100.0% / 70.0%** |

> **关键发现（Induction Head 锚点分析）**：在 3,500 tokens 的贪心生成中，唯一出现的少量未命中全部源于测试句中连续两个 `「` 导致的拷贝头复读（把题干前半段一起抄出），而 4 选 1 似然准确率全区间保持 **100.0%**，第二条测试针（`银杏-4816`）在所有长度与深度上 **100% 直接抄出**。

---

## 4. Stage 2 & Stage 3：中训练退火与双轨后训练

### 4.1 Stage 2：4K 长上下文中训练退火（[`train_hybrid_mid.py`](train_hybrid_mid.py)）
- **配方**：90% 纯净预训练语料（严格零 `COIG-CQIA` 选择题污染）+ 10% 动态构造的 1K–4K 长上下文阅读理解、实体抽取与多段摘要样本。
- **结果**：700 步退火（`lr=6e-5 → 1e-5`, `K=3`）后，确定性 4K `val_loss` 从 `2.5382` 进一步压低至 **`2.4663`**（`checkpoints_57m_hybrid_mid/best.pt`）。

### 4.2 Stage 3A：正经助手轨（SFT → Coda-Only DPO → Dynamic-GRPO）
- **Prompt-Masked SFT** (`train_hybrid_sft.py`, 700 步, 50% 单轮 + 50% 2–3 轮拼接)：20 题 `bench_tiny_zh_code.py` Python Pass@1 达 **18/20 (90.0%)**。
- **Coda-Only DPO** (`train_hybrid_dpo.py`, 100 步, 仅训 16.4% 参数)：耗时 35s，Pass@1 `17/20 (85.0%)`。
- **Dynamic-Sampling GRPO** (`train_hybrid_grpo.py`, `G=8`, `kl_beta=0.04`, Coda-Only)：跑满 100 个真有效梯度步（动态丢弃重抽 132 个零方差组），Pass@1 `16/20 (80.0%)`，**零遗忘复测**：ARC-Easy `28.62%`（vs Base `29.29%`）、CMMLU `28.03%`（vs Base `28.28%`）。

### 4.3 Best-Effort 反过拟合通用助手（[`train_hybrid_chat_best.py`](train_hybrid_chat_best.py)）
- 合并并**严格去重**本地全部干净指令池（每条 prompt 仅出现 1 次，过滤选择题腔与身份污染词），共 **13,494 条唯一指令**（`train=13,094, val=400`），开启 `dropout=0.05` 与温和 `lr=5e-5 → 5e-6`。
- `val_loss` 单调下降至 **`2.7791` (step 600)** 后自动早停，产出泛化能力最强的正经助手 `checkpoints_57m_hybrid_chat_best/best.pt`。

### 4.4 Stage 3B：可插拔「鸡狗+爱祥」Coda-Only 风格卡带（[`train_hybrid_mygo.py`](train_hybrid_mygo.py)）
- 仅训 `coda.* + norm_f.* + logit_bias`（16.4% 参数），500 步仅耗时 **17 秒**（`loss 4.95 → 0.73`），产出独立卡带 `checkpoints_57m_hybrid_mygo/best.pt`。
- 日常角色对话人味自然；但在仅 11 条样本的 JSON 身份卡上仍出现向单模版坍缩现象，后续需对齐提示词句式并扩充对比样本。

---

## 5. 公平擂台赛总榜（同体量五强 + 越级挑战 350M–500M 巨人）

全员 BF16、RTX 5070 Ti、同一套零刷分评测集（[`arena_hybrid_showdown.json`](arena_hybrid_showdown.json) & [`arena_hybrid_vs_giants.json`](arena_hybrid_vs_giants.json)）：

| 模型 | 架构 | 参数量 (倍数) | **中文 80 篇 BPC ↓** | **中文 BPB ↓** | **20 题中文常识 ↑** | **20 题 Python Pass@1 ↑** |
|---|---|---:|---:|---:|---:|---:|
| **Ours: Hybrid-57M (Best-SFT)** | **5 `ins` + 1 `voc` × K=3 (4K)** | **57.08M (1.0×)** | **5.039** | **1.680** | **19 / 20 (95%)** | **13 / 20 (65%)** |
| Ours: Pure-CNN-57M (Chat-v3) | 纯循环 CNN (0 attn, 1K) | 57.34M (1.0×) | 5.421 | 1.807 | 17 / 20 (85%) | 6 / 20 (30%) |
| MiniMind2-Small | 纯 Transformer | 25.83M (0.5×) | 5.672 | 1.891 | 19 / 20 (95%) | 0 / 20* |
| MiniMind2 | 纯 Transformer | 104.03M (1.8×) | 5.264 | 1.755 | 18 / 20 (90%) | 0 / 20* |
| SmolLM2-135M-Instruct | 纯 Transformer | 134.52M (2.4×) | 6.776 | 2.259 | 15 / 20 (75%) | 14 / 20 (70%) |
| LFM2-350M (LiquidAI) | 10 Conv + 6 GQA Hybrid | 354.48M (**6.2×**) | 6.112 | 2.037 | 18 / 20 (90%) | 15 / 20 (75%) |
| SmolLM2-360M-Instruct | 纯 Transformer | 361.82M (**6.3×**) | 6.309 | 2.103 | 17 / 20 (85%) | 15 / 20 (75%) |
| Qwen2.5-0.5B-Instruct | 纯 Transformer (18T tokens) | 494.03M (**8.7×**) | **3.672** | **1.224** | **19 / 20 (95%)** | **17 / 20 (85%)** |

*\*注：MiniMind2 系列在 `transformers 5.x` 下存在生成模板兼容问题，其似然指标（BPC/BPB/ZH20）均正常有效。*

**全新未见阅读理解对比（雪球仓鼠 / 图书馆）**：
- **Hybrid-57M (Best-SFT)** 精准答出「小明的仓鼠叫雪球，最喜欢吃葵花籽」及「每周一闭馆维护，开放时间为上午9点到晚上8点」；
- **Pure-CNN-57M** 则完全失焦（「小白兔和妈妈的叫声是白兔」「明天早上的早间新闻」）。

---

## 6. 已知局限与 128M Scaling 展望

1. **当前 57M 的能力边界**：两位数直接心算（无 CoT 竖式）与复杂多步推理仍受限于 57M 参数容量；开放式长指令（如写病假条）偶尔出现角色漂移。
2. **下一代 128M 双语 Scaling 建议**：
   - 拓扑沿用 `Prelude(2 ins) → Core(5 ins + 1 voc) × K=3 → Coda(2 ins)`，升级至 `d_model=896, ffn_hidden=2432, n_heads=14, n_kv_heads=2, vocab=32,768`（中英双语 BPE）；
   - 语料目标 **2.5B–5.0B tokens**，配比建议：**35% 中文教育 + 25% 英文教育 + 20% 代码与数学推理 + 15% 叙事对话 + 5% 4K 长上下文检索**（退火期提至 15%），全面冲刺 500M 级对手。
