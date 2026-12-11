# Looped Pure-CNN：单卡从零构建 57.34M 纯血循环卷积大语言模型技术报告

> **硬件平台**：单卡 NVIDIA GeForce RTX 5070 Ti (16 GB VRAM, Blackwell sm_120, BF16) / Intel Core Ultra 7 270K Plus / 32 GB RAM  
> **代码与权重根目录**：`E:\cnn-llm\`  
> **核心结论**：在 100% 不使用任何 Attention 机制与 KV Cache 的前提下，通过**三段式循环深度（Recurrent-Depth）+ 多尺度门控因果卷积 + Coda 可插拔风格卡带 + 动态采样 GRPO（DAPO）**，我们在单张消费级显卡上完整跑通了 **Pretrain → Mid-train → SFT → DPO → Dynamic-GRPO** 五阶段现代大语言模型技术栈。最终 57.34M 纯血循环 CNN 在 80 篇未见中文短篇 BPC 上达到 **5.166**（优于 104M Llama Transformer `MiniMind2` 的 5.264）、推理速度达到 **108.8 tok/s**（1.41× 于 MiniMind2）、20 题中文常识二选一达到 **90%**（MiniMind2 为 70%），并在动态采样 GRPO 后将 20 题可执行 Python 单元测试 Pass@1 从 70% 提升至 **95%**，同时保持几乎零对齐税（Alignment Tax ≈ 0）。

---

## 1. 研究动机与硬件边界

大语言模型几乎被 Transformer 架构垄断，但在消费级端侧与中小规模（10M–200M）场景下，纯因果卷积（Pure-CNN）具有两项极具吸引力的结构特性：
1. **显存与预填充复杂度严格线性 $O(L)$**：无 $O(L^2)$ 注意力矩阵，推理期无需不断膨胀的 KV Cache，理论上仅需固定大小的环形卷积缓存即可实现 $O(1)$ 状态解码。
2. **参数效率瓶颈与破局点**：传统直筒 CNN 在小参数下受限于**理论感受野不足**与**有效感受野指数衰减**。本工作提出将**循环深度（Recurrent-Depth / Universal Looping）**引入纯因果卷积骨干，在不增加参数量的前提下将有效深度翻倍至 **22–28 层**，以算力换深度，探索纯血 CNN 在 `<200M` 档位正面硬刚 Transformer 的真实边界。

在单卡 RTX 5070 Ti（16 GB）上，我们实测了从头预训练的硬件甜点区：**10M–20M** 适合分钟级架构消融与排雷，**50M–128M** 是单卡数小时至一天内可充分收敛的最佳甜点区。

---

## 2. 核心架构演进：从 v1 直筒到 v3 循环纯血 CNN

### 2.1 三代架构消融（11.5M 同参数、3,000 步）

我们在 11.5M 规模下进行了严格同条件的架构消融（如图 1a 所示）：
- **v1（基线，8 层独立卷积）**：`dilations=(1,2,4,8,1,2,4,8)`，感受野仅 181（远小于 512 上下文），最佳 `val_loss = 4.5676`。
- **v2（失败对照，Sandwich Norm + `d=64`）**：`val_loss` 反而恶化至 `4.7020`（`+0.134`）。根因分析发现两处致命冲突：（1）`post_norm` 将分支输出强行拉回 RMS≈1，当场作废了 `_init_weights` 中的 $1/\sqrt{2L}$ 残差缩小初始化，导致残差流初期方差膨胀；（2）在 8 层小模型中硬塞 `d=64` 导致高达 42.9% 的卷积算力浪费在左侧 zero-pad 上。
- **v3（Looped Pure-CNN，胜出）**：采用三段式循环拓扑 + Pre-Norm LayerScale + 温和膨胀 + 输入回注 + 零初始化 FiLM，同参数量下将 `val_loss` 压至 **`4.4768`**，全面反超 v1。

![图 1：11.5M 架构消融与 57.34M 四域 Test-Time 循环深度扫描](figures/fig1_arch_ablation_and_scaling.png)

### 2.2 57.34M 旗舰版拓扑设计（`model.py`）

将验证成功的 v3 架构放大至 **57,336,704 参数（57.34M）**，所有矩阵维度严格对齐 128 倍数以吃满 Blackwell Tensor Core：

```text
Input IDs (vocab=16384, <|bos|> / <|endoftext|>)
  └─▶ Token Embedding (d_model=640, 10.49M, Weight-Tied with lm_head)
        └─▶ Prelude: 2 independent ConvBlocks (d = 1, 2)
              └─▶ Core: 6 weight-shared ConvBlocks (d = 1, 2, 4, 8, 16, 32) × K loops
                    ├─ Zero-Init Per-Step FiLM on Conv Pre-Norm: h = RMSNorm(x) * (1 + film[k])
                    └─ Input Injection: h = h + inject[k] * x0   (init 1/(k+1))
              └─▶ Coda: 2 independent ConvBlocks (d = 1, 1)  [Pluggable 9.38M Style Cartridge]
                    └─▶ RMSNorm → lm_head + logit_bias
```

- **单块结构（`ConvBlock`）**：Pre-Norm（`F.rms_norm`，显式将权重 cast 至输入 BF16 以走融合快路径）+ 可学习 **LayerScale**（`init = 1/√(2·L_eff)`）+ SwiGLU FFN（`ffn_hidden=1792`）。
- **多尺度门控因果卷积（`MultiScaleGatedCausalConv1d`）**：主路 `k=7` 严格左侧填充膨胀卷积 + 并联 `k=3, d=1` 稠密局部分支（消除大膨胀网格空洞）+ 门控支路 `k=3, d=1` 因果卷积调制（Delta 初始化最右 tap 为 `1.0`，`gate_conv.bias` 初始化为 `+1.0` 防止初期门控压死分支）。
- **等效深度与算力当量**：`K=3` 时等效 **22 层**、感受野 **1,165 ≥ 1,024**，每 token 计算量约 **617 MFLOPs**（`K=4` 达 28 层 / 786 MFLOPs），以 57.34M 参数实现了对标 103M–131M 稠密 Transformer 的计算深度。如图 1b 所示，在全部四个验证域上，`K=1 → K=2 → K=3` 均呈现严格单调下降，`K=3` 成为全域最优甜点。

---

## 3. 红队审计与关键工程排雷

在启动 0.75B 大规模预训练前，我们执行了严格的红队代码与数据审计，拦截并修复了 5 处高危静默 Bug：
1. **【P0】`generate()` 锁死 `eval()` 模式**：训练期采样若未在 `finally` 中恢复 `self.training`，会导致随机变深度 `K ∈ {2,3,4}` 与 `loop_drop=0.05` 在第一次 eval 后静默失效、全程锁死 `K=4`。
2. **【P0】BPE 分词器顺序截断偏科**：原脚本按文件名排序读取固定条数，会导致单一文件吃光词表配额；改为 **四桶严格 Round-Robin 轮询抽样 + 专名种子**，并在训后审计各域 `tok/char` 压缩率。
3. **【P0】Coda 风格卡带隔离边界**：`step_film` 与 `inject` 位于冻结 Core 内部，后训练阶段动它们会将冻结层推出分布；严格将 `--coda-only` 限定在 Core 之后的 **`coda.* + norm_f.* + logit_bias`**（占 16.4% 参数）。
4. **【P1】优化器 `no_decay` 分组与 `F.rms_norm` 融合**：将 `norm / bias / ls_ / inject / step_film / tok_emb` 划入 `weight_decay=0.0` 分组，防止长训练衰减增益；修复 `F.rms_norm` 的 BF16 权重 dtype 对齐后单步提速 **1.38×**、节省 1.1 GB 显存。
5. **【P1】零因果泄露单元测试（`test_causality.py`）**：每次修改架构均强制通过 `K=4` 前向 `max_diff == 0.0` 与梯度 `future_grad == 0.0` 双重断言。

---

## 4. 6.44 亿 Unique Tokens 预训练实录

### 4.1 四桶均衡语料配方（`tokenizer_750m_16k.json`）

通过 ModelScope 高速通道（~7 MB/s）与 hf-mirror 分散 Range 抽样（4 段均匀切片防头部偏差），构建了全文 BLAKE2b 去重、包裹 `<|bos|>/<|endoftext|>` 的 **643,750,888 unique tokens** 训练集与 **6.37M** 四域独立验证集：

| 数据桶 | 代表语料 | Unique 文档数 | 训练 Tokens | 占比 | 最终验证 Loss (`K=3`) |
|---|---|---:|---:|---:|---:|
| **知识/教科书** | 去噪 `wiki_zh` + `Fineweb-Edu-Chinese-V2.1` (48片) | 203,423 | 218.0M | 33.9% | `4.3013` |
| **故事/网文** | `TinyStoriesZh 1M` + `webnovel-chinese` (4段分散) | 1,049,938 | 230.0M | 35.7% | `2.7833` |
| **对话/问答** | `COIG-CQIA` + `minimind pretrain_t2t_mini` | 486,251 | 141.4M | 22.0% | `2.8196` |
| **代码/数学** | `code_alpaca_zh` + `MetaMathQA_GSM8K_zh` + `python-codes-25k` | 284,269 | 54.4M | 8.5% | `1.7839` |

### 4.2 10,000 步训练表现

在 RTX 5070 Ti 上以 `batch_size=8, grad_accum=8, seq_len=1024`（65,536 tok/step，共 6.55 亿 tokens ≈ **1.02 Epoch**）训练 10,000 步，BF16 峰值显存仅 **11.25 GB / 16 GB**，吞吐达 **45k–53k tok/s**，总耗时约 4.5 小时。如图 2 所示，训练全程无任何尖峰或过拟合，最终混合验证集在 `step 10000` 达到最低 **`val_loss(K=3) = 3.1386`**。

![图 2：57.34M 纯血循环 CNN 10,000 步预训练曲线](figures/fig2_pretrain_curve_57m.png)

---

## 5. `<500M` 开源微小模型全维度擂台赛

为客观定位 57.34M 纯血循环 CNN 的真实战力，我们在同一张 RTX 5070 Ti 上拉取了 `MiniMind2-Small (25.8M)`、`MiniMind2 (104.0M)`、`SmolLM2-135M/360M-Instruct` 及中文天花板 `Qwen2.5-0.5B-Instruct (494.0M)` 进行全维度实测（如图 3 所示）：

| 模型 | 架构 | 参数量 | 训练语料 | 中文 BPC ↓ | 推理速度 ↑ | 峰值显存 | 中文常识 2选1 ↑ | ARC-Easy (2,376) | CMMLU (11,582) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Ours Looped Pure-CNN** | **100% 纯血 CNN** | **57.34M** | **0.64B** | **5.166** | **108.8 tok/s** | **0.123 GB** | **90%** (18/20) | **28.70%** | **25.20%** |
| **MiniMind2-Small** | Llama Transformer | 25.83M | ~10B | 5.672 | 140.6 tok/s | 0.060 GB | 65% (13/20) | 27.31% | 25.63% |
| **MiniMind2** | Llama Transformer | 104.03M | ~10B | 5.264 | 77.4 tok/s | 0.209 GB | 70% (14/20) | 26.47% | 25.11% |
| **SmolLM2-360M-Instruct** | Llama Transformer | 361.82M | 4.0T | 6.206 | — | — | — | 56.40% | 25.01% |
| **Qwen2.5-0.5B-Instruct** | Llama Transformer | 494.03M | 18.0T | **3.672** | 42.6 tok/s | 1.043 GB | **95%** (19/20) | **65.91%** | **50.35%** |

![图 3：500M 以下开源微小模型四维擂台赛总榜](figures/fig3_arena_leaderboard.png)

**核心评测发现**：
1. **同梯队（`<150M`）中文建模与速度双杀**：在 80 篇全模型零重叠中文短篇上，57.34M 纯血 CNN 取得 **5.166 BPC**，显著优于 104M `MiniMind2`（5.264，配对 $t=3.21, p\approx 0.002$）；即使未启用环形卷积缓存，推理速度仍达 **108.8 tok/s**（1.41× 于带 KV Cache 的 MiniMind2，2.55× 于 Qwen2.5-0.5B），且在 20 题中文日常常识二选一上以 **90%** 逼近 494M 的 Qwen2.5-0.5B（95%）。*(注：BPC 对比采用我方 Base 与对方发布 Instruct 权重，属“发布权重实测对比”。)*
2. **标准化考试的规模阈值**：在 11,582 题 CMMLU 上，所有 `<400M` 模型（含 104M MiniMind2 与 362M SmolLM2）均卡在 25% 随机基线，仅 494M + 18T 语料的 Qwen2.5-0.5B 突破至 50.35%；而在 2,376 题英文 ARC-Easy 上，我方 57.34M 以 `28.70%` 小幅领先 MiniMind2 家族。

---

## 6. 后训练探索：文学中训练、Coda 卡带 SFT、DPO 与动态采样 GRPO（DAPO）

在通用基模之上，我们系统验证了四种后训练范式：
1. **文学中训练与 Coda 风格卡带**：剔除含 `故选A` 的刷题语料，使用 18,000 章干净网文与散文退火 800 步；随后在 Stage 3 启用 `--coda-only` 仅微调 16.4% 参数（9.38M），成功将特定角色对话风格注入输出头而不破坏底座。
2. **Prompt-Masked Chat-SFT**：对 `用户：...\n助手：...<|endoftext|>` 实施严格 Prompt Loss Masking（`ignore_index=-100`），将对话干净闭嘴率（Clean EOS）推升至 **97%**，Bigram 重复率压至 **6.7%**（全场最低）。
3. **动态采样 GRPO（DAPO 风格，RLVR）**：
   - 在初期固定采样 GRPO 中，我们观察到 `0/6`（太难）与 `6/6`（太简单）均会触发 `zero-var skip` 浪费算力。
   - 随后我们构建了 **500 题可验证题库**（400 Train + 100 严格零重叠 Held-out，涵盖 250 世界知识 + 150 小学数学/逻辑 + 100 `exec()` 校验通过的 Python 函数），并实现了 **动态采样 GRPO（`G=8`, `coda_only`, `kl_beta=0.04`）**：遇零方差组当场重抽，122 次采样即完成 **100 个有效更新步**（仅 18% 丢弃，接受组平均通过率 **45.6%**，平均 KL 稳在 **0.0323**）。
   - **量化成果（如图 4）**：在标准 20 题可执行 Python 单元测试上，动态采样 GRPO 将 Pass@1 从 `70%` 狠狠提纯至 **`95%`（19/20）**（超越 MiniMind2-104M 的 75%）；在 100 题严格零重叠留出集上，数学/逻辑通过率翻倍（`2/30 → 4/30`）；且全量复测 ARC-Easy（`27.48% → 27.53%`）与 CMMLU（`24.99% → 24.96%`）证实 **Coda-Only DPO/GRPO 几乎实现零遗忘（Alignment Tax ≈ 0）**。

![图 4：后训练与动态采样 GRPO 跃升及零遗忘验证](figures/fig4_posttrain_dapo_grpo.png)

---

## 7. 局限性与未来演进

本实验同样清晰暴露了 **57M + 100% 纯静态卷积** 的两处物理边界：
1. **缺乏动态复制机制（Induction Head）**：在阅读理解实体抽取与多位数算术抄写中，纯卷积缺少 $QK^T$ 动态寻址，容易将题干数字或实体抄偏。
2. **小参数与小样本的泛化天花板**：100 题严格零重叠留出集 `6/100` 的成绩表明，57M 模型对分布内模式提纯极强，但跨任务零样本迁移仍受限于 0.64B 预训练规模。

**下一步高 ROI 演进方向**：
- **语料扩容至 3B–5B tokens**：锁定最优 `K=3`（省去第 4 轮 19% 算力），在单卡 5070 Ti 上训 2–3 天，冲击 `<0.2B` 中文综合实力榜首。
- **4K–16K 长上下文与 $O(1)$ 推理**：在 `Core` 末层引入多尺度因果 EMA / FFT 长卷积，并为 `generate()` 补上环形卷积缓存（Rolling Conv Cache），将生成速度再推高一个数量级。
