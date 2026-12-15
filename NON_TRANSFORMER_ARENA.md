# Non-Transformer / Pure-CNN Family Arena — RTX 5070 Ti

**Date:** 2026-12-11  
**Hardware:** NVIDIA GeForce RTX 5070 Ti (16 GB, sm_120), CUDA 12.8  
**Software:** Python 3.13.13, PyTorch 2.11.0+cu128, transformers 5.27.0, tokenizers 0.23.3  
**Precision:** BF16 for every model in every benchmark  
**Deliverable:** `E:\cnn-llm\NON_TRANSFORMER_ARENA.md`

---

## Executive Summary

| Rank (zh BPC) | Model | Family | Params | **zh BPC ↓** | en BPC ↓ | ARC-Easy acc_norm | CMMLU acc_norm | tok/s ↑ | Peak VRAM |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | **Ours — Looped Pure-CNN** | pure CNN, 0 attention | **57.34M** | **5.165** | 2.386 | 27.40% | 27.40% | 95.6 | **0.123 GB** |
| 2 | LFM2-350M | 10 conv + 6 attention hybrid | 354.48M | 6.112 | 1.034 | **38.80%** | **29.99%** | 79.2 | 0.674 GB |
| 3 | Mamba-130M | SSM + 1D conv, 0 attention | 129.14M | 6.549 | **1.010** | 38.05% | 27.66% | 49.5 | 0.258 GB |
| 4 | CNN-LM 55M | pure CNN, reconstructed | 55.65M | 15.942 | 2.622 | 29.50% | 24.27% | **284.2** | 0.335 GB |

**Headline findings**

- **Ours wins the primary Chinese language-modeling metric by a wide, statistically overwhelming margin.** 5.165 BPC vs 6.112 for LFM2-350M (**+0.952 BPC, paired t = 23.4**), 6.549 for Mamba-130M (**+1.387, t = 34.4**), and 15.942 for CNN-LM (**+10.77**). It does this with **6.2× fewer parameters than LFM2** and **2.25× fewer than Mamba**.
- **LFM2 is the best assistant, but it is not a pure CNN.** It wins ARC-Easy (38.80% norm / 50.38% raw), CMMLU (29.99%), and the generation taste test (8/10). Yet 6 of its 16 layers are full GQA attention, and it still loses Chinese BPC to a 57M model. Its win is a size/post-training/attention win, not a convolutional win.
- **Mamba wins English BPC, narrowly.** 1.010 BPC vs LFM2's 1.034 and ours' 2.386. It is 100% attention-free and only 129M, but it is English-centric (Chinese BPC 6.549), and its 49.5 tok/s is a lower bound because the official `mamba_ssm`/`causal_conv1d` CUDA kernels are unavailable on this Windows stack.
- **CNN-LM 55M is the speed king but English-only.** 284 tok/s, 0.335 GB, English BPC 2.622. Ours is 0.219 BPC better on English (t = 3.64), but that gap is within the uncertainty of CNN-LM's reconstructed forward — treat it as a near-tie. BLiMP 64.21% as reported. On Chinese it collapses to 15.942 BPC because GPT-2 BPE spends 2.154 tokens/char and the model never saw Chinese. Its forward pass had to be reconstructed (official code is 404); the reconstruction matches all 53 state-dict keys, reproduces 65–70% BLiMP on a 6-paradigm sample, and gives 46.8–91.2 ppl on BabyLM dev slices vs the card's 41.4–44.3.
- **Ours is the most efficient Chinese model in the arena.** Fastest Chinese-capable throughput (118.8 chars/s), smallest VRAM (0.123 GB), and the cleanest generator (5/5 EOS, 0.14 bigram repetition). Its weakness is semantics: 27.4% ARC / 27.4% CMMLU / 2/10 taste — a capacity limit, not a decoding artifact.
- **No single winner.** The trade-off is clean: pure CNN wins Chinese language modeling per parameter (ours) and raw English throughput (CNN-LM); a small attention hybrid wins knowledge and chat (LFM2); an SSM wins English BPC per parameter (Mamba). RWKV-7 0.1B was skipped because it is not directly loadable without fla/Triton custom kernels.

> **Primary metric caveat:** the required held-out Chinese BPC is out-of-domain for Mamba and CNN-LM (both English-pretrained), so their Chinese scores mostly measure language/tokenizer coverage. The supplementary English BPC on 16 TinyStories is included precisely to give the English models a fair counterweight; it is out-of-domain for CNN-LM (BabyLM). ARC/CMMLU are 0-shot, option-text likelihood tests, and at <350M CMMLU is within 5 points of chance for every model.

---

## 1. Contenders

| Model | Family / topology | Attention layers | Params | Tokenizer / vocab | Checkpoint used |
|---|---|---|---:|---|---|
| **Ours — Looped Pure-CNN** | 2 prelude + 6 shared core × K=3 + 2 coda, multi-scale gated causal conv, d=640, no attention | **0 / 22 block applications** | **57.34M** | custom byte-BPE, 16,384 | `checkpoints_64m_deep/best.pt` (base, step 10,000); `checkpoints_57m_dapo_grpo/best.pt` (chat) |
| **Mamba-130M** | Mamba SSM: 24 layers of 1D causal conv + selective state-space scan, no attention | **0** | 129.14M | GPT-NeoX, 50,280 | `arena/mamba_130m` (`state-spaces/mamba-130m-hf`) |
| **LFM2-350M** | Hybrid: 10 gated short-conv layers + 6 GQA full-attention layers (16 total), d=1024 | **6 / 16** (37.5%) | 354.48M | LFM2 BPE, 65,536 | `arena/lfm2_350m` (`LiquidAI/LFM2-350M`, post-trained) |
| **CNN-LM 55M** | 8 pre-norm blocks of dilated causal Conv1d(k=3) + sigmoid-GLU + Conv1d(k=1), no attention; learned absolute positions | **0** | 55.65M | GPT-2 BPE, 50,257 | `arena/cnnlm55/convlm55-base/slim.pt` (base); `chat55-mix/slim.pt` (chat) |
| **RWKV-7 0.1B** | RWKV-7 linear-attention / recurrent | — | 191M | RWKV World, 65,536 | **Skipped — see §1.1** |

¹ Parameter counts are **unique/live** parameters. Ours has 67.82M `state_dict` entries because the tied embedding is stored twice; CNN-LM's state dict has 81.38M entries for the same reason (`lm_head.weight` is stored separately from `tok_emb.weight`), against 55.65M live parameters.

### 1.1 Why RWKV-7 was skipped (honest status)

The task allows an RWKV entry only if it is `<300M` **and** directly loadable in PyTorch/transformers without compiling custom CUDA kernels. None of the offered RWKV checkpoints meets both conditions:

- **`fla-hub/rwkv7-0.1B-g1` (191M).** The HF repo ships a four-line `modeling_rwkv7.py` whose entire content is `from fla.models.rwkv7 import RWKV7ForCausalLM, RWKV7Model, RWKV7Config`. It is not a self-contained HF implementation; it requires the `fla` (flash-linear-attention) package. On this Windows / Python 3.13 / PyTorch 2.11 stack `fla` is absent, and its RWKV-7 path depends on Triton/CUDA kernels. Direct import fails with `ModuleNotFoundError: No module named 'fla'`.
- **`BlinkDL/rwkv-7-world`.** Ships raw `.pth` weights (`RWKV-x070-World-0.1B-...pth`) that require the RWKV-LM repository's custom CUDA/runtime code; there is no `config.json`/`modeling_*.py` and no `transformers` `AutoModel` entry point.
- **`RWKV/rwkv-6-world-1b6` and `RWKV/v5-Eagle-7B`.** Both exceed the `<300M` parameter cap.

Per the task's rule, RWKV-7 was therefore skipped cleanly rather than benchmarked through a non-official reimplementation. This is a coverage gap, not a negative result about RWKV.

---

## 2. Methodology

### 2.1 Held-out Chinese BPC (primary language-model metric)

**Corpus.** All **80 stories** in `E:\cnn-llm\data_sft\raw\short_stories.jsonl` — the entire clean pool, no cherry-picking:

- 80 documents, **12,019 non-whitespace characters**, **10,297 CJK characters**.
- Average 150 chars/doc (range 139–188).

**Formula.** For each document with token sequence \(x_1..x_T\):

\[
\mathrm{BPC} = \frac{\sum_d \sum_{t=2}^{T} -\ln p(x_t \mid x_{<t}, \mathrm{BOS})}{\ln 2 \cdot \sum_d \mathrm{chars}(d)}
\]

`chars(d)` = non-whitespace characters (CJK + punctuation), identical for every model. Logits are upcast to float32 before `log_softmax`; the BOS position is excluded from scoring.

**BOS protocol.** Each model is conditioned on its own document-start token, then the BOS position is excluded:

| Model | BOS token | id |
|---|---|---:|
| Ours | `<|bos|>` | 0 |
| Mamba-130M | `<|endoftext|>` (GPT-NeoX BOS) | 0 |
| LFM2-350M | `<|startoftext|>` | 1 |
| CNN-LM 55M | none (GPT-2 has no BOS; token 1 is scored as the continuation) | — |

**Why BPC.** The tokenizers have very different densities on the same Chinese text (ours 0.805 tokens/char, LFM2 0.978, Mamba 1.407, CNN-LM 2.154). Per-token loss would reward the 6k/16k-vocab tokenizers and punish GPT-2; bits-per-character removes that bias.

### 2.2 Supplementary English BPC

Because CNN-LM and Mamba are English-centric, Chinese BPC alone would be a tokenizer/domain contest rather than an architecture contest. As a supplementary check, the same BPC protocol was run on **16 held-out TinyStories V2 (GPT-4) validation stories** (`roneneldan/TinyStories`, validation split): **12,461 non-whitespace characters**, 241–1,952 chars/story. This is clearly labelled as supplementary; the primary metric remains Chinese BPC. CNN-LM has no BOS; the others use their BOS.

### 2.3 ARC-Easy (full test, 2,376 questions)

- Source: `E:\cnn-llm\arena\benchmarks\arc_easy_test.parquet`, all **2,376** rows.
- 2,365 questions have 4 choices, 7 have 3, 4 have 5; mean chance accuracy = **25.02%**.
- Prompt: `Question: {question}\nAnswer:`; each option text is scored as the continuation.
- **acc_raw** = highest total log-probability option; **acc_norm** = highest length-normalized log-probability (mean per answer token). Both are reported; `acc_norm` is the primary ARC number in the literature.
- No few-shot examples, no chain-of-thought — a pure 0-shot likelihood test.

### 2.4 CMMLU (full test, 11,582 questions)

- Source: `E:\cnn-llm\arena\benchmarks\cmmlu\test`, all **67 subjects / 11,582** questions.
- Prompt: `以下是单项选择题，请选择正确答案。\n\n{question}\nA. ...\nB. ...\nC. ...\nD. ...\n答案：`
- Each option text is scored as the continuation; **acc_raw** and **acc_norm** are reported, chance = **25%**.
- LFM2-350M is post-trained and has a native ChatML template, so it is evaluated with `apply_chat_template` (both for MCQ and generation); the other models are evaluated as base completion models with the plain prompt. This is the model's native inference format, not a prompt-tuning advantage.

### 2.5 Inference speed and peak VRAM

- Batch size **1**, BF16, RTX 5070 Ti, **100 forced new tokens** (no EOS early stop).
- Sampling: temperature 0.8, top-k 40, repetition penalty 1.15.
- 2 warm-up runs, then **3 measured repetitions**; median wall time reported.
- `torch.cuda.synchronize()` around each run; `torch.cuda.reset_peak_memory_stats()` before each repetition; peak = `max_memory_allocated` (includes weights + activations).
- Cache policy (honest as-shipped):
  - Ours: **no KV/conv-state cache** — every token re-runs the full prefix through 2 prelude + 6 core × 3 loops + 2 coda = 22 block applications.
  - Mamba / LFM2: their `transformers` built-in state/KV caches. On this Windows stack `causal_conv1d` and `mamba_ssm` are not installed, so the conv/scan kernels fall back to eager PyTorch (transformers prints a "much slower" warning). Their tok/s is therefore a **lower bound** vs the official CUDA kernels.
  - CNN-LM: no streaming cache was released with the weights; the official repo code is unavailable, so we use the same full-prefix recompute policy as ours.
- Chinese prompt: `人工智能正在改变世界，` (model-specific token count; 100 generated tokens are what is measured).

### 2.6 Short Chinese + English generation taste test

**Prompts (3 Chinese + 2 English):**

| # | Lang | Prompt |
|---:|---|---|
| 1 | zh | 请用一句话解释什么是光合作用。 |
| 2 | zh | 写一首关于秋天的五言绝句。 |
| 3 | zh | 推荐一道适合冬天吃的家常菜，并简单说明做法。 |
| 4 | en | Explain in one sentence why the sky is blue. |
| 5 | en | Write a short poem about the ocean. |

**Protocol.** One generation per prompt, seed 1234, temperature 0.7, top-k 40, repetition penalty 1.15, max 200 new tokens, stop at the model's EOS. Chat checkpoints use their native template:

- Ours (chat): `[BOS]用户：{q}\n助手：`
- LFM2-350M: native ChatML template (`<|im_start|>user ... <|im_end|>\n<|im_start|>assistant\n`)
- CNN-LM (chat): `User: {q}\nAssistant:` (the template documented in its model card)
- Mamba-130M and CNN-LM (base): plain prompt + newline (base completion).

**Rubric (0/1/2 per prompt, total /10).**

- **2** = on-topic, coherent, meets the prompt's core constraint (correct fact / poem form / usable recipe).
- **1** = partially on-topic or coherent, but wrong fact, broken form, or mixed language.
- **0** = off-topic, incoherent, degenerate, or wrong language with no usable content.

Generation health is also reported: EOS rate, output length, CJK ratio, and char-bigram repetition \(1 - \frac{\#\text{unique bigrams}}{\#\text{bigrams}}\).

## 3. Results

### 3.1 Headline scoreboard

| Rank (zh BPC) | Model | Family | Attn layers | Params | **zh BPC ↓** | en BPC ↓ | ARC-Easy acc_norm | CMMLU acc_norm | tok/s ↑ | Peak VRAM |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | **Ours — Looped Pure-CNN** | pure CNN | **0** | **57.34M** | **5.1654** | 2.3858 | 27.40 | 27.40 | 95.6 | **0.123 GB** |
| 2 | **LFM2-350M** | 10 conv + 6 attn hybrid | 6/16 | 354.48M | 6.1123 | 1.0336 | **38.80** | **29.99** | 79.2 | 0.674 GB |
| 3 | **Mamba-130M** | SSM + 1D conv | **0** | 129.14M | 6.5489 | **1.0096** | 38.05 | 27.66 | 49.5 | 0.258 GB |
| 4 | **CNN-LM 55M** | pure CNN (reconstructed) | **0** | 55.65M | 15.9418 | 2.6223 | 29.50 | 24.27 | **284.2** | 0.335 GB |
| — | **RWKV-7 0.1B** | RWKV-7 | — | 191M | **skipped — not HF-loadable without fla/Triton** | | | | | |

Bold marks the best value in each metric. ARC chance = **25.02%**, CMMLU chance = **25%**. LFM2 is a hybrid, not a pure CNN: 10 of its 16 layers are gated short-conv, but 6 are full GQA attention. Mamba and ours are attention-free.

### 3.2 Held-out Chinese BPC (primary language-model metric)

| Model | Total tokens | Tokens/char | **BPC** ↓ | Per-doc mean ± std | Δ vs ours | Paired t (df=79) |
|---|---:|---:|---:|---:|---:|---:|
| **Ours 57.34M, K=3** | 9,670 | 0.805 | **5.1654** | 5.173 ± 0.528 | — | — |
| LFM2-350M | 11,752 | 0.978 | 6.1123 | 6.125 ± 0.575 | +0.9522 | **23.37** |
| Mamba-130M | 16,906 | 1.407 | 6.5489 | 6.560 ± 0.520 | +1.3870 | **34.35** |
| CNN-LM 55M (base, reconstructed) | 25,894 | 2.154 | 15.9418 | 15.946 ± 0.402 | +10.7735 | **142.33** |

All positive Δ = worse than ours. With df=79, |t| > 3.4 corresponds to p < 0.001; every gap is overwhelmingly significant.

**Analysis.**

- **Ours wins the Chinese language-modeling metric outright.** It beats LFM2-350M by **0.952 BPC** (ours is 15.5% lower loss) with **6.2× fewer parameters**, Mamba-130M by **1.387 BPC** (21.1% lower), and the 55M English CNN-LM by **10.77 BPC** (67.6% lower).
- **LFM2 is the strongest non-CNN-dominant challenger.** Its 6.112 BPC is a credible multilingual result at 350M, but it is not a pure CNN and still loses to a 57M model on Chinese. This is the cleanest evidence that the looped pure-CNN topology is not paying a language-modeling penalty at this scale.
- **Mamba's 6.549 is an English-model result, not an architecture verdict.** It spends 1.407 GPT-NeoX tokens per Chinese character and was pretrained on the English Pile; the 1.387 BPC gap to ours is mostly language/domain, not SSM-vs-CNN.
- **CNN-LM's 15.942 is a tokenizer + domain failure, not a CNN failure.** GPT-2 BPE spends **2.154 tokens per Chinese character** (25,894 tokens for 12,019 chars), and the model is trained on English BabyLM. Even so, this is the honest as-shipped number: an English pure-CNN cannot be dropped into a Chinese LM role.
- The loop count is the specified K=3; no tuning was done for this arena.

### 3.3 Supplementary English BPC (TinyStories held-out)

| Model | Tokens/char | **BPC** ↓ | Per-doc mean ± std | Δ vs ours | Paired t |
|---|---:|---:|---:|---:|---:|
| **Mamba-130M** | 0.314 | **1.0096** | 1.041 ± 0.158 | −1.2960 | −21.10 |
| LFM2-350M | 0.310 | 1.0336 | 1.056 ± 0.232 | −1.2811 | −21.17 |
| Ours 57.34M | 0.546 | 2.3858 | 2.337 ± 0.236 | — | — |
| CNN-LM 55M (base, reconstructed) | 0.309 | 2.6223 | 2.556 ± 0.292 | +0.2189 | 3.64 |

**Analysis.**

- **Mamba and LFM2 essentially tie for English BPC** (1.010 vs 1.034; 0.024 BPC apart), despite LFM2 being 2.7× larger. Mamba is an English-only model; LFM2 spreads capacity over 8 languages. This is a genuine efficiency win for the SSM.
- **Ours is 0.219 BPC better than CNN-LM on English BPC** (t = 3.64). This is a surprising cross-lingual result: a model trained on Chinese stories/code (plus the 750M-token recipe) is at least on par with a 55M English BabyLM CNN on simple English. **However, the 0.219 BPC gap is small relative to the uncertainty in CNN-LM's reconstructed forward** (see Appendix A; its BabyLM dev ppl reproduces 46.8–91.2 vs the card's 41.4–44.3, so a residual systematic error of this size is plausible). Treat ours vs CNN-LM on English as a **near-tie**, not a decisive win. The robust conclusion is that a Chinese/code-trained pure CNN is not far behind an English BabyLM pure CNN on simple English.
- **CNN-LM's 2.622 is far below its in-domain card numbers** (BabyLM test ppl 44.27; reconstructed BabyLM dev ppl 46.8–91.2). TinyStories is out-of-domain for a BabyLM model trained on child-directed speech/books, so this supplementary number should not be read as its architecture ceiling. Its BLiMP 64.21% shows the model learned English syntax; BPC on a different English distribution is harsher.
- **The two language rankings flip.** Chinese: ours ≫ LFM2 > Mamba ≫ CNN-LM. English: Mamba ≈ LFM2 ≫ ours > CNN-LM. Language specialization dominates family labels on this pair of corpora.

### 3.4 ARC-Easy (full test, 2,376 questions)

| Model | **acc_raw** | **acc_norm** | Δ acc_norm vs chance | Correct (norm) |
|---|---:|---:|---:|---:|
| **LFM2-350M** (native chat) | **50.38%** | **38.80%** | +13.78 | 922 / 2,376 |
| Mamba-130M | 42.89% | 38.05% | +13.03 | 904 / 2,376 |
| CNN-LM 55M (base) | 31.06% | 29.50% | +4.48 | 701 / 2,376 |
| Ours 57.34M (base) | 28.79% | 27.40% | +2.38 | 651 / 2,376 |

Chance = 25.02% (mean 1/n; 2,365 four-choice, 7 three-choice, 4 five-choice). 0-shot, option-text likelihood, no chain-of-thought.

**Analysis.**

- **LFM2 wins ARC-Easy on both raw and normalized accuracy.** Its 50.38% raw is the only result that looks like a real science score; length normalization drops it to 38.80%, but it is still the best norm. The 350M parameters, multilingual post-training, and 6 attention layers all help.
- **Mamba-130M is a close second (38.05% norm)** and is remarkable at 130M: Pile pretraining gives it broad English science knowledge. Its raw/norm gap (42.89 → 38.05) shows it prefers longer answer strings; the normalized score is the fairer one.
- **The two pure CNNs trail.** CNN-LM gets 29.50% norm (English BabyLM data), ours 27.40% (Chinese/code data). Ours is only 2.4 points above chance; this is a training-data coverage limit, not a decoding artifact. CNN-LM's +2.1-point edge over ours is consistent with its English-only pretraining.
- All four are far from the 60–70% ARC-Easy range of modern 1B+ instruct models; at this scale ARC is a coarse knowledge probe, not a sensitive architecture test.

### 3.5 CMMLU (full test, 11,582 questions / 67 subjects)

| Model | **acc_raw** | **acc_norm** | Δ acc_norm vs chance | Correct (norm) |
|---|---:|---:|---:|---:|
| **LFM2-350M** (native chat) | **27.76%** | **29.99%** | +4.99 | 3,473 / 11,582 |
| Mamba-130M | 24.54% | 27.66% | +2.66 | 3,204 / 11,582 |
| Ours 57.34M | 25.72% | 27.40% | +2.40 | 3,174 / 11,582 |
| CNN-LM 55M (base) | 23.75% | 24.27% | −0.73 | 2,811 / 11,582 |

Chance = 25%. Option-text likelihood; LFM2 uses its native chat template, the others plain completion.

**Analysis.**

- **LFM2 is the only model with a clear, consistent CMMLU edge** (+4.99 points norm over chance; +2.59 over ours). Its multilingual post-training and 350M capacity are doing real work, even if 30% is far from useful exam performance.
- **Ours and Mamba are statistically indistinguishable** (27.40 vs 27.66 norm; raw 25.72 vs 24.54). Ours is +2.4 points over chance, Mamba +2.7; the ordering flips between raw and normalized scoring, so there is no meaningful winner here.
- **CNN-LM is below chance on both metrics** (24.27 norm, 23.75 raw). An English-only GPT-2-tokenizer model scoring Chinese options is the expected failure mode; this is a language-coverage result, not evidence about dilated-CNN capacity.
- **CMMLU is saturated by chance at this scale.** All four models sit within 5 points of 25%; per-subject top/bottom lists (e.g., ours 40% `legal_and_moral_basis` vs 20% `high_school_politics`) are mostly noise. Do not over-interpret the 1–2-point ordering.

### 3.6 Inference speed and peak VRAM (B=1, BF16, 100 tokens)

| Model | Median / 100 tok | **tok/s** | ms/token | Chinese chars/s¹ | Peak VRAM | Weights | Cache |
|---|---:|---:|---:|---:|---:|---:|---|
| **CNN-LM 55M** | 0.352 s | **284.2** | 3.52 | **131.9** | 0.335 GB | 0.303 GB | none (recompute) |
| **Ours 57.34M** | 1.046 s | 95.6 | 10.46 | 118.8 | **0.123 GB** | 0.107 GB | none (recompute) |
| **LFM2-350M** | 1.263 s | 79.2 | 12.63 | 81.0 | 0.674 GB | 0.660 GB | state + KV |
| **Mamba-130M** | 2.021 s | 49.5 | 20.21 | 35.2 | 0.258 GB | 0.241 GB | SSM state |

¹ `tok/s ÷ (tokens/char)` from §3.2. This is the fairer cross-tokenizer throughput number, but it measures *Chinese-character* throughput; CNN-LM's 131.9 chars/s is meaningless for Chinese because its output is English bytes.

Measured repetitions (seconds): ours 1.026 / 1.046 / 1.112; Mamba 2.013 / 2.021 / 2.040; LFM2 1.246 / 1.263 / 1.323; CNN-LM 0.350 / 0.352 / 0.360. Run-to-run spread is under 8% for every model.

**Analysis.**

- **CNN-LM is the raw throughput king** (284 tok/s): 8 layers, d=512, k=3, and no attention. It is 3.0× ours and 5.7× Mamba. Its 0.335 GB peak is also modest.
- **Ours is the fastest Chinese-capable model per character** (118.8 chars/s) and uses the least VRAM (0.123 GB), despite recomputing the full prefix for every token through 22 block applications. It is 1.21× LFM2's tok/s with 5.5× less VRAM, and 1.93× Mamba's tok/s with 2.1× less VRAM.
- **Mamba's 49.5 tok/s is a lower bound.** The official `mamba_ssm` / `causal_conv1d` CUDA kernels are not installed on this Windows / Python 3.13 stack; transformers falls back to an eager PyTorch selective-scan loop. With the kernels, Mamba would be substantially faster. The same caveat applies to LFM2's conv layers (`causal_conv1d` fallback), though its attention layers use the normal SDPA path.
- **No-cache policy is honest, not optimal.** Ours and CNN-LM have no streaming cache, so per-token cost grows with context; the 100-token regime is favorable to them. At 1,000+ tokens a KV/conv-state-cached model would close much of the gap. This benchmark measures the specified short-context regime.

### 3.7 Short Chinese + English generation taste test

| Model | zh science | zh poem | zh recipe | en science | en poem | **Total /10** | EOS | Avg chars | CJK ratio | Bigram rep. |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **LFM2-350M** (native chat) | **2** | 1 | 1 | **2** | **2** | **8** | 4/5 | 249 | 0.40 | 0.27 |
| **Ours 57.34M** (chat, DAPO-GRPO) | 0 | 1 | 1 | 0 | 0 | **2** | **5/5** | 109 | 0.51 | **0.14** |
| **CNN-LM 55M** (chat) | 0 | 0 | 0 | 0 | 1 | **1** | 3/5 | 486 | 0.00 | 0.55 |
| **Mamba-130M** (base) | 0 | 0 | 0 | 0 | 0 | **0** | 0/5 | 462 | 0.54 | 0.28 |
| **CNN-LM 55M** (base) | 0 | 0 | 0 | 0 | 0 | **0** | 0/5 | 719 | 0.00 | 0.69 |

**Best answers.**

> **LFM2 — zh science (2/2):** “光合作用是一种绿色植物如何通过阳光、二氧化碳和水，将化学能转化为有机物（如葡萄糖）的过程，用于生产氧气并储存能量。” — correct mechanism, fluent Chinese, one sentence.
>
> **LFM2 — en science (2/2):** “The atmosphere scatters shorter wavelengths of light, like blue and violet, more than longer ones, leaving us to see that it appears blue during daylight hours.” — correct Rayleigh-scattering explanation.
>
> **LFM2 — en poem (2/2):** “The ocean whispers secrets deep, / Beneath the waves, where dreams reside. / Storms rage and calmness reigns supreme, / A living canvas of nature's flow.” — coherent, on-topic, poem-shaped.

**Characteristic failures.**

> **Ours — zh science (0/2):** “光能量的一种表现形式是光的传播。” — fluent Chinese, wrong concept (photosynthesis never mentioned). Ours is the cleanest generator (5/5 EOS, lowest repetition) but the weakest reasoner.
>
> **Ours — en poem (0/2):** `def processes_effectively(navigation): return (x, y)` — the chat checkpoint falls back to Python code for an English creative prompt.
>
> **Mamba — zh science (0/2):** “两者，所以你会现在看到那个月的星期开始？这样一个时间不能变成太长了呢？……” — Chinese-shaped token salad, no EOS, no photosynthesis.
>
> **CNN-LM base — zh science (0/2):** “"the golden eagle" (; ) is a long-running television series starring dafuya kakira and manda dasan…” — English-only, ignores the prompt, 64% bigram repetition, no EOS.
>
> **CNN-LM chat — en poem (1/2):** a fluent, ocean-themed English paragraph (“the salty breeze chirped against me…”) but not a poem and not addressed to the prompt.

**Analysis.**

- **LFM2 is the clear taste winner (8/10).** It is the only model that answers both Chinese and English knowledge prompts correctly, writes a coherent English poem, and attempts the Chinese poem/recipe in Chinese. Its failures are quality failures (the “五言绝句” mixes in English; the recipe invents “冰淇淋汁” and incoherent steps), not competence failures.
- **Ours is the cleanest but shallowest (2/10).** It has the best generation hygiene in the arena — 5/5 EOS, 109-char average, 0.14 bigram repetition, 0.79–0.94 CJK ratio on Chinese prompts — but the content is wrong or incoherent. The DAPO-GRPO chat checkpoint did not fix the semantic capacity limit of a 57M base at 5.17 BPC.
- **Mamba and CNN-LM are base models being asked chat questions.** Mamba produces fluent-shaped Chinese/English rambles with no EOS (0/5); CNN-LM ignores the prompt entirely and repeats (0.69 bigram repetition). CNN-LM's chat fine-tune improves EOS (3/5) and English fluency but still cannot follow the prompt or speak Chinese. Scoring them on a chat rubric is harsh but is the honest as-shipped comparison; a chat-tuned variant would be needed for a fair assistant test.

### 3.8 Verdict

- **Ours — Looped Pure-CNN 57.34M.** Best Chinese BPC in the arena by a large, statistically overwhelming margin (5.165 vs 6.112 for a 6.2× larger LFM2), fastest Chinese-capable model per character, smallest VRAM (0.123 GB), cleanest generation (5/5 EOS, 0.14 repetition). It is **not** a knowledge or chat model at this size: ARC 27.4, CMMLU 27.4, taste 2/10. The looped pure-CNN is a genuinely efficient Chinese language model; its remaining gap is semantic capacity, not decoding hygiene.
- **LFM2-350M.** Best overall assistant in the arena: ARC 38.80 norm, CMMLU 29.99, taste 8/10, English BPC 1.034. It is **not a pure CNN** (6 of 16 layers are full attention), and it loses Chinese BPC to a model 6.2× smaller. Excellent proof that the hybrid family is strong, but not proof that pure conv wins.
- **Mamba-130M.** Best English BPC (1.010, narrowly over LFM2), solid ARC 38.05 norm, attention-free. But it is English-centric (Chinese BPC 6.549, CMMLU 27.66), slow on the eager PyTorch fallback (49.5 tok/s), and its 24-layer eager scan is the bottleneck on this stack. With official CUDA kernels it would likely move up the speed table.
- **CNN-LM 55M.** A real pure-CNN peer with the best speed (284 tok/s), competitive English BPC (2.622), and the reported BLiMP 64.21%. But it is English-only: Chinese BPC 15.942, CMMLU below chance, and no Chinese generation. Its 29.50 ARC norm beats ours by 2.1 points, showing the value of English pretraining at the same scale.
- **RWKV-7 0.1B.** Skipped; not directly loadable without fla/Triton custom kernels. This is a coverage gap, not a loss.

### 3.9 Caveats that could change the ranking

1. **CNN-LM is a reconstructed forward.** The official `src/model.py` was unavailable (GitHub 404); the 53/53 state-dict match and 65–70% BLiMP reproduction make the reconstruction credible, but its numbers are best-effort, not author-code outputs.
2. **CNN-LM's English BPC is domain-shifted and reconstruction-dependent.** TinyStories is not BabyLM; its 2.622 BPC is harsher than the card's in-domain ppl 44.27 (reconstructed BabyLM dev ppl 46.8–91.2). Combined with the reconstructed-forward uncertainty, the 0.219 BPC gap to ours is a near-tie, not a decisive result.
3. **Mamba/LFM2 speeds are lower bounds.** `mamba_ssm` and `causal_conv1d` CUDA kernels are absent on Windows/Python 3.13; both use eager PyTorch fallbacks. Official kernels would improve both, especially Mamba.
4. **Base vs chat asymmetry.** Ours and CNN-LM use chat checkpoints for the taste test; LFM2 is post-trained; Mamba and CNN-LM-base are raw base models. The taste scores measure "as-shipped", not "best achievable after SFT".
5. **Chinese BPC is out-of-domain for English models.** Mamba/CNN-LM were trained on English; their Chinese BPC mostly measures tokenizer density and language coverage. The supplementary English BPC is the fair counterweight, but it is out-of-domain for CNN-LM.
6. **ARC/CMMLU are 0-shot, option-text likelihood tests.** At <350M all CMMLU scores are within 5 points of chance; ARC is more discriminative but still coarse. Letter-based scoring or few-shot prompts could reorder the middle of the table.
7. **Batching can flip ≤1 question.** The full ARC run with cross-question batching gives ours 28.79 raw / 27.40 norm; a per-question run gave 28.75 / 27.44. BF16 reduction order changes a single prediction. No material effect on rankings.
8. **Ours' base checkpoint is pretrain, not SFT.** The 5.165 BPC is the base model's language-modeling ceiling; the DAPO-GRPO chat checkpoint is used only for the taste test. This matches the task's checkpoint specification.
9. **Single-seed generation.** One sample per prompt (seed 1234) is a taste test, not a statistically robust chat benchmark. The health metrics (EOS, repetition, CJK ratio) are more stable than the 0/1/2 rubric.


---

## Appendix A — CNN-LM 55M: official status and forward reconstruction

The model card is explicit: *"The models are not directly compatible with `transformers`; use the `ConvLM` class from the GitHub repository (`src/model.py`)."* The linked repository (`https://github.com/clclyzybzjsq/CNN-LM`) returned **HTTP 404** on 2026-12-11 from GitHub, jsDelivr, and two GitHub proxies, and the HF repo contains no Python source. The `slim.pt` checkpoint is nonetheless a complete, self-describing state dict, so a forward pass was reconstructed and validated rather than treating the model as un-runnable.

**Official architecture/results from the model card** (`README.md`, `results/blimp_55m_chat.json`):

| Item | Value |
|---|---|
| Architecture | decoder-only causal CNN, dilated conv + GLU, **no attention** |
| Params / context | 55.65M / trained at 512, `max_len` 1024 |
| `convlm55-base` dev / test ppl | **41.39 / 44.27** (BabyLM) |
| `chat55-mix` BLiMP | **64.21% macro / 64.21% micro**, 67 paradigms, 67,000 pairs |
| `chat55-mix` closed-book QA | EM 0.76, F1 3.31, lenient EM 2.20, soft 1.84 |

**Reconstruction** (verified against the released `slim.pt`):

- `tok_emb` 50,257×512 + learned absolute `pos_emb` 1,024×512, tied `lm_head`.
- 8 identical blocks: `LayerNorm(512)` → causal `Conv1d(512→2048, k=3, dilation=2^i)` → split into value/gate → `value * sigmoid(gate)` → `Conv1d(1024→512, k=1)` → residual add.
- Final `LayerNorm` → tied `lm_head`; GPT-2 byte-BPE tokenizer, no BOS.
- All **53/53 state-dict keys match exactly**; dilations are `1,2,4,8,16,32,64,128` (cap 128).

**Validation.** On a 6-paradigm, 100-pairs-per-paradigm BLiMP sample, the reconstruction scores **65.0%** (base) and **69.5%** (chat), consistent with the card's 64.21% macro over all 67 paradigms (the 6-paradigm sample is not the official 67-paradigm average). On BabyLM dev slices the reconstructed base model gets **46.8 ppl** on `simple_wikipedia`, **75.0** on `gutenberg`, and **91.2** on `children_stories`, versus the card's dev 41.39 / test 44.27 — the same regime, but not an exact reproduction. This is strong evidence that the reconstructed forward is the trained architecture, but a small systematic gap remains; the numbers in this report are **best-effort reproductions**, not outputs of the author's `src/model.py`. They are labelled "reconstructed" wherever they appear, and conclusions that hinge on a <0.3 BPC difference vs CNN-LM are treated as near-ties.

---

## Appendix B — Reproducibility notes

- Downloads: Mamba-130M from ModelScope `AI-ModelScope/mamba-130m-hf`; LFM2-350M from ModelScope `LiquidAI/LFM2-350M`; CNN-LM 55M weights/results and the GPT-2 tokenizer from `hf-mirror.com` via `huggingface_hub`/`hf_xet`. All new files live under `E:\cnn-llm\arena\` (`mamba_130m/`, `lfm2_350m/`, `cnnlm55/`, `gpt2_tok/`).
- No changes were made to `model.py`, `train.py`, or any existing checkpoint; `git diff` for those paths is empty.
- All models loaded in BF16 on the GPU; HF models via `transformers.AutoModelForCausalLM`, ours via its own `CausalConvLLM`, CNN-LM via the reconstructed `ConvLM` wrapper.
- BPC: per-document forward, BOS-conditioned where the tokenizer defines one, float32 cross-entropy, no truncation (stories are short).
- ARC/CMMLU: option text scored as the continuation, batching across questions with an 8,192-padded-token budget; BF16 forward, float32 log-softmax. CMMLU prompts longer than a model's context are left-truncated while preserving BOS and the answer suffix.
- Speed: 2 warm-ups + 3 measured reps, median, 100 forced tokens, `torch.cuda.synchronize()`, peak `max_memory_allocated`.
- Generation: one sample per prompt, seed 1234, temperature 0.7, top-k 40, repetition penalty 1.15, 200 max new tokens.
- The temporary harness (`E:\cnn-llm\arena\_work\`) was removed after the run; measurement JSONs were retained under `E:\cnn-llm\arena\non_transformer_results\`.

