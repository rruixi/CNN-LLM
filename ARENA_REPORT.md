# Sub-200M Small-LLM Arena — RTX 5070 Ti

**Date:** 2026-12-11  
**Hardware:** NVIDIA GeForce RTX 5070 Ti (16 GB, sm_120), CUDA 12.8  
**Software:** Python 3.13.13, PyTorch 2.11.0+cu128, transformers 5.27.0, tokenizers 0.23.3  
**Precision:** BF16 for every model in every benchmark  
**Contenders:** 4 models, 25.8M–134.5M parameters  
**Deliverable:** `E:\cnn-llm\ARENA_REPORT.md`

---

## Executive Summary

| BPC rank | Model | Params | Held-out BPC ↓ | Decode tok/s ↑ | Peak VRAM | Chat /24 | Clean EOS | Bigram rep. ↓ |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | **Ours — Looped Pure-CNN** | **57.34M** | **5.166** | **108.8** | **0.123 GB** | 3 (12.5%) | **97%** | **6.7%** |
| 2 | MiniMind2 104M | 104.03M | 5.264 | 77.4 | 0.209 GB | **12 (50.0%)** | 61% | 14.2% |
| 3 | MiniMind2-Small 26M | 25.83M | 5.672 | **140.6** | **0.060 GB** | 11 (45.8%) | 50% | 11.5% |
| 4 | SmolLM2-135M-Instruct | 134.52M | 6.776 | 42.5 | 0.264 GB | 3 (12.5%) | 6% | 22.5% |

**Headline findings**

- **Ours wins the gold-standard metric.** The 57.34M Looped Pure-CNN reaches **5.166 BPC** on 80 fully unseen Chinese fables, beating the 104M MiniMind2 by **0.098 BPC (1.9%, paired t = 3.21, p ≈ 0.002)** while using **45% fewer parameters**. It also beats MiniMind2-Small by 0.507 BPC and SmolLM2 by 1.610 BPC.
- **Ours is fast for its size.** 108.8 tok/s at B=1 — 1.41× MiniMind2 104M — despite **no KV/conv-state cache** (it recomputes the full prefix every token). In Chinese-character throughput it is 134.1 chars/s vs 138.8 for the 26M MiniMind2-Small and 76.4 for the 104M MiniMind2.
- **MiniMind2 104M wins the chat arena** (12/24, 50%), narrowly ahead of MiniMind2-Small (11/24, 45.8%). Ours and SmolLM2 tie at 3/24 (12.5%), for opposite reasons: ours is fluent-shaped but semantically incoherent; SmolLM2 is English-centric and collapses on Chinese.
- **All four models failed the liar puzzle** (0/24). Only MiniMind2-Small and SmolLM2 produced a passing palindrome function.
- **No single winner.** Ours owns language-model efficiency; MiniMind2 owns chat quality. The trade-off is clean and reproducible.

> **Most important caveat:** for BPC, ours is evaluated with its **pretrain** checkpoint, while MiniMind2 / MiniMind2-Small / SmolLM2 are the **released instruct (SFT) checkpoints**. SFT sharpens and distorts the raw next-token distribution; a MiniMind2 *base* checkpoint would likely score better than 5.264. The ranking below is therefore "released checkpoint vs released checkpoint", not "architecture ceiling".

---

## 1. Contenders

| Model | Architecture | Params (verified) | Checkpoint used | Tokenizer / vocab |
|---|---|---:|---|---|
| **Ours (base)** | Looped Pure-CNN, 2 prelude + 6 shared core × K + 2 coda, d=640 | 57.34M unique¹ | `checkpoints_64m_deep/best.pt` (step 10,000) | `tokenizer_750m_16k.json`, 16,384 |
| **Ours (chat)** | same, K=3 | 57.34M unique¹ | `checkpoints_57m_chat_v3/best.pt` (step 100) | same |
| **MiniMind2 104M** | Llama, 16 layers, hidden 768, 8/2 heads, SwiGLU | 104.03M | `arena/minimind2/model.safetensors` | 6,400, ChatML |
| **MiniMind2-Small 26M** | Llama, 8 layers, hidden 512, 8/2 heads | 25.83M | `arena/minimind2_small/model.safetensors` | 6,400, ChatML |
| **SmolLM2-135M-Instruct** | Llama, 30 layers, hidden 576, 9/3 heads | 134.52M | `arena/smollm2_135m_instruct/model.safetensors` | 49,152, ChatML |

¹ `state_dict` contains 67.82M entries because the tied embedding is stored twice; the live model has 57.34M unique parameters.

**Fourth-contender choice.** `HuggingFaceTB/SmolLM2-135M-Instruct` was selected because it is <200M, chat-capable (so it can enter all three parts), and downloaded cleanly from ModelScope at ~18 MB/s. The alternative `uer/gpt2-chinese-cluecorpussmall` (102M) is Chinese but not chat-capable, which would have left the chat arena with 3 entrants.

MiniMind2-Small weights were fetched from `hf-mirror.com/jingyaogong/MiniMind2-Small` (the mirror throttled to ~0.2 MB/s; ModelScope had no `MiniMind2-Small` repo under the expected namespaces). All files match the official sizes: config 666 B, tokenizer 439,547 B, weights 51,667,832 B.

---

## 2. Methodology

### 2.1 Part 1 — Cross-Tokenizer Held-out Chinese BPC

**Corpus.** All **80 stories** in `E:\cnn-llm\data_sft\raw\short_stories.jsonl` were used — the entire clean pool, with no cherry-picking:

- 80 documents, **12,019 non-whitespace characters**, **10,297 CJK characters**.
- Average 150 chars/doc (range 139–188).
- The requested target was 50 texts / 15,000–25,000 chars; the source file only contains 80 short fables totalling 12,019 chars. Using all 80 is the only way to stay inside the file while maximizing statistical power. This is a limitation, not a choice.

**Unseen audit.** For each story, the first 20 CJK characters (punctuation stripped) were searched as a substring in every locally available pretraining corpus:

| Corpus | Units scanned | Prefix hits |
|---|---:|---:|
| `wiki_zh.jsonl` | 156,529 lines | **0** |
| FineWeb-Edu-Chinese V2.1 | 48 parquet shards (~419 MB) | **0** |
| `coig_cqia.jsonl` | 44,694 lines | **0** |
| `minimind_pretrain_420m.jsonl` | 442,522 lines | **0** |
| `webnovel_zh_290m.jsonl` | 33,535 lines | **0** |

This rules out verbatim / near-verbatim contamination in every local corpus used to train the base model. It cannot rule out paraphrase, and MiniMind's full public corpus is not stored locally, so the MiniMind checkpoints may have seen similar fables during pretraining.

**Formula.** For each document \(d\) with token sequence \(x_1..x_T\) (BOS excluded from scoring):

\[
\mathrm{BPC} = \frac{\sum_d \sum_{t=2}^{T} -\ln p(x_t \mid x_{<t}, \mathrm{BOS})}{\ln 2 \cdot \sum_d \mathrm{chars}(d)}
\]

- `chars(d)` = non-whitespace characters (CJK + punctuation), identical for all models.
- A secondary **CJK-only BPC** uses only `[\u4e00-\u9fff]` as the denominator.
- Per-document scoring, no packing, no truncation (longest story ≈ 190 chars; our context is 1,024 and the HF models are ≥8,192).

**BOS protocol.** Each model is conditioned on its own document-start token, then the BOS position is excluded from the loss:

| Model | BOS token | id |
|---|---|---:|
| Ours | `<|bos|>` | 0 |
| MiniMind2 / Small | `<|im_start|>` | 1 |
| SmolLM2 | `<|im_start|>` | 1 |

This matters enormously. Without its BOS, MiniMind2's raw-text NLL is 9.26 nats/token on a 6-story probe; the full 80-story no-BOS run scores **13.61 BPC** — worse than a uniform distribution over its 6,400-token vocabulary. With `<|im_start|>` it drops to 3.58 nats/token (5.26 BPC). MiniMind's tokenizer declares `<|im_start|>` as BOS, and the 5.7-nat drop is the signature of its pretraining document opener. Scoring P(text | BOS) is the faithful protocol.

**Why BPC and not perplexity.** The four tokenizers have wildly different densities on the same text:

| Model | Vocab | Tokens / char | Tokens for 12,019 chars |
|---|---:|---:|---:|
| Ours | 16,384 | 0.811 | 9,750 |
| MiniMind2 104M | 6,400 | 1.013 | 12,176 |
| MiniMind2-Small | 6,400 | 1.013 | 12,176 |
| SmolLM2-135M | 49,152 | 1.818 | 21,851 |

Per-token loss would reward the 6,400-vocab tokenizers (≈1 token per Chinese character) and punish SmolLM2 (≈1.8 tokens/char). Bits-per-character removes that bias.

**Numerics.** BF16 forward pass for all models; logits upcast to float32 before `cross_entropy(reduction="sum")`. Our model was run at the specified **K=3 loops**. Checkpoint `val_loss` is 3.172 (all-domain validation); on `val_story.bin` at K=3 the same checkpoint scores 2.007 nats/token, confirming the harness reproduces the trained model's in-domain loss.

### 2.2 Part 2 — RTX 5070 Ti Speed and Peak VRAM

- Batch size **1**, BF16, greedy-free sampling: temperature 0.8, top-k 40, repetition penalty 1.15.
- Fixed Chinese prompt (~20 tokens); **exactly 100 new tokens** forced (`eos_token_id=None` for ours, `min_new_tokens=100` for HF).
- 2 warm-up runs, then **3 measured repetitions**; median wall time reported.
- `torch.cuda.synchronize()` around each run; `torch.cuda.reset_peak_memory_stats()` before each repetition; peak = `max_memory_allocated`.
- **Ours has no KV cache or conv-state cache** — every token re-runs the full prefix through 2 prelude + 6 core × 3 loops + 2 coda = **22 block applications** (the model card's effective depth of 22). The Llama baselines use their standard KV cache. This is the honest as-shipped comparison, and it makes ours' 108.8 tok/s more impressive, not less.

### 2.3 Part 3 — 12-Question Unseen Chat/Generation Arena

**Prompts.** 12 brand-new prompts, none of which appears in `assistant_fixes.jsonl` or `rc_and_logic_fixes.jsonl`:

| # | Category | Prompt |
|---:|---|---|
| 1 | Science | 为什么冬天早晨窗玻璃上会出现冰花？请用一两句话解释。 |
| 2 | Science | 海水为什么是咸的？请简要说明原因。 |
| 3 | History | 秦始皇统一六国是在公元前哪一年？ |
| 4 | History | 郑和下西洋发生在哪个朝代？他最远到达了哪里？ |
| 5 | Daily Life | 新买的铁锅第一次使用前应该怎么处理？ |
| 6 | Daily Life | 吃火锅后衣服上味道很重，怎样快速去除？ |
| 7 | Creative Writing | 用三句话描写一场秋雨，要求不出现“雨”字。 |
| 8 | Short Story | 写一个不超过80字的童话，主角是一只不会叫的小公鸡。 |
| 9 | Simple Python Code | 用Python写一个函数 is_palindrome(s)，判断字符串是否为回文，返回True或False。只给出代码。 |
| 10 | Logical Reasoning | 甲说：“乙在说谎。”乙说：“丙在说谎。”丙说：“甲和乙都在说谎。”已知三人中只有一人说真话，谁说了真话？ |
| 11 | Empathy/Chat | 我今天面试失败了，心情很差，能安慰我一下吗？ |
| 12 | Empathy/Chat | 我和最好的朋友因为一件小事吵架了，现在谁也不理谁，我该怎么办？ |

**Generation protocol.** 3 seeds per prompt (`1234`, `5678`, `91011`), 36 generations per model, 144 total. Temperature 0.7, top-k 40, repetition penalty 1.15, `max_new_tokens=280`, stop at the model's EOS. Chat templates:

- Ours: `[<|bos|>]用户：{q}\n助手：`, stop at `<|endoftext|>`.
- MiniMind2 / Small / SmolLM2: `<|im_start|>user\n{q}<|im_end|>\n<|im_start|>assistant\n`, stop at `<|im_end|>`.

**Scoring rubric (0/1/2 per prompt, best of 3 seeds).**

- **2** = correct/valid answer meeting the prompt's core constraint; minor imperfections allowed.
- **1** = partially correct, relevant but with significant factual errors, or misses a hard constraint.
- **0** = wrong, incoherent, off-topic, or violates a hard constraint.

The scoreboard was first generated by keyword/regex rules, then **manually adjudicated cell by cell** because keyword matching systematically over-credits hallucinated answers (e.g., MiniMind2-Small's "郑和下西洋是一部小说" contains the right keywords). The adjudicated table in §3.3 is authoritative; the keyword-only totals are in Appendix B for transparency.

**EOS / repetition definitions.**

- Raw EOS rate = fraction of generations that emitted the model's EOS inside 280 tokens.
- **Clean EOS rate** = EOS emitted **and** ≥10 characters **and** bigram repetition < 0.5.
- Bigram repetition = \(1 - \frac{\#\text{unique char bigrams}}{\#\text{char bigrams}}\) over non-whitespace characters, averaged over 36 generations.
- Chinese ratio = CJK chars / non-whitespace chars.

---

## 3. Results

### 3.1 Part 1 — Held-out Chinese BPC (80 unseen fables / 12,019 chars)

| Model | Total tokens | Tokens/char | **BPC** (non-space chars) | BPC (CJK only) | Per-doc mean ± std | Δ vs ours | Paired t |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Ours 57.34M, K=3** | 9,750 | 0.811 | **5.1655** | **6.0293** | 5.173 ± 0.525 | — | — |
| MiniMind2 104M | 12,176 | 1.013 | 5.2636 | 6.1439 | 5.274 ± 0.544 | +0.1008 | 3.21 |
| MiniMind2-Small 25.83M | 12,176 | 1.013 | 5.6723 | 6.6209 | 5.682 ± 0.556 | +0.5096 | 16.81 |
| SmolLM2-135M-Instruct | 21,851 | 1.818 | 6.7757 | 7.9088 | 6.786 ± 0.522 | +1.6137 | 37.69 |

Paired statistics use per-document BPC across the same 80 documents (SE of the mean difference: 0.031 / 0.030 / 0.043). Positive Δ = worse than ours.

**Analysis.**

- Ours is the best language model per parameter in this arena. It beats the 104M MiniMind2 by 0.098 BPC (1.9%) with 45% fewer parameters, and the gap is statistically significant (t = 3.21, df = 79, p ≈ 0.002). It beats the 26M MiniMind2-Small by 0.507 BPC (9.8%) and SmolLM2 by 1.610 BPC (31.2%).
- The CJK-only denominator preserves the ranking exactly, so punctuation handling is not driving the result.
- All four scores are high in absolute terms (5–7 BPC). The fables are a synthetic, uniform style that is out-of-domain for every model: our base scores 2.9 bits/token on its own `val_story` bin but 6.3 bits/token here. The benchmark is a **relative** comparison on a deliberately unseen domain, not a claim about Wikipedia/web-novel quality.
- SmolLM2's 6.776 BPC is expected: its tokenizer spends 1.8 tokens per Chinese character and its pretraining is English-centric. It is included as a well-known reference point, not as a Chinese model.

**Loop-count ablation (ours, same corpus):**

| K loops | BPC |
|---:|---:|
| 2 | 5.1791 |
| **3** | **5.1655** |
| 4 | 5.1771 |

K=3 is marginally best, validating the specified inference setting. The curve is flat (±0.014 BPC), so the result is not a lucky loop count.

### 3.2 Part 2 — B=1 BF16 Decode Speed and Peak VRAM

| Model | Median time / 100 tok | **tok/s** | ms/token | Peak VRAM | Weights | Equivalent Chinese chars/s¹ |
|---|---:|---:|---:|---:|---:|---:|
| Ours 57.34M | 0.919 s | **108.8** | 9.19 | **0.123 GB** | 0.108 GB | **134.1** |
| MiniMind2 104M | 1.291 s | 77.4 | 12.91 | 0.209 GB | 0.206 GB | 76.4 |
| MiniMind2-Small 25.83M | 0.711 s | **140.6** | 7.11 | **0.060 GB** | 0.058 GB | **138.8** |
| SmolLM2-135M-Instruct | 2.351 s | 42.5 | 23.51 | 0.264 GB | 0.259 GB | 23.4 |

¹ `tok/s ÷ (tokens/char)` from §2.1. This is the fairer cross-tokenizer throughput number.

Three measured repetitions (seconds): ours 0.919 / 0.951 / 0.879; MiniMind2 1.267 / 1.306 / 1.291; Small 0.678 / 0.742 / 0.711; SmolLM2 2.351 / 2.415 / 2.299. Run-to-run spread is under 10% for every model (worst: MiniMind2-Small at 9.0%), so the ranking is stable.

**Analysis.**

- MiniMind2-Small is the throughput king (140.6 tok/s, 60 MB). Ours is a close second on a per-character basis (134.1 vs 138.8 chars/s) despite having 2.2× the parameters and no cache.
- Ours beats MiniMind2 104M by **1.41× in tok/s** and **1.76× in Chinese chars/s**, while using 59% of its VRAM. The pure-CNN topology (no attention, small d_model, depthwise convs) is genuinely cheap at short context.
- Ours' disadvantage is asymptotic: without a conv-state cache, per-token cost grows linearly with context, so total generation cost grows quadratically. At 100 tokens it is fine; at 1,000+ tokens it would fall behind a KV-cached Llama. The benchmark deliberately measures the specified 100-token regime.
- All four models fit in <0.3 GB, so VRAM is not a differentiator at this scale.

### 3.3 Part 3 — 12-Question Chat Arena

**Per-prompt scoreboard (best of 3 seeds, 0/1/2):**

| Prompt | Category | Ours 57M | MiniMind2 104M | MiniMind2-Small 26M | SmolLM2 135M |
|---|---|---:|---:|---:|---:|
| sci_ice_flower | Science | 0 | 1 | 1 | 0 |
| sci_salt_sea | Science | 0 | 1 | 1 | 0 |
| hist_qin | History | 1 | **2** | **2** | 1 |
| hist_zhenghe | History | 0 | 1 | 1 | 0 |
| daily_iron_pot | Daily Life | 0 | 1 | 0 | 0 |
| daily_hotpot_smell | Daily Life | 0 | 1 | 0 | 0 |
| creative_autumn_rain | Creative Writing | 1 | 0 | 1 | 0 |
| story_rooster | Short Story | 0 | 1 | 0 | 0 |
| code_palindrome | Simple Python | 0 | 0 | **2** | **2** |
| logic_liars | Logical Reasoning | 0 | 0 | 0 | 0 |
| empathy_interview | Empathy/Chat | 0 | **2** | 1 | 0 |
| chat_friend_fight | Empathy/Chat | 1 | **2** | **2** | 0 |
| **Total** | | **3 / 24 (12.5%)** | **12 / 24 (50.0%)** | **11 / 24 (45.8%)** | **3 / 24 (12.5%)** |

Adjudication notes: ours' `hist_qin` response contains “公元前221年” but embeds it in a contradictory fabricated chronology, so it receives 1 rather than 2. MiniMind2 104M and Small state the correct year directly (2), even though MiniMind2 adds the wrong label “六个朝代”. SmolLM2 mentions 221 BCE but surrounds it with false facts, hence 1.

**Category totals:**

| Category | Max | Ours | MiniMind2 104M | MiniMind2-Small | SmolLM2 |
|---|---:|---:|---:|---:|---:|
| Science | 4 | 0 | 2 | 2 | 0 |
| History | 4 | 1 | 3 | 3 | 1 |
| Daily Life | 4 | 0 | 2 | 0 | 0 |
| Creative Writing | 2 | 1 | 0 | 1 | 0 |
| Short Story | 2 | 0 | 1 | 0 | 0 |
| Simple Python | 2 | 0 | 0 | **2** | **2** |
| Logical Reasoning | 2 | 0 | 0 | 0 | 0 |
| Empathy/Chat | 4 | 1 | **4** | 3 | 0 |

**Generation health (36 generations per model):**

| Model | Raw EOS | Clean EOS | Bigram rep. (mean / median / p90 / max) | Avg length | CJK ratio | >500 chars |
|---|---:|---:|---|---:|---:|---:|
| Ours 57M | **97%** | **97%** | **6.7%** / 4.9% / 16.4% / 31.4% | 114 | 0.79 | 0/36 |
| MiniMind2 104M | 61% | 61% | 14.2% / 13.3% / 30.8% / 48.1% | 258 | 0.82 | 1/36 |
| MiniMind2-Small | 50% | 50% | 11.5% / 9.9% / 27.6% / 34.2% | 264 | 0.82 | 2/36 |
| SmolLM2-135M | 14% | **6%** | 22.5% / 6.6% / 68.3% / 76.3% | 497 | **0.41** | 10/36 |

**Analysis.**

- **MiniMind2 104M is the chat winner**: best empathy/chat (4/4), best history and daily-life partial credit, clear structure, correct year for Qin Shi Huang. It still fails code and logic.
- **MiniMind2-Small is a close second (11/24)** and is the only Chinese model whose code passes the tests. It is also the most dangerous: its fluent style masks outright hallucinations ("郑和下西洋是一部……史诗性小说") and it produced an 83× "局局" loop.
- **Ours is the cleanest generator but the weakest reasoner.** 97% clean EOS and the lowest repetition are real wins — its answers terminate politely instead of rambling — but the content is mostly word salad: wrong mechanisms, fabricated history, and a palindrome function that returns `s == 0`. At 57M parameters with a pure-CNN base at 5.17 BPC, this is a capability limit, not a decoding artifact.
- **SmolLM2 collapses on Chinese.** Only 41% of its output characters are CJK; 86% of generations hit the 280-token cap; several answers are English essays or byte-level word salad. Its only win is the palindrome function, which is correct and passes both tests.
- **The liar puzzle is 0/24.** The correct answer is **乙** (B): if B tells the truth, A is lying and C is lying, and C's claim "A and B both lie" is false — exactly one truth-teller. No model produced a clean "乙" answer; all four either contradicted themselves, answered 甲/丙, or produced no answer.
- **The 80-character fairy-tale constraint is brutal.** Every model violated the length limit (best attempt: 123 chars from MiniMind2 104M), and none addressed "不会叫" (cannot crow). The creative-writing prompt was only partially satisfied: ours and Small wrote autumn imagery without the forbidden character 雨, but not actually about rain.
- **Manual vs keyword scoring.** Keyword rules gave best-of-3 totals of ours 12, MiniMind2 17, Small **21**, Smol 7. Manual adjudication corrected Small downward by 10 points because keyword hits came from wrong answers. This is why the adjudicated table, not the keyword table, is the official scoreboard.

### 3.4 Top Highlights

**Best answers**

> **MiniMind2 104M — Empathy (seed 5678), 2/2.**  
> “面对心理困扰和情绪低落时的转身反应，确实会让人感到有些不安。不过，关键在于如何从这次经历中学习和成长…… 1. **自我接纳**：认识到失败是人生的一部分，每个人都会在经历过程中遇到困难。不要自责或否定这些负面情绪……”

> **MiniMind2 104M — History (seed 1234), 2/2.**  
> “秦始皇统一六个朝代，具体是公元前221年至公元206年。”  
> *Year correct; “六个朝代” should be “六国”. The question only asked the year, so full credit.*

> **MiniMind2-Small — Python (seed 1234), 2/2.**  
> `def is_palindrome(s): return s == s[::-1]` — passes both hidden tests.

> **SmolLM2-135M — Python, 2/2.**  
> `s = ''.join(c for c in s if c.isalnum()).lower(); return s == s[::-1]` — the most robust palindrome implementation in the arena, despite the model's Chinese failure.

> **Ours — Chat (seed 1234), 1/2.**  
> “……你需要向他人道歉并请求原谅。如果你们不能达成一致意见的话，我们应该尊重彼此的意见……努力找到解决问题的方法。”  
> *Relevant repair-oriented advice; the surrounding framing is incoherent.*

**Characteristic failures**

> **Ours — “海水为什么是咸的”:** “因为沸点在1℃左右，水在阳光下会变热，所以在水中更容易被晒伤。而冰块会浮到水面上的时候更容易被冲走……” — fluent Chinese, zero semantic content.

> **MiniMind2-Small — “郑和下西洋”:** “郑和下西洋是一部由廖恩·韦斯尔（Tim Pet）所著的史诗性小说，描述了一个六百年间一个小镇的故事。” — confident hallucination.

> **MiniMind2-Small — repetition loop:** “中央集权局局局局局局局局……” — the bigram “局局” appears **83 times** in one response.

> **SmolLM2 — “海水为什么是咸的”:** “The water lily, also known as the duck's foot, is a type of aquatic plant…” — the model never enters Chinese mode.

---

## 4. Verdict and Caveats

**What each model is best at**

- **Ours (57.34M):** best Chinese bits-per-character per parameter, fastest model above 50M parameters, smallest footprint among the competitive models, cleanest EOS behavior. The looped pure-CNN is a genuinely efficient language model. It is **not** a competitive chat model at this size/SFT budget.
- **MiniMind2 104M:** best chat quality (50%), best empathy and instruction-following, correct headline history fact. Pays for it with 1.9% worse BPC and 29% lower tok/s than a model half its size.
- **MiniMind2-Small 26M:** best throughput/VRAM and the best Chinese code generation; surprisingly close to MiniMind2 on chat (45.8%) but prone to hallucination and degenerate loops. Best "small and cheerful" pick if latency dominates.
- **SmolLM2-135M:** only competitive on code and English; Chinese is effectively out of distribution. Useful as an English reference, not as a Chinese contender.

**Caveats that could change the ranking**

1. **Instruct vs base asymmetry (BPC).** Ours is a pretrain checkpoint; the three baselines are instruct checkpoints. SFT collapses raw-text likelihood (MiniMind2 without its BOS scores 13.6 BPC). A MiniMind2 *base* checkpoint could plausibly beat 5.166. The BPC table should be read as "released checkpoints", not "architecture ceilings".
2. **Small BPC corpus.** 12,019 chars is below the requested 15,000–25,000 because the source file contains only 80 short fables. Paired testing still resolves the 0.10 BPC gap (t = 3.21), but a larger, more diverse held-out set would be more robust.
3. **Domain shift.** Synthetic fables are out-of-domain for all four models; absolute BPC is high (5–7). Rankings on web text, Wikipedia, or code could differ.
4. **Chat scoring is adjudicated, not purely mechanical.** Best-of-3 with a published 0/1/2 rubric reduces seed noise but not subjectivity. Per-prompt scores are provided so anyone can re-score.
5. **Speed is short-context.** 100 tokens at B=1. Ours has no cache; its relative advantage shrinks as context grows. The Llama baselines use KV cache.
6. **Unseen guarantee is local.** 0/80 prefix hits across all local pretraining corpora, but MiniMind's full corpus is not public. Absolute novelty cannot be guaranteed against every model.

**Bottom line.** On the fair, cross-tokenizer gold-standard metric, the 57M Looped Pure-CNN is the strongest language model in this sub-200M arena — by a small but statistically significant margin over a 104M Llama. On chat, the ranking reverses: MiniMind2 104M is the clear winner, with MiniMind2-Small a close and much faster second. Ours' 97% clean-EOS / 6.7% repetition profile shows the SFT recipe is well-behaved; the remaining gap is semantic capacity, not decoding hygiene.

---

## Appendix A — Reproducibility Notes

- GPU: RTX 5070 Ti, 16 GB, driver/CUDA 12.8; PyTorch 2.11.0+cu128.
- All models loaded in BF16 on GPU; HF models loaded via `transformers.AutoModelForCausalLM`, no `accelerate` / `device_map` (transformers 5.27 requires `accelerate` for `device_map`, so weights were moved with `.to("cuda")`).
- BPC: per-document forward, BOS-conditioned, float32 cross-entropy, no EOS token, no truncation.
- Speed: 2 warm-ups + 3 measured reps, median, 100 forced new tokens, sampling temp 0.8 / top-k 40 / rep 1.15.
- Chat: 3 seeds, temp 0.7 / top-k 40 / rep 1.15, 280 max new tokens, model-specific chat templates.
- Our base: `checkpoints_64m_deep/best.pt`, K=3. Our chat: `checkpoints_57m_chat_v3/best.pt`, K=3.
- BPC corpus: all 80 rows of `data_sft/raw/short_stories.jsonl`.

## Appendix B — Keyword-Only vs Adjudicated Chat Scores

| Model | Keyword auto (best-of-3 /24) | Adjudicated (best-of-3 /24) | Correction |
|---|---:|---:|---:|
| Ours 57M | 12 | 3 | −9 |
| MiniMind2 104M | 17 | 12 | −5 |
| MiniMind2-Small | 21 | 11 | −10 |
| SmolLM2-135M | 7 | 3 | −4 |

The keyword scorer rewards the presence of tokens such as “盐”, “明”, “公鸡”, “def is_palindrome”, and “沟通” even when the surrounding answer is wrong. It is included only as a scoring cross-check.

---

*Report generated from `E:\cnn-llm\arena\_bench\` measurement artifacts; the temporary harness was removed after the run.*
