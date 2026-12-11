# DAPO Pipeline on the 57.34M Looped Pure-CNN

**Date:** 2026-12-11  
**Model:** 57.34M Looped Pure-CNN (`checkpoints_64m_deep/best.pt`, vocab 16,384)  
**Hardware:** NVIDIA RTX 5070 Ti 16 GB, BF16, PyTorch 2.11.0+cu128  
**Pipeline:** Focused SFT → DPO → Dynamic-Sampling GRPO (DAPO-style)

---

## Executive Summary

| Stage | Held-out 100 (Pass@1) | Standard 20-task Python bench |
|---|---:|---:|
| Pretrain base (`checkpoints_64m_deep`) | 4/100 (4%) | — |
| Stage 1 SFT | 4/100 (4%) | **14/20 (70%)** |
| Stage 2 + DPO | 3/100 (3%) | 14/20 (70%) |
| Stage 3 + Dynamic GRPO | **6/100 (6%)** | **19/20 (95%)** |

- **Dynamic-sampling GRPO is the decisive stage.** On the standard 20-task Python bench it moves 14/20 → **19/20 (95%)**, i.e. **+25 points** over SFT/DPO, **+40 points** over the earlier 55% code-GRPO run (`checkpoints_57m_code_grpo`, 11/20), and **+20 points** over MiniMind2 104M (15/20, 75%) on the identical harness.
- **Dynamic sampling worked as designed.** 100 effective updates used only **122 rollout groups**: 84 accepted on the first try, 10 on the second, 6 on the third; **22 groups discarded (18%)**. Accepted-group mean pass rate **45.6%**, overall rollout pass rate **44.0%**, mean KL **0.0323** (a small, stable trust-region drift with `kl_beta=0.04`).
- **The honest limit is generalization.** Held-out Pass@1 improves only 4% → 6% overall (math 2/30 → 4/30; fact and code flat). The 57M model masters the 400-task bank but does not transfer to unseen facts, arithmetic word problems, or novel functions. The 95% bench number is in-distribution (the bench's 20 prompts are part of the SFT train bank), exactly as in the earlier 55% run.

---

## 1. The 500-Task Verifiable Bank (`data_57m_dapo/`)

Exactly **500 tasks: 400 train + 100 held-out eval**.

| Split | World knowledge | Math / logic | Executable Python | Total |
|---|---:|---:|---:|---:|
| Train | 200 | 120 | 80 | 400 |
| Held-out eval | 50 | 30 | 20 | 100 |

- **World knowledge (200 train / 50 eval):** world capitals, China province/region capitals, astronomy, biology, geography, Chinese and world history, literature. Each task carries `prompt`, `response`, `keyword`, `forbidden`.
- **Math/logic (120 / 30):** single- and two-digit addition/subtraction, multiplication, exact division, parity, min/max comparison, and one-step word problems. Each carries `prompt`, `response`, `answer`; responses end in `答案：X`.
- **Python (80 / 20):** 1–5-line functions covering arithmetic, strings, lists, conditionals, and loops. The 80 train functions include the 20 standard `bench_tiny_zh_code.py` functions (matching the earlier 55% protocol) plus 60 new ones; the 20 held-out functions are novel (`is_leap`, `count_vowels`, `gcd`, `lcm`, `digit_sum`, `is_prime`, `median_three`, `remove_duplicates`, …). Every task was `exec()`-verified before saving.

### Zero-overlap audit (enforced by the builder, not by inspection)

- 500 unique prompts; train and eval prompt sets are disjoint **and** no prompt is a substring of a prompt in the other split.
- Fact `entity` keys are disjoint across splits.
- No held-out answer keyword appears in any train response, nor in any train `forbidden` set.
- COIG replay was filtered until **zero** held-out prompt or held-out answer-keyword hits remained in the 3,000 replay rows.
- All 100 held-out gold responses pass the same reward functions used by GRPO; all 300 DPO pairs were checked so chosen passes and rejected fails.
- `data_57m_dapo/manifest.json` records counts, overlap results, and SHA-256 of every JSONL.

Caveat: “held-out” means unseen by SFT, DPO, GRPO, and the COIG replay — not unseen by pretraining. The 2% held-out fact score suggests pretraining contributes almost nothing here.

---

## 2. Stage 1 — Focused SFT (`checkpoints_57m_dapo_sft/best.pt`)

- Init: `checkpoints_64m_deep/best.pt`; tokenizer `tokenizer_750m_16k.json`.
- Data: **6,440 pairs** = 2,000 fact (200 × 10) + 960 math (120 × 8) + 480 code (80 × 6) + **3,000 clean COIG-CQIA replay**. All 400 train tasks are present; 39 over-length COIG rows were skipped; COIG-only validation = 146 rows.
- Prompt-masked SFT (`ignore_index=-100`, all prompt tokens + padding masked), `n_loops=3`, BF16, 600 optimizer steps, micro-batch 8 × grad-accum 4 (effective 32), seq 384, AdamW, LR 8e-5 with 30-step warmup + cosine to 8e-6.

**Pass@8 sweet-spot sweep** (20 tasks per type, G=8, temp 0.8, top-k 40, K=3):

| SFT step | Fact | Math | Code | Overall | 0/8 | 8/8 | Degenerate |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 200 | 34.4% | 16.9% | 21.9% | 24.4% | 30.0% | 1.7% | 31.7% |
| 400 | 30.6% | 34.4% | 38.1% | 34.4% | 18.3% | 10.0% | 28.3% |
| **600 (chosen)** | **35.6%** | **31.9%** | **39.4%** | **35.6%** | **21.7%** | **3.3%** | **25.0%** |

`best.pt` is the **step-600** checkpoint, selected by train-task Pass@8 (35.6% overall, 25% degenerate, balanced across all three categories), **not** by COIG validation loss. COIG val loss bottomed early (4.263 at step 200; 4.350 at step 600) because the task-dominant mix overfits the small replay set; selecting on it would have shipped an under-trained policy. Step 600 is the checkpoint that gives DAPO genuine mixed-group signal.

---

## 3. Stage 2 — DPO (`checkpoints_57m_dapo_dpo/best.pt`)

- 300 preference pairs built from the 400 train tasks: **160 fact + 80 math + 60 code**. Chosen = verified answer; rejected = wrong entity / wrong arithmetic / buggy function. All pairs replay-verified (chosen passes, rejected fails).
- `dpo_train.py --coda-only`, 100 steps, LR 3e-5 (cosine to 3e-6, 10 warmup), `beta=0.1`, `n_loops=3`, micro-batch 4 × grad-accum 2, seq 384.
- Final train preference accuracy 1.000; held-out (30 pairs) DPO loss **0.5577**, accuracy **0.625**, margin **+0.792**. `best.pt` = step 100.
- Effect: neutral on the standard bench (14/20 → 14/20) and slightly negative on held-out (4 → 3). DPO sharpened the preference margin without adding new capability.

---

## 4. Stage 3 — Dynamic-Sampling GRPO (`checkpoints_57m_dapo_grpo/best.pt`)

Implementation: `E:\cnn-llm\grpo_dapo_train.py`.

- Init: DPO `best.pt`; frozen DPO reference; **coda-only** policy (9,380,224 trainable, 16.36% of 57.34M); `n_loops=3`; `G=8`; temp 0.8 / top-k 40 / rep 1.05; `kl_beta=0.04`; LR 2.5e-5; k3 KL estimator; gradient clipping 1.0.
- **DAPO dynamic sampling:** a group is discarded if reward std < 1e-6 **or** 0/8 correct (too hard) **or** 8/8 correct (too easy); the sampler immediately draws another task, up to **6 retries**. Only mixed groups update the optimizer. Task queue cycles all 400 train tasks (uniform type weights).

| Metric | Value |
|---|---:|
| Effective optimizer steps | **100** |
| Total rollout groups | 122 |
| Resampled skips (discarded) | **22** (18.0%) |
| Accepted on 1st / 2nd / 3rd attempt | 84 / 10 / 6 |
| Mean pass rate (accepted groups) | **45.6%** |
| Overall rollout pass rate (all 122 groups) | 44.0% |
| Mean KL (k3) | **0.0323** |
| Accepted groups by type | fact 53, math 29, code 18 |
| Wall time | 112.5 s |

The accepted-group pass rate sits almost exactly at 50%, which is the regime where group-normalized advantages carry the most signal. KL stayed at 0.032, indicating a stable trust region.

---

## 5. Final Evaluation

### 5.1 Held-out 100 tasks (Pass@1, temp 0.2 / top-k 20 / K=3)

| Stage | World knowledge (50) | Math / logic (30) | Python code (20) | Overall (100) |
|---|---:|---:|---:|---:|
| Pretrain base (`checkpoints_64m_deep`) | 1/50 (2%) | 0/30 (0%) | 3/20 (15%) | 4/100 (4%) |
| SFT | 1/50 (2%) | 2/30 (6.7%) | 1/20 (5%) | 4/100 (4%) |
| + DPO | 1/50 (2%) | 2/30 (6.7%) | 0/20 (0%) | 3/100 (3%) |
| **+ Dynamic GRPO** | **1/50 (2%)** | **4/30 (13.3%)** | **1/20 (5%)** | **6/100 (6%)** |
| Earlier 55% run (`checkpoints_57m_code_grpo`) | 1/50 (2%) | 0/30 (0%) | 2/20 (10%) | 3/100 (3%) |

Failures are genuine, not scoring artifacts: e.g. Chile's capital answered as Lima, `20 ÷ 2 = 12`, and a function named `count_spaces` emitted for a `count_words` prompt. Held-out generalization remains the binding constraint at this model size.

### 5.2 Standard 20-task `bench_tiny_zh_code.py` Python Pass@1

| Model | Python Pass@1 |
|---|---:|
| MiniMind2 104M | 15/20 (75%) |
| Earlier 57M code-GRPO (“55% run”) | 11/20 (55%) |
| DAPO SFT | 14/20 (70%) |
| DAPO + DPO | 14/20 (70%) |
| **DAPO + Dynamic GRPO** | **19/20 (95%)** |

Only `max_two` still fails. These 20 prompts are part of the 80-function SFT train bank, so this table measures task mastery, not generalization — the same protocol as the earlier 55% run.

---

## 6. Findings

1. **Dynamic-sampling GRPO is the workhorse.** SFT gives format and partial task skill (70% bench); DPO only sharpens preferences (70%); GRPO adds +25 points (95%). The gain is concentrated in code, where executable rewards are dense and the policy can repair syntax/semantics.
2. **Dynamic sampling is cheap and effective here.** Only 22 of 122 groups were degenerate; 84% of updates were accepted on the first draw. The 45.6% accepted pass rate is the sweet spot for group-relative advantages.
3. **DPO is not a capability booster at this scale.** It achieves 100% train preference accuracy and +0.79 held-out margin, but does not improve Pass@1 on either evaluation. It is best viewed as preference sharpening before RL.
4. **The 400-task bank is memorized, not generalized.** Train Pass@8 is 35.6%, but held-out Pass@1 is 6%. The 95% bench result and the 6% held-out result are both real; they answer different questions.
5. **SFT validation is misleading on a task-dominant mix.** COIG val loss bottomed at step 200 while Pass@8 kept improving to step 600. Checkpoint selection by Pass@8, not val loss, was necessary to give DAPO a usable starting policy.

## 7. Caveats

- Standard bench is in-distribution by construction (same 20 prompts as the earlier 55% run). Do not read 95% as general code ability.
- Held-out facts are task-level disjoint and COIG-clean, but pretraining may contain some facts; the 2% fact score indicates no meaningful leakage.
- Pass@1 uses one seed (42) at temp 0.2 / top-k 20; Pass@8 uses temp 0.8 / top-k 40. Both at K=3. A different seed could move the small held-out counts by ±1–2 tasks.
- DPO and GRPO are coda-only (16.36% of parameters), deliberately preserving base representations and keeping VRAM/step time tiny.
- The SFT corpus is small (6,440 pairs) and overfits quickly; the 600-step final checkpoint was chosen for Pass@8, not for replay loss.

## 8. Artifacts

| Path | Contents |
|---|---|
| `E:\cnn-llm\data_57m_dapo\train_tasks.jsonl` | 400 train tasks |
| `E:\cnn-llm\data_57m_dapo\eval_tasks.jsonl` | 100 held-out tasks |
| `E:\cnn-llm\data_57m_dapo\sft_pairs.jsonl` | 6,440 SFT pairs |
| `E:\cnn-llm\data_57m_dapo\dpo_pairs.jsonl` | 300 preference pairs |
| `E:\cnn-llm\data_57m_dapo\manifest.json` | counts, audit, SHA-256 |
| `E:\cnn-llm\data_57m_dapo\pass8_sft_sweep.json` | SFT Pass@8 sweep |
| `E:\cnn-llm\data_57m_dapo\heldout_results.json` | held-out per-task results |
| `E:\cnn-llm\data_57m_dapo\bench20_results.json` | 20-task bench results |
| `E:\cnn-llm\checkpoints_57m_dapo_sft\best.pt` | SFT step 600 |
| `E:\cnn-llm\checkpoints_57m_dapo_dpo\best.pt` | DPO step 100 |
| `E:\cnn-llm\checkpoints_57m_dapo_grpo\best.pt` | Dynamic-GRPO step 100 |
| `E:\cnn-llm\checkpoints_57m_dapo_grpo\grpo_metrics.json` | per-step GRPO telemetry |
| `E:\cnn-llm\build_dapo_bank.py` | bank + SFT/DPO data builder |
| `E:\cnn-llm\dapo_sft_train.py` | Stage 1 SFT |
| `E:\cnn-llm\grpo_dapo_train.py` | Stage 3 DAPO dynamic-sampling GRPO |
| `E:\cnn-llm\dapo_eval.py` | Pass@8 / held-out / bench harness |

No existing model, training script, or checkpoint was modified. `dpo_train.py` was used unchanged.
