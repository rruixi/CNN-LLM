"""Stage 3A.2: Coda-Only On-Policy DPO to eliminate greedy repetition & sharpen EOS/format control.

Design invariants (per Stage3-128M-Dual-Track-Post-Training.md Section 5 & 9):
  - Start from Best-SFT (checkpoints_128m_stage3a_sft/best.pt)
  - On-policy sampling from Best-SFT + gold/clean chosen pairs to form 320-512 preference pairs
    specifically targeting: (1) repetition penalty, (2) clean EOS, (3) strict JSON, (4) concise bilingual chat
  - Precompute reference log-probs with frozen Best-SFT (zero extra reference model VRAM)
  - Unfreeze ONLY coda.* and norm_f.* (coda_lr=1.5e-6, norm_f_lr=3e-7, beta=0.10, 1.0 epoch)
  - Self-check: initial DPO loss ~= ln(2) = 0.6931
  - Save both dpo_final.pt (lambda=1.0) and dpo_interp_05.pt (lambda=0.5) for gated selection
"""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict
import json
import math
from pathlib import Path
import random
import time

from tokenizers import Tokenizer
import torch
import torch.nn as nn
import torch.nn.functional as F

from model_hybrid_128m import Hybrid128MConfig, Hybrid128MLoopedLLM

ROOT = Path("E:/cnn-llm")
SFT_BEST = ROOT / "checkpoints_128m_stage3a_sft/best.pt"
TOK_PATH = ROOT / "tokenizer_bilingual_32k.json"
DATA_DIR = ROOT / "data_stage3"
OUT_DIR = ROOT / "checkpoints_128m_stage3a_dpo"


def ngram_repeat_ratio(tokens: list[int], n: int = 4) -> float:
    if len(tokens) < n + 2:
        return 0.0
    grams = [tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)]
    c = Counter(grams)
    rep = sum(v - 1 for v in c.values() if v > 1)
    return rep / max(1, len(grams))


@torch.no_grad()
def batch_sample_completions(
    model: Hybrid128MLoopedLLM,
    tok: Tokenizer,
    prompts: list[str],
    device: torch.device,
    max_new_tokens: int = 96,
    temperature: float = 0.85,
    top_p: float = 0.92,
) -> list[tuple[str, list[int], bool]]:
    """Sample one completion per prompt (sequentially batched by length or single for simplicity)."""
    bos_id = tok.token_to_id("<|bos|>")
    eos_id = tok.token_to_id("<|endoftext|>")
    results = []
    for p in prompts:
        ids = [bos_id] + tok.encode(f"User: {p}\nAssistant: ").ids
        if len(ids) > 1024:
            ids = ids[-1024:]
        x = torch.tensor([ids], dtype=torch.long, device=device)
        gen: list[int] = []
        hit_eos = False
        for _ in range(max_new_tokens):
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits, _ = model(x, targets=None, n_loops=3)
            l = logits[0, -1].float() / max(temperature, 1e-4)
            probs = F.softmax(l, dim=-1)
            sorted_probs, sorted_idx = torch.sort(probs, descending=True)
            cdf = torch.cumsum(sorted_probs, dim=-1)
            mask = cdf - sorted_probs > top_p
            sorted_probs[mask] = 0.0
            sorted_probs /= sorted_probs.sum()
            nxt = int(sorted_idx[torch.multinomial(sorted_probs, 1)].item())
            if nxt == eos_id:
                hit_eos = True
                break
            gen.append(nxt)
            x = torch.cat([x, torch.tensor([[nxt]], dtype=torch.long, device=device)], dim=1)
        results.append((tok.decode(gen).strip(), gen, hit_eos))
    return results


def seq_logprob(
    model: Hybrid128MLoopedLLM,
    prompt_ids: list[int],
    resp_ids: list[int],
    device: torch.device,
) -> torch.Tensor:
    """Sum of log-probs over response tokens (including EOS), masking prompt tokens."""
    full = prompt_ids + resp_ids
    x = torch.tensor([full[:-1]], dtype=torch.long, device=device)
    y = torch.tensor([full[1:]], dtype=torch.long, device=device)
    prompt_len = len(prompt_ids) - 1  # shifted by 1
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        logits, _ = model(x, targets=None, n_loops=3)
    logp = F.log_softmax(logits[0].float(), dim=-1)
    tok_logp = logp.gather(1, y[0].unsqueeze(1)).squeeze(1)
    return tok_logp[prompt_len:].sum()


def build_preference_pairs(
    model: Hybrid128MLoopedLLM,
    tok: Tokenizer,
    device: torch.device,
    n_prompts: int = 320,
) -> list[dict]:
    """Construct on-policy preference pairs from Track A train subset:
    Sample from Best-SFT; if sample has repetition, no EOS, or format error, pair gold (chosen) vs sample (rejected).
    """
    rng = random.Random(202604)
    rows = [json.loads(l) for l in open(DATA_DIR / "track_a_train.jsonl", "r", encoding="utf-8")]
    # Focus on short/medium single-turn chat, json, honesty, translation, python
    cands = [
        r for r in rows
        if len(r["messages"]) == 2
        and r["domain"] in ("general_chat", "json_instruction", "honesty", "translation", "python_code")
        and len(r["messages"][0]["content"]) <= 500
        and len(r["messages"][1]["content"]) <= 450
    ]
    rng.shuffle(cands)
    cands = cands[:n_prompts]

    bos_id = tok.token_to_id("<|bos|>")
    eos_id = tok.token_to_id("<|endoftext|>")
    pairs = []
    t0 = time.perf_counter()

    for idx, r in enumerate(cands):
        u = r["messages"][0]["content"].strip()
        gold = r["messages"][1]["content"].strip()
        dom = r["domain"]

        # Sample 1 greedy/low-temp completion to catch actual failure modes (repetition / no-eos / bad json)
        samp_txt, samp_ids, hit_eos = batch_sample_completions(
            model, tok, [u], device, max_new_tokens=96, temperature=0.8, top_p=0.92
        )[0]

        rep = ngram_repeat_ratio(samp_ids, n=4)
        bad_json = False
        if dom == "json_instruction" and r.get("meta", {}).get("expected_json"):
            try:
                bad_json = json.loads(samp_txt) != json.loads(gold)
            except Exception:
                bad_json = True

        # Accept pair if sampled output is clearly worse than gold (repetition, truncated, bad json, or different)
        is_worse = (rep >= 0.08) or (not hit_eos) or bad_json or (samp_txt != gold and len(samp_ids) >= 8)
        if not is_worse:
            continue

        p_ids = [bos_id] + tok.encode(f"User: {u}\nAssistant: ").ids
        c_ids = tok.encode(gold).ids + [eos_id]
        r_ids = samp_ids + ([eos_id] if hit_eos else [])
        if len(c_ids) < 2 or len(r_ids) < 2:
            continue
        # Length ratio guard (unless rejected is clearly repetitive/truncated)
        ratio = len(c_ids) / max(1, len(r_ids))
        if not (rep >= 0.08 or not hit_eos) and not (0.5 <= ratio <= 1.8):
            continue

        pairs.append({
            "domain": dom,
            "prompt_ids": p_ids,
            "chosen_ids": c_ids,
            "rejected_ids": r_ids,
            "rep": round(rep, 3),
            "hit_eos": hit_eos,
        })
        if (idx + 1) % 80 == 0:
            print(f"[SAMPLE] {idx+1}/{len(cands)} -> {len(pairs)} pairs ({time.perf_counter()-t0:.1f}s)", flush=True)

    print(f"[SAMPLE] Built {len(pairs)} on-policy preference pairs in {time.perf_counter()-t0:.1f}s", flush=True)
    return pairs


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-prompts", type=int, default=320)
    parser.add_argument("--beta", type=float, default=0.10)
    parser.add_argument("--coda-lr", type=float, default=1.5e-6)
    parser.add_argument("--norm-lr", type=float, default=3.0e-7)
    parser.add_argument("--batch-pairs", type=int, default=8)
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.manual_seed(42)
    rng = random.Random(42)

    tok = Tokenizer.from_file(str(TOK_PATH))
    ckpt = torch.load(SFT_BEST, map_location="cpu", weights_only=False)
    cfg = Hybrid128MConfig(**ckpt["config"])
    cfg.train_loop_min = 3
    cfg.train_loop_max = 3
    cfg.loop_drop = 0.0
    cfg.dropout = 0.0
    cfg.grad_checkpoint = False

    model = Hybrid128MLoopedLLM(cfg).to(device)
    base_sd = ckpt.get("model_state_dict") or ckpt["model"]
    model.load_state_dict(base_sd, strict=True)
    model.eval()

    # 1. Sample on-policy preference pairs
    pairs = build_preference_pairs(model, tok, device, n_prompts=args.n_prompts)
    if len(pairs) < 64:
        print("[ABORT] Too few valid pairs; keeping Best-SFT.", flush=True)
        return

    # 2. Precompute reference log-probs (zero extra ref model VRAM!)
    print("[REF] Precomputing reference log-probs...", flush=True)
    with torch.no_grad():
        for p in pairs:
            p["ref_chosen"] = float(seq_logprob(model, p["prompt_ids"], p["chosen_ids"], device).item())
            p["ref_rejected"] = float(seq_logprob(model, p["prompt_ids"], p["rejected_ids"], device).item())

    # 3. Freeze everything except coda.* and norm_f.*
    coda_params, norm_params = [], []
    for name, param in model.named_parameters():
        if name.startswith("coda."):
            param.requires_grad_(True)
            coda_params.append(param)
        elif name.startswith("norm_f."):
            param.requires_grad_(True)
            norm_params.append(param)
        else:
            param.requires_grad_(False)

    optimizer = torch.optim.AdamW(
        [
            {"params": coda_params, "lr": args.coda_lr, "weight_decay": 0.0},
            {"params": norm_params, "lr": args.norm_lr, "weight_decay": 0.0},
        ],
        betas=(0.9, 0.95),
        eps=1e-8,
        fused=True,
    )

    # 4. DPO Training (1.0 epoch)
    rng.shuffle(pairs)
    total_steps = max(1, len(pairs) // args.batch_pairs)
    warmup = max(1, int(total_steps * 0.08))
    model.train()
    t0 = time.perf_counter()

    for step in range(total_steps):
        if step < warmup:
            scale = (step + 1) / warmup
        else:
            prog = (step - warmup) / max(1, total_steps - warmup)
            scale = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))
        optimizer.param_groups[0]["lr"] = args.coda_lr * scale
        optimizer.param_groups[1]["lr"] = args.norm_lr * scale

        optimizer.zero_grad(set_to_none=True)
        batch = pairs[step * args.batch_pairs : (step + 1) * args.batch_pairs]
        loss_acc = 0.0
        acc_hits = 0

        for item in batch:
            pi_c = seq_logprob(model, item["prompt_ids"], item["chosen_ids"], device)
            pi_r = seq_logprob(model, item["prompt_ids"], item["rejected_ids"], device)
            margin = (pi_c - item["ref_chosen"]) - (pi_r - item["ref_rejected"])
            loss = -F.logsigmoid(args.beta * margin) / len(batch)
            loss.backward()
            loss_acc += float(loss.item())
            if margin.item() > 0:
                acc_hits += 1

        gnorm = float(torch.nn.utils.clip_grad_norm_(coda_params + norm_params, 1.0).item())
        optimizer.step()

        if step == 0 or (step + 1) % 5 == 0 or (step + 1) == total_steps:
            print(
                f"step {step+1:3d}/{total_steps} | dpo_loss={loss_acc:.4f} | pair_acc={100*acc_hits/len(batch):.1f}% "
                f"| gnorm={gnorm:.3f} | lr_scale={scale:.3f}",
                flush=True,
            )

    # 5. Save lambda=1.0 and lambda=0.5 interpolated checkpoints
    dpo_sd = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    torch.save({"config": asdict(cfg), "model_state_dict": dpo_sd, "step": total_steps}, OUT_DIR / "dpo_final.pt")

    interp_sd = {}
    for k in base_sd:
        if k.startswith("coda.") or k.startswith("norm_f."):
            interp_sd[k] = (0.5 * base_sd[k].float() + 0.5 * dpo_sd[k].float()).to(base_sd[k].dtype)
        else:
            interp_sd[k] = base_sd[k]
    torch.save({"config": asdict(cfg), "model_state_dict": interp_sd, "step": total_steps}, OUT_DIR / "dpo_interp_05.pt")
    print(f"[DONE] Stage 3A.2 Coda-Only DPO finished in {(time.perf_counter()-t0)/60:.2f}m", flush=True)


if __name__ == "__main__":
    main()
