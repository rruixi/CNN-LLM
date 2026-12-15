"""Full-Scale Public LLM Benchmarks for Hybrid-128M Stage 3A Final Assistant (dpo_final.pt).

Runs 4 standard public benchmarks in full (0-shot log-likelihood, BF16, K=3):
  1. ARC-Easy       (allenai/ai2_arc, ARC-Easy, test, 2,376 items)
  2. ARC-Challenge  (allenai/ai2_arc, ARC-Challenge, test, 1,172 items)
  3. WinoGrande     (allenai/winogrande, winogrande_xl, validation, 1,267 items)
  4. BoolQ          (google/boolq, validation, 3,270 items)
Total: 8,085 questions.
"""

from __future__ import annotations

import json
from pathlib import Path
import time

from datasets import load_dataset
from tokenizers import Tokenizer
import torch
import torch.nn.functional as F

from model_hybrid_128m import Hybrid128MConfig, Hybrid128MLoopedLLM

ROOT = Path("E:/cnn-llm")
CKPT_PATH = ROOT / "checkpoints_128m_stage3a_dpo/dpo_final.pt"
TOK_PATH = ROOT / "tokenizer_bilingual_32k.json"
OUT_JSON = ROOT / "checkpoints_128m_stage3a_dpo/bench_public_full.json"


@torch.no_grad()
def load_model(device: torch.device) -> tuple[Hybrid128MLoopedLLM, Tokenizer]:
    tok = Tokenizer.from_file(str(TOK_PATH))
    ckpt = torch.load(CKPT_PATH, map_location="cpu", weights_only=False)
    cfg = Hybrid128MConfig(**ckpt["config"])
    cfg.train_loop_min = 3
    cfg.train_loop_max = 3
    cfg.loop_drop = 0.0
    cfg.dropout = 0.0
    cfg.grad_checkpoint = False
    model = Hybrid128MLoopedLLM(cfg).to(device)
    model.load_state_dict(ckpt.get("model_state_dict") or ckpt["model"], strict=True)
    model.eval()
    return model, tok


@torch.no_grad()
def score_choices_batched(
    model: Hybrid128MLoopedLLM,
    tok: Tokenizer,
    bos_id: int,
    pad_id: int,
    pairs: list[tuple[str, str]],
    device: torch.device,
    batch_size: int = 32,
) -> list[tuple[float, float]]:
    """Return (sum_logprob, norm_logprob) for each (prompt, continuation) pair."""
    encoded = []
    for p, c in pairs:
        p_ids = [bos_id] + tok.encode(p).ids
        c_ids = tok.encode(c).ids
        if not c_ids:
            c_ids = [pad_id]
        # Truncate prompt from left if > 2000
        if len(p_ids) + len(c_ids) > 2048:
            p_ids = [bos_id] + p_ids[-(2048 - len(c_ids) - 1) :]
        encoded.append((p_ids, c_ids))

    # Sort by length for minimal padding, then unsort
    order = sorted(range(len(encoded)), key=lambda i: len(encoded[i][0]) + len(encoded[i][1]))
    results: list[tuple[float, float]] = [(0.0, 0.0)] * len(encoded)

    for start in range(0, len(order), batch_size):
        idxs = order[start : start + batch_size]
        seqs = [encoded[i][0] + encoded[i][1] for i in idxs]
        max_len = max(len(s) for s in seqs)
        B = len(seqs)
        x = torch.full((B, max_len - 1), pad_id, dtype=torch.long)
        y = torch.full((B, max_len - 1), -100, dtype=torch.long)
        spans = []
        for row, (i, s) in enumerate(zip(idxs, seqs)):
            L = len(s)
            p_len = len(encoded[i][0])
            c_len = len(encoded[i][1])
            x[row, : L - 1] = torch.tensor(s[:-1], dtype=torch.long)
            y[row, : L - 1] = torch.tensor(s[1:], dtype=torch.long)
            spans.append((p_len - 1, p_len - 1 + c_len, c_len))

        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits, _ = model(x, targets=None, n_loops=3)
        # Compute per-token logp only on needed slices
        logp = F.log_softmax(logits.float(), dim=-1)
        for row, (i, (s0, s1, clen)) in enumerate(zip(idxs, spans)):
            tok_lp = logp[row, s0:s1].gather(1, y[row, s0:s1].unsqueeze(1)).squeeze(1)
            tot = float(tok_lp.sum().item())
            results[i] = (tot, tot / max(1, clen))
    return results


def eval_arc(model, tok, bos_id, pad_id, device, subset: str) -> dict:
    t0 = time.perf_counter()
    ds = load_dataset("allenai/ai2_arc", subset, split="test")
    pairs = []
    meta = []
    for row in ds:
        q = row["question"].strip()
        labels = row["choices"]["label"]
        texts = row["choices"]["text"]
        ans = row["answerKey"]
        if ans not in labels:
            continue
        gold_idx = labels.index(ans)
        prompt = f"Question: {q}\nAnswer:"
        start = len(pairs)
        for t in texts:
            pairs.append((prompt, " " + t.strip()))
        meta.append((start, len(texts), gold_idx))

    scores = score_choices_batched(model, tok, bos_id, pad_id, pairs, device, batch_size=32)
    raw_ok, norm_ok = 0, 0
    for start, n_c, gold in meta:
        sl = scores[start : start + n_c]
        if max(range(n_c), key=lambda k: sl[k][0]) == gold:
            raw_ok += 1
        if max(range(n_c), key=lambda k: sl[k][1]) == gold:
            norm_ok += 1
    n = len(meta)
    return {
        "n": n,
        "acc_raw": round(100.0 * raw_ok / n, 2),
        "acc_norm": round(100.0 * norm_ok / n, 2),
        "sec": round(time.perf_counter() - t0, 1),
    }


def eval_winogrande(model, tok, bos_id, pad_id, device) -> dict:
    t0 = time.perf_counter()
    ds = load_dataset("allenai/winogrande", "winogrande_xl", split="validation")
    pairs = []
    golds = []
    for row in ds:
        sent = row["sentence"]
        idx = sent.find("_")
        if idx == -1:
            continue
        prefix = sent[:idx]
        suffix = sent[idx + 1 :]
        opt1 = row["option1"].strip()
        opt2 = row["option2"].strip()
        pairs.append((prefix + opt1, suffix))
        pairs.append((prefix + opt2, suffix))
        golds.append(0 if row["answer"] == "1" else 1)

    scores = score_choices_batched(model, tok, bos_id, pad_id, pairs, device, batch_size=32)
    raw_ok, norm_ok = 0, 0
    for i, gold in enumerate(golds):
        s0, s1 = scores[2 * i], scores[2 * i + 1]
        if (0 if s0[0] >= s1[0] else 1) == gold:
            raw_ok += 1
        if (0 if s0[1] >= s1[1] else 1) == gold:
            norm_ok += 1
    n = len(golds)
    return {
        "n": n,
        "acc_raw": round(100.0 * raw_ok / n, 2),
        "acc_norm": round(100.0 * norm_ok / n, 2),
        "sec": round(time.perf_counter() - t0, 1),
    }


def eval_boolq(model, tok, bos_id, pad_id, device) -> dict:
    t0 = time.perf_counter()
    ds = load_dataset("google/boolq", split="validation")
    pairs = []
    golds = []
    for row in ds:
        passage = row["passage"].strip()
        q = row["question"].strip()
        prompt = f"{passage}\nQuestion: {q}?\nAnswer:"
        pairs.append((prompt, " yes"))
        pairs.append((prompt, " no"))
        golds.append(0 if row["answer"] else 1)

    scores = score_choices_batched(model, tok, bos_id, pad_id, pairs, device, batch_size=16)
    raw_ok, norm_ok = 0, 0
    for i, gold in enumerate(golds):
        s0, s1 = scores[2 * i], scores[2 * i + 1]
        if (0 if s0[0] >= s1[0] else 1) == gold:
            raw_ok += 1
        if (0 if s0[1] >= s1[1] else 1) == gold:
            norm_ok += 1
    n = len(golds)
    return {
        "n": n,
        "acc_raw": round(100.0 * raw_ok / n, 2),
        "acc_norm": round(100.0 * norm_ok / n, 2),
        "sec": round(time.perf_counter() - t0, 1),
    }


def main() -> None:
    t_all = time.perf_counter()
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    model, tok = load_model(device)
    bos_id = tok.token_to_id("<|bos|>")
    pad_id = tok.token_to_id("<|endoftext|>")
    print(f"=== Full Public Benchmarks ({CKPT_PATH.name}) ===", flush=True)

    r_arce = eval_arc(model, tok, bos_id, pad_id, device, "ARC-Easy")
    print("[1/4] ARC-Easy (full 2,376):", r_arce, flush=True)

    r_arcc = eval_arc(model, tok, bos_id, pad_id, device, "ARC-Challenge")
    print("[2/4] ARC-Challenge (full 1,172):", r_arcc, flush=True)

    r_wg = eval_winogrande(model, tok, bos_id, pad_id, device)
    print("[3/4] WinoGrande (full 1,267):", r_wg, flush=True)

    r_bq = eval_boolq(model, tok, bos_id, pad_id, device)
    print("[4/4] BoolQ (full 3,270):", r_bq, flush=True)

    summary = {
        "checkpoint": str(CKPT_PATH),
        "ARC-Easy": r_arce,
        "ARC-Challenge": r_arcc,
        "WinoGrande": r_wg,
        "BoolQ": r_bq,
        "total_questions": r_arce["n"] + r_arcc["n"] + r_wg["n"] + r_bq["n"],
        "total_sec": round(time.perf_counter() - t_all, 1),
    }
    OUT_JSON.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[DONE] All 4 full benchmarks saved to {OUT_JSON} in {summary['total_sec']}s", flush=True)


if __name__ == "__main__":
    main()
