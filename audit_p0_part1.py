"""P0 Audit Part 1:
1. 4-Checkpoint Attribution (S1 / S2 / S3A-SFT / S3A-DPO) on ARC-Easy (full 2,376, raw & norm)
2. BoolQ Deep Audit on S3A-DPO (full 3,270: raw & norm, confusion matrix, Balanced Acc, + No-Passage control)
3. K=1/2/3/4 Inference Curve & OOD-48 Per-Document Bootstrap CI on S3A-DPO
"""

from __future__ import annotations

import json
from pathlib import Path
import random
import time

from datasets import load_dataset
import numpy as np
from tokenizers import Tokenizer
import torch
import torch.nn.functional as F

from model_hybrid_128m import Hybrid128MConfig, Hybrid128MLoopedLLM

ROOT = Path("E:/cnn-llm")
TOK_PATH = ROOT / "tokenizer_bilingual_32k.json"
OOD48_PATH = ROOT / "eval_ood_bilingual.jsonl"
OUT_JSON = ROOT / "checkpoints_128m_stage3a_dpo/audit_p0_part1.json"

CKPTS = {
    "S1_4K": ROOT / "checkpoints_128m_hybrid_4k/step_43400.pt",
    "S2_8K": ROOT / "checkpoints_128m_hybrid_8k/final_step_00960.pt",
    "S3A_SFT": ROOT / "checkpoints_128m_stage3a_sft/best.pt",
    "S3A_DPO": ROOT / "checkpoints_128m_stage3a_dpo/dpo_final.pt",
}


@torch.no_grad()
def load_ckpt(path: Path, device: torch.device) -> Hybrid128MLoopedLLM:
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    cfg = Hybrid128MConfig(**ckpt["config"])
    cfg.train_loop_min = 3
    cfg.train_loop_max = 3
    cfg.loop_drop = 0.0
    cfg.dropout = 0.0
    cfg.grad_checkpoint = False
    model = Hybrid128MLoopedLLM(cfg).to(device)
    model.load_state_dict(ckpt.get("model_state_dict") or ckpt["model"], strict=True)
    model.eval()
    return model


@torch.no_grad()
def score_batched(
    model: Hybrid128MLoopedLLM,
    tok: Tokenizer,
    bos_id: int,
    pad_id: int,
    pairs: list[tuple[str, str]],
    device: torch.device,
    batch_size: int = 32,
    n_loops: int = 3,
) -> list[tuple[float, float]]:
    encoded = []
    for p, c in pairs:
        p_ids = [bos_id] + tok.encode(p).ids
        c_ids = tok.encode(c).ids or [pad_id]
        if len(p_ids) + len(c_ids) > 2048:
            p_ids = [bos_id] + p_ids[-(2048 - len(c_ids) - 1) :]
        encoded.append((p_ids, c_ids))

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
            logits, _ = model(x, targets=None, n_loops=n_loops)
        logp = F.log_softmax(logits.float(), dim=-1)
        for row, (i, (s0, s1, clen)) in enumerate(zip(idxs, spans)):
            tok_lp = logp[row, s0:s1].gather(1, y[row, s0:s1].unsqueeze(1)).squeeze(1)
            tot = float(tok_lp.sum().item())
            results[i] = (tot, tot / max(1, clen))
    return results


@torch.no_grad()
def eval_ood48_per_doc(model: Hybrid128MLoopedLLM, tok: Tokenizer, device: torch.device, n_loops: int = 3) -> dict:
    bos_id = tok.token_to_id("<|bos|>")
    eos_id = tok.token_to_id("<|endoftext|>")
    zh_bpbs, en_bpbs = [], []
    t0 = time.perf_counter()
    with open(OOD48_PATH, "r", encoding="utf-8") as f:
        for line in f:
            obj = json.loads(line)
            text, lang = obj["text"], obj["lang"]
            ids = [bos_id] + tok.encode(text).ids + [eos_id]
            arr = torch.tensor(ids, dtype=torch.long, device=device)
            x, y = arr[:-1].unsqueeze(0), arr[1:].unsqueeze(0)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits, _ = model(x, targets=None, n_loops=n_loops)
                nll = float(F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1), reduction="sum").item())
            bpb = (nll / 0.6931471805599453) / max(1, len(text.encode("utf-8")))
            if lang == "zh":
                zh_bpbs.append(bpb)
            else:
                en_bpbs.append(bpb)
    sec = time.perf_counter() - t0
    rng = np.random.default_rng(42)
    boots = []
    for _ in range(1000):
        zb = rng.choice(zh_bpbs, size=len(zh_bpbs), replace=True).mean()
        eb = rng.choice(en_bpbs, size=len(en_bpbs), replace=True).mean()
        boots.append(0.5 * (zb + eb))
    ci_lo, ci_hi = np.percentile(boots, [2.5, 97.5])
    return {
        "n_loops": n_loops,
        "zh_mean_bpb": round(float(np.mean(zh_bpbs)), 4),
        "en_mean_bpb": round(float(np.mean(en_bpbs)), 4),
        "macro_mean_bpb": round(0.5 * (float(np.mean(zh_bpbs)) + float(np.mean(en_bpbs))), 4),
        "ci95": [round(float(ci_lo), 4), round(float(ci_hi), 4)],
        "sec": round(sec, 2),
    }


def main() -> None:
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    tok = Tokenizer.from_file(str(TOK_PATH))
    bos_id = tok.token_to_id("<|bos|>")
    pad_id = tok.token_to_id("<|endoftext|>")

    # Prepare ARC-Easy
    ds_arc = load_dataset("allenai/ai2_arc", "ARC-Easy", split="test")
    arc_pairs, arc_meta = [], []
    for row in ds_arc:
        labels, texts, ans = row["choices"]["label"], row["choices"]["text"], row["answerKey"]
        if ans not in labels:
            continue
        prompt = f"Question: {row['question'].strip()}\nAnswer:"
        s = len(arc_pairs)
        for t in texts:
            arc_pairs.append((prompt, " " + t.strip()))
        arc_meta.append((s, len(texts), labels.index(ans)))

    print("=== [1/3] 4-Checkpoint ARC-Easy Attribution ===", flush=True)
    arc_results = {}
    for name, path in CKPTS.items():
        model = load_ckpt(path, device)
        scores = score_batched(model, tok, bos_id, pad_id, arc_pairs, device, batch_size=32)
        raw_ok = sum(1 for s, nc, g in arc_meta if max(range(nc), key=lambda k: scores[s + k][0]) == g)
        norm_ok = sum(1 for s, nc, g in arc_meta if max(range(nc), key=lambda k: scores[s + k][1]) == g)
        n = len(arc_meta)
        arc_results[name] = {
            "raw_correct": raw_ok,
            "acc_raw": round(100.0 * raw_ok / n, 2),
            "norm_correct": norm_ok,
            "acc_norm": round(100.0 * norm_ok / n, 2),
        }
        print(f"  {name:8s}: raw={arc_results[name]['acc_raw']}% ({raw_ok}), norm={arc_results[name]['acc_norm']}% ({norm_ok})", flush=True)
        if name != "S3A_DPO":
            del model
            torch.cuda.empty_cache()

    # Keep S3A_DPO loaded for BoolQ Deep Audit + K-curve
    print("\n=== [2/3] BoolQ Deep Audit (Full vs No-Passage Control) ===", flush=True)
    ds_bq = load_dataset("google/boolq", split="validation")
    bq_full_pairs, bq_nopass_pairs, bq_golds = [], [], []
    for row in ds_bq:
        p_full = f"{row['passage'].strip()}\nQuestion: {row['question'].strip()}?\nAnswer:"
        p_no = f"Question: {row['question'].strip()}?\nAnswer:"
        bq_full_pairs.extend([(p_full, " yes"), (p_full, " no")])
        bq_nopass_pairs.extend([(p_no, " yes"), (p_no, " no")])
        bq_golds.append(1 if row["answer"] else 0)

    sc_full = score_batched(model, tok, bos_id, pad_id, bq_full_pairs, device, batch_size=16)
    sc_no = score_batched(model, tok, bos_id, pad_id, bq_nopass_pairs, device, batch_size=32)

    def summarize_boolq(scores):
        tp = fp = tn = fn = 0
        preds = []
        for i, g in enumerate(bq_golds):
            pred = 1 if scores[2 * i][1] >= scores[2 * i + 1][1] else 0
            preds.append(pred)
            if pred == 1 and g == 1: tp += 1
            elif pred == 1 and g == 0: fp += 1
            elif pred == 0 and g == 0: tn += 1
            else: fn += 1
        rec_t = tp / max(1, tp + fn)
        rec_f = tn / max(1, tn + fp)
        return {
            "acc": round(100.0 * (tp + tn) / len(bq_golds), 2),
            "balanced_acc": round(100.0 * 0.5 * (rec_t + rec_f), 2),
            "pred_true_rate": round(100.0 * (tp + fp) / len(bq_golds), 2),
            "confusion": {"TP": tp, "FP": fp, "TN": tn, "FN": fn},
            "preds": preds,
        }

    bq_full_stat = summarize_boolq(sc_full)
    bq_no_stat = summarize_boolq(sc_no)
    flip_rate = round(100.0 * sum(a != b for a, b in zip(bq_full_stat["preds"], bq_no_stat["preds"])) / len(bq_golds), 2)
    del bq_full_stat["preds"], bq_no_stat["preds"]
    boolq_audit = {"full": bq_full_stat, "no_passage": bq_no_stat, "passage_flip_rate": flip_rate}
    print("  BoolQ Full:      ", bq_full_stat, flush=True)
    print("  BoolQ No-Passage:", bq_no_stat, f"| flip_rate={flip_rate}%", flush=True)

    print("\n=== [3/3] K=1/2/3/4 Inference Curve & OOD-48 Bootstrap CI ===", flush=True)
    k_curve = {}
    for k in (1, 2, 3, 4):
        k_curve[f"K={k}"] = eval_ood48_per_doc(model, tok, device, n_loops=k)
        print(f"  K={k}:", k_curve[f"K={k}"], flush=True)

    summary = {"arc_easy_attribution": arc_results, "boolq_audit": boolq_audit, "k_curve_ood48": k_curve}
    OUT_JSON.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[DONE] Saved {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
