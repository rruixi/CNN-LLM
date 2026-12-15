"""Stage 2: 4K -> 8K Long-Context Annealing for Hybrid-128.68M.

Spec (aligned with stage2_8k.md):
  - Init: Stage 1 final checkpoint with full AdamW state (latest.pt, step=43400)
  - RoPE: static ABF rope_theta=100000.0, max_seq_len=8192 (FP32 cache)
  - Loop: fixed K=3, loop_drop=0.0
  - Mixed microbatches (GA=8, 65,536 tok/step):
      * 4 x (B=2, T=4096) from train.bin (Stage 1 5-domain replay)
      * 4 x (B=1, T=8192) from continuous >=8192-tok docs in train.bin (90%)
        + on-the-fly bilingual 8K long-range entity/multi-hop retrieval docs (10%)
  - LR schedule (960 steps = 62.91M tokens):
      * 0..48   (5%):  3e-5 -> 4e-5 linear rewarm
      * 48..192 (15%): 4e-5 constant
      * 192..960 (80%): 4e-5 -> 0 linear decay
  - Pre-training freeze: Group A (4K/50k), Group B (8K/50k), Group C (8K/100k)
  - Periodic eval at steps 192, 384, 576, 768, 960: 4K/8K bucket PPL, G_context, OOD-48
"""

from __future__ import annotations

import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

sys.path.insert(0, "E:/cnn-llm")
from model_hybrid_128m import Hybrid128MConfig, Hybrid128MLoopedLLM

STAGE1_LATEST = Path("E:/cnn-llm/checkpoints_128m_hybrid_4k/latest.pt")
TRAIN_BIN = Path("E:/cnn-llm/data_128m/processed/train.bin")
VAL_BIN = Path("E:/cnn-llm/data_128m/processed/val.bin")
TOK_PATH = Path("E:/cnn-llm/tokenizer_bilingual_32k.json")
OOD_PATH = Path("E:/cnn-llm/eval_ood_bilingual.jsonl")
OUT_DIR = Path("E:/cnn-llm/checkpoints_128m_hybrid_8k")

MAX_STEPS = 960
WARMUP_STEPS = 48
STABLE_STEPS = 192
START_LR = 3.0e-5
PEAK_LR = 4.0e-5
END_LR = 0.0
EVAL_STEPS = {192, 384, 576, 768, 960}


def get_lr(step: int) -> float:
    if step < WARMUP_STEPS:
        return START_LR + (PEAK_LR - START_LR) * (step / max(1, WARMUP_STEPS))
    if step < STABLE_STEPS:
        return PEAK_LR
    progress = (step - STABLE_STEPS) / max(1, MAX_STEPS - STABLE_STEPS)
    return max(END_LR, PEAK_LR * (1.0 - progress))


def index_long_docs(bin_path: Path, min_len: int = 8193, max_scan_tokens: int | None = None) -> np.ndarray:
    """Return array of (start, length) for continuous documents >= min_len in bin_path."""
    arr = np.memmap(bin_path, dtype=np.uint16, mode="r")
    n = len(arr) if max_scan_tokens is None else min(len(arr), max_scan_tokens)
    chunk = 100_000_000
    docs: list[tuple[int, int]] = []
    prev_end = 0
    for offset in range(0, n, chunk):
        end = min(n, offset + chunk)
        eos_rel = np.flatnonzero(arr[offset:end] == 1)
        for pos in eos_rel:
            abs_pos = offset + int(pos)
            doc_len = abs_pos - prev_end + 1
            if doc_len >= min_len:
                docs.append((prev_end, doc_len))
            prev_end = abs_pos + 1
    return np.array(docs, dtype=np.int64)


def make_synthetic_8k_retrieval(
    tok: Tokenizer,
    train_arr: np.memmap,
    long_docs: np.ndarray,
    rng: random.Random,
    seq_len: int = 8192,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build an 8K causal-LM document with dispersed bilingual facts + natural recall at tail."""
    idx = rng.randrange(len(long_docs))
    start, length = int(long_docs[idx, 0]), int(long_docs[idx, 1])
    off = rng.randint(0, max(0, length - seq_len - 1))
    base_ids = train_arr[start + off : start + off + seq_len + 1].astype(np.int64).tolist()

    # Disjoint synthetic entities (never overlap with NIAH eval needles)
    cities = ["北辰港", "云溪镇", "霜林站", "赤峰所", "松涛馆", "星河湾", "Harbor-7", "Crestview", "Alderwood", "Kestrel"]
    codes = [f"{rng.choice(['K', 'M', 'R', 'T', 'V', 'X'])}-{rng.randint(1000, 9999)}" for _ in range(4)]
    names = ["陈致远", "沈知秋", "周明哲", "陆嘉禾", "Dr. Vance", "Elena Cruz", "Marcus Lin", "Sora Sato"]
    c1, c2 = rng.sample(cities, 2)
    n1, n2 = rng.sample(names, 2)
    k1, k2 = codes[0], codes[1]

    if rng.random() < 0.5:
        fact1 = tok.encode(f"\n【档案记录】站点 {c1} 由负责人 {n1} 签发，校验编号为 {k1}。\n").ids
        fact2 = tok.encode(f"\n【交接说明】负责人 {n1} 将权限移交至 {c2}，新批次编号为 {k2}。\n").ids
        tail = tok.encode(
            f"\n综上所述，最初在 {c1} 签发校验编号 {k1} 的负责人是 {n1}，随后权限移交至 {c2} 并启用编号 {k2}。"
        ).ids
    else:
        fact1 = tok.encode(f"\n[Log Entry] Station {c1} was audited by {n1} under verification code {k1}.\n").ids
        fact2 = tok.encode(f"\n[Transfer Note] {n1} reassigned the archive to {c2} with batch tag {k2}.\n").ids
        tail = tok.encode(
            f"\nIn summary, the officer who issued code {k1} at {c1} was {n1}, who later moved the archive to {c2} under tag {k2}."
        ).ids

    p1 = rng.randint(200, 1800)
    p2 = rng.randint(2400, 5200)
    seq = base_ids[:p1] + fact1 + base_ids[p1:p2] + fact2 + base_ids[p2:]
    seq = seq[: seq_len + 1 - len(tail)] + tail
    seq = seq[: seq_len + 1]
    t = torch.tensor(seq, dtype=torch.long)
    return t[:-1].unsqueeze(0), t[1:].unsqueeze(0)


@torch.no_grad()
def evaluate_stage2(
    model: Hybrid128MLoopedLLM,
    val_arr: np.memmap,
    val_long_docs: np.ndarray,
    tok: Tokenizer,
    ood_zh: list[str],
    ood_en: list[str],
    device: torch.device,
) -> dict[str, float]:
    model.eval()
    bos = tok.token_to_id("<|bos|>")

    # 1. 4K val loss (16 deterministic slices)
    rng = np.random.default_rng(2026)
    starts_4k = rng.integers(0, len(val_arr) - 4097, size=16)
    l4k = []
    for s in starts_4k:
        x = torch.from_numpy(val_arr[s : s + 4096].astype(np.int64)).unsqueeze(0).to(device)
        y = torch.from_numpy(val_arr[s + 1 : s + 4097].astype(np.int64)).unsqueeze(0).to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            _, loss = model(x, y, n_loops=3)
        l4k.append(loss.item())

    # 2. 8K bucketed loss & G_context on held-out >=8192 continuous docs
    n_eval_docs = min(20, len(val_long_docs))
    nll_4_6, nll_6_8, nll_full_tail, nll_suf_tail = [], [], [], []
    for i in range(n_eval_docs):
        s = int(val_long_docs[i, 0])
        seq = torch.from_numpy(val_arr[s : s + 8193].astype(np.int64)).unsqueeze(0).to(device)
        x_full, y_full = seq[:, :-1], seq[:, 1:]
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits_full, _ = model(x_full, n_loops=3)
        ce_full = F.cross_entropy(logits_full[0].float(), y_full[0], reduction="none")
        nll_4_6.append(ce_full[4096:6144].mean().item())
        nll_6_8.append(ce_full[6144:8192].mean().item())
        nll_full_tail.append(ce_full[7168:8192].mean().item())

        # Truncated suffix [4096, 8192), scored on same tail [7168, 8192) -> local [3072, 4096)
        x_suf, y_suf = seq[:, 4096:-1], seq[:, 4097:]
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits_suf, _ = model(x_suf, n_loops=3)
        ce_suf = F.cross_entropy(logits_suf[0].float(), y_suf[0], reduction="none")
        nll_suf_tail.append(ce_suf[3072:4096].mean().item())

    # 3. OOD-48 BPB
    def score_bpb(docs: list[str]) -> float:
        nll, nb = 0.0, 0
        for t in docs:
            ids = [bos] + tok.encode(t).ids
            x = torch.tensor([ids[:-1]], dtype=torch.long, device=device)
            y = torch.tensor([ids[1:]], dtype=torch.long, device=device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits, _ = model(x, n_loops=3)
            lp = F.log_softmax(logits.float(), dim=-1)
            nll += -lp.gather(-1, y.unsqueeze(-1)).squeeze(-1).sum().item()
            nb += len(t.encode("utf-8"))
        return nll / (math.log(2.0) * nb)

    zh_bpb = score_bpb(ood_zh)
    en_bpb = score_bpb(ood_en)
    model.train()
    return {
        "val_4k_loss": float(np.mean(l4k)),
        "val_8k_4_6k": float(np.mean(nll_4_6)),
        "val_8k_6_8k": float(np.mean(nll_6_8)),
        "g_context": float(np.mean(nll_suf_tail) - np.mean(nll_full_tail)),
        "ood_zh_bpb": zh_bpb,
        "ood_en_bpb": en_bpb,
        "ood_avg_bpb": (zh_bpb + en_bpb) / 2.0,
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    log_jsonl = OUT_DIR / "train_stage2_8k_log.jsonl"
    device = torch.device("cuda")
    torch.manual_seed(2026)
    torch.cuda.manual_seed_all(2026)
    rng = random.Random(2026)

    tok = Tokenizer.from_file(str(TOK_PATH))
    ood_rows = [json.loads(l) for l in OOD_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]
    ood_zh = [r["text"] for r in ood_rows if r["lang"] == "zh"]
    ood_en = [r["text"] for r in ood_rows if r["lang"] == "en"]

    print("[DATA] Indexing continuous >=8192-tok documents in train.bin & val.bin...", flush=True)
    t_idx = time.perf_counter()
    train_arr = np.memmap(TRAIN_BIN, dtype=np.uint16, mode="r")
    val_arr = np.memmap(VAL_BIN, dtype=np.uint16, mode="r")
    train_long_docs = index_long_docs(TRAIN_BIN, min_len=8193)
    val_long_docs = index_long_docs(VAL_BIN, min_len=8193)
    print(
        f"[DATA] train_long_docs={len(train_long_docs):,} | val_long_docs={len(val_long_docs):,} "
        f"({time.perf_counter()-t_idx:.1f}s)",
        flush=True,
    )

    print(f"[LOAD] Loading Stage 1 full checkpoint {STAGE1_LATEST}...", flush=True)
    ckpt = torch.load(str(STAGE1_LATEST), map_location="cpu", weights_only=False)
    cfg_d = dict(ckpt["config"])
    for k in ("prelude_dilations", "core_pre_dilations", "core_mid_dilations", "coda_dilations"):
        if isinstance(cfg_d.get(k), list):
            cfg_d[k] = tuple(cfg_d[k])

    # Freeze Group A/B (theta=50000, max_seq_len=8192) before switching to 100000
    cfg_50k = dict(cfg_d, max_seq_len=8192, rope_theta=50000.0, train_loop_min=3, train_loop_max=3, loop_drop=0.0)
    m_ref = Hybrid128MLoopedLLM(Hybrid128MConfig(**cfg_50k))
    m_ref.load_state_dict(ckpt["model"])
    m_ref = m_ref.to(device)
    ref_50k = evaluate_stage2(m_ref, val_arr, val_long_docs, tok, ood_zh, ood_en, device)
    print(f"[FREEZE A/B | theta=50k] {json.dumps(ref_50k)}", flush=True)
    del m_ref
    torch.cuda.empty_cache()

    # Build Stage 2 model (theta=100000, max_seq_len=8192, fixed K=3, loop_drop=0.0)
    cfg_100k = dict(cfg_d, max_seq_len=8192, rope_theta=100000.0, train_loop_min=3, train_loop_max=3, loop_drop=0.0, grad_checkpoint=True)
    model = Hybrid128MLoopedLLM(Hybrid128MConfig(**cfg_100k)).to(device)
    model.load_state_dict(ckpt["model"])

    # Freeze Group C (theta=100000, before weight updates)
    ref_100k = evaluate_stage2(model, val_arr, val_long_docs, tok, ood_zh, ood_en, device)
    print(f"[FREEZE C   | theta=100k] {json.dumps(ref_100k)}", flush=True)
    with log_jsonl.open("a", encoding="utf-8") as f:
        f.write(json.dumps({"type": "freeze_50k", **ref_50k}) + "\n")
        f.write(json.dumps({"type": "freeze_100k", **ref_100k}) + "\n")

    # Inherit AdamW state (preserve param groups, exp_avg, exp_avg_sq, internal step)
    decay_params, no_decay_params = [], []
    no_decay_keys = ("norm", "bias", "ls_", "inject", "step_film", "tok_emb")
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim < 2 or any(k in name for k in no_decay_keys):
            no_decay_params.append(p)
        else:
            decay_params.append(p)
    optimizer = torch.optim.AdamW(
        [{"params": decay_params, "weight_decay": 0.1}, {"params": no_decay_params, "weight_decay": 0.0}],
        lr=START_LR,
        betas=(0.9, 0.95),
        eps=1e-8,
        fused=True,
    )
    if "optimizer" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer"])
        print("[OPT] Inherited Stage 1 AdamW momentum/variance/step state successfully.", flush=True)
    del ckpt
    torch.cuda.empty_cache()

    best_8k_loss = float("inf")
    t_start = time.perf_counter()
    model.train()

    for step in range(MAX_STEPS):
        lr = get_lr(step)
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        optimizer.zero_grad(set_to_none=True)
        # 4 x 4K microbatches (B=2, T=4096) + 4 x 8K microbatches (B=1, T=8192), shuffled
        mb_plan = ["4k", "4k", "4k", "4k", "8k", "8k", "8k", "8k"]
        rng.shuffle(mb_plan)
        step_loss = 0.0

        for kind in mb_plan:
            if kind == "4k":
                xs, ys = [], []
                for _ in range(2):
                    s = rng.randint(0, len(train_arr) - 4097)
                    xs.append(torch.from_numpy(train_arr[s : s + 4096].astype(np.int64)))
                    ys.append(torch.from_numpy(train_arr[s + 1 : s + 4097].astype(np.int64)))
                x = torch.stack(xs).to(device, non_blocking=True)
                y = torch.stack(ys).to(device, non_blocking=True)
            else:
                if rng.random() < 0.10:
                    x, y = make_synthetic_8k_retrieval(tok, train_arr, train_long_docs, rng, seq_len=8192)
                    x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
                else:
                    di = rng.randrange(len(train_long_docs))
                    ds, dl = int(train_long_docs[di, 0]), int(train_long_docs[di, 1])
                    off = rng.randint(0, max(0, dl - 8193))
                    s = ds + off
                    x = torch.from_numpy(train_arr[s : s + 8192].astype(np.int64)).unsqueeze(0).to(device, non_blocking=True)
                    y = torch.from_numpy(train_arr[s + 1 : s + 8193].astype(np.int64)).unsqueeze(0).to(device, non_blocking=True)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                _, loss = model(x, y, n_loops=3)
            (loss / 8.0).backward()
            step_loss += loss.item() / 8.0

        gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
        optimizer.step()

        done_step = step + 1
        if done_step == 1 or done_step % 20 == 0 or done_step == MAX_STEPS:
            elapsed = time.perf_counter() - t_start
            tps = (done_step * 65536) / max(elapsed, 1e-6)
            eta_min = ((MAX_STEPS - done_step) * 65536) / max(tps, 1e-6) / 60.0
            peak_gb = torch.cuda.max_memory_allocated(device) / (1024**3)
            print(
                f"stage2 {done_step:4d}/{MAX_STEPS} | loss {step_loss:.4f} | gn {gn:.2f} | "
                f"lr {lr:.2e} | {tps:,.0f} tok/s | peak {peak_gb:.2f}GB | eta {eta_min:.1f}m",
                flush=True,
            )
            with log_jsonl.open("a", encoding="utf-8") as f:
                f.write(json.dumps({"type": "train", "step": done_step, "loss": step_loss, "gn": gn, "lr": lr, "tok_s": tps}) + "\n")

        if done_step in EVAL_STEPS:
            metrics = evaluate_stage2(model, val_arr, val_long_docs, tok, ood_zh, ood_en, device)
            print(f"[EVAL step {done_step}] {json.dumps(metrics)}", flush=True)
            with log_jsonl.open("a", encoding="utf-8") as f:
                f.write(json.dumps({"type": "eval", "step": done_step, **metrics}) + "\n")

            ckpt_weights = {"model": model.state_dict(), "config": cfg_100k, "step": done_step, "metrics": metrics}
            if metrics["val_8k_6_8k"] < best_8k_loss:
                best_8k_loss = metrics["val_8k_6_8k"]
                tmp = OUT_DIR / "best.pt.tmp"
                torch.save(ckpt_weights, tmp)
                tmp.replace(OUT_DIR / "best.pt")

            if done_step == 768:
                ckpt_full = {**ckpt_weights, "optimizer": optimizer.state_dict()}
                tmp = OUT_DIR / "step_00768_full.pt.tmp"
                torch.save(ckpt_full, tmp)
                tmp.replace(OUT_DIR / "step_00768_full.pt")

            if done_step == MAX_STEPS:
                tmp = OUT_DIR / "final_step_00960.pt.tmp"
                torch.save(ckpt_weights, tmp)
                tmp.replace(OUT_DIR / "final_step_00960.pt")

    print("[DONE] Stage 2 8K Long-Context Annealing completed!", flush=True)


if __name__ == "__main__":
    main()
