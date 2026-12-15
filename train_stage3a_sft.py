"""Stage 3A: Differential-LR Assistant SFT for Hybrid-128M (8K).

Key design invariants (per Stage3-128M-Dual-Track-Post-Training.md):
  - Init from checkpoints_128m_hybrid_8k/final_step_00960.pt (K=3, loop_drop=0.0, rope_theta=100k, max_seq_len=8192)
  - Freeze tied tok_emb/lm_head + logit_bias; differential LR:
      prelude=5e-6, core(+inject)=8e-6, coda=2e-5, norm_f=5e-6
  - Length Bucketing + Padding (NO cross-sample packing, preserving dilated causal conv boundaries)
  - Exact supervised-token normalization across gradient accumulation window
  - 5% independent-normalized pretraining LM replay (0.95 * L_assistant + 0.05 * L_lm_replay)
  - 1.25 epochs (~550 steps), eval every 50 steps, save best.pt + milestone checkpoints
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import math
from pathlib import Path
import random
import time

import numpy as np
from tokenizers import Tokenizer
import torch
import torch.nn as nn
import torch.nn.functional as F

from model_hybrid_128m import Hybrid128MConfig, Hybrid128MLoopedLLM

ROOT = Path("E:/cnn-llm")
BASE_CKPT = ROOT / "checkpoints_128m_hybrid_8k/final_step_00960.pt"
TOK_PATH = ROOT / "tokenizer_bilingual_32k.json"
DATA_DIR = ROOT / "data_stage3"
TRAIN_BIN = ROOT / "data_128m/processed/train.bin"
VAL_BIN = ROOT / "data_128m/processed/val.bin"
OUT_DIR = ROOT / "checkpoints_128m_stage3a_sft"


def encode_dialogue(
    messages: list[dict[str, str]],
    tok: Tokenizer,
    bos_id: int,
    eos_id: int,
    max_seq_len: int = 8192,
) -> tuple[list[int], list[int]] | None:
    """Chat Template: <|bos|>User: ...\nAssistant: ...<|endoftext|>\n..."""
    full_ids = [bos_id]
    full_labels = [-100]
    i = 0
    while i + 1 < len(messages):
        if messages[i]["role"] != "user" or messages[i + 1]["role"] != "assistant":
            i += 1
            continue
        u = messages[i]["content"].strip()
        a = messages[i + 1]["content"].strip()
        prefix = f"User: {u}\nAssistant: " if i == 0 else f"\nUser: {u}\nAssistant: "
        p_ids = tok.encode(prefix).ids
        a_ids = tok.encode(a).ids + [eos_id]
        if len(full_ids) + len(p_ids) + len(a_ids) > max_seq_len + 1:
            break
        full_ids.extend(p_ids)
        full_labels.extend([-100] * len(p_ids))
        full_ids.extend(a_ids)
        full_labels.extend(a_ids)
        i += 2

    if len(full_ids) < 4:
        return None
    x = full_ids[:-1]
    y = full_labels[1:]
    if all(t == -100 for t in y):
        return None
    return x, y


def load_encoded_jsonl(path: Path, tok: Tokenizer, bos_id: int, eos_id: int) -> list[tuple[list[int], list[int]]]:
    items = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            obj = json.loads(line)
            enc = encode_dialogue(obj["messages"], tok, bos_id, eos_id, max_seq_len=8192)
            if enc is not None:
                items.append(enc)
    return items


def bucket_id(seq_len: int) -> int:
    if seq_len <= 512:
        return 512
    if seq_len <= 1024:
        return 1024
    if seq_len <= 2048:
        return 2048
    if seq_len <= 4096:
        return 4096
    return 8192


BUCKET_MBS = {512: 8, 1024: 4, 2048: 2, 4096: 1, 8192: 1}


def make_micro_batches(
    dataset: list[tuple[list[int], list[int]]],
    rng: random.Random,
) -> list[list[tuple[list[int], list[int]]]]:
    buckets: dict[int, list[tuple[list[int], list[int]]]] = {512: [], 1024: [], 2048: [], 4096: [], 8192: []}
    for ex in dataset:
        buckets[bucket_id(len(ex[0]))].append(ex)

    mbs: list[list[tuple[list[int], list[int]]]] = []
    for b_len, rows in buckets.items():
        rng.shuffle(rows)
        mbs_size = BUCKET_MBS[b_len]
        for i in range(0, len(rows), mbs_size):
            mbs.append(rows[i : i + mbs_size])
    rng.shuffle(mbs)
    return mbs


def collate_pad(batch: list[tuple[list[int], list[int]]], pad_id: int, device: torch.device):
    max_len = max(len(x) for x, _ in batch)
    # Round up to multiple of 8 for tensor cores
    max_len = ((max_len + 7) // 8) * 8
    max_len = min(max_len, 8192)
    B = len(batch)
    x_t = torch.full((B, max_len), pad_id, dtype=torch.long)
    y_t = torch.full((B, max_len), -100, dtype=torch.long)
    non_pad_tokens = 0
    sup_tokens = 0
    for i, (x, y) in enumerate(batch):
        L = min(len(x), max_len)
        x_t[i, :L] = torch.tensor(x[:L], dtype=torch.long)
        y_t[i, :L] = torch.tensor(y[:L], dtype=torch.long)
        non_pad_tokens += L
        sup_tokens += sum(1 for t in y[:L] if t != -100)
    return x_t.to(device, non_blocking=True), y_t.to(device, non_blocking=True), non_pad_tokens, sup_tokens


def build_optimizer(model: Hybrid128MLoopedLLM, weight_decay: float = 0.01) -> torch.optim.AdamW:
    # Freeze tied tok_emb/lm_head and logit_bias
    model.tok_emb.weight.requires_grad_(False)
    model.lm_head.weight.requires_grad_(False)
    model.logit_bias.requires_grad_(False)

    groups: dict[tuple[str, float, float], list[nn.Parameter]] = {}
    seen_ids: set[int] = set()

    for name, p in model.named_parameters():
        if not p.requires_grad or id(p) in seen_ids:
            continue
        seen_ids.add(id(p))

        if name.startswith("prelude."):
            lr = 5.0e-6
            gname = "prelude"
        elif name.startswith("core.") or name == "inject":
            lr = 8.0e-6
            gname = "core"
        elif name.startswith("coda."):
            lr = 2.0e-5
            gname = "coda"
        elif name.startswith("norm_f."):
            lr = 5.0e-6
            gname = "norm_f"
        else:
            lr = 5.0e-6
            gname = "other"

        is_no_decay = (
            p.ndim < 2
            or "norm" in name
            or "bias" in name
            or "ls_" in name
            or "step_film" in name
            or name == "inject"
        )
        wd = 0.0 if is_no_decay else weight_decay
        key = (gname, lr, wd)
        groups.setdefault(key, []).append(p)

    param_groups = [
        {"params": ps, "lr": lr, "base_lr": lr, "weight_decay": wd, "group_name": gname}
        for (gname, lr, wd), ps in groups.items()
    ]
    trainable = sum(p.numel() for g in param_groups for p in g["params"])
    total = sum(p.numel() for p in model.parameters())
    print(f"[OPT] trainable={trainable/1e6:.2f}M / {total/1e6:.2f}M ({100*trainable/total:.1f}%), groups={len(param_groups)}", flush=True)
    return torch.optim.AdamW(param_groups, betas=(0.9, 0.95), eps=1e-8, fused=True)


def set_lr(optimizer: torch.optim.Optimizer, step: int, total_steps: int, warmup_steps: int, min_ratio: float = 0.10) -> float:
    if step < warmup_steps:
        scale = (step + 1) / max(1, warmup_steps)
    else:
        prog = min(1.0, (step - warmup_steps) / max(1, total_steps - warmup_steps))
        scale = min_ratio + 0.5 * (1.0 - min_ratio) * (1.0 + math.cos(math.pi * prog))
    for g in optimizer.param_groups:
        g["lr"] = g["base_lr"] * scale
    return scale


@torch.no_grad()
def evaluate(
    model: Hybrid128MLoopedLLM,
    val_items: list[tuple[list[int], list[int]]],
    val_bin: np.memmap,
    pad_id: int,
    device: torch.device,
) -> tuple[float, float]:
    model.eval()
    # 1. Assistant Val NLL
    total_loss = 0.0
    total_sup = 0
    val_mbs = make_micro_batches(val_items, random.Random(42))
    for mb in val_mbs:
        x, y, _, sup = collate_pad(mb, pad_id, device)
        if sup == 0:
            continue
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits, _ = model(x, targets=None, n_loops=3)
            loss_sum = F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1), ignore_index=-100, reduction="sum")
        total_loss += float(loss_sum.item())
        total_sup += sup
    val_nll = total_loss / max(1, total_sup)

    # 2. Pretraining 4K LM retention check (8 fixed slices from val.bin)
    lm_loss = 0.0
    n_slices = 8
    stride = (len(val_bin) - 4097) // n_slices
    for i in range(n_slices):
        s = i * stride
        arr = torch.from_numpy(val_bin[s : s + 4097].astype(np.int64)).to(device)
        x = arr[:-1].unsqueeze(0)
        y = arr[1:].unsqueeze(0)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits, _ = model(x, targets=None, n_loops=3)
            l = F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1))
        lm_loss += float(l.item())
    val_lm_4k = lm_loss / n_slices

    model.train()
    return val_nll, val_lm_4k


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=float, default=1.25)
    parser.add_argument("--target-tokens", type=int, default=16384)
    parser.add_argument("--eval-steps", type=int, default=50)
    parser.add_argument("--replay-weight", type=float, default=0.05)
    parser.add_argument("--bench-only", action="store_true")
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.manual_seed(42)
    rng = random.Random(42)

    tok = Tokenizer.from_file(str(TOK_PATH))
    bos_id = tok.token_to_id("<|bos|>")
    eos_id = tok.token_to_id("<|endoftext|>")
    pad_id = eos_id

    print("[DATA] Encoding Track A train & val...", flush=True)
    train_items = load_encoded_jsonl(DATA_DIR / "track_a_train.jsonl", tok, bos_id, eos_id)
    val_items = load_encoded_jsonl(DATA_DIR / "track_a_val.jsonl", tok, bos_id, eos_id)
    train_bin = np.memmap(TRAIN_BIN, dtype=np.uint16, mode="r")
    val_bin = np.memmap(VAL_BIN, dtype=np.uint16, mode="r")

    total_train_tokens = sum(len(x) for x, _ in train_items)
    print(f"[DATA] train={len(train_items):,} ({total_train_tokens/1e6:.2f}M tokens), val={len(val_items):,}", flush=True)

    # Load Stage 2 8K checkpoint
    ckpt = torch.load(BASE_CKPT, map_location="cpu", weights_only=False)
    cfg_dict = ckpt["config"]
    cfg = Hybrid128MConfig(**cfg_dict)
    cfg.train_loop_min = 3
    cfg.train_loop_max = 3
    cfg.loop_drop = 0.0
    cfg.dropout = 0.0
    cfg.grad_checkpoint = True

    model = Hybrid128MLoopedLLM(cfg).to(device)
    model.load_state_dict(ckpt.get("model_state_dict") or ckpt["model"], strict=True)
    print(f"[MODEL] Loaded {BASE_CKPT.name}, K=3, rope_theta={cfg.rope_theta}, max_seq_len={cfg.max_seq_len}", flush=True)

    optimizer = build_optimizer(model, weight_decay=0.01)

    # Build epoch schedule of micro-batches for args.epochs
    all_mbs: list[list[tuple[list[int], list[int]]]] = []
    full_epochs = int(math.floor(args.epochs))
    frac = args.epochs - full_epochs
    for ep in range(full_epochs):
        all_mbs.extend(make_micro_batches(train_items, random.Random(42 + ep)))
    if frac > 1e-6:
        extra = make_micro_batches(train_items, random.Random(42 + full_epochs))
        all_mbs.extend(extra[: int(len(extra) * frac)])

    # Group micro-batches into optimizer update windows of ~target_tokens
    windows: list[list[list[tuple[list[int], list[int]]]]] = []
    cur_win: list[list[tuple[list[int], list[int]]]] = []
    cur_toks = 0
    for mb in all_mbs:
        mb_toks = sum(len(x) for x, _ in mb)
        cur_win.append(mb)
        cur_toks += mb_toks
        if cur_toks >= args.target_tokens:
            windows.append(cur_win)
            cur_win = []
            cur_toks = 0
    if cur_win:
        windows.append(cur_win)

    total_steps = len(windows)
    warmup_steps = max(1, int(total_steps * 0.05))
    print(f"[SCHED] total_steps={total_steps}, warmup={warmup_steps}, target_tokens={args.target_tokens}", flush=True)

    if not args.bench_only:
        init_nll, init_lm = evaluate(model, val_items, val_bin, pad_id, device)
        print(f"[INIT] val_nll={init_nll:.4f}, val_lm_4k={init_lm:.4f}", flush=True)
        best_val_nll = init_nll
    else:
        init_lm = 2.43
        best_val_nll = 999.0

    log_path = OUT_DIR / "train_stage3a_log.jsonl"
    model.train()
    t_start = time.perf_counter()
    tokens_processed = 0
    torch.cuda.reset_peak_memory_stats()

    max_run_steps = 10 if args.bench_only else total_steps
    for step in range(max_run_steps):
        t0 = time.perf_counter()
        lr_scale = set_lr(optimizer, step, total_steps, warmup_steps, min_ratio=0.10)
        optimizer.zero_grad(set_to_none=True)

        win = windows[step]
        # Pre-collate to get exact total supervised tokens across the window
        collated = [collate_pad(mb, pad_id, device) for mb in win]
        total_sup = sum(c[3] for c in collated)
        win_tokens = sum(c[2] for c in collated)

        sft_loss_val = 0.0
        if total_sup > 0:
            for x, y, _, sup in collated:
                if sup == 0:
                    continue
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    logits, _ = model(x, targets=None, n_loops=3)
                    loss_sum = F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1), ignore_index=-100, reduction="sum")
                    loss = (1.0 - args.replay_weight) * (loss_sum / total_sup)
                loss.backward()
                sft_loss_val += float((loss_sum / total_sup).item())

        # 5% Pretraining LM replay (independent normalization)
        lm_loss_val = 0.0
        if args.replay_weight > 0:
            s_idx = rng.randint(0, len(train_bin) - 1026)
            arr = torch.from_numpy(train_bin[s_idx : s_idx + 1025].astype(np.int64)).to(device)
            rx = arr[:-1].unsqueeze(0)
            ry = arr[1:].unsqueeze(0)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                r_logits, _ = model(rx, targets=None, n_loops=3)
                r_loss = F.cross_entropy(r_logits.view(-1, r_logits.size(-1)), ry.view(-1))
                (args.replay_weight * r_loss).backward()
            lm_loss_val = float(r_loss.item())
            win_tokens += 1024

        grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
        optimizer.step()

        dt = time.perf_counter() - t0
        tokens_processed += win_tokens
        tps = win_tokens / max(dt, 1e-6)
        peak_gb = torch.cuda.max_memory_allocated() / (1024**3)

        if args.bench_only or (step + 1) % 10 == 0 or step == 0:
            print(
                f"step {step+1:4d}/{total_steps} | sft_loss={sft_loss_val:.4f} | lm_replay={lm_loss_val:.4f} "
                f"| gnorm={grad_norm:.3f} | lr_scale={lr_scale:.3f} | tok/s={tps:,.0f} | peak={peak_gb:.2f}GiB",
                flush=True,
            )

        if args.bench_only:
            continue

        rec = {
            "step": step + 1,
            "sft_loss": round(sft_loss_val, 5),
            "lm_replay": round(lm_loss_val, 5),
            "grad_norm": round(grad_norm, 4),
            "lr_scale": round(lr_scale, 4),
            "tps": round(tps, 1),
        }

        if (step + 1) % args.eval_steps == 0 or (step + 1) == total_steps:
            val_nll, val_lm_4k = evaluate(model, val_items, val_bin, pad_id, device)
            rec["val_nll"] = round(val_nll, 5)
            rec["val_lm_4k"] = round(val_lm_4k, 5)
            elapsed = (time.perf_counter() - t_start) / 60.0
            print(
                f"[EVAL] step {step+1:4d}/{total_steps} | val_nll={val_nll:.4f} | val_lm_4k={val_lm_4k:.4f} "
                f"(base={init_lm:.4f}) | elapsed={elapsed:.1f}m",
                flush=True,
            )

            ckpt_payload = {
                "step": step + 1,
                "config": asdict(cfg),
                "model_state_dict": model.state_dict(),
                "val_nll": val_nll,
                "val_lm_4k": val_lm_4k,
            }
            torch.save(ckpt_payload, OUT_DIR / f"step_{step+1:04d}.pt")
            if val_nll < best_val_nll and val_lm_4k <= init_lm + 0.06:
                best_val_nll = val_nll
                torch.save(ckpt_payload, OUT_DIR / "best.pt")
                print(f"[BEST] Updated best.pt at step {step+1} (val_nll={val_nll:.4f})", flush=True)

        with open(log_path, "a", encoding="utf-8") as lf:
            lf.write(json.dumps(rec) + "\n")

    total_min = (time.perf_counter() - t_start) / 60.0
    avg_tps = tokens_processed / max(time.perf_counter() - t_start, 1e-6)
    print(f"[DONE] {'BENCH' if args.bench_only else 'TRAIN'} finished in {total_min:.2f}m | avg={avg_tps:,.0f} tok/s | peak={torch.cuda.max_memory_allocated()/(1024**3):.2f} GiB", flush=True)


if __name__ == "__main__":
    main()
