"""Stage 3B: Coda-Only Pluggable Character Cartridge Training (MyGO / AnSk).

Design invariants (per Stage3-128M-Dual-Track-Post-Training.md Section 7 & 10):
  - Init from immutable Assistant Final A (checkpoints_128m_stage3a_sft/best.pt)
  - Freeze Embedding, LM Head, logit_bias, Prelude, Core, inject, AND norm_f
  - Train ONLY coda.* (19.49M / 15.1%, 3 ins + 1 global voc)
  - Intra-Coda differential LR:
      coda_ins=1e-5, voc_qk=3e-6, voc_qk_norm=1e-6, voc_vo=8e-6, voc_ffn=1e-5, coda_norm=3e-6
  - 60:40 independent-normalized loss: 0.60 * L_style + 0.40 * L_retain (6 style + 4 retain per step)
  - Export standalone ~37.17 MiB BF16 cartridge + SHA256 metadata for hot-swapping & alpha-interpolation
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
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
from train_stage3a_sft import collate_pad, load_encoded_jsonl, set_lr

ROOT = Path("E:/cnn-llm")
BASE_A_CKPT = ROOT / "checkpoints_128m_stage3a_sft/best.pt"
TOK_PATH = ROOT / "tokenizer_bilingual_32k.json"
DATA_DIR = ROOT / "data_stage3"
OUT_DIR = ROOT / "checkpoints_128m_stage3b_mygo_coda"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_coda_optimizer(model: Hybrid128MLoopedLLM, weight_decay: float = 0.01) -> torch.optim.AdamW:
    for name, p in model.named_parameters():
        p.requires_grad_(name.startswith("coda."))

    groups: dict[tuple[str, float, float], list[nn.Parameter]] = {}
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if name.startswith("coda.3."):
            if "q_proj" in name or "k_proj" in name:
                lr, gname = 5.0e-6, "coda_voc_qk"
            elif "q_norm" in name or "k_norm" in name:
                lr, gname = 2.0e-6, "coda_voc_qknorm"
            elif "v_proj" in name or "o_proj" in name:
                lr, gname = 1.5e-5, "coda_voc_vo"
            elif "ffn." in name:
                lr, gname = 2.0e-5, "coda_voc_ffn"
            else:
                lr, gname = 5.0e-6, "coda_voc_norm"
        else:
            if "norm" in name or "ls_" in name:
                lr, gname = 5.0e-6, "coda_ins_norm"
            else:
                lr, gname = 2.5e-5, "coda_ins"

        is_no_decay = p.ndim < 2 or "norm" in name or "bias" in name or "ls_" in name
        wd = 0.0 if is_no_decay else weight_decay
        groups.setdefault((gname, lr, wd), []).append(p)

    param_groups = [
        {"params": ps, "lr": lr, "base_lr": lr, "weight_decay": wd, "group_name": gname}
        for (gname, lr, wd), ps in groups.items()
    ]
    trainable = sum(p.numel() for g in param_groups for p in g["params"])
    total = sum(p.numel() for p in model.parameters())
    print(f"[CODA-OPT] trainable={trainable/1e6:.2f}M / {total/1e6:.2f}M ({100*trainable/total:.2f}%), groups={len(param_groups)}", flush=True)
    return torch.optim.AdamW(param_groups, betas=(0.9, 0.95), eps=1e-8, fused=True)


@torch.no_grad()
def eval_nll(model: Hybrid128MLoopedLLM, items: list[tuple[list[int], list[int]]], pad_id: int, device: torch.device) -> float:
    model.eval()
    tot_loss = 0.0
    tot_sup = 0
    for i in range(0, len(items), 4):
        x, y, _, sup = collate_pad(items[i : i + 4], pad_id, device)
        if sup == 0:
            continue
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits, _ = model(x, targets=None, n_loops=3)
            loss_sum = F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1), ignore_index=-100, reduction="sum")
        tot_loss += float(loss_sum.item())
        tot_sup += sup
    model.train()
    return tot_loss / max(1, tot_sup)


def export_cartridge(model: Hybrid128MLoopedLLM, base_ckpt: Path, out_path: Path, step: int, keep_fp32: bool = False) -> None:
    coda_sd = {
        k: (v.detach().cpu() if keep_fp32 else v.detach().to(torch.bfloat16).cpu())
        for k, v in model.state_dict().items()
        if k.startswith("coda.")
    }
    meta = {
        "format_version": 1,
        "base_model_path": str(base_ckpt),
        "base_model_hash": sha256_file(base_ckpt),
        "tokenizer_hash": sha256_file(TOK_PATH),
        "architecture": "hybrid_looped_conv_attn",
        "loop_k": 3,
        "d_model": model.cfg.d_model,
        "vocab_size": model.cfg.vocab_size,
        "coda_layers": len(model.coda),
        "dtype": "bfloat16",
        "trainable_scope": "coda",
        "weight_mode": "full",
        "step": step,
    }
    torch.save({"meta": meta, "coda_state_dict": coda_sd}, out_path)
    mb = out_path.stat().st_size / (1024 * 1024)
    print(f"[CARTRIDGE] Exported {out_path.name} ({mb:.2f} MiB, {len(coda_sd)} tensors)", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-ckpt", type=Path, default=BASE_A_CKPT)
    parser.add_argument("--steps", type=int, default=90)
    parser.add_argument("--eval-steps", type=int, default=15)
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

    style_tr = load_encoded_jsonl(DATA_DIR / "track_b_style_train.jsonl", tok, bos_id, eos_id)
    style_va = load_encoded_jsonl(DATA_DIR / "track_b_style_val.jsonl", tok, bos_id, eos_id)
    retain_tr = load_encoded_jsonl(DATA_DIR / "track_b_retain_train.jsonl", tok, bos_id, eos_id)
    print(f"[DATA] style_tr={len(style_tr)}, style_va={len(style_va)}, retain_tr={len(retain_tr)}", flush=True)

    ckpt = torch.load(args.base_ckpt, map_location="cpu", weights_only=False)
    cfg = Hybrid128MConfig(**ckpt["config"])
    cfg.train_loop_min = 3
    cfg.train_loop_max = 3
    cfg.loop_drop = 0.0
    cfg.dropout = 0.0
    cfg.grad_checkpoint = True

    model = Hybrid128MLoopedLLM(cfg).to(device)
    model.load_state_dict(ckpt.get("model_state_dict") or ckpt["model"], strict=True)

    # Save immutable copy of Assistant A default Coda (original precision for bit-exact A->B->A recovery)
    export_cartridge(model, args.base_ckpt, OUT_DIR / "cartridge_assistant_default.pt", step=0, keep_fp32=True)

    optimizer = build_coda_optimizer(model, weight_decay=0.01)
    warmup_steps = max(1, int(args.steps * 0.08))

    init_style_val = eval_nll(model, style_va, pad_id, device)
    print(f"[INIT] style_val_nll={init_style_val:.4f}", flush=True)
    best_val = init_style_val

    t0 = time.perf_counter()
    for step in range(args.steps):
        lr_scale = set_lr(optimizer, step, args.steps, warmup_steps, min_ratio=0.10)
        optimizer.zero_grad(set_to_none=True)

        # Sample 6 style + 4 retain
        s_batch = rng.sample(style_tr, 6)
        r_batch = rng.sample(retain_tr, 4)

        # Independent normalization: 0.60 * L_style + 0.40 * L_retain
        sx, sy, _, s_sup = collate_pad(s_batch, pad_id, device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            s_logits, _ = model(sx, targets=None, n_loops=3)
            s_loss = F.cross_entropy(s_logits.view(-1, s_logits.size(-1)), sy.view(-1), ignore_index=-100)
            (0.60 * s_loss).backward()

        rx, ry, _, r_sup = collate_pad(r_batch, pad_id, device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            r_logits, _ = model(rx, targets=None, n_loops=3)
            r_loss = F.cross_entropy(r_logits.view(-1, r_logits.size(-1)), ry.view(-1), ignore_index=-100)
            (0.40 * r_loss).backward()

        gnorm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 0.8).item())
        optimizer.step()

        if (step + 1) % 10 == 0 or step == 0:
            print(
                f"step {step+1:3d}/{args.steps} | style_loss={s_loss.item():.4f} | retain_loss={r_loss.item():.4f} "
                f"| gnorm={gnorm:.3f} | lr_scale={lr_scale:.3f}",
                flush=True,
            )

        if (step + 1) % args.eval_steps == 0 or (step + 1) == args.steps:
            val_nll = eval_nll(model, style_va, pad_id, device)
            print(f"[EVAL] step {step+1:3d}/{args.steps} | style_val_nll={val_nll:.4f}", flush=True)
            export_cartridge(model, args.base_ckpt, OUT_DIR / f"cartridge_mygo_step_{step+1:03d}.pt", step=step + 1)
            if val_nll < best_val:
                best_val = val_nll
                export_cartridge(model, args.base_ckpt, OUT_DIR / "cartridge_mygo_best.pt", step=step + 1)
                print(f"[BEST] Updated cartridge_mygo_best.pt at step {step+1} (style_val_nll={val_nll:.4f})", flush=True)

    print(f"[DONE] Stage 3B Cartridge finished in {(time.perf_counter()-t0)/60:.2f}m", flush=True)


if __name__ == "__main__":
    main()
