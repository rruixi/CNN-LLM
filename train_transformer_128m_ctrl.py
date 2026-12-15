"""Controlled Baseline: Standard 128.4M 4K Bilingual Transformer (23-layer GQA+RoPE+QK-Norm+SwiGLU).

Strictly matched to Hybrid-128M Stage 1 (train_hybrid_128m.py):
  - Same 32K bilingual tokenizer, same train.bin & 5-domain val_*.bin
  - Same d_model=640, ffn_hidden=1920, GQA 10:2, head_dim=64, QK-Norm, RoPE theta=50000, Weight Tying
  - Same effective batch = 65,536 tokens/step (B=2, GA=8, T=4096)
  - Same AdamW (wd=0.1 decay / 0.0 no-decay, betas=(0.9, 0.95)) & Cosine LR schedule (max_steps=43400, warmup=1000, lr=3e-4 -> 3e-5)
  - Stops at step 4,000 (~262.1M tokens) for iso-token & iso-wallclock comparison
  - Saves checkpoint every 400 steps (step_0400.pt .. step_4000.pt) + evaluates at every 400 steps & 1000/2000/3000/4000
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import time

import numpy as np
from tokenizers import Tokenizer
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from model_hybrid_128m import RMSNorm, VocBlock
from train_hybrid_128m import get_batch, get_lr


@dataclass
class Transformer128MConfig:
    vocab_size: int = 32768
    d_model: int = 640
    ffn_hidden: int = 1920
    n_layers: int = 23
    n_heads: int = 10
    n_kv_heads: int = 2
    head_dim: int = 64
    rope_theta: float = 50000.0
    max_seq_len: int = 4096
    dropout: float = 0.0
    norm_eps: float = 1e-6
    grad_checkpoint: bool = True


class StandardTransformer128M(nn.Module):
    def __init__(self, cfg: Transformer128MConfig):
        super().__init__()
        self.cfg = cfg
        ls_init = 1.0 / math.sqrt(2.0 * cfg.n_layers)
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.layers = nn.ModuleList([
            VocBlock(
                d_model=cfg.d_model,
                n_heads=cfg.n_heads,
                n_kv_heads=cfg.n_kv_heads,
                head_dim=cfg.head_dim,
                rope_theta=cfg.rope_theta,
                max_seq_len=cfg.max_seq_len,
                n_steps=1,
                ls_init=ls_init,
                norm_eps=cfg.norm_eps,
                ffn_hidden=cfg.ffn_hidden,
                dropout=cfg.dropout,
            )
            for _ in range(cfg.n_layers)
        ])
        self.norm_f = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.logit_bias = nn.Parameter(torch.zeros(cfg.vocab_size))
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight
        self._init_weights()

    def _init_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, (nn.Linear, nn.Embedding)):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward(self, input_ids: torch.Tensor, targets: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor | None]:
        h = self.tok_emb(input_ids)
        use_ckpt = self.cfg.grad_checkpoint and self.training and torch.is_grad_enabled()
        for blk in self.layers:
            if use_ckpt:
                h = checkpoint(blk, h, 0, use_reentrant=False)
            else:
                h = blk(h, 0)
        logits = self.lm_head(self.norm_f(h)) + self.logit_bias.to(h.dtype)
        loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1)) if targets is not None else None
        return logits, loss


@torch.no_grad()
def eval_split(model: StandardTransformer128M, data: np.memmap, batch_size: int, seq_len: int, eval_iters: int, device: torch.device) -> float:
    was_training = model.training
    model.eval()
    try:
        losses = []
        for _ in range(eval_iters):
            x, y = get_batch(data, batch_size, seq_len, device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                _, loss = model(x, y)
            losses.append(float(loss.item()))
        return sum(losses) / len(losses)
    finally:
        model.train(was_training)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stop-step", type=int, default=4000)
    parser.add_argument("--save-every", type=int, default=400)
    parser.add_argument("--max-steps", type=int, default=43400)
    parser.add_argument("--warmup-steps", type=int, default=1000)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--min-lr", type=float, default=3e-5)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--seq-len", type=int, default=4096)
    parser.add_argument("--data-dir", type=Path, default=Path("E:/cnn-llm/data_128m/processed"))
    parser.add_argument("--ckpt-dir", type=Path, default=Path("E:/cnn-llm/checkpoints_128m_transformer_ctrl"))
    args = parser.parse_args()

    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.manual_seed(42)

    tok = Tokenizer.from_file("E:/cnn-llm/tokenizer_bilingual_32k.json")
    cfg = Transformer128MConfig(vocab_size=tok.get_vocab_size(), max_seq_len=args.seq_len, grad_checkpoint=True)
    model = StandardTransformer128M(cfg).to(device)
    print(f"[MODEL] StandardTransformer128M: {model.num_parameters():,} params ({model.num_parameters()/1e6:.2f}M), layers={cfg.n_layers}", flush=True)

    decay_params, nodecay_params = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim < 2 or any(k in name for k in ("norm", "bias", "ls_", "tok_emb")):
            nodecay_params.append(p)
        else:
            decay_params.append(p)
    optimizer = torch.optim.AdamW(
        [{"params": decay_params, "weight_decay": 0.1}, {"params": nodecay_params, "weight_decay": 0.0}],
        lr=args.lr, betas=(0.9, 0.95), fused=True,
    )

    train_data = np.memmap(args.data_dir / "train.bin", dtype=np.uint16, mode="r")
    val_data = np.memmap(args.data_dir / "val.bin", dtype=np.uint16, mode="r")
    domain_vals = {}
    for dom in ("zh_general", "zh_logic", "code", "translation", "en_general"):
        p = args.data_dir / f"val_{dom}.bin"
        if p.exists():
            domain_vals[dom] = np.memmap(p, dtype=np.uint16, mode="r")

    args.ckpt_dir.mkdir(parents=True, exist_ok=True)
    log_path = args.ckpt_dir / "train_log.jsonl"
    tokens_per_step = args.batch_size * args.grad_accum * args.seq_len
    best_val = float("inf")
    t_start = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()

    model.train()
    for step in range(1, args.stop_step + 1):
        t0 = time.perf_counter()
        lr = get_lr(step - 1, args.warmup_steps, args.max_steps, args.lr, args.min_lr)
        for g in optimizer.param_groups:
            g["lr"] = lr

        optimizer.zero_grad(set_to_none=True)
        loss_acc = 0.0
        for _ in range(args.grad_accum):
            x, y = get_batch(train_data, args.batch_size, args.seq_len, device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                _, loss = model(x, y)
                (loss / args.grad_accum).backward()
            loss_acc += float(loss.item()) / args.grad_accum

        gnorm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
        optimizer.step()

        dt = time.perf_counter() - t0
        tps = tokens_per_step / max(dt, 1e-6)
        elapsed_min = (time.perf_counter() - t_start) / 60.0

        if step == 1 or step % 50 == 0:
            peak_gb = torch.cuda.max_memory_allocated() / (1024**3)
            print(
                f"step {step:4d}/{args.stop_step} | loss={loss_acc:.4f} | gn={gnorm:.3f} | lr={lr:.6f} "
                f"| tok/s={tps:,.0f} | peak={peak_gb:.2f}GiB | elapsed={elapsed_min:.1f}m",
                flush=True,
            )
            with open(log_path, "a", encoding="utf-8") as lf:
                lf.write(json.dumps({
                    "type": "train", "step": step, "tokens": step * tokens_per_step,
                    "loss": loss_acc, "grad_norm": gnorm, "lr": lr, "tok_s": tps, "elapsed_min": round(elapsed_min, 2),
                }) + "\n")

        is_save = (step % args.save_every == 0) or (step == args.stop_step)
        is_milestone = step in (1000, 2000, 3000, 4000)
        if is_save or is_milestone:
            val_loss = eval_split(model, val_data, args.batch_size, args.seq_len, 16, device)
            dom_losses = {d: eval_split(model, arr, args.batch_size, args.seq_len, 8, device) for d, arr in domain_vals.items()}
            if val_loss < best_val:
                best_val = val_loss
                torch.save({"step": step, "config": asdict(cfg), "model": model.state_dict(), "val_loss": val_loss}, args.ckpt_dir / "best.pt")
            if is_save:
                torch.save({"step": step, "config": asdict(cfg), "model": model.state_dict(), "val_loss": val_loss}, args.ckpt_dir / f"step_{step:04d}.pt")
            print(
                f"[EVAL] step {step:4d} | val_loss={val_loss:.4f} (best={best_val:.4f}) | "
                + " ".join(f"{k}={v:.3f}" for k, v in dom_losses.items())
                + f" | elapsed={elapsed_min:.1f}m",
                flush=True,
            )
            with open(log_path, "a", encoding="utf-8") as lf:
                lf.write(json.dumps({
                    "type": "eval", "step": step, "tokens": step * tokens_per_step,
                    "val_loss": val_loss, "best_val": best_val, "domain_val_loss": dom_losses,
                    "elapsed_min": round(elapsed_min, 2),
                }) + "\n")

    print(f"[DONE] StandardTransformer128M finished {args.stop_step} steps in {(time.perf_counter()-t_start)/60:.2f}m", flush=True)


if __name__ == "__main__":
    main()
