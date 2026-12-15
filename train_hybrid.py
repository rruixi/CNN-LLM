"""Train the 57M 4K-context Hybrid Looped Conv-Attn LLM on RTX 5070 Ti (BF16)."""

import argparse
from dataclasses import asdict
import json
import math
from pathlib import Path
import time
import numpy as np
from tokenizers import Tokenizer
import torch

from model_hybrid import HybridLLMConfig, HybridLoopedLLM


def get_batch(
    data: np.memmap, batch_size: int, seq_len: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    max_start = len(data) - seq_len - 1
    ix = torch.randint(0, max_start, (batch_size,))
    x = torch.stack([torch.from_numpy(data[i : i + seq_len].astype(np.int64)) for i in ix])
    y = torch.stack([torch.from_numpy(data[i + 1 : i + 1 + seq_len].astype(np.int64)) for i in ix])
    if device.type == "cuda":
        x = x.pin_memory().to(device, non_blocking=True)
        y = y.pin_memory().to(device, non_blocking=True)
    else:
        x, y = x.to(device), y.to(device)
    return x, y


@torch.no_grad()
def eval_split(
    model: HybridLoopedLLM,
    data: np.memmap,
    batch_size: int,
    seq_len: int,
    eval_iters: int,
    device: torch.device,
    use_bf16: bool,
    n_loops: int = 3,
) -> float:
    was_training = model.training
    model.eval()
    try:
        losses = []
        for _ in range(eval_iters):
            x, y = get_batch(data, batch_size, seq_len, device)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                _, loss = model(x, y, n_loops=n_loops)
            losses.append(loss.item())
        return sum(losses) / len(losses)
    finally:
        model.train(was_training)


@torch.no_grad()
def eval_loop_sweep(
    model: HybridLoopedLLM,
    val_data: np.memmap,
    batch_size: int,
    seq_len: int,
    eval_iters: int,
    device: torch.device,
    use_bf16: bool,
    ks: tuple[int, ...] = (1, 2, 3, 4),
) -> dict[int, float]:
    was_training = model.training
    model.eval()
    try:
        batches = [get_batch(val_data, batch_size, seq_len, device) for _ in range(eval_iters)]
        out: dict[int, float] = {}
        for k in ks:
            losses = []
            for x, y in batches:
                with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                    _, loss = model(x, y, n_loops=k)
                losses.append(loss.item())
            out[k] = sum(losses) / len(losses)
        return out
    finally:
        model.train(was_training)


def get_lr(step: int, warmup_steps: int, max_steps: int, max_lr: float, min_lr: float) -> float:
    if step < warmup_steps:
        return max_lr * (step + 1) / max(1, warmup_steps)
    if step >= max_steps:
        return min_lr
    progress = (step - warmup_steps) / max(1, max_steps - warmup_steps)
    coeff = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr + coeff * (max_lr - min_lr)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("E:/cnn-llm/data_750m/processed"))
    parser.add_argument("--tokenizer-path", type=Path, default=Path("E:/cnn-llm/tokenizer_750m_16k.json"))
    parser.add_argument("--ckpt-dir", type=Path, default=Path("E:/cnn-llm/checkpoints_57m_hybrid_4k"))
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument("--max-steps", type=int, default=20000)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--seq-len", type=int, default=4096)
    parser.add_argument("--lr", type=float, default=4e-4)
    parser.add_argument("--min-lr", type=float, default=4e-5)
    parser.add_argument("--warmup-steps", type=int, default=600)
    parser.add_argument("--eval-interval", type=int, default=1000)
    parser.add_argument("--eval-iters", type=int, default=20)
    parser.add_argument("--log-interval", type=int, default=20)
    parser.add_argument("--grad-checkpoint", action="store_true")
    parser.add_argument("--sample-prompt", type=str, default="人工智能的发展历程中，")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    train_data = np.memmap(args.data_dir / "train.bin", dtype=np.uint16, mode="r")
    val_data = np.memmap(args.data_dir / "val.bin", dtype=np.uint16, mode="r")
    domain_vals: dict[str, np.memmap] = {}
    for dom in ("knowledge", "story", "dialogue", "code_math"):
        p = args.data_dir / f"val_{dom}.bin"
        if p.exists():
            domain_vals[dom] = np.memmap(p, dtype=np.uint16, mode="r")

    tokenizer = Tokenizer.from_file(str(args.tokenizer_path))

    cfg = HybridLLMConfig(
        vocab_size=tokenizer.get_vocab_size(),
        d_model=640,
        ffn_hidden=1792,
        kernel_size=7,
        prelude_dilations=(1, 2),
        core_dilations=(1, 2, 4, 8, 16),
        coda_dilations=(1, 1),
        n_heads=10,
        n_kv_heads=2,
        head_dim=64,
        rope_theta=50000.0,
        max_loops=4,
        train_loop_min=2,
        train_loop_max=3,
        loop_drop=0.05,
        max_seq_len=args.seq_len,
        grad_checkpoint=args.grad_checkpoint,
    )

    meta_path = args.data_dir / "meta.json"
    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        assert meta.get("vocab_size") == cfg.vocab_size, (
            f"Vocab mismatch! meta.json={meta.get('vocab_size')} vs tokenizer={cfg.vocab_size}"
        )

    model = HybridLoopedLLM(cfg).to(device)
    decay_params, nodecay_params = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim < 2 or any(k in name for k in ("norm", "bias", "ls_", "inject", "step_film", "tok_emb")):
            nodecay_params.append(p)
        else:
            decay_params.append(p)
    optimizer = torch.optim.AdamW(
        [
            {"params": decay_params, "weight_decay": 0.1},
            {"params": nodecay_params, "weight_decay": 0.0},
        ],
        lr=args.lr,
        betas=(0.9, 0.95),
    )

    start_step = 0
    best_val = float("inf")
    if args.resume is not None and args.resume.exists():
        ckpt_in = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(ckpt_in["model"])
        if "optimizer" in ckpt_in:
            optimizer.load_state_dict(ckpt_in["optimizer"])
        start_step = int(ckpt_in.get("step", 0))
        best_val = float(ckpt_in.get("best_val", ckpt_in.get("val_loss", float("inf"))))
        print(f"[RESUME] Loaded from {args.resume} (step={start_step}, best_val={best_val:.4f})", flush=True)

    args.ckpt_dir.mkdir(parents=True, exist_ok=True)
    log_path = args.ckpt_dir / "train_log.jsonl"

    tokens_per_step = args.batch_size * args.grad_accum * args.seq_len
    total_tokens = args.max_steps * tokens_per_step
    print(
        f"[MODEL] Hybrid Looped Conv-Attn LLM parameters: {model.num_parameters():,} "
        f"({model.num_parameters() / 1e6:.2f}M)",
        flush=True,
    )
    print(
        f"[ENV]   device={device}, bf16={use_bf16}, grad_ckpt={args.grad_checkpoint}, "
        f"B={args.batch_size}, GA={args.grad_accum}, T={args.seq_len}, tok/step={tokens_per_step:,}",
        flush=True,
    )
    print(
        f"[DATA]  train_tokens={len(train_data):,}, val_tokens={len(val_data):,}, "
        f"target={total_tokens / 1e9:.2f}B tokens ({total_tokens / len(train_data):.2f} epochs)",
        flush=True,
    )

    t0 = time.perf_counter()
    train_start = time.perf_counter()

    for step in range(start_step + 1, args.max_steps + 1):
        lr = get_lr(step - 1, args.warmup_steps, args.max_steps, args.lr, args.min_lr)
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        optimizer.zero_grad(set_to_none=True)
        accum_loss = torch.zeros((), device=device)
        for _ in range(args.grad_accum):
            x, y = get_batch(train_data, args.batch_size, args.seq_len, device)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                _, loss = model(x, y)
                loss = loss / args.grad_accum
            loss.backward()
            accum_loss += loss.detach()

        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5).item()
        optimizer.step()

        if step % args.log_interval == 0 or step == 1:
            dt = time.perf_counter() - t0
            steps_done = args.log_interval if step > 1 else 1
            tok_s = (tokens_per_step * steps_done) / max(dt, 1e-6)
            elapsed_h = (time.perf_counter() - train_start) / 3600.0
            eta_h = ((args.max_steps - step) * tokens_per_step / max(tok_s, 1.0)) / 3600.0
            loss_val = accum_loss.item()
            print(
                f"step {step:5d}/{args.max_steps} | loss {loss_val:.4f} | gn {grad_norm:.2f} | "
                f"lr {lr:.2e} | {tok_s:,.0f} tok/s | elapsed {elapsed_h:.2f}h | eta {eta_h:.2f}h",
                flush=True,
            )
            with log_path.open("a", encoding="utf-8") as f:
                f.write(
                    json.dumps(
                        {
                            "type": "train",
                            "step": step,
                            "tokens": step * tokens_per_step,
                            "loss": loss_val,
                            "grad_norm": grad_norm,
                            "lr": lr,
                            "tok_s": tok_s,
                        }
                    )
                    + "\n"
                )
            t0 = time.perf_counter()

        if step % args.eval_interval == 0 or step == args.max_steps:
            train_loss_eval = eval_split(
                model, train_data, args.batch_size, args.seq_len, args.eval_iters, device, use_bf16, n_loops=3
            )
            val_loss_eval = eval_split(
                model, val_data, args.batch_size, args.seq_len, args.eval_iters, device, use_bf16, n_loops=3
            )
            sweep = eval_loop_sweep(
                model, val_data, args.batch_size, args.seq_len, min(10, args.eval_iters), device, use_bf16
            )
            dom_losses = {}
            for dom, ddata in domain_vals.items():
                dom_losses[dom] = eval_split(
                    model, ddata, args.batch_size, args.seq_len, min(10, args.eval_iters), device, use_bf16, n_loops=3
                )

            sweep_str = " | ".join(f"K={k}:{v:.4f}" for k, v in sweep.items())
            dom_str = " | ".join(f"{k}:{v:.4f}" for k, v in dom_losses.items())
            peak_gb = torch.cuda.max_memory_allocated() / (1024 ** 3) if device.type == "cuda" else 0.0
            print(
                f"[EVAL]  step {step:5d} | train {train_loss_eval:.4f} | val(K=3) {val_loss_eval:.4f} | peak {peak_gb:.2f}GB",
                flush=True,
            )
            print(f"[SWEEP] step {step:5d} | {sweep_str}", flush=True)
            if dom_losses:
                print(f"[DOM]   step {step:5d} | {dom_str}", flush=True)

            is_best = val_loss_eval < best_val
            if is_best:
                best_val = val_loss_eval

            ckpt = {
                "step": step,
                "config": asdict(cfg),
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "val_loss": val_loss_eval,
                "best_val": best_val,
                "sweep": sweep,
                "domain_val_loss": dom_losses,
            }
            torch.save(ckpt, args.ckpt_dir / "latest.pt")
            torch.save(ckpt, args.ckpt_dir / f"step_{step:05d}.pt")
            if is_best:
                torch.save(ckpt, args.ckpt_dir / "best.pt")

            with log_path.open("a", encoding="utf-8") as f:
                f.write(
                    json.dumps(
                        {
                            "type": "eval",
                            "step": step,
                            "tokens": step * tokens_per_step,
                            "train_loss": train_loss_eval,
                            "val_loss": val_loss_eval,
                            "best_val": best_val,
                            "sweep": {str(k): v for k, v in sweep.items()},
                            "domain_val_loss": dom_losses,
                        }
                    )
                    + "\n"
                )

            prompt_ids = tokenizer.encode(args.sample_prompt).ids
            if prompt_ids:
                idx = torch.tensor([prompt_ids], dtype=torch.long, device=device)
                out = model.generate(
                    idx,
                    max_new_tokens=80,
                    temperature=0.75,
                    top_k=40,
                    repetition_penalty=1.15,
                    n_loops=3,
                    eos_token_id=tokenizer.token_to_id("<|endoftext|>"),
                )
                sample = tokenizer.decode(out[0].tolist())
                print(f"[SAMPLE] {sample}\n", flush=True)

            t0 = time.perf_counter()


if __name__ == "__main__":
    main()
