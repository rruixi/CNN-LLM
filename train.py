"""Train the Looped Pure-CNN v3 LLM on RTX 5070 Ti (BF16) with test-time loop sweep."""

import argparse
from dataclasses import asdict
import math
from pathlib import Path
import time
import numpy as np
from tokenizers import Tokenizer
import torch

from model import CausalConvLLM, ConvLLMConfig


def get_batch(data: np.memmap, batch_size: int, seq_len: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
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
def estimate_loss(
    model: CausalConvLLM,
    train_data: np.memmap,
    val_data: np.memmap,
    batch_size: int,
    seq_len: int,
    eval_iters: int,
    device: torch.device,
    use_bf16: bool,
    n_loops: int = 3,
) -> dict[str, float]:
    model.eval()
    out: dict[str, float] = {}
    for split, data in (("train", train_data), ("val", val_data)):
        losses = []
        for _ in range(eval_iters):
            x, y = get_batch(data, batch_size, seq_len, device)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                _, loss = model(x, y, n_loops=n_loops)
            losses.append(loss.item())
        out[split] = sum(losses) / len(losses)
    model.train()
    return out


@torch.no_grad()
def eval_loop_sweep(
    model: CausalConvLLM,
    val_data: np.memmap,
    batch_size: int,
    seq_len: int,
    eval_iters: int,
    device: torch.device,
    use_bf16: bool,
    ks: tuple[int, ...] = (1, 2, 3, 4, 5),
) -> dict[int, float]:
    model.eval()
    batches = [get_batch(val_data, batch_size, seq_len, device) for _ in range(eval_iters)]
    out: dict[int, float] = {}
    for k in ks:
        losses = []
        for x, y in batches:
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                _, loss = model(x, y, n_loops=k)
            losses.append(loss.item())
        out[k] = sum(losses) / len(losses)
    model.train()
    return out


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
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--tokenizer-path", type=Path, default=Path("tokenizer.json"))
    parser.add_argument("--ckpt-dir", type=Path, default=Path("checkpoints_v3"))
    parser.add_argument("--preset", type=str, choices=("11m", "16m", "64m", "64m_deep"), default="16m")
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument("--init-from", type=Path, default=None)
    parser.add_argument("--coda-only", action="store_true", help="Freeze Prelude+Core+tok_emb, train only Coda+norm_f+logit_bias")
    parser.add_argument("--max-steps", type=int, default=3000)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--seq-len", type=int, default=512)
    parser.add_argument("--lr", type=float, default=6e-4)
    parser.add_argument("--min-lr", type=float, default=6e-5)
    parser.add_argument("--warmup-steps", type=int, default=150)
    parser.add_argument("--eval-interval", type=int, default=200)
    parser.add_argument("--eval-iters", type=int, default=20)
    parser.add_argument("--sample-prompt", type=str, default="丰川祥子")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    train_data = np.memmap(args.data_dir / "train.bin", dtype=np.uint16, mode="r")
    val_data = np.memmap(args.data_dir / "val.bin", dtype=np.uint16, mode="r")
    tokenizer = Tokenizer.from_file(str(args.tokenizer_path))

    if args.preset == "64m_deep":
        cfg = ConvLLMConfig(
            vocab_size=tokenizer.get_vocab_size(),
            d_model=640,
            ffn_hidden=1792,
            prelude_dilations=(1, 2),
            core_dilations=(1, 2, 4, 8, 16, 32),
            coda_dilations=(1, 1),
            max_seq_len=args.seq_len,
        )
    elif args.preset == "64m":
        cfg = ConvLLMConfig(
            vocab_size=tokenizer.get_vocab_size(),
            d_model=768,
            ffn_hidden=2048,
            max_seq_len=args.seq_len,
        )
    elif args.preset == "16m":
        cfg = ConvLLMConfig(
            vocab_size=tokenizer.get_vocab_size(),
            d_model=384,
            ffn_hidden=1024,
            max_seq_len=args.seq_len,
        )
    else:
        cfg = ConvLLMConfig(vocab_size=tokenizer.get_vocab_size(), max_seq_len=args.seq_len)

    meta_path = args.data_dir / "meta.json"
    if meta_path.exists():
        import json
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        assert meta.get("vocab_size") == cfg.vocab_size, (
            f"Vocab mismatch! meta.json={meta.get('vocab_size')} vs tokenizer={cfg.vocab_size}"
        )

    model = CausalConvLLM(cfg).to(device)
    start_step = 0
    if args.resume is not None and args.resume.exists():
        ckpt_in = torch.load(args.resume, map_location=device, weights_only=True)
        model.load_state_dict(ckpt_in["model"])
        start_step = int(ckpt_in.get("step", 0))
        print(f"[RESUME] Loaded weights from {args.resume} (step={start_step})")
    elif args.init_from is not None and args.init_from.exists():
        ckpt_in = torch.load(args.init_from, map_location=device, weights_only=True)
        model.load_state_dict(ckpt_in["model"])
        print(f"[INIT] Loaded pretrained weights from {args.init_from} (starting SFT from step 1)")
    print(f"[MODEL] Looped Pure-CNN ({args.preset}) parameters: {model.num_parameters():,} ({model.num_parameters() / 1e6:.2f}M)")
    print(f"[ENV]   device={device}, bf16={use_bf16}, train_tokens={len(train_data):,}, val_tokens={len(val_data):,}")

    if args.coda_only:
        for name, p in model.named_parameters():
            if not (name.startswith("coda.") or name.startswith("norm_f.") or name == "logit_bias"):
                p.requires_grad = False
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"[FREEZE] --coda-only enabled: trainable={trainable:,} ({trainable / model.num_parameters() * 100:.1f}%)")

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
    args.ckpt_dir.mkdir(parents=True, exist_ok=True)
    best_val = float("inf")
    t0 = time.perf_counter()
    tokens_per_step = args.batch_size * args.grad_accum * args.seq_len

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

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
        optimizer.step()

        if step % 20 == 0 or step == 1:
            dt = time.perf_counter() - t0
            tok_s = (tokens_per_step * (20 if step > 1 else 1)) / max(dt, 1e-6)
            print(f"step {step:5d}/{args.max_steps} | loss {accum_loss.item():.4f} | lr {lr:.2e} | {tok_s:,.0f} tok/s")
            t0 = time.perf_counter()

        if step % args.eval_interval == 0 or step == args.max_steps:
            losses = estimate_loss(
                model, train_data, val_data, args.batch_size, args.seq_len, args.eval_iters, device, use_bf16, n_loops=4
            )
            print(f"[EVAL] step {step:5d} | train_loss {losses['train']:.4f} | val_loss(K=4) {losses['val']:.4f}")
            if step % (args.eval_interval * 3) == 0 or step == args.max_steps:
                sweep = eval_loop_sweep(
                    model, val_data, args.batch_size, args.seq_len, min(10, args.eval_iters), device, use_bf16
                )
                sweep_str = " | ".join(f"K={k}:{v:.4f}" for k, v in sweep.items())
                print(f"[SWEEP] step {step:5d} | {sweep_str}")

            ckpt = {
                "step": step,
                "config": asdict(cfg),
                "model": model.state_dict(),
                "val_loss": losses["val"],
            }
            torch.save(ckpt, args.ckpt_dir / "latest.pt")
            torch.save(ckpt, args.ckpt_dir / f"step_{step:05d}.pt")
            if losses["val"] < best_val:
                best_val = losses["val"]
                torch.save(ckpt, args.ckpt_dir / "best.pt")

            prompt_ids = tokenizer.encode(args.sample_prompt).ids
            if prompt_ids:
                idx = torch.tensor([prompt_ids], dtype=torch.long, device=device)
                out = model.generate(
                    idx,
                    max_new_tokens=80,
                    temperature=0.75,
                    top_k=40,
                    repetition_penalty=1.15,
                    n_loops=4,
                    eos_token_id=tokenizer.token_to_id("<|endoftext|>"),
                )
                sample = tokenizer.decode(out[0].tolist())
                print(f"[SAMPLE] {sample}\n")


if __name__ == "__main__":
    main()
