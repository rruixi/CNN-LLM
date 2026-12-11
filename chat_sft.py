"""Chat-SFT with strict Prompt Loss Masking for 57.34M Looped Pure-CNN.

Trains the model to follow `用户：...\n助手：...<|endoftext|>` format, computing
cross-entropy loss ONLY on assistant response tokens + EOS (prompt masked to -100).
"""

import argparse
from dataclasses import asdict
import json
import math
from pathlib import Path
import random
import time
from tokenizers import Tokenizer
import torch
import torch.nn.functional as F

from model import CausalConvLLM, ConvLLMConfig


def load_clean_qa_pairs(
    coig_path: Path,
    synth_qa_path: Path,
    fixes_path: Path | None = None,
    max_coig: int = 15000,
) -> list[tuple[str, str]]:
    pairs: list[tuple[str, str]] = []
    bad_markers = ("故选", "A.", "B.", "C.", "D.", "A、", "B、", "下列", "选项", "选择题", "填空题")

    if coig_path.exists():
        with coig_path.open("r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                if not line.strip():
                    continue
                obj = json.loads(line)
                inst = (obj.get("instruction") or "").strip()
                inp = (obj.get("input") or "").strip()
                out = (obj.get("output") or "").strip()
                if not inst or not out:
                    continue
                q = f"{inst}\n{inp}" if inp else inst
                if len(q) > 250 or len(out) < 10 or len(out) > 400:
                    continue
                if any(m in q or m in out for m in bad_markers):
                    continue
                pairs.append((q, out))
                if len(pairs) >= max_coig:
                    break

    # Include our 120 clean synthetic common-sense Q&A (boosted 5x for crisp answers)
    if synth_qa_path.exists():
        synth_pairs: list[tuple[str, str]] = []
        for line in synth_qa_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            t = json.loads(line)["text"].strip()
            if "答：" in t:
                q_part, a_part = t.split("答：", 1)
                q_part = q_part.replace("请问：", "").replace("问：", "").strip()
                a_part = a_part.strip()
                if q_part and a_part:
                    synth_pairs.append((q_part, a_part))
        pairs.extend(synth_pairs * 5)

    # High-priority assistant identity, science & habit fixes (boosted 20x)
    if fixes_path is not None and fixes_path.exists():
        fix_pairs: list[tuple[str, str]] = []
        for line in fixes_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            obj = json.loads(line)
            q_part, a_part = (obj.get("prompt") or "").strip(), (obj.get("response") or "").strip()
            if q_part and a_part:
                fix_pairs.append((q_part, a_part))
        pairs.extend(fix_pairs * 20)

    return pairs


def encode_pairs(
    pairs: list[tuple[str, str]],
    tok: Tokenizer,
    max_seq_len: int = 512,
) -> list[tuple[list[int], list[int]]]:
    bos_id = tok.token_to_id("<|bos|>")
    eos_id = tok.token_to_id("<|endoftext|>")
    assert bos_id is not None and eos_id is not None

    encoded: list[tuple[list[int], list[int]]] = []
    for q, a in pairs:
        prompt_ids = [bos_id] + tok.encode(f"用户：{q}\n助手：").ids
        answer_ids = tok.encode(a).ids + [eos_id]
        full = prompt_ids + answer_ids
        if len(full) > max_seq_len + 1:
            full = full[: max_seq_len + 1]
        if len(full) <= len(prompt_ids) + 1:
            continue
        x = full[:-1]
        y = full[1:]
        # Mask all prompt tokens so loss is computed strictly on assistant answer + EOS
        mask_len = max(0, len(prompt_ids) - 1)
        y = [-100] * mask_len + y[mask_len:]
        encoded.append((x, y))
    return encoded


def make_batch(
    samples: list[tuple[list[int], list[int]]],
    batch_size: int,
    pad_id: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    chosen = random.choices(samples, k=batch_size)
    max_len = max(len(x) for x, _ in chosen)
    # Pad to multiple of 16 for Tensor Core friendliness
    max_len = ((max_len + 15) // 16) * 16
    xs = torch.full((batch_size, max_len), pad_id, dtype=torch.long)
    ys = torch.full((batch_size, max_len), -100, dtype=torch.long)
    for i, (x, y) in enumerate(chosen):
        xs[i, : len(x)] = torch.tensor(x, dtype=torch.long)
        ys[i, : len(y)] = torch.tensor(y, dtype=torch.long)
    if device.type == "cuda":
        return xs.pin_memory().to(device, non_blocking=True), ys.pin_memory().to(device, non_blocking=True)
    return xs.to(device), ys.to(device)


@torch.no_grad()
def eval_sft(
    model: CausalConvLLM,
    val_samples: list[tuple[list[int], list[int]]],
    batch_size: int,
    pad_id: int,
    device: torch.device,
    use_bf16: bool,
    n_loops: int = 3,
    eval_iters: int = 16,
) -> float:
    was_training = model.training
    model.eval()
    losses = []
    try:
        for _ in range(eval_iters):
            x, y = make_batch(val_samples, batch_size, pad_id, device)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                logits, _ = model(x, n_loops=n_loops)
                loss = F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1), ignore_index=-100)
            losses.append(loss.item())
    finally:
        model.train(was_training)
    return sum(losses) / max(1, len(losses))


def get_lr(step: int, warmup_steps: int, max_steps: int, max_lr: float, min_lr: float) -> float:
    if step < warmup_steps:
        return max_lr * (step + 1) / max(1, warmup_steps)
    if step >= max_steps:
        return min_lr
    progress = (step - warmup_steps) / max(1, max_steps - warmup_steps)
    return min_lr + 0.5 * (1.0 + math.cos(math.pi * progress)) * (max_lr - min_lr)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--init-from", type=Path, default=Path("checkpoints_64m_deep/best.pt"))
    parser.add_argument("--tokenizer-path", type=Path, default=Path("tokenizer_750m_16k.json"))
    parser.add_argument("--coig-path", type=Path, default=Path("data_750m/raw/coig_cqia.jsonl"))
    parser.add_argument("--synth-qa-path", type=Path, default=Path("data_sft/raw/dialogue_qa.jsonl"))
    parser.add_argument("--fixes-path", type=Path, default=Path("data_sft/raw/assistant_fixes.jsonl"))
    parser.add_argument("--ckpt-dir", type=Path, default=Path("checkpoints_57m_chat"))
    parser.add_argument("--coda-only", action="store_true")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--max-seq-len", type=int, default=512)
    parser.add_argument("--max-steps", type=int, default=600)
    parser.add_argument("--lr", type=float, default=8e-5)
    parser.add_argument("--min-lr", type=float, default=1e-5)
    parser.add_argument("--warmup-steps", type=int, default=40)
    parser.add_argument("--eval-interval", type=int, default=150)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    tok = Tokenizer.from_file(str(args.tokenizer_path))
    eos_id = tok.token_to_id("<|endoftext|>")
    bos_id = tok.token_to_id("<|bos|>")

    pairs = load_clean_qa_pairs(args.coig_path, args.synth_qa_path, args.fixes_path)
    random.Random(42).shuffle(pairs)
    encoded = encode_pairs(pairs, tok, max_seq_len=args.max_seq_len)
    n_val = max(200, int(len(encoded) * 0.05))
    val_samples, train_samples = encoded[:n_val], encoded[n_val:]
    print(f"[DATA] Clean Chat-SFT pairs: train={len(train_samples):,} | val={len(val_samples):,}")

    ckpt_in = torch.load(args.init_from, map_location=device, weights_only=True)
    cfg = ConvLLMConfig(**ckpt_in["config"])
    model = CausalConvLLM(cfg).to(device)
    model.load_state_dict(ckpt_in["model"])
    print(f"[INIT] Loaded {args.init_from} ({model.num_parameters() / 1e6:.2f}M)")

    if args.coda_only:
        for name, p in model.named_parameters():
            if not (name.startswith("coda.") or name.startswith("norm_f.") or name == "logit_bias"):
                p.requires_grad = False
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"[FREEZE] --coda-only: trainable={trainable:,}")

    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim < 2 or any(k in name for k in ("norm", "bias", "ls_", "inject", "step_film", "tok_emb")):
            no_decay.append(p)
        else:
            decay.append(p)

    optimizer = torch.optim.AdamW(
        [{"params": decay, "weight_decay": 0.1}, {"params": no_decay, "weight_decay": 0.0}],
        lr=args.lr,
        betas=(0.9, 0.95),
    )

    args.ckpt_dir.mkdir(parents=True, exist_ok=True)
    best_val = float("inf")
    t0 = time.perf_counter()

    for step in range(1, args.max_steps + 1):
        lr = get_lr(step - 1, args.warmup_steps, args.max_steps, args.lr, args.min_lr)
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        optimizer.zero_grad(set_to_none=True)
        accum_loss = torch.zeros((), device=device)
        for _ in range(args.grad_accum):
            x, y = make_batch(train_samples, args.batch_size, eos_id, device)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                logits, _ = model(x)
                loss = F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1), ignore_index=-100)
                loss = loss / args.grad_accum
            loss.backward()
            accum_loss += loss.detach()

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        if step % 30 == 0 or step == 1:
            dt = time.perf_counter() - t0
            print(f"step {step:4d}/{args.max_steps} | sft_loss {accum_loss.item():.4f} | lr {lr:.2e} | {dt:.1f}s")
            t0 = time.perf_counter()

        if step % args.eval_interval == 0 or step == args.max_steps:
            val_loss = eval_sft(model, val_samples, args.batch_size, eos_id, device, use_bf16, n_loops=3)
            print(f"[EVAL] step {step:4d} | val_sft_loss(K=3) {val_loss:.4f}")
            ckpt = {"step": step, "config": asdict(cfg), "model": model.state_dict(), "val_loss": val_loss}
            torch.save(ckpt, args.ckpt_dir / "latest.pt")
            torch.save(ckpt, args.ckpt_dir / f"step_{step:05d}.pt")
            if val_loss < best_val:
                best_val = val_loss
                torch.save(ckpt, args.ckpt_dir / "best.pt")

            # Quick sample
            prompt_ids = [bos_id] + tok.encode("用户：什么是人工智能？\n助手：").ids
            idx = torch.tensor([prompt_ids], dtype=torch.long, device=device)
            out = model.generate(
                idx, max_new_tokens=90, temperature=0.7, top_k=40, repetition_penalty=1.15, n_loops=3, eos_token_id=eos_id
            )
            ans = tok.decode(out[0, len(prompt_ids) :].tolist()).strip()
            print(f"[SAMPLE] 助手：{ans}\n")


if __name__ == "__main__":
    main()
