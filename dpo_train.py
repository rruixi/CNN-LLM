"""Stage 4: Direct Preference Optimization (DPO) for the 16M Looped Pure-CNN.

Objective (Rafailov et al., 2023):

    L_DPO = -log sigmoid( beta * ( (log pi(y_w|x) - log ref(y_w|x))
                                  - (log pi(y_l|x) - log ref(y_l|x)) ) )

* log-probabilities are SUMMED over completion tokens only; prompt tokens and
  right-padding are masked out of the loss.
* policy and frozen reference both run at n_loops=3 (the optimal depth for the
  16M model, matching the K=3 sweep from pretraining).
* --coda-only (default ON) trains only coda.* + norm_f.* + logit_bias, which
  preserves base knowledge and keeps VRAM / step time tiny.
* checkpoints are written in the exact layout produced by train.py:
      {step, config, model, val_loss}
  so generate.py can load best.pt / latest.pt directly.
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

BOS_TOKEN = "<|bos|>"
EOS_TOKEN = "<|endoftext|>"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="DPO fine-tuning for the 16M Looped Pure-CNN")
    parser.add_argument("--init-from", type=Path, default=Path("checkpoints_16m_sft/best.pt"),
                        help="SFT checkpoint used as policy init and frozen reference")
    parser.add_argument("--tokenizer-path", type=Path, default=Path("tokenizer_16m_8k.json"))
    parser.add_argument("--data-path", type=Path, default=Path("data_16m_dpo/dpo_pairs.jsonl"))
    parser.add_argument("--ckpt-dir", type=Path, default=Path("checkpoints_16m_dpo"))
    parser.add_argument("--coda-only", action=argparse.BooleanOptionalAction, default=True,
                        help="Train only coda.* + norm_f.* + logit_bias (default: True)")
    parser.add_argument("--beta", type=float, default=0.1, help="DPO temperature beta")
    parser.add_argument("--n-loops", type=int, default=3, help="Loop count for policy and reference")
    parser.add_argument("--max-steps", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=4, help="Preference pairs per micro-batch")
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--seq-len", type=int, default=512)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--min-lr", type=float, default=5e-6)
    parser.add_argument("--warmup-steps", type=int, default=20)
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--eval-interval", type=int, default=50)
    parser.add_argument("--val-frac", type=float, default=0.1)
    parser.add_argument("--log-interval", type=int, default=10)
    parser.add_argument("--seed", type=int, default=1337)
    args = parser.parse_args()
    return args


def load_pairs(path: Path) -> list[tuple[str, str, str]]:
    pairs: list[tuple[str, str, str]] = []
    with path.open("r", encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{lineno}: invalid JSON ({exc})") from exc
            prompt, chosen, rejected = obj.get("prompt"), obj.get("chosen"), obj.get("rejected")
            for key, value in (("prompt", prompt), ("chosen", chosen), ("rejected", rejected)):
                if not isinstance(value, str) or not value.strip():
                    raise ValueError(f"{path}:{lineno}: field '{key}' must be a non-empty string")
            pairs.append((prompt, chosen, rejected))
    if not pairs:
        raise ValueError(f"{path}: no preference pairs found")
    return pairs


def encode_example(
    tokenizer: Tokenizer,
    prompt: str,
    completion: str,
    bos_id: int,
    eos_id: int,
    seq_len: int,
) -> tuple[list[int], int]:
    """Return (input_ids, prompt_len). input_ids = [bos] + prompt + completion + [eos].

    If the pair exceeds seq_len, keep the whole completion and trim the prompt
    from the left (never below one token); a completion that alone overflows is
    truncated before its EOS so the model still learns to stop.
    """
    prompt_ids = tokenizer.encode(prompt, add_special_tokens=False).ids
    comp_ids = tokenizer.encode(completion, add_special_tokens=False).ids + [eos_id]

    budget = seq_len - 1  # room for BOS
    if len(comp_ids) > budget - 1:
        comp_ids = comp_ids[: max(1, budget - 2)] + [eos_id]
    max_prompt = budget - len(comp_ids)
    if len(prompt_ids) > max_prompt:
        prompt_ids = prompt_ids[-max_prompt:] if max_prompt > 0 else []

    ids = [bos_id] + prompt_ids + comp_ids
    return ids, 1 + len(prompt_ids)


def collate(
    samples: list[tuple[list[int], int]],
    pad_id: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Right-pad a batch and build the completion mask over shifted target positions."""
    max_len = max(len(seq) for seq, _ in samples)
    input_ids = torch.full((len(samples), max_len), pad_id, dtype=torch.long)
    target_mask = torch.zeros((len(samples), max_len - 1), dtype=torch.bool)
    for i, (seq, prompt_len) in enumerate(samples):
        input_ids[i, : len(seq)] = torch.tensor(seq, dtype=torch.long)
        # logits[j] predicts token j+1; token t belongs to the completion iff t >= prompt_len
        target_mask[i, prompt_len - 1 : len(seq) - 1] = True
    return input_ids.to(device), target_mask.to(device)


def completion_logprobs(
    model: CausalConvLLM,
    input_ids: torch.Tensor,
    target_mask: torch.Tensor,
    n_loops: int,
) -> torch.Tensor:
    """Sum of log p(token) over completion tokens, one scalar per sequence."""
    logits, _ = model(input_ids, n_loops=n_loops)
    shift_logits = logits[:, :-1, :].float()
    shift_targets = input_ids[:, 1:]
    token_nll = F.cross_entropy(
        shift_logits.reshape(-1, shift_logits.size(-1)),
        shift_targets.reshape(-1),
        reduction="none",
    ).view(shift_targets.shape)
    token_logp = -token_nll * target_mask
    return token_logp.sum(dim=-1)


def dpo_terms(
    policy: CausalConvLLM,
    reference: CausalConvLLM,
    chosen: tuple[torch.Tensor, torch.Tensor],
    rejected: tuple[torch.Tensor, torch.Tensor],
    beta: float,
    n_loops: int,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Standard DPO loss and detached metrics for one batch of preference pairs."""
    chosen_ids, chosen_mask = chosen
    rejected_ids, rejected_mask = rejected

    # Single padded forward for chosen + rejected; right padding is causal-safe.
    pair_ids = torch.cat([chosen_ids, rejected_ids], dim=0)
    pair_mask = torch.cat([chosen_mask, rejected_mask], dim=0)
    policy_logp = completion_logprobs(policy, pair_ids, pair_mask, n_loops)
    with torch.no_grad():
        ref_logp = completion_logprobs(reference, pair_ids, pair_mask, n_loops)

    policy_w, policy_l = policy_logp.chunk(2)
    ref_w, ref_l = ref_logp.chunk(2)

    chosen_reward = beta * (policy_w - ref_w)
    rejected_reward = beta * (policy_l - ref_l)
    margin = chosen_reward - rejected_reward
    loss = -F.logsigmoid(margin).mean()

    with torch.no_grad():
        metrics = {
            "dpo_loss": loss.detach(),
            "chosen_reward": chosen_reward.mean(),
            "rejected_reward": rejected_reward.mean(),
            "reward_margin": margin.mean(),
            "accuracy": (margin > 0).float().mean(),
            "chosen_logp": policy_w.mean(),
            "rejected_logp": policy_l.mean(),
        }
    return loss, metrics


def get_lr(step: int, warmup_steps: int, max_steps: int, max_lr: float, min_lr: float) -> float:
    if step < warmup_steps:
        return max_lr * (step + 1) / max(1, warmup_steps)
    if step >= max_steps:
        return min_lr
    progress = (step - warmup_steps) / max(1, max_steps - warmup_steps)
    coeff = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr + coeff * (max_lr - min_lr)


def cycle_batches(indices: list[int], batch_size: int, rng: random.Random):
    """Yield shuffled index batches forever."""
    pool: list[int] = []
    while True:
        if len(pool) < batch_size:
            fresh = indices[:]
            rng.shuffle(fresh)
            pool.extend(fresh)
        batch, pool = pool[:batch_size], pool[batch_size:]
        yield batch


@torch.no_grad()
def evaluate(
    policy: CausalConvLLM,
    reference: CausalConvLLM,
    chosen_samples: list[tuple[list[int], int]],
    rejected_samples: list[tuple[list[int], int]],
    batch_size: int,
    beta: float,
    n_loops: int,
    pad_id: int,
    device: torch.device,
) -> dict[str, float]:
    policy.eval()
    totals: dict[str, float] = {}
    n_batches = 0
    for start in range(0, len(chosen_samples), batch_size):
        chunk = chosen_samples[start : start + batch_size] + rejected_samples[start : start + batch_size]
        input_ids, target_mask = collate(chunk, pad_id, device)
        half = len(chunk) // 2
        chosen = (input_ids[:half], target_mask[:half])
        rejected = (input_ids[half:], target_mask[half:])
        loss, metrics = dpo_terms(policy, reference, chosen, rejected, beta, n_loops)
        for key, value in metrics.items():
            totals[key] = totals.get(key, 0.0) + float(value)
        n_batches += 1
    policy.train()
    return {key: value / max(n_batches, 1) for key, value in totals.items()}


def main() -> None:
    args = parse_args()

    if args.val_frac <= 0.0:
        raise SystemExit("[ERROR] --val-frac must be > 0 (a held-out DPO val_loss is required for best.pt)")
    if not args.init_from.exists():
        raise SystemExit(
            f"[ERROR] --init-from not found: {args.init_from}\n"
            "        Stage 3 SFT must finish first (checkpoints_16m_sft/best.pt)."
        )
    if not args.data_path.exists():
        raise SystemExit(f"[ERROR] preference data not found: {args.data_path}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    tokenizer = Tokenizer.from_file(str(args.tokenizer_path))
    bos_id = tokenizer.token_to_id(BOS_TOKEN)
    eos_id = tokenizer.token_to_id(EOS_TOKEN)
    if bos_id is None or eos_id is None:
        raise SystemExit(f"[ERROR] tokenizer missing {BOS_TOKEN}/{EOS_TOKEN}")

    ckpt_in = torch.load(args.init_from, map_location="cpu", weights_only=True)
    cfg = ConvLLMConfig(**ckpt_in["config"])
    if cfg.vocab_size != tokenizer.get_vocab_size():
        raise SystemExit(
            f"[ERROR] vocab mismatch: checkpoint={cfg.vocab_size} tokenizer={tokenizer.get_vocab_size()}"
        )
    if args.seq_len > cfg.max_seq_len:
        print(f"[WARN] --seq-len {args.seq_len} > model max_seq_len {cfg.max_seq_len}; clamping.")
        args.seq_len = cfg.max_seq_len

    policy = CausalConvLLM(cfg).to(device)
    policy.load_state_dict(ckpt_in["model"])
    reference = CausalConvLLM(cfg).to(device)
    reference.load_state_dict(ckpt_in["model"])
    reference.eval()
    for p in reference.parameters():
        p.requires_grad_(False)

    if args.coda_only:
        for name, p in policy.named_parameters():
            if not (name.startswith("coda.") or name.startswith("norm_f.") or name == "logit_bias"):
                p.requires_grad = False
    trainable = sum(p.numel() for p in policy.parameters() if p.requires_grad)
    total = policy.num_parameters()
    print(
        f"[MODEL] policy/reference from {args.init_from} ({args.init_from.stat().st_size / 1e6:.1f} MB)\n"
        f"[MODEL] params={total:,} ({total / 1e6:.2f}M) | "
        f"trainable={trainable:,} ({trainable / total * 100:.2f}%) | coda_only={args.coda_only}\n"
        f"[ENV]   device={device} bf16={use_bf16} beta={args.beta} n_loops={args.n_loops}"
    )

    pairs = load_pairs(args.data_path)
    encoded = [
        (
            encode_example(tokenizer, prompt, chosen, bos_id, eos_id, args.seq_len),
            encode_example(tokenizer, prompt, rejected, bos_id, eos_id, args.seq_len),
        )
        for prompt, chosen, rejected in pairs
    ]

    rng = random.Random(args.seed)
    order = list(range(len(encoded)))
    rng.shuffle(order)
    n_val = max(1, int(round(len(order) * args.val_frac))) if args.val_frac > 0 else 0
    val_idx, train_idx = order[:n_val], order[n_val:]
    if not train_idx:
        raise SystemExit("[ERROR] no training pairs after validation split")

    val_chosen: list[tuple[list[int], int]] = []
    val_rejected: list[tuple[list[int], int]] = []
    for i in val_idx:
        val_chosen.append(encoded[i][0])
        val_rejected.append(encoded[i][1])
    print(
        f"[DATA]  {len(pairs)} pairs from {args.data_path} | train={len(train_idx)} val={len(val_idx)} | "
        f"max_len={max(max(len(e[0][0]), len(e[1][0])) for e in encoded)} tok"
    )

    decay_params, nodecay_params = [], []
    for name, p in policy.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim < 2 or any(k in name for k in ("norm", "bias", "ls_", "inject", "step_film", "tok_emb")):
            nodecay_params.append(p)
        else:
            decay_params.append(p)
    optimizer = torch.optim.AdamW(
        [
            {"params": decay_params, "weight_decay": args.weight_decay},
            {"params": nodecay_params, "weight_decay": 0.0},
        ],
        lr=args.lr,
        betas=(0.9, 0.95),
    )

    args.ckpt_dir.mkdir(parents=True, exist_ok=True)
    batch_iter = cycle_batches(train_idx, args.batch_size, rng)
    best_val = float("inf")
    t0 = time.perf_counter()
    running: dict[str, float] = {}
    n_logged = 0

    for step in range(1, args.max_steps + 1):
        lr = get_lr(step - 1, args.warmup_steps, args.max_steps, args.lr, args.min_lr)
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        optimizer.zero_grad(set_to_none=True)
        step_metrics: dict[str, torch.Tensor] | None = None
        for _ in range(args.grad_accum):
            indices = next(batch_iter)
            chunk = [encoded[i][0] for i in indices] + [encoded[i][1] for i in indices]
            input_ids, target_mask = collate(chunk, eos_id, device)
            chosen_ids, chosen_mask = input_ids[: len(indices)], target_mask[: len(indices)]
            rejected_ids, rejected_mask = input_ids[len(indices) :], target_mask[len(indices) :]
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                loss, metrics = dpo_terms(
                    policy,
                    reference,
                    (chosen_ids, chosen_mask),
                    (rejected_ids, rejected_mask),
                    args.beta,
                    args.n_loops,
                )
                scaled = loss / args.grad_accum
            scaled.backward()
            step_metrics = metrics if step_metrics is None else {
                k: step_metrics[k] + metrics[k] for k in metrics
            }

        if args.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_([p for p in policy.parameters() if p.requires_grad], args.grad_clip)
        optimizer.step()

        assert step_metrics is not None
        for key, value in step_metrics.items():
            running[key] = running.get(key, 0.0) + float(value) / args.grad_accum
        n_logged += 1
        if step % args.log_interval == 0 or step == 1:
            dt = time.perf_counter() - t0
            it_s = n_logged / max(dt, 1e-6)
            print(
                f"step {step:4d}/{args.max_steps} | "
                f"dpo_loss {running['dpo_loss'] / n_logged:.4f} | "
                f"chosen_reward {running['chosen_reward'] / n_logged:+.4f} | "
                f"rejected_reward {running['rejected_reward'] / n_logged:+.4f} | "
                f"reward_margin {running['reward_margin'] / n_logged:+.4f} | "
                f"accuracy {running['accuracy'] / n_logged:.3f} | "
                f"lr {lr:.2e} | {it_s:.1f} it/s"
            )
            t0 = time.perf_counter()
            running, n_logged = {}, 0

        if step % args.eval_interval == 0 or step == args.max_steps:
            val = evaluate(
                policy, reference, val_chosen, val_rejected, args.batch_size,
                args.beta, args.n_loops, eos_id, device,
            )
            print(
                f"[EVAL] step {step:4d} | val_dpo_loss {val['dpo_loss']:.4f} | "
                f"val_accuracy {val['accuracy']:.3f} | val_margin {val['reward_margin']:+.4f}"
            )
            ckpt = {
                "step": step,
                "config": asdict(cfg),
                "model": policy.state_dict(),
                "val_loss": val["dpo_loss"],
            }
            torch.save(ckpt, args.ckpt_dir / "latest.pt")
            torch.save(ckpt, args.ckpt_dir / f"step_{step:05d}.pt")
            if val["dpo_loss"] < best_val:
                best_val = val["dpo_loss"]
                torch.save(ckpt, args.ckpt_dir / "best.pt")
                print(f"[CKPT] best.pt updated (val_dpo_loss={best_val:.4f})")

    print(f"[DONE] DPO finished at step {args.max_steps}; checkpoints in {args.ckpt_dir}")


if __name__ == "__main__":
    main()
