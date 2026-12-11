"""Stage 3 DAPO-style GRPO with Dynamic Sampling for the 57.34M Looped Pure-CNN.

Per optimizer step:
  1. Draw a verifiable task from the 400-task TRAIN bank.
  2. Sample G=8 rollouts at temperature 0.8 / top-k 40 (coda-only policy).
  3. Score with the verifiable reward (fact keyword / math answer / executable Python).
  4. DAPO Dynamic Sampling: if the group is degenerate -- reward std < 1e-6, or
     0/8 correct (too hard) or 8/8 correct (too easy) -- DISCARD it and immediately
     draw another task, up to --max-retries. Only a mixed group produces a genuine
     non-zero advantage and is allowed to update the optimizer.
  5. GRPO objective with group-normalized advantages + k3 KL penalty to the frozen
     DPO reference (beta=0.04), gradients accumulated over the 8 rollouts.

Runs exactly --steps EFFECTIVE updates and reports effective_steps, resampled_skips,
mean_pass_rate and kl.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import random
import time

from tokenizers import Tokenizer
import torch
import torch.nn.functional as F

from model import CausalConvLLM, ConvLLMConfig
from grpo_code_train import compute_reward as compute_code_reward, completion_token_logprobs
from grpo_mega_train import compute_fact_reward, compute_math_reward

MAX_NEW = {"fact": 48, "math": 64, "code": 110}


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--init-from", type=Path, default=Path("checkpoints_57m_dapo_dpo/best.pt"))
    ap.add_argument("--tokenizer-path", type=Path, default=Path("tokenizer_750m_16k.json"))
    ap.add_argument("--tasks-path", type=Path, default=Path("data_57m_dapo/train_tasks.jsonl"))
    ap.add_argument("--ckpt-dir", type=Path, default=Path("checkpoints_57m_dapo_grpo"))
    ap.add_argument("--steps", type=int, default=100, help="effective optimizer steps")
    ap.add_argument("--group-size", type=int, default=8)
    ap.add_argument("--max-retries", type=int, default=6, help="discard+resample retries per step")
    ap.add_argument("--max-attempt-factor", type=int, default=25,
                    help="hard safety cap = steps * factor total rollout groups")
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top-k", type=int, default=40)
    ap.add_argument("--rep-penalty", type=float, default=1.05)
    ap.add_argument("--lr", type=float, default=2.5e-5)
    ap.add_argument("--kl-beta", type=float, default=0.04)
    ap.add_argument("--n-loops", type=int, default=3)
    ap.add_argument("--max-seq-len", type=int, default=1024)
    ap.add_argument("--coda-only", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--type-weights", type=str, default="1,1,1",
                    help="sampling weights for fact,math,code")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--log-interval", type=int, default=10)
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)

    tok = Tokenizer.from_file(str(args.tokenizer_path))
    bos_id, eos_id = tok.token_to_id("<|bos|>"), tok.token_to_id("<|endoftext|>")

    tasks = [json.loads(l) for l in args.tasks_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    weights = [float(x) for x in args.type_weights.split(",")]
    if len(weights) != 3:
        raise SystemExit("--type-weights must be fact,math,code")
    by_type = {"fact": [], "math": [], "code": []}
    for t in tasks:
        by_type[t["type"]].append(t)
    types = ["fact", "math", "code"]
    print(f"[DAPO-GRPO] tasks={len(tasks)} ({', '.join(f'{k}={len(by_type[k])}' for k in types)}) "
          f"weights={weights} G={args.group_size} retries={args.max_retries}")

    ckpt = torch.load(args.init_from, map_location=device, weights_only=True)
    cfg = ConvLLMConfig(**ckpt["config"])
    policy = CausalConvLLM(cfg).to(device)
    policy.load_state_dict(ckpt["model"])
    ref = CausalConvLLM(cfg).to(device).eval()
    ref.load_state_dict(ckpt["model"])
    for p in ref.parameters():
        p.requires_grad = False

    if args.coda_only:
        for name, p in policy.named_parameters():
            if not (name.startswith("coda.") or name.startswith("norm_f.") or name == "logit_bias"):
                p.requires_grad = False
    trainable = sum(p.numel() for p in policy.parameters() if p.requires_grad)
    print(f"[DAPO-GRPO] init={args.init_from} | params={policy.num_parameters():,} | "
          f"trainable={trainable:,} | coda_only={args.coda_only} | lr={args.lr} | kl_beta={args.kl_beta}")

    optimizer = torch.optim.AdamW(
        [p for p in policy.parameters() if p.requires_grad],
        lr=args.lr, betas=(0.9, 0.95), weight_decay=0.0,
    )
    args.ckpt_dir.mkdir(parents=True, exist_ok=True)

    # --- task queue: shuffle every 400 tasks, then refill; weighted by type ---
    queue: list[dict] = []

    def refill() -> None:
        for typ, w in zip(types, weights):
            if w <= 0 or not by_type[typ]:
                continue
            pool = by_type[typ][:]
            rng.shuffle(pool)
            n = max(1, int(round(len(pool) * w)))
            queue.extend(pool[: min(n, len(pool))])
        rng.shuffle(queue)

    def next_task() -> dict:
        if not queue:
            refill()
        return queue.pop()

    def score(task: dict, text: str, stopped: bool) -> tuple[float, bool]:
        if task["type"] == "fact":
            return compute_fact_reward(text, task["keyword"], task["forbidden"], stopped)
        if task["type"] == "math":
            return compute_math_reward(text, task["answer"], stopped)
        return compute_code_reward(text, task["fn_name"], task["assert_stmt"], stopped)

    def rollout_group(task: dict) -> tuple[list[float], list[bool], list[list[int]], int]:
        prompt_ids = [bos_id] + tok.encode(f"用户：{task['prompt']}\n助手：").ids
        prompt_len = len(prompt_ids)
        policy.eval()
        idx = torch.tensor([prompt_ids] * args.group_size, dtype=torch.long, device=device)
        with torch.no_grad():
            rollouts = policy.generate(
                idx,
                max_new_tokens=MAX_NEW[task["type"]],
                temperature=args.temperature,
                top_k=args.top_k,
                repetition_penalty=args.rep_penalty,
                n_loops=args.n_loops,
                eos_token_id=eos_id,
            )
        rewards, passes, seqs = [], [], []
        for g in range(args.group_size):
            comp_ids = rollouts[g, prompt_len:].tolist()
            stopped = eos_id in comp_ids
            if stopped:
                comp_ids = comp_ids[: comp_ids.index(eos_id) + 1]
            text = tok.decode(comp_ids).replace("<|endoftext|>", "").strip()
            r, ok = score(task, text, stopped)
            rewards.append(float(r))
            passes.append(bool(ok))
            seqs.append(prompt_ids + comp_ids)
        return rewards, passes, seqs, prompt_len

    records: list[dict] = []
    effective = 0
    resampled_skips = 0
    total_attempts = 0
    accepted_pass_rates: list[float] = []
    accepted_kls: list[float] = []
    all_pass_rates: list[float] = []
    hard_cap = args.steps * args.max_attempt_factor
    t0 = time.perf_counter()
    last_log = time.perf_counter()

    while effective < args.steps:
        if total_attempts >= hard_cap:
            raise SystemExit(
                f"[ERROR] hit attempt cap {hard_cap}: only {effective}/{args.steps} effective steps. "
                "The task bank is too easy/hard for dynamic sampling; adjust SFT or weights.")

        group = None
        task = None
        attempts_this_step = 0
        for attempt in range(args.max_retries + 1):
            task = next_task()
            rewards, passes, seqs, prompt_len = rollout_group(task)
            total_attempts += 1
            attempts_this_step += 1
            n_pass = sum(passes)
            all_pass_rates.append(n_pass / args.group_size)
            r_tensor = torch.tensor(rewards, dtype=torch.float32, device=device)
            std = float(r_tensor.std().item())
            degenerate = (n_pass == 0 or n_pass == args.group_size or std < 1e-6)
            if degenerate:
                resampled_skips += 1
                if attempt < args.max_retries:
                    continue
                break
            group = (rewards, passes, seqs, prompt_len, r_tensor, std, n_pass)
            break

        if group is None:
            # all retries degenerated: do not count an update, immediately move on
            if total_attempts % 50 == 0:
                print(f"[SKIP] {args.max_retries + 1} degenerate groups in a row "
                      f"(attempts={total_attempts}, effective={effective}/{args.steps})")
            continue

        rewards, passes, seqs, prompt_len, r_tensor, std, n_pass = group
        adv = (r_tensor - r_tensor.mean()) / (std + 1e-6)
        policy.train()
        optimizer.zero_grad(set_to_none=True)
        total_kl = 0.0
        for g in range(args.group_size):
            seq = torch.tensor([seqs[g]], dtype=torch.long, device=device)
            if seq.size(1) <= prompt_len:
                continue
            pol_lp = completion_token_logprobs(policy, seq, prompt_len, args.n_loops, use_bf16)
            with torch.no_grad():
                ref_lp = completion_token_logprobs(ref, seq, prompt_len, args.n_loops, use_bf16)
            log_ratio = ref_lp - pol_lp
            kl = (torch.exp(log_ratio.clamp(-10, 10)) - log_ratio - 1.0).mean()
            loss_g = (-(adv[g] * pol_lp.mean()) + args.kl_beta * kl) / args.group_size
            loss_g.backward()
            total_kl += float(kl.item()) / args.group_size

        torch.nn.utils.clip_grad_norm_([p for p in policy.parameters() if p.requires_grad], 1.0)
        optimizer.step()

        effective += 1
        pass_rate = n_pass / args.group_size
        accepted_pass_rates.append(pass_rate)
        accepted_kls.append(total_kl)
        records.append({
            "effective_step": effective,
            "task_id": task["id"],
            "type": task["type"],
            "attempts": attempts_this_step,
            "pass_count": n_pass,
            "group_size": args.group_size,
            "pass_rate": pass_rate,
            "reward_mean": sum(rewards) / len(rewards),
            "reward_std": std,
            "kl": total_kl,
        })

        if effective % args.log_interval == 0 or effective == 1:
            now = time.perf_counter()
            print(f"[DAPO-GRPO] effective {effective:3d}/{args.steps} | task={task['type']:4s} "
                  f"| pass={n_pass}/{args.group_size} | mean_pass_rate={sum(accepted_pass_rates)/len(accepted_pass_rates)*100:5.1f}% "
                  f"| resampled_skips={resampled_skips} | kl={sum(accepted_kls)/len(accepted_kls):.4f} "
                  f"| {now - last_log:.1f}s")
            last_log = now

        if effective % 25 == 0:
            ck = {"step": effective, "config": asdict(cfg), "model": policy.state_dict(), "val_loss": 0.0}
            torch.save(ck, args.ckpt_dir / f"step_{effective:05d}.pt")
            torch.save(ck, args.ckpt_dir / "latest.pt")

    final = {"step": effective, "config": asdict(cfg), "model": policy.state_dict(), "val_loss": 0.0}
    torch.save(final, args.ckpt_dir / "best.pt")
    torch.save(final, args.ckpt_dir / "latest.pt")

    summary = {
        "effective_steps": effective,
        "resampled_skips": resampled_skips,
        "total_rollout_groups": total_attempts,
        "mean_pass_rate": sum(accepted_pass_rates) / len(accepted_pass_rates),
        "overall_rollout_pass_rate": sum(all_pass_rates) / len(all_pass_rates),
        "mean_kl": sum(accepted_kls) / len(accepted_kls),
        "elapsed_s": time.perf_counter() - t0,
        "records": records,
    }
    (args.ckpt_dir / "grpo_metrics.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"[DONE] effective_steps={effective} | resampled_skips={resampled_skips} | "
          f"mean_pass_rate={summary['mean_pass_rate']*100:.1f}% | "
          f"overall_rollout_pass_rate={summary['overall_rollout_pass_rate']*100:.1f}% | "
          f"kl={summary['mean_kl']:.4f} | groups={total_attempts} | {summary['elapsed_s']:.1f}s")
    print(f"[DONE] Saved DAPO-GRPO checkpoint -> {args.ckpt_dir / 'best.pt'}")


if __name__ == "__main__":
    main()
