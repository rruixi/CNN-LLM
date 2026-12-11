"""GRPO (Group Relative Policy Optimization) with Verifiable Python Execution Rewards (RLVR)
for our 57.34M Looped Pure-CNN on a single RTX 5070 Ti.

Algorithm:
- For each coding prompt q, sample G completions {y_1, ..., y_G} from the current policy.
- Execute each completion against deterministic Python unit tests to get verifiable reward r_i in [0, 1.3].
- Compute group-relative advantage: A_i = (r_i - mean(r)) / (std(r) + 1e-6).
- Update policy (Coda + norm_f + logit_bias by default) with GRPO objective + KL penalty to frozen ref.
"""

import argparse
from dataclasses import asdict
import random
import re
from pathlib import Path
import time
from tokenizers import Tokenizer
import torch
import torch.nn.functional as F

from model import CausalConvLLM, ConvLLMConfig


# Verifiable Python coding tasks (prompt, fn_name, assert_stmt)
GRPO_TASKS = [
    ("请用Python写一个函数 add(a, b)，返回两个数的和。", "add", "assert add(2, 3) == 5 and add(-4, 1) == -3"),
    ("请用Python写一个函数 sub(a, b)，返回 a 减去 b 的差。", "sub", "assert sub(9, 4) == 5 and sub(1, 6) == -5"),
    ("请用Python写一个函数 mul(a, b)，返回两个数的乘积。", "mul", "assert mul(3, 5) == 15 and mul(0, 7) == 0"),
    ("请用Python写一个函数 square(x)，返回 x 的平方。", "square", "assert square(5) == 25 and square(-2) == 4"),
    ("请用Python写一个函数 cube(x)，返回 x 的立方。", "cube", "assert cube(2) == 8 and cube(-3) == -27"),
    ("请用Python写一个函数 is_even(n)，判断整数 n 是否为偶数，返回布尔值。", "is_even", "assert is_even(6) is True and is_even(9) is False"),
    ("请用Python写一个函数 is_odd(n)，判断整数 n 是否为奇数，返回布尔值。", "is_odd", "assert is_odd(7) is True and is_odd(4) is False"),
    ("请用Python写一个函数 abs_val(x)，返回 x 的绝对值。", "abs_val", "assert abs_val(-8) == 8 and abs_val(3) == 3"),
    ("请用Python写一个函数 max_two(a, b)，返回两个数中较大的那个。", "max_two", "assert max_two(4, 9) == 9 and max_two(12, 3) == 12"),
    ("请用Python写一个函数 min_two(a, b)，返回两个数中较小的那个。", "min_two", "assert min_two(4, 9) == 4 and min_two(12, 3) == 3"),
    ("请用Python写一个函数 find_max(nums)，返回列表 nums 中的最大值。", "find_max", "assert find_max([2, 8, 1]) == 8"),
    ("请用Python写一个函数 find_min(nums)，返回列表 nums 中的最小值。", "find_min", "assert find_min([5, 2, 9]) == 2"),
    ("请用Python写一个函数 sum_list(nums)，返回列表 nums 中所有数字的和。", "sum_list", "assert sum_list([1, 2, 3]) == 6 and sum_list([]) == 0"),
    ("请用Python写一个函数 avg_list(nums)，返回非空列表 nums 的平均值。", "avg_list", "assert abs(avg_list([2, 4, 6]) - 4.0) < 1e-6"),
    ("请用Python写一个函数 reverse_str(s)，返回反转后的字符串。", "reverse_str", 'assert reverse_str("abc") == "cba"'),
    ("请用Python写一个函数 str_len(s)，返回字符串 s 的长度。", "str_len", 'assert str_len("abcd") == 4 and str_len("") == 0'),
    ("请用Python写一个函数 to_upper(s)，将字符串 s 全部转为大写并返回。", "to_upper", 'assert to_upper("hi") == "HI"'),
    ("请用Python写一个函数 to_lower(s)，将字符串 s 全部转为小写并返回。", "to_lower", 'assert to_lower("HI") == "hi"'),
    ("请用Python写一个函数 is_palin(s)，判断字符串 s 是否为回文串，返回布尔值。", "is_palin", 'assert is_palin("aba") is True and is_palin("ab") is False'),
    ("请用Python写一个函数 fact(n)，返回非负整数 n 的阶乘。", "fact", "assert fact(0) == 1 and fact(5) == 120"),
]


def extract_code(text: str) -> str:
    m = re.search(r"```(?:python)?\s*(.*?)```", text, re.S)
    code = m.group(1) if m else text
    idx = code.find("def ")
    if idx != -1:
        code = code[idx:]
    lines = []
    for line in code.splitlines():
        if lines and line and not line.startswith((" ", "\t", "def ", "return", "if ", "else", "elif", "for ", "while ", "import ", "#")):
            break
        lines.append(line)
    return "\n".join(lines)


def compute_reward(text: str, fn_name: str, test_stmt: str, stopped_eos: bool) -> tuple[float, bool]:
    """Verifiable reward: +1.0 unit-test pass, +0.2 valid syntax, +0.1 clean format/EOS."""
    reward = 0.0
    if "def " in text and stopped_eos:
        reward += 0.1
    code = extract_code(text)
    if not code.strip():
        return reward, False

    ns: dict = {}
    try:
        exec(code, ns, ns)
        reward += 0.2  # compiles and defines cleanly
    except Exception:
        return reward, False

    try:
        if fn_name not in ns:
            funcs = [v for k, v in ns.items() if callable(v) and not k.startswith("__")]
            if funcs:
                ns[fn_name] = funcs[0]
        exec(test_stmt, ns, ns)
        return reward + 1.0, True
    except Exception:
        return reward, False


def completion_token_logprobs(
    model: CausalConvLLM,
    full_ids: torch.Tensor,
    prompt_len: int,
    n_loops: int,
    use_bf16: bool,
) -> torch.Tensor:
    """Return per-token log-probabilities for completion tokens [prompt_len : T]."""
    with torch.amp.autocast(device_type=full_ids.device.type, dtype=torch.bfloat16, enabled=use_bf16):
        logits, _ = model(full_ids[:, :-1], n_loops=n_loops)
    log_probs = F.log_softmax(logits.float(), dim=-1)
    targets = full_ids[:, 1:]
    tok_lp = log_probs.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    return tok_lp[:, prompt_len - 1 :]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--init-from", type=Path, default=Path("checkpoints_57m_chat_v3/best.pt"))
    parser.add_argument("--tokenizer-path", type=Path, default=Path("tokenizer_750m_16k.json"))
    parser.add_argument("--ckpt-dir", type=Path, default=Path("checkpoints_57m_grpo"))
    parser.add_argument("--steps", type=int, default=60)
    parser.add_argument("--group-size", type=int, default=6)
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--kl-beta", type=float, default=0.04)
    parser.add_argument("--n-loops", type=int, default=3)
    parser.add_argument("--coda-only", action="store_true", default=True)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    tok = Tokenizer.from_file(str(args.tokenizer_path))
    bos_id = tok.token_to_id("<|bos|>")
    eos_id = tok.token_to_id("<|endoftext|>")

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
    print(f"[GRPO] Loaded {args.init_from} ({policy.num_parameters()/1e6:.2f}M) | trainable={trainable:,} | G={args.group_size} | beta={args.kl_beta}")

    optimizer = torch.optim.AdamW([p for p in policy.parameters() if p.requires_grad], lr=args.lr, betas=(0.9, 0.95), weight_decay=0.0)
    args.ckpt_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(42)

    recent_pass = []
    recent_reward = []
    t0 = time.perf_counter()

    for step in range(1, args.steps + 1):
        q, fn_name, test_stmt = rng.choice(GRPO_TASKS)
        prompt_ids = [bos_id] + tok.encode(f"用户：{q}\n助手：").ids
        prompt_len = len(prompt_ids)

        # 1. Rollout G completions from current policy
        policy.eval()
        idx = torch.tensor([prompt_ids] * args.group_size, dtype=torch.long, device=device)
        with torch.no_grad():
            rollouts = policy.generate(
                idx,
                max_new_tokens=args.max_new_tokens,
                temperature=0.85,
                top_k=40,
                repetition_penalty=1.05,
                n_loops=args.n_loops,
                eos_token_id=eos_id,
            )

        rewards = []
        passes = []
        valid_seqs = []
        for g in range(args.group_size):
            comp_ids = rollouts[g, prompt_len:].tolist()
            stopped = eos_id in comp_ids
            if stopped:
                comp_ids = comp_ids[: comp_ids.index(eos_id) + 1]
            text = tok.decode(comp_ids).replace("<|endoftext|>", "").strip()
            r, ok = compute_reward(text, fn_name, test_stmt, stopped)
            rewards.append(r)
            passes.append(1.0 if ok else 0.0)
            valid_seqs.append(prompt_ids + comp_ids)

        recent_pass.append(sum(passes) / len(passes))
        recent_reward.append(sum(rewards) / len(rewards))

        r_tensor = torch.tensor(rewards, dtype=torch.float32, device=device)
        std = r_tensor.std()
        if std.item() < 1e-6:
            # All G rollouts got identical reward -> zero advantage, skip update
            if step % 10 == 0:
                print(f"step {step:3d}/{args.steps} | task={fn_name:11s} | mean_r={r_tensor.mean():.2f} | pass={sum(passes)/len(passes)*100:4.0f}% | (zero-var skip)")
            continue

        adv = (r_tensor - r_tensor.mean()) / (std + 1e-6)

        # 2. GRPO policy gradient + KL penalty to frozen ref
        policy.train()
        optimizer.zero_grad(set_to_none=True)
        total_loss = torch.zeros((), device=device)
        total_kl = 0.0

        for g in range(args.group_size):
            seq = torch.tensor([valid_seqs[g]], dtype=torch.long, device=device)
            if seq.size(1) <= prompt_len:
                continue
            pol_lp = completion_token_logprobs(policy, seq, prompt_len, args.n_loops, use_bf16)
            with torch.no_grad():
                ref_lp = completion_token_logprobs(ref, seq, prompt_len, args.n_loops, use_bf16)

            # Schulman k3 KL estimator: exp(ref - pol) - (ref - pol) - 1 >= 0
            log_ratio = ref_lp - pol_lp
            kl = (torch.exp(log_ratio.clamp(-10, 10)) - log_ratio - 1.0).mean()
            pg_loss = -(adv[g] * pol_lp.mean())
            loss_g = (pg_loss + args.kl_beta * kl) / args.group_size
            loss_g.backward()
            total_loss += loss_g.detach()
            total_kl += kl.item() / args.group_size

        torch.nn.utils.clip_grad_norm_([p for p in policy.parameters() if p.requires_grad], 1.0)
        optimizer.step()

        if step % 10 == 0 or step == 1:
            dt = time.perf_counter() - t0
            avg_p = sum(recent_pass[-10:]) / len(recent_pass[-10:]) * 100
            avg_r = sum(recent_reward[-10:]) / len(recent_reward[-10:])
            print(
                f"step {step:3d}/{args.steps} | task={fn_name:11s} | "
                f"rollout_pass(10)={avg_p:5.1f}% | mean_r={avg_r:.2f} | kl={total_kl:.4f} | {dt:.1f}s"
            )
            t0 = time.perf_counter()

    out_ckpt = {"step": args.steps, "config": asdict(cfg), "model": policy.state_dict(), "val_loss": 0.0}
    torch.save(out_ckpt, args.ckpt_dir / "best.pt")
    print(f"[DONE] Saved GRPO checkpoint -> {args.ckpt_dir / 'best.pt'}")


if __name__ == "__main__":
    main()
