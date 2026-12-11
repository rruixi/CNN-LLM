"""Interactive multi-turn CLI chat for Looped Pure-CNN LLM."""

import argparse
from pathlib import Path
from tokenizers import Tokenizer
import torch

from model import CausalConvLLM, ConvLLMConfig


def main() -> None:
    parser = argparse.ArgumentParser(description="Interactive CLI chat with Looped Pure-CNN")
    parser.add_argument("--ckpt", type=Path, default=Path("checkpoints_57m_chat/best.pt"))
    parser.add_argument("--tokenizer-path", type=Path, default=Path("tokenizer_750m_16k.json"))
    parser.add_argument("--n-loops", type=int, default=3)
    parser.add_argument("--max-new-tokens", type=int, default=160)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--repetition-penalty", type=float, default=1.15)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.ckpt, map_location=device, weights_only=True)
    cfg = ConvLLMConfig(**ckpt["config"])
    model = CausalConvLLM(cfg).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    tok = Tokenizer.from_file(str(args.tokenizer_path))
    bos_id = tok.token_to_id("<|bos|>")
    eos_id = tok.token_to_id("<|endoftext|>")

    print(f"Loaded {args.ckpt} ({model.num_parameters() / 1e6:.2f}M, K={args.n_loops}, ctx={cfg.max_seq_len})")
    print("Type your message (or '/clear' to reset history, '/quit' to exit).\n")

    history: list[tuple[str, str]] = []
    while True:
        try:
            user_msg = input("你：").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n再见！")
            break
        if not user_msg:
            continue
        if user_msg in ("/quit", "/exit", "exit", "quit"):
            print("再见！")
            break
        if user_msg == "/clear":
            history.clear()
            print("[已清空对话历史]\n")
            continue

        # Keep recent turns within context budget
        turns = history[-3:]
        prompt = ""
        for u, a in turns:
            prompt += f"用户：{u}\n助手：{a}\n"
        prompt += f"用户：{user_msg}\n助手："

        prompt_ids = ([bos_id] if bos_id is not None else []) + tok.encode(prompt).ids
        idx = torch.tensor([prompt_ids[-cfg.max_seq_len :]], dtype=torch.long, device=device)

        out = model.generate(
            idx,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
            repetition_penalty=args.repetition_penalty,
            n_loops=args.n_loops,
            eos_token_id=eos_id,
        )
        gen_ids = out[0, idx.size(1) :].tolist()
        if eos_id in gen_ids:
            gen_ids = gen_ids[: gen_ids.index(eos_id)]
        reply = tok.decode(gen_ids).strip()
        if "\n用户：" in reply:
            reply = reply.split("\n用户：", 1)[0].strip()

        print(f"助手：{reply}\n")
        history.append((user_msg, reply))


if __name__ == "__main__":
    main()
