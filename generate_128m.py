"""Standalone CLI text generation for Hybrid-128M-Base (8K, K=3)."""

from __future__ import annotations

import argparse
from pathlib import Path
from tokenizers import Tokenizer
import torch
import torch.nn.functional as F

from model_hybrid_128m import Hybrid128MConfig, Hybrid128MLoopedLLM


@torch.no_grad()
def generate(
    model: Hybrid128MLoopedLLM,
    tok: Tokenizer,
    prompt: str,
    device: torch.device,
    max_new_tokens: int = 160,
    temperature: float = 0.7,
    top_k: int = 40,
    repetition_penalty: float = 1.12,
    n_loops: int = 3,
) -> str:
    bos_id = tok.token_to_id("<|bos|>")
    eos_id = tok.token_to_id("<|endoftext|>")
    ids = [bos_id] + tok.encode(prompt).ids
    x = torch.tensor([ids], dtype=torch.long, device=device)
    gen: list[int] = []

    for _ in range(max_new_tokens):
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            logits, _ = model(x, targets=None, n_loops=n_loops)
        l = logits[0, -1].float()
        if repetition_penalty > 1.0 and gen:
            for tid in set(gen[-64:]):
                l[tid] = l[tid] / repetition_penalty if l[tid] > 0 else l[tid] * repetition_penalty
        if temperature <= 0.0:
            nxt = int(l.argmax(dim=-1).item())
        else:
            l = l / temperature
            if top_k > 0:
                v, _ = torch.topk(l, min(top_k, l.size(-1)))
                l[l < v[-1]] = float("-inf")
            probs = F.softmax(l, dim=-1)
            nxt = int(torch.multinomial(probs, 1).item())
        if nxt == eos_id:
            break
        gen.append(nxt)
        x = torch.cat([x, torch.tensor([[nxt]], dtype=torch.long, device=device)], dim=1)
    return tok.decode(gen)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=Path, default=Path("best.pt"))
    parser.add_argument("--tokenizer-path", type=Path, default=Path("tokenizer_bilingual_32k.json"))
    parser.add_argument("--prompt", type=str, default="人工智能正在改变现代医疗，")
    parser.add_argument("--max-new-tokens", type=int, default=160)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--repetition-penalty", type=float, default=1.12)
    parser.add_argument("--n-loops", type=int, default=3)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.ckpt, map_location=device, weights_only=True)
    cfg = Hybrid128MConfig(**ckpt["config"])
    cfg.grad_checkpoint = False
    model = Hybrid128MLoopedLLM(cfg).to(device).eval()
    model.load_state_dict(ckpt["model"])

    tok = Tokenizer.from_file(str(args.tokenizer_path))
    out = generate(
        model, tok, args.prompt, device,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
        repetition_penalty=args.repetition_penalty,
        n_loops=args.n_loops,
    )
    print(args.prompt + out)


if __name__ == "__main__":
    main()
