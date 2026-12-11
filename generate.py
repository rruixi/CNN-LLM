"""Generate text from a trained CausalConvLLM checkpoint."""

import argparse
from pathlib import Path
from tokenizers import Tokenizer
import torch

from model import CausalConvLLM, ConvLLMConfig


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=Path, default=Path("checkpoints/best.pt"))
    parser.add_argument("--tokenizer-path", type=Path, default=Path("tokenizer.json"))
    parser.add_argument("--prompt", type=str, default="丰川祥子")
    parser.add_argument("--max-new-tokens", type=int, default=160)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=40)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.ckpt, map_location=device, weights_only=True)
    cfg = ConvLLMConfig(**ckpt["config"])
    model = CausalConvLLM(cfg).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    tokenizer = Tokenizer.from_file(str(args.tokenizer_path))
    ids = tokenizer.encode(args.prompt).ids
    idx = torch.tensor([ids], dtype=torch.long, device=device)
    out = model.generate(
        idx,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
        eos_token_id=tokenizer.token_to_id("<|endoftext|>"),
    )
    print(tokenizer.decode(out[0].tolist()))


if __name__ == "__main__":
    main()
