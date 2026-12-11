"""Unit tests verifying strict causality (zero future-token leakage) for Looped Pure-CNN v3."""

import torch
from model import CausalConvLLM, ConvLLMConfig


def test_forward_causality() -> None:
    torch.manual_seed(42)
    cfg = ConvLLMConfig(
        vocab_size=256,
        d_model=64,
        ffn_hidden=128,
        kernel_size=5,
        prelude_dilations=(1, 2),
        core_dilations=(1, 2, 4, 8),
        coda_dilations=(1, 1),
    )
    model = CausalConvLLM(cfg).eval()

    x1 = torch.randint(0, cfg.vocab_size, (2, 64))
    x2 = x1.clone()
    split_pos = 31
    x2[:, split_pos:] = torch.randint(0, cfg.vocab_size, (2, 64 - split_pos))

    with torch.no_grad():
        logits1, _ = model(x1, n_loops=4)
        logits2, _ = model(x2, n_loops=4)

    max_diff = (logits1[:, :split_pos, :] - logits2[:, :split_pos, :]).abs().max().item()
    assert max_diff == 0.0, f"Causal leakage detected! max_diff={max_diff}"
    print(f"[PASS] Forward causality verified (K=4, max_diff={max_diff:.1e})")


def test_gradient_causality() -> None:
    torch.manual_seed(123)
    cfg = ConvLLMConfig(
        vocab_size=256,
        d_model=64,
        ffn_hidden=128,
        kernel_size=5,
        prelude_dilations=(1, 2),
        core_dilations=(1, 2, 4, 8),
        coda_dilations=(1, 1),
    )
    model = CausalConvLLM(cfg).train()

    x = torch.randint(0, cfg.vocab_size, (1, 48))
    emb = model.tok_emb(x).detach().requires_grad_(True)
    logits = model.forward_from_embeddings(emb, n_loops=4)

    target_t = 20
    logits[0, target_t].sum().backward()
    future_grad = emb.grad[0, target_t + 1 :].abs().max().item()
    assert future_grad == 0.0, f"Gradient leakage from future tokens! max_grad={future_grad}"
    print(f"[PASS] Gradient causality verified (K=4, future_grad={future_grad:.1e})")


def test_parameter_count() -> None:
    cfg = ConvLLMConfig()
    model = CausalConvLLM(cfg)
    n_params = model.num_parameters()
    print(f"[INFO] Looped Pure-CNN v3 parameters: {n_params:,} ({n_params / 1e6:.2f}M)")


if __name__ == "__main__":
    test_forward_causality()
    test_gradient_causality()
    test_parameter_count()
