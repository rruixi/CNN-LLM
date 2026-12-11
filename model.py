"""Looped Pure-CNN (57.34M flagship): Recurrent-Depth Multi-Scale Gated Causal Conv LLM.

Macro topology: Prelude(2) -> Core(6 shared, d=1,2,4,8,16,32) x K -> Coda(2)
Parameters: 57.34M | Effective depth: 22 @K=3 (28 @K=4) | RF: 1165 @K=3 (>= 1024 ctx)
"""

from dataclasses import dataclass
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class ConvLLMConfig:
    vocab_size: int = 16384
    d_model: int = 640
    ffn_hidden: int = 1792
    kernel_size: int = 7
    prelude_dilations: tuple[int, ...] = (1, 2)
    core_dilations: tuple[int, ...] = (1, 2, 4, 8, 16, 32)
    coda_dilations: tuple[int, ...] = (1, 1)
    max_loops: int = 4
    train_loop_min: int = 2
    train_loop_max: int = 4
    loop_drop: float = 0.05
    max_seq_len: int = 1024
    dropout: float = 0.0
    norm_eps: float = 1e-6
    layer_scale_init: float | None = None


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Match weight dtype to input (BF16) to stay on the fused cuDNN/PyTorch fast path
        return F.rms_norm(x, (x.shape[-1],), self.weight.to(x.dtype), self.eps)


class MultiScaleGatedCausalConv1d(nn.Module):
    """Pure-CNN causal block: dilated depthwise conv + dense local k=3 branch + conv-gated modulation."""

    def __init__(self, d_model: int, kernel_size: int, dilation: int = 1, dropout: float = 0.0):
        super().__init__()
        self.left_pad = (kernel_size - 1) * dilation
        self.local_pad = 2

        self.in_proj = nn.Linear(d_model, 2 * d_model, bias=False)
        self.dw_conv = nn.Conv1d(
            d_model, d_model, kernel_size, dilation=dilation, groups=d_model, bias=True
        )
        self.local_conv = nn.Conv1d(
            d_model, d_model, 3, dilation=1, groups=d_model, bias=False
        )
        self.gate_conv = nn.Conv1d(
            d_model, d_model, 3, dilation=1, groups=d_model, bias=True
        )
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        u, gate = self.in_proj(x).chunk(2, dim=-1)
        u_t = u.transpose(1, 2)
        g_t = gate.transpose(1, 2)

        u_main = self.dw_conv(F.pad(u_t, (self.left_pad, 0)))
        u_local = self.local_conv(F.pad(u_t, (self.local_pad, 0)))
        g_ctx = self.gate_conv(F.pad(g_t, (self.local_pad, 0)))

        y = (u_main + u_local) * F.silu(g_ctx)
        return self.dropout(self.out_proj(y.transpose(1, 2)))


class SwiGLUFFN(nn.Module):
    def __init__(self, d_model: int, hidden_dim: int, dropout: float = 0.0):
        super().__init__()
        self.w12 = nn.Linear(d_model, 2 * hidden_dim, bias=False)
        self.w3 = nn.Linear(hidden_dim, d_model, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a, b = self.w12(x).chunk(2, dim=-1)
        return self.dropout(self.w3(F.silu(a) * b))


class ConvBlock(nn.Module):
    """Pre-Norm + LayerScale block with optional zero-init per-loop FiLM modulation."""

    def __init__(
        self,
        d_model: int,
        kernel_size: int,
        dilation: int,
        n_steps: int,
        ls_init: float,
        norm_eps: float,
        ffn_hidden: int,
        dropout: float,
    ):
        super().__init__()
        self.norm_conv = RMSNorm(d_model, norm_eps)
        self.conv = MultiScaleGatedCausalConv1d(d_model, kernel_size, dilation, dropout)
        self.norm_ffn = RMSNorm(d_model, norm_eps)
        self.ffn = SwiGLUFFN(d_model, ffn_hidden, dropout)

        self.ls_conv = nn.Parameter(torch.full((d_model,), ls_init))
        self.ls_ffn = nn.Parameter(torch.full((d_model,), ls_init))
        self.step_film = nn.Parameter(torch.zeros(n_steps, d_model)) if n_steps > 1 else None

    def forward(self, x: torch.Tensor, step: int = 0) -> torch.Tensor:
        h = self.norm_conv(x)
        if self.step_film is not None:
            h = h * (1.0 + self.step_film[step].to(h.dtype))
        x = x + self.ls_conv.to(x.dtype) * self.conv(h)
        x = x + self.ls_ffn.to(x.dtype) * self.ffn(self.norm_ffn(x))
        return x


class CausalConvLLM(nn.Module):
    def __init__(self, cfg: ConvLLMConfig):
        super().__init__()
        self.cfg = cfg
        d = cfg.d_model
        l_eff = (
            len(cfg.prelude_dilations)
            + len(cfg.core_dilations) * cfg.train_loop_max
            + len(cfg.coda_dilations)
        )
        ls_init = cfg.layer_scale_init if cfg.layer_scale_init is not None else 1.0 / math.sqrt(2.0 * l_eff)

        def make_stage(dilations: tuple[int, ...], n_steps: int) -> nn.ModuleList:
            return nn.ModuleList([
                ConvBlock(d, cfg.kernel_size, dl, n_steps, ls_init, cfg.norm_eps, cfg.ffn_hidden, cfg.dropout)
                for dl in dilations
            ])

        self.tok_emb = nn.Embedding(cfg.vocab_size, d)
        self.prelude = make_stage(cfg.prelude_dilations, 1)
        self.core = make_stage(cfg.core_dilations, cfg.max_loops)
        self.coda = make_stage(cfg.coda_dilations, 1)
        self.inject = nn.Parameter(
            torch.stack([torch.full((d,), 1.0 / (k + 1)) for k in range(cfg.max_loops)], dim=0)
        )
        self.logit_bias = nn.Parameter(torch.zeros(cfg.vocab_size))
        self.norm_f = RMSNorm(d, cfg.norm_eps)
        self.lm_head = nn.Linear(d, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight

        self._init_weights()

    def _init_weights(self) -> None:
        for name, module in self.named_modules():
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
            elif isinstance(module, nn.Conv1d):
                if name.endswith(("dw_conv", "gate_conv")):
                    nn.init.zeros_(module.weight)
                    with torch.no_grad():
                        module.weight[:, 0, -1] = 1.0
                else:
                    nn.init.normal_(module.weight, mean=0.0, std=0.1)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 1.0 if name.endswith("gate_conv") else 0.0)

    def _sample_k(self) -> int:
        if not self.training:
            return self.cfg.train_loop_max
        if self.cfg.loop_drop > 0.0 and torch.rand(()).item() < self.cfg.loop_drop:
            return 0
        return int(torch.randint(self.cfg.train_loop_min, self.cfg.train_loop_max + 1, (1,)).item())

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward_from_embeddings(self, x0: torch.Tensor, n_loops: int | None = None) -> torch.Tensor:
        for blk in self.prelude:
            x0 = blk(x0, 0)

        k_loops = self._sample_k() if n_loops is None else int(n_loops)
        h = x0
        for k in range(k_loops):
            s = min(k, self.cfg.max_loops - 1)
            for blk in self.core:
                h = blk(h, s)
            h = h + self.inject[s].to(h.dtype) * x0

        for blk in self.coda:
            h = blk(h, 0)
        return self.lm_head(self.norm_f(h)) + self.logit_bias.to(h.dtype)

    def forward(
        self,
        input_ids: torch.Tensor,
        targets: torch.Tensor | None = None,
        n_loops: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        x0 = self.tok_emb(input_ids)
        logits = self.forward_from_embeddings(x0, n_loops=n_loops)

        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 128,
        temperature: float = 0.8,
        top_k: int = 40,
        repetition_penalty: float = 1.15,
        n_loops: int | None = None,
        eos_token_id: int | None = None,
    ) -> torch.Tensor:
        was_training = self.training
        self.eval()
        try:
            for _ in range(max_new_tokens):
                idx_cond = input_ids[:, -self.cfg.max_seq_len :]
                logits, _ = self(idx_cond, n_loops=n_loops)
                logits = logits[:, -1, :]

                if repetition_penalty != 1.0:
                    recent = idx_cond[:, -64:]
                    for b in range(logits.size(0)):
                        seen = torch.unique(recent[b])
                        scores = logits[b, seen]
                        logits[b, seen] = torch.where(
                            scores < 0, scores * repetition_penalty, scores / repetition_penalty
                        )

                logits = logits / max(temperature, 1e-5)
                if top_k is not None and top_k > 0:
                    v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                    logits[logits < v[:, [-1]]] = float("-inf")
                probs = F.softmax(logits, dim=-1)
                next_token = torch.multinomial(probs, num_samples=1)
                input_ids = torch.cat([input_ids, next_token], dim=1)
                if eos_token_id is not None and (next_token == eos_token_id).all():
                    break
            return input_ids
        finally:
            self.train(was_training)
