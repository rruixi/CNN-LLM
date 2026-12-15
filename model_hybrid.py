"""Hybrid Looped Conv-Attn LLM (57M, 4K context): 5:1 Recurrent-Depth Multi-Scale Conv + GQA RoPE Attention.

Macro topology:
  Prelude(2 Conv, d=1,2)
  -> Core(5 Conv d=1,2,4,8,16 + 1 GQA+RoPE Global Causal Attention) x K
  -> Coda(2 Conv, d=1,1)

Parameters: ~57M (d_model=640, ffn_hidden=1792, vocab_size=16384, weight tying)
"""

from dataclasses import dataclass
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


@dataclass
class HybridLLMConfig:
    vocab_size: int = 16384
    d_model: int = 640
    ffn_hidden: int = 1792
    kernel_size: int = 7
    prelude_dilations: tuple[int, ...] = (1, 2)
    core_dilations: tuple[int, ...] = (1, 2, 4, 8, 16)
    coda_dilations: tuple[int, ...] = (1, 1)
    n_heads: int = 10
    n_kv_heads: int = 2
    head_dim: int = 64
    rope_theta: float = 50000.0
    max_loops: int = 4
    train_loop_min: int = 2
    train_loop_max: int = 3
    loop_drop: float = 0.05
    max_seq_len: int = 4096
    dropout: float = 0.0
    norm_eps: float = 1e-6
    layer_scale_init: float | None = None
    grad_checkpoint: bool = False


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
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
    """Pre-Norm + LayerScale Conv block with optional zero-init per-loop FiLM modulation."""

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


def _build_rope_cache(
    seq_len: int, head_dim: int, theta: float, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim))
    t = torch.arange(seq_len, device=device, dtype=torch.float32)
    freqs = torch.outer(t, inv_freq)  # (T, D/2)
    cos = freqs.cos()[None, None, :, :]  # (1, 1, T, D/2)
    sin = freqs.sin()[None, None, :, :]  # (1, 1, T, D/2)
    return cos, sin


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: (B, H, T, D), cos/sin: (1, 1, T, D/2)
    x1, x2 = x[..., 0::2], x[..., 1::2]
    c = cos.to(x.dtype)
    s = sin.to(x.dtype)
    out = torch.stack((x1 * c - x2 * s, x1 * s + x2 * c), dim=-1)
    return out.flatten(-2)


class GQACausalAttention(nn.Module):
    """Grouped-Query Causal Self-Attention with RoPE and SDPA fast path."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        n_kv_heads: int,
        head_dim: int,
        rope_theta: float = 50000.0,
        max_seq_len: int = 4096,
        dropout: float = 0.0,
    ):
        super().__init__()
        assert n_heads % n_kv_heads == 0, "n_heads must be divisible by n_kv_heads"
        assert n_heads * head_dim == d_model, "n_heads * head_dim must equal d_model"
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.head_dim = head_dim
        self.n_rep = n_heads // n_kv_heads
        self.rope_theta = rope_theta
        self.dropout_p = dropout

        self.q_proj = nn.Linear(d_model, n_heads * head_dim, bias=False)
        self.k_proj = nn.Linear(d_model, n_kv_heads * head_dim, bias=False)
        self.v_proj = nn.Linear(d_model, n_kv_heads * head_dim, bias=False)
        self.o_proj = nn.Linear(n_heads * head_dim, d_model, bias=False)
        self.resid_dropout = nn.Dropout(dropout)

        cos, sin = _build_rope_cache(max_seq_len, head_dim, rope_theta, torch.device("cpu"))
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

    def _get_rope(self, seq_len: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        if seq_len <= self.rope_cos.size(2):
            return self.rope_cos[:, :, :seq_len, :], self.rope_sin[:, :, :seq_len, :]
        cos, sin = _build_rope_cache(seq_len, self.head_dim, self.rope_theta, device)
        self.rope_cos = cos
        self.rope_sin = sin
        return cos, sin

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, _ = x.shape
        q = self.q_proj(x).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)

        cos, sin = self._get_rope(seq_len, x.device)
        q = _apply_rope(q, cos, sin)
        k = _apply_rope(k, cos, sin)

        if self.n_rep > 1:
            k = k.repeat_interleave(self.n_rep, dim=1)
            v = v.repeat_interleave(self.n_rep, dim=1)

        y = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=None,
            dropout_p=self.dropout_p if self.training else 0.0,
            is_causal=True,
        )
        y = y.transpose(1, 2).contiguous().view(bsz, seq_len, self.n_heads * self.head_dim)
        return self.resid_dropout(self.o_proj(y))


class AttnBlock(nn.Module):
    """Pre-Norm + LayerScale GQA Attention block with optional zero-init per-loop FiLM modulation."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        n_kv_heads: int,
        head_dim: int,
        rope_theta: float,
        max_seq_len: int,
        n_steps: int,
        ls_init: float,
        norm_eps: float,
        ffn_hidden: int,
        dropout: float,
    ):
        super().__init__()
        self.norm_attn = RMSNorm(d_model, norm_eps)
        self.attn = GQACausalAttention(
            d_model=d_model,
            n_heads=n_heads,
            n_kv_heads=n_kv_heads,
            head_dim=head_dim,
            rope_theta=rope_theta,
            max_seq_len=max_seq_len,
            dropout=dropout,
        )
        self.norm_ffn = RMSNorm(d_model, norm_eps)
        self.ffn = SwiGLUFFN(d_model, ffn_hidden, dropout)

        self.ls_attn = nn.Parameter(torch.full((d_model,), ls_init))
        self.ls_ffn = nn.Parameter(torch.full((d_model,), ls_init))
        self.step_film = nn.Parameter(torch.zeros(n_steps, d_model)) if n_steps > 1 else None

    def forward(self, x: torch.Tensor, step: int = 0) -> torch.Tensor:
        h = self.norm_attn(x)
        if self.step_film is not None:
            h = h * (1.0 + self.step_film[step].to(h.dtype))
        x = x + self.ls_attn.to(x.dtype) * self.attn(h)
        x = x + self.ls_ffn.to(x.dtype) * self.ffn(self.norm_ffn(x))
        return x


class HybridLoopedLLM(nn.Module):
    def __init__(self, cfg: HybridLLMConfig):
        super().__init__()
        self.cfg = cfg
        d = cfg.d_model
        core_depth = len(cfg.core_dilations) + 1  # 5 Conv + 1 GQA Attn
        l_eff = len(cfg.prelude_dilations) + core_depth * cfg.train_loop_max + len(cfg.coda_dilations)
        ls_init = cfg.layer_scale_init if cfg.layer_scale_init is not None else 1.0 / math.sqrt(2.0 * l_eff)

        def make_conv_stage(dilations: tuple[int, ...], n_steps: int) -> nn.ModuleList:
            return nn.ModuleList([
                ConvBlock(d, cfg.kernel_size, dl, n_steps, ls_init, cfg.norm_eps, cfg.ffn_hidden, cfg.dropout)
                for dl in dilations
            ])

        self.tok_emb = nn.Embedding(cfg.vocab_size, d)
        self.prelude = make_conv_stage(cfg.prelude_dilations, 1)

        core_blocks: list[nn.Module] = [
            ConvBlock(d, cfg.kernel_size, dl, cfg.max_loops, ls_init, cfg.norm_eps, cfg.ffn_hidden, cfg.dropout)
            for dl in cfg.core_dilations
        ]
        core_blocks.append(
            AttnBlock(
                d_model=d,
                n_heads=cfg.n_heads,
                n_kv_heads=cfg.n_kv_heads,
                head_dim=cfg.head_dim,
                rope_theta=cfg.rope_theta,
                max_seq_len=cfg.max_seq_len,
                n_steps=cfg.max_loops,
                ls_init=ls_init,
                norm_eps=cfg.norm_eps,
                ffn_hidden=cfg.ffn_hidden,
                dropout=cfg.dropout,
            )
        )
        self.core = nn.ModuleList(core_blocks)
        self.coda = make_conv_stage(cfg.coda_dilations, 1)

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

    def _run_core_step(self, h: torch.Tensor, x0: torch.Tensor, s: int) -> torch.Tensor:
        for blk in self.core:
            h = blk(h, s)
        return h + self.inject[s].to(h.dtype) * x0

    def forward_from_embeddings(self, x0: torch.Tensor, n_loops: int | None = None) -> torch.Tensor:
        for blk in self.prelude:
            x0 = blk(x0, 0)

        k_loops = self._sample_k() if n_loops is None else int(n_loops)
        h = x0
        use_ckpt = self.cfg.grad_checkpoint and self.training and torch.is_grad_enabled()
        for k in range(k_loops):
            s = min(k, self.cfg.max_loops - 1)
            if use_ckpt:
                h = checkpoint(self._run_core_step, h, x0, s, use_reentrant=False)
            else:
                h = self._run_core_step(h, x0, s)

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
