"""128M 4K Hybrid Looped Conv-Attn LLM Prototype: 2 + (4 + 1 + 10 + 1) * K + (3 + 1).

Terminology:
  - ins (Instrumental): Multi-Scale Gated Causal Conv1d block (local/mid-range rhythm & synthesis)
  - voc (Vocal):        GQA + RoPE + QK-Norm Global Causal Self-Attention block (long-range retrieval)

Macro topology (K=3 -> 54 effective layers: 47 ins + 7 voc):
  Prelude: 2 ins  [d=(1, 2)]
  Core x K:
    - Stage A: 4 ins  [d=(1, 2, 4, 8)]
    - Voc 1:   1 voc  [GQA 10:2, head_dim=64, RoPE theta=50000, QK-Norm]
    - Stage B: 10 ins [d=(1, 2, 4, 8, 16, 1, 2, 4, 8, 16)]
    - Voc 2:   1 voc  [GQA 10:2, head_dim=64, RoPE theta=50000, QK-Norm]
    - Residual Input Injection: h = h + inject[k] * x0
  Coda: 3 ins [d=(1, 2, 1)] + 1 voc  (enables high-capacity Coda-Only cartridges with global addressing!)
"""

from dataclasses import dataclass
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


@dataclass
class Hybrid128MConfig:
    vocab_size: int = 32768
    d_model: int = 640
    ffn_hidden: int = 1920
    kernel_size: int = 7
    prelude_dilations: tuple[int, ...] = (1, 2)
    core_pre_dilations: tuple[int, ...] = (1, 2, 4, 8)
    core_mid_dilations: tuple[int, ...] = (1, 2, 4, 8, 16, 1, 2, 4, 8, 16)
    coda_dilations: tuple[int, ...] = (1, 2, 1)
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
    grad_checkpoint: bool = True


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.rms_norm(x, (x.shape[-1],), self.weight.to(x.dtype), self.eps)


class MultiScaleGatedCausalConv1d(nn.Module):
    def __init__(self, d_model: int, kernel_size: int, dilation: int = 1, dropout: float = 0.0):
        super().__init__()
        self.left_pad = (kernel_size - 1) * dilation
        self.local_pad = 2

        self.in_proj = nn.Linear(d_model, 2 * d_model, bias=False)
        self.dw_conv = nn.Conv1d(d_model, d_model, kernel_size, dilation=dilation, groups=d_model, bias=True)
        self.local_conv = nn.Conv1d(d_model, d_model, 3, dilation=1, groups=d_model, bias=False)
        self.gate_conv = nn.Conv1d(d_model, d_model, 3, dilation=1, groups=d_model, bias=True)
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


class InsBlock(nn.Module):
    """Instrumental (ins) block: Pre-Norm + LayerScale Multi-Scale Causal Conv + SwiGLU FFN."""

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


def _build_rope_cache(seq_len: int, head_dim: int, theta: float, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim))
    t = torch.arange(seq_len, device=device, dtype=torch.float32)
    freqs = torch.outer(t, inv_freq)
    return freqs.cos()[None, None, :, :], freqs.sin()[None, None, :, :]


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    x1, x2 = x[..., 0::2], x[..., 1::2]
    c, s = cos.to(x.dtype), sin.to(x.dtype)
    return torch.stack((x1 * c - x2 * s, x1 * s + x2 * c), dim=-1).flatten(-2)


class GQACausalAttentionQKNorm(nn.Module):
    """Grouped-Query Causal Self-Attention with QK-Norm, RoPE, and SDPA fast path."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        n_kv_heads: int,
        head_dim: int,
        rope_theta: float = 50000.0,
        max_seq_len: int = 4096,
        norm_eps: float = 1e-6,
        dropout: float = 0.0,
    ):
        super().__init__()
        assert n_heads % n_kv_heads == 0
        assert n_heads * head_dim == d_model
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
        self.q_norm = RMSNorm(head_dim, norm_eps)
        self.k_norm = RMSNorm(head_dim, norm_eps)
        self.resid_dropout = nn.Dropout(dropout)

        cos, sin = _build_rope_cache(max_seq_len, head_dim, rope_theta, torch.device("cpu"))
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

    def _get_rope(self, seq_len: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        if seq_len <= self.rope_cos.size(2):
            return self.rope_cos[:, :, :seq_len, :], self.rope_sin[:, :, :seq_len, :]
        cos, sin = _build_rope_cache(seq_len, self.head_dim, self.rope_theta, device)
        self.rope_cos, self.rope_sin = cos, sin
        return cos, sin

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, _ = x.shape
        q = self.q_proj(x).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)

        q = self.q_norm(q)
        k = self.k_norm(k)

        cos, sin = self._get_rope(seq_len, x.device)
        q = _apply_rope(q, cos, sin)
        k = _apply_rope(k, cos, sin)

        if self.n_rep > 1:
            k = k.repeat_interleave(self.n_rep, dim=1)
            v = v.repeat_interleave(self.n_rep, dim=1)

        y = F.scaled_dot_product_attention(
            q, k, v, attn_mask=None, dropout_p=self.dropout_p if self.training else 0.0, is_causal=True
        )
        y = y.transpose(1, 2).contiguous().view(bsz, seq_len, self.n_heads * self.head_dim)
        return self.resid_dropout(self.o_proj(y))


class VocBlock(nn.Module):
    """Vocal (voc) block: Pre-Norm + LayerScale GQA+RoPE+QK-Norm Attention + SwiGLU FFN."""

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
        self.attn = GQACausalAttentionQKNorm(
            d_model=d_model,
            n_heads=n_heads,
            n_kv_heads=n_kv_heads,
            head_dim=head_dim,
            rope_theta=rope_theta,
            max_seq_len=max_seq_len,
            norm_eps=norm_eps,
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


class Hybrid128MLoopedLLM(nn.Module):
    def __init__(self, cfg: Hybrid128MConfig):
        super().__init__()
        self.cfg = cfg
        d = cfg.d_model
        core_depth = len(cfg.core_pre_dilations) + 1 + len(cfg.core_mid_dilations) + 1
        coda_depth = len(cfg.coda_dilations) + 1
        self.effective_depth = len(cfg.prelude_dilations) + core_depth * cfg.train_loop_max + coda_depth
        ls_init = cfg.layer_scale_init if cfg.layer_scale_init is not None else 1.0 / math.sqrt(2.0 * self.effective_depth)

        def make_ins(dl: int, n_steps: int) -> InsBlock:
            return InsBlock(d, cfg.kernel_size, dl, n_steps, ls_init, cfg.norm_eps, cfg.ffn_hidden, cfg.dropout)

        def make_voc(n_steps: int) -> VocBlock:
            return VocBlock(
                d, cfg.n_heads, cfg.n_kv_heads, cfg.head_dim, cfg.rope_theta,
                cfg.max_seq_len, n_steps, ls_init, cfg.norm_eps, cfg.ffn_hidden, cfg.dropout,
            )

        self.tok_emb = nn.Embedding(cfg.vocab_size, d)
        self.prelude = nn.ModuleList([make_ins(dl, 1) for dl in cfg.prelude_dilations])

        core_blocks: list[nn.Module] = []
        core_blocks.extend(make_ins(dl, cfg.max_loops) for dl in cfg.core_pre_dilations)
        core_blocks.append(make_voc(cfg.max_loops))
        core_blocks.extend(make_ins(dl, cfg.max_loops) for dl in cfg.core_mid_dilations)
        core_blocks.append(make_voc(cfg.max_loops))
        self.core = nn.ModuleList(core_blocks)

        coda_blocks: list[nn.Module] = [make_ins(dl, 1) for dl in cfg.coda_dilations]
        coda_blocks.append(make_voc(1))
        self.coda = nn.ModuleList(coda_blocks)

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
            if isinstance(module, (nn.Linear, nn.Embedding)):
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
        self, input_ids: torch.Tensor, targets: torch.Tensor | None = None, n_loops: int | None = None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        x0 = self.tok_emb(input_ids)
        logits = self.forward_from_embeddings(x0, n_loops=n_loops)
        loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1)) if targets is not None else None
        return logits, loss
