"""Small GPT for the instability study, following the architecture of Wortsman et al. (2024):
pre-norm, no biases, rotary position embeddings, GELU MLP (4x), untied output head, and
optional per-head qk-layernorm. Width, depth and heads are scaled together (see SIZES).

The loss is computed from log Z = logsumexp(logits) so that the z-loss (mean log^2 Z,
Chowdhery et al. 2022) and the output-logit drift Wortsman et al. describe can be read off
the same quantity.
"""
import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

# Joint scaling ladder: (width, n_layer). head_dim is fixed at 64, so heads = width / 64.
SIZES = {
    "s1": (128, 2),
    "s2": (256, 4),
    "s3": (384, 6),
    "s4": (512, 8),
    "s5": (768, 12),  # held out: used only for the divergence-prediction test
}


@dataclass
class GPTConfig:
    vocab_size: int = 50304  # GPT-2 vocab padded to a multiple of 64
    seq_len: int = 512
    n_layer: int = 4
    width: int = 256
    head_dim: int = 64
    qk_norm: bool = False
    attn_softcap: float = 0.0  # >0: cap attention logits at c*tanh(z/c) (Gemma 2 style)
    rope: bool = True
    tie: bool = False

    @property
    def n_head(self) -> int:
        assert self.width % self.head_dim == 0
        return self.width // self.head_dim


def rope_tables(T, hd, device, base=10000.0):
    inv = 1.0 / (base ** (torch.arange(0, hd, 2, device=device, dtype=torch.float32) / hd))
    f = torch.outer(torch.arange(T, device=device, dtype=torch.float32), inv)  # (T, hd/2)
    return f.cos(), f.sin()


def apply_rope(x, cos, sin):  # x: (B, H, T, hd), rotate pairs (x1, x2) = first/second half
    x1, x2 = x.float().chunk(2, dim=-1)
    out = torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)
    return out.type_as(x)


class Attention(nn.Module):
    def __init__(self, c: GPTConfig):
        super().__init__()
        self.nh, self.hd, self.use_rope, self.cap = c.n_head, c.head_dim, c.rope, c.attn_softcap
        self.q = nn.Linear(c.width, c.width, bias=False)
        self.k = nn.Linear(c.width, c.width, bias=False)
        self.v = nn.Linear(c.width, c.width, bias=False)
        self.proj = nn.Linear(c.width, c.width, bias=False)
        # per-head qk-layernorm (LayerNorm over head_dim, shared across heads, gain only)
        self.q_ln = nn.LayerNorm(c.head_dim, bias=False) if c.qk_norm else None
        self.k_ln = nn.LayerNorm(c.head_dim, bias=False) if c.qk_norm else None
        self.probe = None  # set to {} to record attention-logit statistics on the next forward

    def forward(self, x, cos, sin):
        B, T, C = x.shape
        q, k, v = (m(x).view(B, T, self.nh, self.hd).transpose(1, 2) for m in (self.q, self.k, self.v))
        if self.q_ln is not None:
            q, k = self.q_ln(q), self.k_ln(k)
        if self.use_rope:
            q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        if self.probe is not None:
            with torch.no_grad():
                qf, kf = q.float(), k.float()
                z = (qf @ kf.transpose(-2, -1)) / math.sqrt(self.hd)
                mask = torch.ones(T, T, device=x.device, dtype=torch.bool).tril()
                self.probe.update(  # max_logit is before any soft-cap
                    max_logit=z.masked_fill(~mask, float("-inf")).amax().item(),
                    q_norm=qf.norm(dim=-1).mean().item(),
                    k_norm=kf.norm(dim=-1).mean().item(),
                )
        if self.cap > 0:  # explicit attention: fused kernels cannot cap the logits
            z = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(self.hd))
            z = self.cap * torch.tanh(z.float() / self.cap)
            mask = torch.ones(T, T, device=x.device, dtype=torch.bool).tril()
            y = z.masked_fill(~mask, float("-inf")).softmax(dim=-1).type_as(v) @ v
        else:
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.proj(y.transpose(1, 2).contiguous().view(B, T, C))


class MLP(nn.Module):
    def __init__(self, c: GPTConfig):
        super().__init__()
        self.fc = nn.Linear(c.width, 4 * c.width, bias=False)
        self.proj = nn.Linear(4 * c.width, c.width, bias=False)

    def forward(self, x):
        return self.proj(F.gelu(self.fc(x)))


class Block(nn.Module):
    def __init__(self, c: GPTConfig):
        super().__init__()
        self.ln1 = nn.LayerNorm(c.width, bias=False)
        self.attn = Attention(c)
        self.ln2 = nn.LayerNorm(c.width, bias=False)
        self.mlp = MLP(c)

    def forward(self, x, cos, sin):
        x = x + self.attn(self.ln1(x), cos, sin)
        return x + self.mlp(self.ln2(x))


def lm_loss(logits, targets, chunks=4):
    """Cross-entropy and log Z, computed in float32 in row chunks to bound peak memory.

    Returns (mean CE, mean log^2 Z, per-token log Z detached)."""
    V = logits.size(-1)
    lg_all, t_all = logits.reshape(-1, V), targets.reshape(-1)
    ce, lz = [], []
    for lg, t in zip(lg_all.chunk(chunks), t_all.chunk(chunks)):
        lg = lg.float()
        z = torch.logsumexp(lg, dim=-1)
        ce.append(z - lg.gather(1, t[:, None]).squeeze(1))
        lz.append(z)
    ce, lz = torch.cat(ce), torch.cat(lz)
    return ce.mean(), lz.pow(2).mean(), lz.detach()


class GPT(nn.Module):
    def __init__(self, c: GPTConfig):
        super().__init__()
        self.cfg = c
        self.wte = nn.Embedding(c.vocab_size, c.width)
        self.wpe = None if c.rope else nn.Embedding(c.seq_len, c.width)
        self.blocks = nn.ModuleList([Block(c) for _ in range(c.n_layer)])
        self.ln_f = nn.LayerNorm(c.width, bias=False)
        self.lm_head = nn.Linear(c.width, c.vocab_size, bias=False)
        if c.tie:
            self.lm_head.weight = self.wte.weight
        self.apply(self._init)
        for name, p in self.named_parameters():
            if name.endswith("proj.weight"):  # residual projections, GPT-2 style
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * c.n_layer))
        cos, sin = rope_tables(c.seq_len, c.head_dim, "cpu")
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)

    @staticmethod
    def _init(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def forward(self, idx, targets=None):
        T = idx.size(1)
        x = self.wte(idx)
        if self.wpe is not None:
            x = x + self.wpe(torch.arange(T, device=idx.device))
        cos, sin = self.cos[:T], self.sin[:T]
        for blk in self.blocks:
            x = blk(x, cos, sin)
        logits = self.lm_head(self.ln_f(x))
        if targets is None:
            return logits
        return lm_loss(logits, targets)

    def param_groups(self):
        """(decayed, not decayed): matrices and embeddings vs LayerNorm gains."""
        decay, no_decay = [], []
        for _, p in self.named_parameters():
            (decay if p.ndim == 2 else no_decay).append(p)
        return decay, no_decay

    def num_params(self, non_embedding=True):
        n = sum(p.numel() for p in self.parameters())
        if non_embedding:
            n -= self.wte.weight.numel()
            if not self.cfg.tie:
                n -= self.lm_head.weight.numel()
            if self.wpe is not None:
                n -= self.wpe.weight.numel()
        return n
