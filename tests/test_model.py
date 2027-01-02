"""CPU unit tests (seconds): python tests/test_model.py"""
import os
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from model import GPT, GPTConfig, SIZES, apply_rope, lm_loss, rope_tables  # noqa: E402
from train import build_optimizer, resolve  # noqa: E402


def test_loss_matches_cross_entropy():
    torch.manual_seed(0)
    logits, t = torch.randn(2, 16, 100) * 5, torch.randint(0, 100, (2, 16))
    ce, zl, lz = lm_loss(logits, t, chunks=3)
    assert torch.allclose(ce, F.cross_entropy(logits.view(-1, 100), t.view(-1)), atol=1e-5)
    assert torch.allclose(zl, torch.logsumexp(logits, -1).pow(2).mean(), atol=1e-4)


def test_rope_is_relative():
    cos, sin = rope_tables(64, 16, "cpu")
    q, k = torch.randn(16), torch.randn(16)
    def dot(i, j):
        Q = torch.zeros(1, 1, 64, 16); K = torch.zeros(1, 1, 64, 16)
        Q[0, 0, i], K[0, 0, j] = q, k
        return (apply_rope(Q, cos, sin)[0, 0, i] * apply_rope(K, cos, sin)[0, 0, j]).sum()
    assert torch.allclose(dot(10, 3), dot(40, 33), atol=1e-4)


def test_independent_decay_ignores_peak_lr():
    """With zero gradients AdamW only decays; independent decay must not depend on the peak lr."""
    out = []
    for lr in (1e-3, 1e-1):
        torch.manual_seed(0)
        m = GPT(GPTConfig(width=64, n_layer=1, vocab_size=128, seq_len=16))
        cfg = resolve(dict(lr=lr, weight_decay=1e-2, wd_mode="independent"))
        opt = build_optimizer(m, cfg)
        for p in m.parameters():
            p.grad = torch.zeros_like(p)
        w0 = m.blocks[0].mlp.fc.weight.detach().clone()
        for g in opt.param_groups:
            g["lr"] = lr * 0.5  # schedule multiplier 0.5
        opt.step()
        out.append(m.blocks[0].mlp.fc.weight.detach() / w0)
    assert torch.allclose(out[0], out[1]) and torch.allclose(out[0], torch.full_like(out[0], 1 - 0.5 * 1e-2))


def test_qk_norm_bounds_logits_and_probe_runs():
    torch.manual_seed(0)
    for qk in (False, True):
        m = GPT(GPTConfig(width=128, n_layer=2, vocab_size=128, seq_len=32, qk_norm=qk))
        with torch.no_grad():  # blow up the query/key weights, as a too-high lr would
            for b in m.blocks:
                b.attn.q.weight.mul_(100); b.attn.k.weight.mul_(100)
            for b in m.blocks:
                b.attn.probe = {}
            m(torch.randint(0, 128, (2, 32)), torch.randint(0, 128, (2, 32)))
            mx = max(b.attn.probe["max_logit"] for b in m.blocks)
        # LayerNorm caps |q|,|k| at ~sqrt(head_dim) (times the gain), so logits stay <= sqrt(64) = 8
        assert (mx <= 8.5) if qk else (mx > 100), (qk, mx)


def test_softcap():
    """A very large cap must match the fused kernel; a small one bounds what softmax sees."""
    torch.manual_seed(0)
    x, y = torch.randint(0, 128, (2, 32)), torch.randint(0, 128, (2, 32))
    ref = GPT(GPTConfig(width=128, n_layer=2, vocab_size=128, seq_len=32))
    big = GPT(GPTConfig(width=128, n_layer=2, vocab_size=128, seq_len=32, attn_softcap=1e6))
    big.load_state_dict(ref.state_dict())
    with torch.no_grad():
        assert torch.allclose(ref(x), big(x), atol=1e-4)
    from model import Attention
    a = Attention(GPTConfig(width=128, n_layer=1, seq_len=32, attn_softcap=5.0))
    with torch.no_grad():
        a.q.weight.mul_(100); a.k.weight.mul_(100)
        a.probe = {}
        from model import rope_tables
        cos, sin = rope_tables(32, 64, "cpu")
        out = a(torch.randn(1, 32, 128), cos, sin)
    assert torch.isfinite(out).all() and a.probe["max_logit"] > 5.0  # probe reports the raw logit


def test_sizes():
    for s, (w, L) in SIZES.items():
        m = GPT(GPTConfig(width=w, n_layer=L))
        print(f"  {s}: width {w}, {L} layers, {w // 64} heads, {m.num_params(True) / 1e6:.2f}M non-emb, "
              f"{m.num_params(False) / 1e6:.1f}M total")


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"ok {name}")
