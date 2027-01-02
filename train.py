"""Train one model and write results/<run_id>.json.

Usage:
  python train.py --cfg '{"size": "s2", "qk_norm": true, "z_coef": 1e-4, "lr": 0.01}'
  python train.py --config configs/0_smoke.yaml   # first run of that grid (debugging)

Knobs studied (Wortsman et al. 2024 Sec. 3):
  qk_norm      per-head LayerNorm on queries and keys
  z_coef       z-loss coefficient (loss += z_coef * mean(log^2 Z))
  weight_decay with wd_mode "independent" (decay = weight_decay * schedule multiplier, not
               multiplied by the peak lr) or "coupled" (PyTorch AdamW: decay = lr_t * weight_decay)
  warmup_frac  linear warm-up length as a fraction of training
  adam_eps     AdamW epsilon
Logged every probe_interval steps on one fixed batch: max attention logit, mean |q| and |k|
per layer, mean log Z; every eval step: validation loss and gradient RMS.
"""
import argparse
import json
import math
import os

os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "1")  # keep Triton's current default, silence its warning
import shutil
import time

import numpy as np
import torch

from model import GPT, GPTConfig, SIZES

DEFAULTS = dict(
    size=None, width=256, n_layer=4, head_dim=64, seq_len=512, rope=True, tie=False,
    qk_norm=False, z_coef=0.0, attn_softcap=0.0,
    batch_size=32, grad_accum=1, tokens=50_000_000,
    lr=1e-3, min_lr=1e-5,  # linear warm-up, then cosine to the absolute min_lr (as in the paper)
    warmup_frac=0.05,
    weight_decay=0.0, wd_mode="independent",
    beta1=0.9, beta2=0.95, adam_eps=1e-8, grad_clip=1.0,
    eval_interval=250, eval_batches=40, probe_interval=50, probe_seqs=8,
    seed=0, data_dir="data/tinystories", out_dir="results",
    compile=True, device="auto", run_id=None,
)


def resolve(cfg):
    cfg = {**DEFAULTS, **cfg}
    if cfg["size"] is not None:
        cfg["width"], cfg["n_layer"] = SIZES[cfg["size"]]
    return cfg


def arm_of(cfg):
    """Short tag for the intervention settings (everything but size, lr and seed)."""
    wd = "wd0" if cfg["weight_decay"] == 0 else f"wd{cfg['wd_mode'][0]}{cfg['weight_decay']:g}"
    cap = f"_cap{cfg['attn_softcap']:g}" if cfg.get("attn_softcap") else ""  # old run ids unchanged
    return (f"qk{int(cfg['qk_norm'])}_z{cfg['z_coef']:g}_{wd}"
            f"_wu{cfg['warmup_frac']:g}_eps{cfg['adam_eps']:g}{cap}")


def run_id_of(cfg):
    cfg = resolve(cfg)
    return cfg.get("run_id") or f"w{cfg['width']}L{cfg['n_layer']}_{arm_of(cfg)}_lr{cfg['lr']:.1e}_s{cfg['seed']}"


# Where to look for an existing TinyStories tokenisation (GPT-2 BPE, uint16, EOT between stories).
DATA_FALLBACKS = [os.environ.get("TS_DATA_DIR", ""), "../muon-lr-transfer/data/tinystories",
                  "../wsd-replication/data", "../loss-curve-laws/data"]


def resolve_data_dir(data_dir):
    here = os.path.dirname(os.path.abspath(__file__))
    for d in [data_dir] + DATA_FALLBACKS:
        if not d:
            continue
        d = d if os.path.isabs(d) else os.path.join(here, d)
        if all(os.path.exists(os.path.join(d, f"{s}.bin")) for s in ("train", "val")):
            return os.path.normpath(d)
    raise FileNotFoundError(f"no train.bin/val.bin in {data_dir} or {DATA_FALLBACKS}: "
                            "set TS_DATA_DIR or run prepare_data.py")


class Batches:
    def __init__(self, data_dir, seq_len, batch_size, device, seed):
        data_dir = resolve_data_dir(data_dir)
        print(f"[data] {data_dir}")
        self.paths = {s: os.path.join(data_dir, f"{s}.bin") for s in ("train", "val")}
        self.T, self.B, self.device = seq_len, batch_size, device
        self.rng = np.random.default_rng(seed)

    def _mm(self, split):  # re-open each call to avoid the np.memmap memory leak
        return np.memmap(self.paths[split], dtype=np.uint16, mode="r")

    def _make(self, data, ix):
        x = torch.from_numpy(np.stack([data[i:i + self.T].astype(np.int64) for i in ix]))
        y = torch.from_numpy(np.stack([data[i + 1:i + 1 + self.T].astype(np.int64) for i in ix]))
        if self.device == "cuda":
            return x.pin_memory().to("cuda", non_blocking=True), y.pin_memory().to("cuda", non_blocking=True)
        return x.to(self.device), y.to(self.device)

    def train(self):
        data = self._mm("train")
        return self._make(data, self.rng.integers(0, len(data) - self.T - 1, self.B))

    def val_set(self, n_batches, batch_size=None, seed=1234):
        """Fixed validation batches, identical for every run."""
        data = self._mm("val")
        rng = np.random.default_rng(seed)
        B = batch_size or self.B
        return [self._make(data, rng.integers(0, len(data) - self.T - 1, B)) for _ in range(n_batches)]


def lr_mult(step, total, warmup, min_frac):
    if step < warmup:
        return (step + 1) / warmup
    prog = (step - warmup) / max(1, total - warmup)
    return min_frac + (1 - min_frac) * 0.5 * (1 + math.cos(math.pi * prog))


def build_optimizer(model, cfg):
    decay, no_decay = model.param_groups()
    wd = cfg["weight_decay"]
    if cfg["wd_mode"] == "independent" and wd > 0:
        # PyTorch AdamW shrinks p by lr_t * weight_decay. Passing weight_decay / peak_lr makes that
        # weight_decay * (lr_t / peak_lr): decay follows the schedule but not the lr's magnitude,
        # i.e. theta <- theta - s_t * (eta * update + lambda * theta) as in Wortsman et al.
        wd = wd / cfg["lr"]
    elif cfg["wd_mode"] not in ("independent", "coupled"):
        raise ValueError(f"wd_mode {cfg['wd_mode']}")
    groups = [dict(params=decay, weight_decay=wd), dict(params=no_decay, weight_decay=0.0)]
    return torch.optim.AdamW(groups, lr=cfg["lr"], betas=(cfg["beta1"], cfg["beta2"]), eps=cfg["adam_eps"])


@torch.no_grad()
def evaluate(model, val, ctx):
    model.eval()
    losses = []
    for x, y in val:
        with ctx:
            losses.append(model(x, y)[0].item())
    model.train()
    return float(np.mean(losses))


@torch.no_grad()
def probe(model, batch, ctx):
    """Attention-logit and output-logit statistics on one fixed batch (uncompiled model)."""
    model.eval()
    for blk in model.blocks:
        blk.attn.probe = {}
    x, y = batch
    with ctx:
        ce, _, lz = model(x, y)
    layers = [blk.attn.probe for blk in model.blocks]
    for blk in model.blocks:
        blk.attn.probe = None
    model.train()
    return dict(max_logit=[l["max_logit"] for l in layers], q_norm=[l["q_norm"] for l in layers],
                k_norm=[l["k_norm"] for l in layers], log_z_mean=lz.mean().item(),
                log_z_abs=lz.abs().mean().item(), ce=ce.item())


def grad_rms(model):
    """Per-tensor gradient RMS (before clipping), summarised over all parameter tensors."""
    r = [p.grad.float().pow(2).mean().sqrt().item() for p in model.parameters() if p.grad is not None]
    return dict(mean=float(np.mean(r)), median=float(np.median(r)), min=float(np.min(r)))


def main(cfg):
    cfg = resolve(cfg)
    rid = run_id_of(cfg)
    os.makedirs(cfg["out_dir"], exist_ok=True)
    out_path = os.path.join(cfg["out_dir"], f"{rid}.json")
    if os.path.exists(out_path):
        print(f"[skip] {rid} already done")
        return

    device = cfg["device"] if cfg["device"] != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    if device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        ctx = torch.autocast("cuda", dtype=torch.bfloat16)
    else:
        from contextlib import nullcontext
        ctx = nullcontext()

    mcfg = GPTConfig(seq_len=cfg["seq_len"], n_layer=cfg["n_layer"], width=cfg["width"],
                     head_dim=cfg["head_dim"], qk_norm=cfg["qk_norm"], rope=cfg["rope"], tie=cfg["tie"],
                     attn_softcap=cfg["attn_softcap"])
    model = GPT(mcfg).to(device)
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    n_params, n_nonemb = model.num_params(False), model.num_params(True)
    opt = build_optimizer(model, cfg)
    use_compile = cfg["compile"] and device == "cuda"
    if use_compile and not (os.environ.get("CC") or shutil.which("cc") or shutil.which("gcc")):
        print("[warn] no C compiler found (apt install build-essential): running without torch.compile")
        use_compile = False
    fwd = torch.compile(model) if use_compile else model

    data = Batches(cfg["data_dir"], cfg["seq_len"], cfg["batch_size"], device, cfg["seed"])
    val = data.val_set(cfg["eval_batches"])
    probe_batch = data.val_set(1, batch_size=cfg["probe_seqs"], seed=4321)[0]
    tok_per_step = cfg["batch_size"] * cfg["seq_len"] * cfg["grad_accum"]
    total = max(1, cfg["tokens"] // tok_per_step)
    warmup = max(1, int(cfg["warmup_frac"] * total))
    min_frac = min(1.0, cfg["min_lr"] / cfg["lr"])

    print(f"[run] {rid}: {n_params / 1e6:.2f}M params ({n_nonemb / 1e6:.2f}M non-emb), "
          f"{total} steps x {tok_per_step} tok, device={device}")
    curve, probes, grads = [], [], []
    diverged, t0, train_ema = False, time.time(), None
    init_val = evaluate(fwd, val, ctx)
    curve.append(dict(step=0, tokens=0, train=None, val=init_val))
    probes.append(dict(step=0, **probe(model, probe_batch, ctx)))

    for step in range(total):
        m = lr_mult(step, total, warmup, min_frac)
        for g in opt.param_groups:
            g["lr"] = cfg["lr"] * m
        loss_acc = 0.0
        for _ in range(cfg["grad_accum"]):
            x, y = data.train()
            with ctx:
                ce, zl, _ = fwd(x, y)
                loss = (ce + cfg["z_coef"] * zl) / cfg["grad_accum"]
            loss.backward()
            loss_acc += ce.item() / cfg["grad_accum"]
        if not math.isfinite(loss_acc):
            diverged = True
            print(f"[diverged] non-finite loss at step {step}")
            break
        log_now = (step + 1) % cfg["eval_interval"] == 0 or step == total - 1
        if log_now:
            grads.append(dict(step=step + 1, **grad_rms(model)))
        if cfg["grad_clip"]:
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"])
        opt.step()
        opt.zero_grad(set_to_none=True)
        train_ema = loss_acc if train_ema is None else 0.95 * train_ema + 0.05 * loss_acc

        if (step + 1) % cfg["probe_interval"] == 0 or step == total - 1:
            probes.append(dict(step=step + 1, **probe(model, probe_batch, ctx)))
        if log_now:
            v = evaluate(fwd, val, ctx)
            el = time.time() - t0
            curve.append(dict(step=step + 1, tokens=(step + 1) * tok_per_step, train=train_ema, val=v))
            p = probes[-1]
            print(f"  step {step + 1}/{total} train {train_ema:.4f} val {v:.4f} "
                  f"max_attn_logit {max(p['max_logit']):.1f} logZ {p['log_z_mean']:+.2f} "
                  f"({(step + 1) * tok_per_step / el:,.0f} tok/s)")
            if not math.isfinite(v) or v > init_val + 0.5:
                diverged = True
                print("[diverged] val loss exploded")
                break

    wall = time.time() - t0
    vals = [c["val"] for c in curve if c["val"] is not None and math.isfinite(c["val"])]
    res = dict(run_id=rid, arm=arm_of(cfg), cfg=cfg, compiled=use_compile, n_params=n_params,
               n_params_nonemb=n_nonemb, steps=total, tokens_per_step=tok_per_step, diverged=diverged,
               init_val=init_val, final_val=(curve[-1]["val"] if not diverged else float("nan")),
               best_val=(min(vals) if vals else float("nan")),
               curve=curve, probes=probes, grad_rms=grads, wall_time_s=wall,
               tok_per_s=(curve[-1]["tokens"] / wall if curve[-1]["tokens"] else None),
               torch_version=torch.__version__,
               peak_mem_gb=(torch.cuda.max_memory_allocated() / 1e9 if device == "cuda" else None),
               gpu=(torch.cuda.get_device_name(0) if device == "cuda" else "cpu"))
    tmp = out_path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(res, f, indent=1, default=float)
    os.replace(tmp, out_path)  # atomic: an interrupted run never leaves a half-written result
    print(f"[done] {rid}: final val {res['final_val']:.4f} in {wall / 60:.1f} min"
          + (f", peak GPU memory {res['peak_mem_gb']:.2f} GB" if res["peak_mem_gb"] else ""))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfg", default="{}", help="JSON dict of overrides")
    ap.add_argument("--config", default=None, help="grid YAML: run its first combination")
    a = ap.parse_args()
    cfg = json.loads(a.cfg)
    if a.config:
        from sweep import expand
        cfg = {**expand(a.config)[0], **cfg}
    main(cfg)
