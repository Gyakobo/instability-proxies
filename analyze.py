"""Aggregate results into tables and figures.

  python analyze.py                                  # results/ -> analysis/, figures/
  python analyze.py --results results_smoke --out analysis_smoke --figs figures_smoke

LR sensitivity (Wortsman et al. 2024, Sec. 2.2), per size, arm and seed, over the 7-point lr grid:
    sens = mean_lr[ min(L(lr), L0) - L* ]
where L(lr) is the final validation loss (a diverged run counts as L0), L0 the loss at
initialisation and L* the best final loss over the grid. Only complete grids get a value.
"""
import argparse
import glob
import json
import os

import numpy as np
import pandas as pd

from model import SIZES

SIZE_OF = {v: k for k, v in SIZES.items()}
CORE_ARMS = {  # (qk_norm, z_coef) on the core setting (no decay, 5 % warm-up, eps 1e-8)
    (False, 0.0): "baseline",
    (False, 1e-4): "z-loss",
    (True, 0.0): "qk-LN",
    (True, 1e-4): "qk-LN + z-loss",
}
ARM_COLOR = {"baseline": "#7f7f7f", "z-loss": "#d62728", "qk-LN": "#1f77b4", "qk-LN + z-loss": "#2ca02c"}
GRID = [3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1]


def label_of(c):
    """Human-readable arm name; core arms get their CORE_ARMS name."""
    cap = c.get("attn_softcap", 0.0)
    core = (c["weight_decay"] == 0 and c["warmup_frac"] == 0.05 and c["adam_eps"] == 1e-8 and not cap)
    base = CORE_ARMS[(bool(c["qk_norm"]), float(c["z_coef"]))]
    if core:
        return base
    extra = []
    if c["weight_decay"]:
        extra.append(f"{c['wd_mode']} wd {c['weight_decay']:g}")
    if c["warmup_frac"] != 0.05:
        extra.append(f"warm-up {c['warmup_frac']:.0%}")
    if c["adam_eps"] != 1e-8:
        extra.append(f"eps {c['adam_eps']:g}")
    if cap:
        extra.append(f"softcap {cap:g}")
    return f"{base}, " + ", ".join(extra)


def load(results_dirs):
    rows, raw = [], {}
    for d in results_dirs:
        for p in sorted(glob.glob(os.path.join(d, "*.json"))):
            with open(p) as f:
                r = json.load(f)
            c = r["cfg"]
            last = r["probes"][-1]
            peak = max(max(p_["max_logit"]) for p_ in r["probes"])
            rows.append(dict(
                run_id=r["run_id"], size=SIZE_OF.get((c["width"], c["n_layer"]), f"w{c['width']}L{c['n_layer']}"),
                width=c["width"], n_layer=c["n_layer"], n_params_nonemb=r["n_params_nonemb"],
                arm=r["arm"], label=label_of(c), qk_norm=bool(c["qk_norm"]), z_coef=c["z_coef"],
                weight_decay=c["weight_decay"], wd_mode=c["wd_mode"], warmup_frac=c["warmup_frac"],
                adam_eps=c["adam_eps"], lr=c["lr"], seed=c["seed"], diverged=r["diverged"],
                init_val=r["init_val"], final_val=r["final_val"],
                max_attn_logit_final=max(last["max_logit"]), max_attn_logit_peak=peak,
                log_z_final=last["log_z_mean"],
                grad_rms_final=(r["grad_rms"][-1]["median"] if r["grad_rms"] else np.nan),
                wall_time_s=r["wall_time_s"], tok_per_s=r["tok_per_s"]))
            raw[r["run_id"]] = r
    if not rows:
        raise SystemExit(f"no results in {results_dirs}")
    return pd.DataFrame(rows), raw


def lr_sensitivity(df):
    out = []
    for (size, arm, seed), g in df.groupby(["size", "arm", "seed"]):
        g = g.sort_values("lr")
        complete = len(g) == len(GRID) and np.allclose(sorted(g["lr"]), GRID)
        L0 = g["init_val"].max()
        L = g["final_val"].fillna(L0).clip(upper=L0)
        Lstar = L.min()
        out.append(dict(size=size, n_params_nonemb=g["n_params_nonemb"].iloc[0], arm=arm,
                        label=g["label"].iloc[0], seed=seed, n_lr=len(g), complete=complete,
                        lr_sensitivity=(float((L - Lstar).mean()) if complete else np.nan),
                        best_loss=float(Lstar), best_lr=float(g["lr"].iloc[int(np.argmin(L.values))]),
                        n_failed=int(g["diverged"].sum())))
    return pd.DataFrame(out)


def summarise(sens):
    g = sens.groupby(["size", "n_params_nonemb", "arm", "label"])
    s = g["lr_sensitivity"].agg(["mean", "std", "count"]).rename(
        columns={"mean": "lr_sensitivity", "std": "sd", "count": "n_seeds"})
    s["best_loss"] = g["best_loss"].mean()
    return s.reset_index().sort_values(["label", "n_params_nonemb"])


def figures(df, sens, raw, figs):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "savefig.dpi": 200})
    os.makedirs(figs, exist_ok=True)
    core = df[df["label"].isin(CORE_ARMS.values()) & (df["seed"] == 0) & (df["size"] != "s5")]  # s5: predict.py
    sizes = sorted(core["size"].unique())
    cmap = plt.get_cmap("viridis")
    size_color = {s: cmap(i / max(1, len(sizes) - 1) * 0.9) for i, s in enumerate(sizes)}

    def save(fig, name):
        for ext in ("pdf", "png"):
            fig.savefig(os.path.join(figs, f"{name}.{ext}"))
        plt.close(fig)

    # Fig 1: final loss vs lr, one panel per core arm, one line per size
    fig, axes = plt.subplots(1, 4, figsize=(11, 2.8), sharey=True, constrained_layout=True)
    for ax, arm in zip(axes, CORE_ARMS.values()):
        for s in sizes:
            g = core[(core["label"] == arm) & (core["size"] == s)].sort_values("lr")
            if g.empty:
                continue
            y = g["final_val"].fillna(g["init_val"]).clip(upper=g["init_val"])
            n = g["n_params_nonemb"].iloc[0]
            ax.plot(g["lr"], y, "o-", ms=3, color=size_color[s], label=f"{s} ({n / 1e6:.1f}M)")
        ax.set_xscale("log")
        ax.set_title(arm)
        ax.set_xlabel("peak learning rate")
    axes[0].set_ylabel("final validation loss")
    lo = core["final_val"].min()
    if np.isfinite(lo):
        axes[0].set_ylim(lo - 0.05, lo + 1.5)
    axes[-1].legend(frameon=False, fontsize=7, title="size (non-emb.)", title_fontsize=7)
    save(fig, "fig1_loss_vs_lr")

    # Fig 2: LR sensitivity vs non-embedding parameters, one line per core arm (mean +- sd over seeds)
    summ = summarise(sens[sens["complete"] & (sens["size"] != "s5")])
    fig, ax = plt.subplots(figsize=(4, 3), constrained_layout=True)
    for arm in CORE_ARMS.values():
        g = summ[summ["label"] == arm].sort_values("n_params_nonemb")
        if g.empty:
            continue
        ax.errorbar(g["n_params_nonemb"], g["lr_sensitivity"], yerr=g["sd"].fillna(0), fmt="o-", ms=4,
                    capsize=2, color=ARM_COLOR[arm], label=arm)
    ax.set_xscale("log")
    ax.set_xlabel("non-embedding parameters")
    ax.set_ylabel("LR sensitivity")
    ax.legend(frameon=False, fontsize=7)
    save(fig, "fig2_lr_sensitivity")

    # Fig 3: max attention logit over training, largest core size, without / with qk-layernorm
    big = sizes[-1] if sizes else None
    lrs = sorted(core["lr"].unique())
    lr_color = {lr: plt.get_cmap("plasma")(i / max(1, len(lrs) - 1) * 0.9) for i, lr in enumerate(lrs)}
    fig, axes = plt.subplots(1, 2, figsize=(8, 2.8), sharey=True, constrained_layout=True)
    for ax, (qk, title) in zip(axes, [(False, "z-loss (no qk-LN)"), (True, "qk-LN + z-loss")]):
        for lr in lrs:
            g = core[(core["size"] == big) & (core["qk_norm"] == qk) & (core["z_coef"] == 1e-4) & (core["lr"] == lr)]
            if g.empty:
                continue
            pr = raw[g["run_id"].iloc[0]]["probes"]
            ax.plot([p["step"] for p in pr], [max(p["max_logit"]) for p in pr], color=lr_color[lr], label=f"{lr:g}")
        ax.set_yscale("log")
        ax.set_title(f"{big}: {title}")
        ax.set_xlabel("step")
    axes[0].set_ylabel("max attention logit (any layer)")
    axes[-1].legend(frameon=False, fontsize=7, title="lr", title_fontsize=7)
    save(fig, "fig3_attention_logits")

    # Fig 4: mean log Z over training, largest core size, qk-LN on, without / with z-loss
    fig, axes = plt.subplots(1, 2, figsize=(8, 2.8), sharey=True, constrained_layout=True)
    for ax, (z, title) in zip(axes, [(0.0, "qk-LN, no z-loss"), (1e-4, "qk-LN + z-loss")]):
        for lr in lrs:
            g = core[(core["size"] == big) & core["qk_norm"] & (core["z_coef"] == z) & (core["lr"] == lr)]
            if g.empty:
                continue
            pr = raw[g["run_id"].iloc[0]]["probes"]
            ax.plot([p["step"] for p in pr], [p["log_z_mean"] for p in pr], color=lr_color[lr], label=f"{lr:g}")
        ax.axhline(0, color="k", lw=0.5)
        ax.set_title(f"{big}: {title}")
        ax.set_xlabel("step")
    axes[0].set_ylabel("mean log Z")
    axes[-1].legend(frameon=False, fontsize=7, title="lr", title_fontsize=7)
    save(fig, "fig4_log_z")

    # Fig 5: other interventions, loss vs lr at each size where they were run
    extra = df[~df["label"].isin(CORE_ARMS.values()) & (df["seed"] == 0)]
    if not extra.empty:
        ex_sizes = sorted(extra["size"].unique())
        fig, axes = plt.subplots(2, len(ex_sizes), figsize=(4.2 * len(ex_sizes), 5.6), squeeze=False, constrained_layout=True)
        groups = [("qk-LN + z-loss", lambda l: l.startswith("qk-LN + z-loss")),
                  ("z-loss", lambda l: l.startswith("z-loss"))]
        for j, s in enumerate(ex_sizes):
            for i, (ref, sel) in enumerate(groups):
                ax = axes[i, j]
                labels = sorted(l for l in df["label"].unique() if sel(l))
                for k, l in enumerate(labels):
                    g = df[(df["label"] == l) & (df["size"] == s) & (df["seed"] == 0)].sort_values("lr")
                    if g.empty:
                        continue
                    y = g["final_val"].fillna(g["init_val"]).clip(upper=g["init_val"])
                    ax.plot(g["lr"], y, "o-", ms=3, lw=2 if l == ref else 1,
                            color="k" if l == ref else plt.get_cmap("tab10")(k), label=l)
                ax.set_xscale("log")
                ax.set_title(f"{s}")
                ax.set_xlabel("peak learning rate")
                ax.set_ylabel("final validation loss")
                ax.legend(frameon=False, fontsize=6)
                if np.isfinite(lo):
                    ax.set_ylim(lo - 0.05, lo + 1.5)
        save(fig, "fig5_interventions")

    # Fig 6: gradient RMS at the end of training vs lr, against the AdamW epsilon
    fig, ax = plt.subplots(figsize=(4, 3), constrained_layout=True)
    g0 = core[core["label"] == "qk-LN + z-loss"]
    for s in sizes:
        g = g0[g0["size"] == s].sort_values("lr")
        ax.plot(g["lr"], g["grad_rms_final"], "o-", ms=3, color=size_color[s], label=s)
    ax.axhline(1e-8, color="k", ls="--", lw=0.8)
    ax.text(GRID[0], 1.4e-8, "AdamW eps = 1e-8", fontsize=7)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("peak learning rate")
    ax.set_ylabel("median per-tensor grad RMS (final)")
    ax.legend(frameon=False, fontsize=7)
    save(fig, "fig6_grad_rms")


def extra_figures(df, raw, figs):
    """fig7: early-warning scatter; fig8: held-out size s5, loss vs lr for every s5 run."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from early_warning import STEPS, logit_at, threshold, train_set, with_failures
    d = with_failures(df)
    step = 250
    d["logit"] = [logit_at(raw[r], step) for r in d["run_id"]]
    thr, _ = threshold(train_set(d), "logit")
    best = d.groupby(["size", "arm", "seed"])["final_val"].transform("min")
    d["excess"] = (d["final_val"].fillna(d["init_val"]).clip(upper=d["init_val"]) - best).clip(lower=1e-3)
    fig, ax = plt.subplots(figsize=(4.5, 3.2), constrained_layout=True)
    for qk, m, lab in [(False, "o", "no qk-LN"), (True, "s", "qk-LN")]:
        g = d[d["qk_norm"] == qk]
        ax.scatter(g["logit"], g["excess"], s=10, marker=m, c=np.where(g["failed"], "#d62728", "#1f77b4"),
                   alpha=0.7, label=lab)
    ax.axvline(thr, color="k", ls="--", lw=0.8)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel(f"max attention logit at step {step}")
    ax.set_ylabel("final loss above group best")
    ax.legend(frameon=False, fontsize=7)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(figs, f"fig7_early_warning.{ext}"))
    plt.close(fig)
    s5 = d[d["size"] == "s5"]
    if not s5.empty:
        fig, ax = plt.subplots(figsize=(4.5, 3.2), constrained_layout=True)
        for (lab, seed), g in s5.groupby(["label", "seed"]):
            g = g.sort_values("lr")
            y = g["final_val"].fillna(g["init_val"]).clip(upper=g["init_val"])
            ax.plot(g["lr"], y, "o-", ms=3, label=f"{lab}, seed {seed}")
        ax.set_xscale("log"); ax.set_xlabel("peak learning rate"); ax.set_ylabel("final validation loss")
        ax.set_title("s5 (85M non-emb., held out)")
        ax.legend(frameon=False, fontsize=7)
        for ext in ("pdf", "png"):
            fig.savefig(os.path.join(figs, f"fig8_s5.{ext}"))
        plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", nargs="+", default=["results"])
    ap.add_argument("--out", default="analysis")
    ap.add_argument("--figs", default="figures")
    a = ap.parse_args()
    df, raw = load(a.results)
    os.makedirs(a.out, exist_ok=True)
    df.sort_values(["label", "size", "lr", "seed"]).to_csv(os.path.join(a.out, "runs.csv"), index=False)
    sens = lr_sensitivity(df)
    sens.to_csv(os.path.join(a.out, "lr_sensitivity_by_seed.csv"), index=False)
    summ = summarise(sens[sens["complete"]]) if sens["complete"].any() else pd.DataFrame()
    summ.to_csv(os.path.join(a.out, "lr_sensitivity.csv"), index=False)
    pd.set_option("display.width", 160)
    print(sens.drop(columns=["arm"]).to_string(index=False, float_format=lambda v: f"{v:.4g}"))
    figures(df, sens, raw, a.figs)
    extra_figures(df, raw, a.figs)
    print(f"tables -> {a.out}/, figures -> {a.figs}/")


if __name__ == "__main__":
    main()
