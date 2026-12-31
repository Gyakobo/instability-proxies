"""Predict which learning rates will fail at the held-out size s5, before running it
(Wortsman et al. 2024, Sec. 3.4, on attention-logit growth).

  python predict.py            # fit on s1-s4 -> predictions/s5.json   (commit this BEFORE 3_predict.yaml)
  python predict.py --check    # after 3_predict.yaml: compare the predictions with what happened

For the arm without qk-layernorm (z-loss on, core setting) and each lr, fit a quadratic in
log10(non-embedding params) to log10(max attention logit at --step) over s1-s4, then extrapolate
to s5. A run is called "failed" when its lr is above the best lr of its size and its final loss
is more than --margin above the best loss of its size and arm (or it diverged). The failure
threshold on the logit is taken from s1-s4: the
geometric midpoint between the largest logit of a run that did not fail and the smallest logit
of a run that did. Wortsman et al.'s threshold (1e4) is reported alongside.
"""
import argparse
import datetime
import json
import os
import subprocess

import numpy as np

from analyze import load
from model import GPT, GPTConfig, SIZES

ARM = "qk0_z0.0001_wd0_wu0.05_eps1e-08"
TRAIN_SIZES = ["s1", "s2", "s3", "s4"]


def logit_at(run, step):
    pr = min(run["probes"], key=lambda p: abs(p["step"] - step))
    tol = run["cfg"]["probe_interval"]
    return max(pr["max_logit"]) if abs(pr["step"] - step) <= tol else np.nan  # nan: stopped before step


def failed_flags(df, margin):
    """Instability failures only: runs above their size's best lr that diverged or ended more than
    margin above the best loss (a too-small lr under-trains, which is not an instability)."""
    best = df.groupby("size")["final_val"].transform("min")
    best_lr = df.loc[df.groupby("size")["final_val"].idxmin(), ["size", "lr"]].set_index("size")["lr"]
    above = df["lr"] > df["size"].map(best_lr)
    return above & (df["diverged"] | df["final_val"].isna() | (df["final_val"] > best + margin))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", nargs="+", default=["results"])
    ap.add_argument("--step", type=int, default=500)
    ap.add_argument("--margin", type=float, default=0.1)
    ap.add_argument("--out", default="predictions/s5.json")
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    df, raw = load(a.results)
    df = df[(df["arm"] == ARM) & (df["seed"] == 0)].copy()
    df["logit_at_step"] = [logit_at(raw[r], a.step) for r in df["run_id"]]
    df["failed"] = failed_flags(df, a.margin)

    if a.check:
        with open(a.out) as f:
            pred = json.load(f)
        s5 = df[df["size"] == "s5"]
        if s5.empty:
            raise SystemExit("no s5 results yet: run configs/3_predict.yaml")
        rows = []
        for p in pred["per_lr"]:
            g = s5[np.isclose(s5["lr"], p["lr"])]
            if g.empty:
                continue
            r = g.iloc[0]
            rows.append(dict(lr=p["lr"], predicted_logit=p["predicted_logit"], actual_logit=r["logit_at_step"],
                             predicted_failed=p["predicted_failed"], actual_failed=bool(r["failed"]),
                             final_val=r["final_val"]))
        hits = sum(r["predicted_failed"] == r["actual_failed"] for r in rows)
        for r in rows:
            print(f"  lr {r['lr']:<7g} logit pred {r['predicted_logit']:10.3g} actual {r['actual_logit']:10.3g}   "
                  f"failed pred {str(r['predicted_failed']):5} actual {str(r['actual_failed']):5}  "
                  f"final {r['final_val']:.4f}")
        print(f"{hits}/{len(rows)} failure calls correct")
        with open(a.out.replace(".json", "_check.json"), "w") as f:
            json.dump(dict(rows=rows, correct=hits, n=len(rows)), f, indent=1, default=float)
        return

    tr = df[df["size"].isin(TRAIN_SIZES)]
    ok, bad = tr[~tr["failed"]]["logit_at_step"].dropna(), tr[tr["failed"]]["logit_at_step"].dropna()
    if len(bad) and len(ok):
        thr = float(np.sqrt(ok.max() * bad.min()))  # overlapping classes: still the midpoint, flagged below
        separable = bool(bad.min() > ok.max())
    else:
        thr, separable = (np.nan, False)
    w, L = SIZES["s5"]
    n5 = GPT(GPTConfig(width=w, n_layer=L)).num_params(True)
    per_lr = []
    for lr, g in tr.groupby("lr"):
        g = g.dropna(subset=["logit_at_step"])
        if len(g) < 3:
            per_lr.append(dict(lr=lr, n_points=len(g), predicted_logit=np.nan, predicted_failed=None))
            continue
        x, y = np.log10(g["n_params_nonemb"]), np.log10(g["logit_at_step"])
        c = np.polyfit(x, y, deg=2 if len(g) >= 4 else 1)
        yhat = float(10 ** np.polyval(c, np.log10(n5)))
        per_lr.append(dict(lr=lr, n_points=len(g), fit=list(c), predicted_logit=yhat,
                           predicted_failed=(bool(yhat > thr) if np.isfinite(thr) else None),
                           predicted_failed_paper_1e4=bool(yhat > 1e4)))
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        commit = None
    out = dict(made_at=datetime.datetime.now(datetime.timezone.utc).isoformat(), git_commit=commit,
               arm=ARM, probe_step=a.step, margin=a.margin, train_sizes=TRAIN_SIZES, s5_nonemb_params=n5,
               threshold=thr, threshold_separates_train=separable,
               train_points=tr[["size", "lr", "logit_at_step", "failed", "final_val"]].to_dict("records"),
               per_lr=per_lr)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(out, f, indent=1, default=float)
    print(f"threshold {thr:.3g} (separates s1-s4 failures: {separable})")
    for p in per_lr:
        print(f"  lr {p['lr']:<7g} predicted max logit {p['predicted_logit']:10.3g}  failed: {p['predicted_failed']}")
    print(f"-> {a.out}  (commit it before running configs/3_predict.yaml)")


if __name__ == "__main__":
    main()
