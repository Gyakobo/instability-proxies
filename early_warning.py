"""Attention-logit early warning: can a run's own max attention logit, early in training, tell
whether that run will fail? And a second pre-registered test at the held-out size s5.

  python early_warning.py --table        # retrospective scan over probe steps -> analysis/early_warning.csv
  python early_warning.py --preregister  # -> predictions/s5_followup.json (commit BEFORE 4_s5_followup.yaml)
  python early_warning.py --check        # after 4_s5_followup.yaml -> predictions/s5_followup_check.json

Failure: a run above its group's best lr whose final loss is more than MARGIN above the group's best
(or that diverged); a group is one size, arm and seed over the 7-point lr grid. MARGIN = 0.5 nats: on
s1-s4 (seed 0) the smallest failure without qk-layernorm is 0.88 above best and the largest excess of
any qk-layernorm run is 0.23, and 0.5 marks the same qk0 runs as failed as predict.py's 0.1 did.

Threshold at probe step S: geometric midpoint between the largest max-attention-logit at S of a run
that did not fail and the smallest of a run that did, over s1-s4, seed 0, arm without qk-layernorm.

Two rules per probe step S:
  own-logit rule    flag a run if its own max attention logit at step S exceeds the threshold
  extrapolation     fit log10(logit at S) vs log10(non-embedding params) over s1-s4 (quadratic) for
                    each lr and flag the lr if the extrapolated s5 value exceeds the threshold
"""
import argparse
import datetime
import json
import os
import subprocess

import numpy as np
import pandas as pd

from analyze import load

MARGIN = 0.5
ARMS = {"qk0": "qk0_z0.0001_wd0_wu0.05_eps1e-08", "qk1": "qk1_z0.0001_wd0_wu0.05_eps1e-08"}
TRAIN_SIZES = ["s1", "s2", "s3", "s4"]
STEPS = [25, 50, 100, 150, 250, 500, 1000, 1500]
PREREG_STEPS = [100, 250, 500]
PRIMARY = dict(own_logit_step=250, extrapolation_step=500)


def logit_at(run, step):
    pr = min(run["probes"], key=lambda p: abs(p["step"] - step))
    return max(pr["max_logit"]) if abs(pr["step"] - step) <= run["cfg"]["probe_interval"] else np.nan


def with_failures(df):
    df = df.copy()
    df["failed"] = False
    for _, g in df.groupby(["size", "arm", "seed"]):
        L = g["final_val"].fillna(np.inf)
        i_best = L.idxmin()
        best, best_lr = L[i_best], g.loc[i_best, "lr"]
        f = (g["lr"] > best_lr) & (g["diverged"] | g["final_val"].isna() | (g["final_val"] > best + MARGIN))
        df.loc[g.index, "failed"] = f
    return df


def threshold(train, col):
    ok, bad = train[~train["failed"]][col].dropna(), train[train["failed"]][col].dropna()
    if ok.empty or bad.empty:
        return np.nan, False
    return float(np.sqrt(ok.max() * bad.min())), bool(bad.min() > ok.max())


def extrapolate(train, col, n_target):
    out = {}
    for lr, g in train.groupby("lr"):
        g = g.dropna(subset=[col])
        if len(g) < 3:
            continue
        c = np.polyfit(np.log10(g["n_params_nonemb"]), np.log10(g[col]), 2 if len(g) >= 4 else 1)
        out[float(lr)] = float(10 ** np.polyval(c, np.log10(n_target)))
    return out


def prepare(results):
    df, raw = load(results)
    df = with_failures(df)
    for s in STEPS:
        df[f"logit_{s}"] = [logit_at(raw[r], s) for r in df["run_id"]]
    return df


def train_set(df):
    return df[(df["arm"] == ARMS["qk0"]) & (df["seed"] == 0) & df["size"].isin(TRAIN_SIZES)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", nargs="+", default=["results"])
    ap.add_argument("--table", action="store_true")
    ap.add_argument("--preregister", action="store_true")
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    df = prepare(a.results)
    tr = train_set(df)
    held = df[~df.index.isin(tr.index) & df["arm"].isin(ARMS.values())]  # every other run of the two arms

    if a.table:
        rows = []
        for s in STEPS:
            thr, sep = threshold(tr, f"logit_{s}")
            for name, g in [("s5, qk0, seed 0", held[(held["size"] == "s5") & (held["arm"] == ARMS["qk0"]) & (held["seed"] == 0)]),
                            ("all held-out runs (both arms)", held)]:
                g = g.dropna(subset=[f"logit_{s}"])
                flag = g[f"logit_{s}"] > thr
                tp, fp = int((flag & g["failed"]).sum()), int((flag & ~g["failed"]).sum())
                fn, tn = int((~flag & g["failed"]).sum()), int((~flag & ~g["failed"]).sum())
                rows.append(dict(step=s, frac_of_training=s / 3051, threshold=thr, separates_train=sep, test_set=name,
                                 n=len(g), correct=tp + tn, true_pos=tp, false_pos=fp, false_neg=fn, true_neg=tn))
        t = pd.DataFrame(rows)
        os.makedirs("analysis", exist_ok=True)
        t.to_csv("analysis/early_warning.csv", index=False)
        print(t.to_string(index=False, float_format=lambda v: f"{v:.3g}"))
        return

    if a.preregister:
        out_path = "predictions/s5_followup.json"
        if os.path.exists(out_path):
            raise SystemExit(f"{out_path} exists: a pre-registration is never rewritten")
        n5 = 84953856
        try:
            commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL).strip()
        except Exception:
            commit = None
        pred = dict(made_at=datetime.datetime.now(datetime.timezone.utc).isoformat(), code_commit=commit,
                    margin=MARGIN, primary=PRIMARY, train="s1-s4, seed 0, qk0 arm (z-loss 1e-4, no decay)",
                    tests={"s5 qk0 seed 1": "new seed at the held-out size, arm without qk-layernorm",
                           "s5 qk1 seed 0": "held-out size with qk-layernorm (prediction: no failures)"},
                    steps={})
        s5_seen = df[(df["size"] == "s5") & (df["arm"] == ARMS["qk0"]) & (df["seed"] == 0)]
        pred["s5_qk0_seed0_failed_already_known"] = {float(r.lr): bool(r.failed) for r in s5_seen.itertuples()}
        for s in PREREG_STEPS:
            col = f"logit_{s}"
            thr, sep = threshold(tr, col)
            entry = dict(threshold=thr, separates_train=sep, arms={})
            for k, arm in ARMS.items():
                t_arm = df[(df["arm"] == arm) & (df["seed"] == 0) & df["size"].isin(TRAIN_SIZES)]
                ex = extrapolate(t_arm, col, n5)
                entry["arms"][k] = {str(lr): dict(extrapolated_logit=v, predicted_failed=bool(v > thr)) for lr, v in ex.items()}
            pred["steps"][str(s)] = entry
        pred["qk1_s5_lr_sensitivity_predicted_below"] = 0.15
        os.makedirs("predictions", exist_ok=True)
        with open(out_path, "w") as f:
            json.dump(pred, f, indent=1, default=float)
        for s, e in pred["steps"].items():
            calls = {k: [lr for lr, v in d.items() if v["predicted_failed"]] for k, d in e["arms"].items()}
            print(f"step {s}: threshold {e['threshold']:.4g} (separates train: {e['separates_train']}); predicted failing lrs {calls}")
        print(f"-> {out_path}: commit it before running configs/4_s5_followup.yaml")
        return

    if a.check:
        with open("predictions/s5_followup.json") as f:
            pred = json.load(f)
        report = dict(rows=[], summary={})
        for k, seed in [("qk0", 1), ("qk1", 0)]:
            g = df[(df["size"] == "s5") & (df["arm"] == ARMS[k]) & (df["seed"] == seed)]
            if len(g) == 0:
                print(f"no s5 results for {k} seed {seed} yet")
                continue
            for s in PREREG_STEPS:
                e = pred["steps"][str(s)]
                own = extr = 0
                for r in g.itertuples():
                    own_flag = bool(getattr(r, f"logit_{s}") > e["threshold"])
                    ex = e["arms"][k].get(str(float(r.lr)))
                    ex_flag = ex["predicted_failed"] if ex else None
                    own += own_flag == bool(r.failed)
                    extr += ex_flag == bool(r.failed)
                    report["rows"].append(dict(test=f"{k} seed {seed}", step=s, lr=r.lr, failed=bool(r.failed),
                                               own_logit=getattr(r, f"logit_{s}"), own_flag=own_flag,
                                               extrapolated=(ex or {}).get("extrapolated_logit"), extrap_flag=ex_flag,
                                               final_val=r.final_val))
                report["summary"][f"{k} seed {seed}, step {s}"] = dict(own_logit_correct=own, extrapolation_correct=extr, n=len(g))
                print(f"{k} seed {seed}, step {s}: own-logit rule {own}/{len(g)}, extrapolation {extr}/{len(g)}")
            if k == "qk1":
                L0 = g["init_val"].max()
                Lx = g["final_val"].fillna(L0).clip(upper=L0)
                sens = float((Lx - Lx.min()).mean()) if len(g) == 7 else float("nan")
                report["summary"]["qk1 s5 lr_sensitivity"] = dict(value=sens, predicted_below=pred["qk1_s5_lr_sensitivity_predicted_below"])
                print(f"qk1 s5 LR sensitivity {sens:.4f} (predicted below {pred['qk1_s5_lr_sensitivity_predicted_below']})")
        with open("predictions/s5_followup_check.json", "w") as f:
            json.dump(report, f, indent=1, default=float)
        return
    ap.print_help()


if __name__ == "__main__":
    main()
