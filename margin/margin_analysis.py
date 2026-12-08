"""
Continuous log-likelihood margin analysis (run1).

Checks whether the accuracy jump is an artifact of the discrete 0/1 metric:
accuracy thresholds the continuous quantity
margin = log P(sentence_good) - log P(sentence_bad) at zero, so smoothly rising
margins can produce an abrupt accuracy jump. Here we plot the mean margin on
proxy-val examples across checkpoints and fit the same four-parameter logistic
used for the accuracy curves. If the margin itself plateaus and then rises
sharply, the transition is not a thresholding artifact.

Outputs (in margin/):
  - margin_curves_run1.csv     per-checkpoint mean/median margin per dataset
  - margin_fit_results_run1.csv logistic fit parameters per dataset
  - margin_curves_run1.png     margin curves + fits, accuracy overlaid

Usage:
    python margin/margin_analysis.py
"""

import csv
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import curve_fit

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from lm_eval_utils import (  # noqa: E402
    find_samples_file, load_split_keys, load_all_examples,
    compute_accuracy_curve, DATASETS, SHORT_NAMES, SEED_DIRS, STEPS)

TRAIN_VAL_DIR = os.path.join(REPO_ROOT, "train_val_ds")
OUT_DIR = os.path.dirname(os.path.abspath(__file__))
SEED = "run1"


def load_margins(results_dir, task):
    """Per-example margin log P(good) - log P(bad) at each checkpoint.
    Returns {(sentence_good, sentence_bad): {step: margin}}."""
    margins = {}
    n_mismatch = 0
    for step in STEPS:
        sf = find_samples_file(results_dir, step, task)
        if sf is None:
            continue
        with open(sf) as f:
            for line in f:
                if not line.strip():
                    continue
                rec = json.loads(line)
                key = (rec["doc"]["sentence_good"], rec["doc"]["sentence_bad"])
                ll_good = float(rec["filtered_resps"][0][0])
                ll_bad = float(rec["filtered_resps"][1][0])
                margin = ll_good - ll_bad
                # sanity: accuracy should equal margin > 0
                if bool(rec["acc"]) != (margin > 0):
                    n_mismatch += 1
                margins.setdefault(key, {})[step] = margin
    if n_mismatch:
        print(f"  WARNING: {n_mismatch} records where acc != (margin > 0)")
    return margins


def margin_curve(example_margins, key_set):
    """Mean and median margin over key_set at each checkpoint."""
    mean_c, median_c = {}, {}
    for step in STEPS:
        vals = [example_margins[k][step] for k in key_set
                if k in example_margins and step in example_margins[k]]
        if vals:
            mean_c[step] = float(np.mean(vals))
            median_c[step] = float(np.median(vals))
    return mean_c, median_c


def sigmoid(t, base, gain, k, t0):
    return base + gain / (1.0 + np.exp(-k * (t - t0)))


def fit_curve(steps, vals):
    """Logistic fit; margins are unbounded, so wide base/gain bounds."""
    steps = np.asarray(steps, dtype=float)
    vals = np.asarray(vals, dtype=float)
    p0 = [vals.min(), vals.max() - vals.min(), 0.01,
          steps[np.argmax(np.diff(vals)) + 1]]
    bounds = ([-50.0, 0.0, 1e-4, steps.min()],
              [50.0, 100.0, 1.0, steps.max() + 500])
    try:
        popt, _ = curve_fit(sigmoid, steps, vals, p0=p0, bounds=bounds,
                            maxfev=20000)
    except RuntimeError:
        return None
    base, gain, k, t0 = popt
    pred = sigmoid(steps, *popt)
    ss_res = np.sum((vals - pred) ** 2)
    ss_tot = np.sum((vals - vals.mean()) ** 2)
    return {
        "base": base, "gain": gain, "k": k, "t0": t0,
        "plateau_end": t0 - np.log(9) / k,
        "width_20_80": 2 * np.log(4) / k,
        "r2": 1 - ss_res / ss_tot if ss_tot > 0 else np.nan,
    }


def main():
    seed_dir = SEED_DIRS[SEED]
    curve_rows, fit_rows = [], []
    all_curves = {}

    for dataset in DATASETS:
        val_keys = load_split_keys(
            os.path.join(TRAIN_VAL_DIR, dataset, "val_ds.jsonl"))
        print(f"{SHORT_NAMES[dataset]}:")
        example_margins = load_margins(seed_dir, dataset)
        mean_c, median_c = margin_curve(example_margins, val_keys)

        steps = [s for s in STEPS if s in mean_c]
        vals = [mean_c[s] for s in steps]
        all_curves[dataset] = (steps, vals)

        for s in steps:
            curve_rows.append({"dataset": dataset, "step": s,
                               "mean_margin": f"{mean_c[s]:.4f}",
                               "median_margin": f"{median_c[s]:.4f}"})

        fit = fit_curve(steps, vals)
        row = {"dataset": dataset, "short_name": SHORT_NAMES[dataset]}
        if fit is None:
            print("  fit failed")
        else:
            row.update({k: f"{v:.4f}" for k, v in fit.items()})
            print(f"  base={fit['base']:.3f} gain={fit['gain']:.3f} "
                  f"t0={fit['t0']:.0f} plateau_end={fit['plateau_end']:.0f} "
                  f"width_20_80={fit['width_20_80']:.0f} r2={fit['r2']:.3f}")
        fit_rows.append(row)

    with open(os.path.join(OUT_DIR, f"margin_curves_{SEED}.csv"), "w",
              newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["dataset", "step",
                                               "mean_margin", "median_margin"])
        writer.writeheader()
        writer.writerows(curve_rows)

    with open(os.path.join(OUT_DIR, f"margin_fit_results_{SEED}.csv"), "w",
              newline="") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "dataset", "short_name", "base", "gain", "k", "t0",
            "plateau_end", "width_20_80", "r2"])
        writer.writeheader()
        writer.writerows(fit_rows)
    print(f"\nSaved CSVs in {OUT_DIR}")

    # Figure: margin (left axis) with fit, accuracy overlaid (right axis)

    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    fig.patch.set_facecolor("white")
    t_fine = np.linspace(STEPS[0], STEPS[-1], 400)

    for i, dataset in enumerate(DATASETS):
        ax = axes[i // 3, i % 3]
        ax.set_facecolor("white")
        steps, vals = all_curves[dataset]

        ax.plot(steps, vals, "o", color="#4e79a7", markersize=4,
                label="Mean margin (val)")
        fit = fit_curve(steps, vals)
        if fit is not None:
            ax.plot(t_fine, sigmoid(t_fine, fit["base"], fit["gain"],
                                    fit["k"], fit["t0"]),
                    "-", color="#4e79a7", linewidth=1.5, alpha=0.8)
        ax.axhline(0.0, color="grey", linestyle=":", linewidth=1)
        ax.set_title(SHORT_NAMES[dataset], fontsize=10)
        ax.tick_params(labelsize=8)
        if i // 3 == 1:
            ax.set_xlabel("Training step", fontsize=9)
        if i % 3 == 0:
            ax.set_ylabel("log P(good) - log P(bad)", fontsize=9)

        # accuracy overlay
        val_keys = load_split_keys(
            os.path.join(TRAIN_VAL_DIR, dataset, "val_ds.jsonl"))
        acc_curve = compute_accuracy_curve(
            load_all_examples(SEED_DIRS[SEED], dataset), val_keys)
        acc_steps = [s for s in STEPS if s in acc_curve]
        ax2 = ax.twinx()
        ax2.plot(acc_steps, [acc_curve[s] for s in acc_steps], "s--",
                 color="#e15759", markersize=3, linewidth=1, alpha=0.6,
                 label="Accuracy (val)")
        ax2.set_ylim(0, 1.05)
        ax2.tick_params(labelsize=8, colors="#e15759")
        if i % 3 == 2:
            ax2.set_ylabel("Proxy-val accuracy", fontsize=9, color="#e15759")

        if i == 0:
            lines1, labels1 = ax.get_legend_handles_labels()
            lines2, labels2 = ax2.get_legend_handles_labels()
            ax.legend(lines1 + lines2, labels1 + labels2, fontsize=7,
                      loc="lower right")

    plt.tight_layout()
    plot_path = os.path.join(OUT_DIR, f"margin_curves_{SEED}.png")
    plt.savefig(plot_path, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"Saved: {plot_path}")


if __name__ == "__main__":
    main()
