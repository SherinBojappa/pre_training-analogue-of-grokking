"""
Table 8: mean proxy-val log-likelihood margin (and accuracy) at selected
checkpoints for run1, plus the C4 training loss at the same steps.

Requires margin_curves_run1.csv from margin_analysis.py.

Usage:
    python margin/margin_table.py
"""

import csv
import os
import sys

OUT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(OUT_DIR)
sys.path.insert(0, OUT_DIR)

from lm_eval_utils import (  # noqa: E402
    load_all_examples, load_split_keys, compute_accuracy_curve,
    DATASETS, SHORT_NAMES, SEED_DIRS)

TRAIN_VAL_DIR = os.path.join(REPO_ROOT, "train_val_ds")
SEED = "run1"

TABLE_STEPS = [100, 200, 300, 400, 500, 600, 2000]
LOSS_CSV = os.path.join(OUT_DIR, "run1_60M_loss.csv")
LOSS_COL = "polished-leaf-7 - loss"


def load_margin_curves():
    """{dataset: {step: mean_margin}} from margin_curves_run1.csv."""
    curves = {}
    with open(os.path.join(OUT_DIR, f"margin_curves_{SEED}.csv")) as f:
        for r in csv.DictReader(f):
            curves.setdefault(r["dataset"], {})[int(r["step"])] = \
                float(r["mean_margin"])
    return curves


def load_loss():
    """{update_step: loss} from the wandb export.

    The wandb 'Step' axis counts micro-steps: it increments by 16 per
    optimizer update (2001 rows, 16..32016, for the 2000-update run), so
    update_step = wandb_step / 16 and wandb step 32016 = checkpoint 2000.
    """
    loss = {}
    with open(LOSS_CSV) as f:
        for r in csv.DictReader(f):
            loss[int(r["Step"]) // 16] = float(r[LOSS_COL])
    return loss


def loss_at(loss, step):
    nearest = min(loss, key=lambda s: abs(s - step))
    return loss[nearest], nearest


def main():
    margin_curves = load_margin_curves()
    loss = load_loss()

    acc_curves = {}
    for dataset in DATASETS:
        val_keys = load_split_keys(
            os.path.join(TRAIN_VAL_DIR, dataset, "val_ds.jsonl"))
        acc_curves[dataset] = compute_accuracy_curve(
            load_all_examples(SEED_DIRS[SEED], dataset), val_keys)

    print("Mean val margin (val accuracy) at selected steps")
    header = ["dataset"] + [f"step_{s}" for s in TABLE_STEPS]
    rows = []
    for dataset in DATASETS:
        row = {"dataset": SHORT_NAMES[dataset]}
        cells = []
        for s in TABLE_STEPS:
            m = margin_curves[dataset].get(s)
            a = acc_curves[dataset].get(s)
            cell = f"{m:+.2f} ({a:.2f})" if m is not None and a is not None \
                else ""
            row[f"step_{s}"] = cell
            cells.append(cell)
        rows.append(row)
        print(f"  {SHORT_NAMES[dataset]:34s} " + "  ".join(
            f"{c:14s}" for c in cells))

    loss_row = {"dataset": "Training loss"}
    loss_cells = []
    for s in TABLE_STEPS:
        val, _ = loss_at(loss, s)
        loss_row[f"step_{s}"] = f"{val:.2f}"
        loss_cells.append(f"{val:.2f}")
    rows.append(loss_row)
    print(f"  {'Training loss (shared)':34s} " + "  ".join(
        f"{c:14s}" for c in loss_cells))

    path = os.path.join(OUT_DIR, f"margin_table_{SEED}.csv")
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=header)
        writer.writeheader()
        writer.writerows(rows)
    print(f"  Saved: {path}")


if __name__ == "__main__":
    main()
