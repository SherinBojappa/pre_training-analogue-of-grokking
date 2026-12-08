"""
Compute train/val split accuracy across checkpoints using lm_eval --log_samples output.

Single-seed usage (backward-compatible):
    python compute_split_accuracy.py \
        --results_dir /path/to/results \
        --train_ds train_ds.jsonl \
        --val_ds val_ds.jsonl \
        --task determiner_noun_agreement_1

Multi-seed usage:
    python compute_split_accuracy.py \
        --results_dirs /path/seed1/blimp_full_evaluation \
                       /path/seed2/blimp_full_evaluation \
                       /path/seed3/blimp_full_evaluation \
        --seed_names run1 run2 run3 \
        --train_ds train_val_ds/determiner_noun_agreement_1/train_ds.jsonl \
        --val_ds   train_val_ds/determiner_noun_agreement_1/val_ds.jsonl \
        --task determiner_noun_agreement_1 \
        --out_dir result_plots/determiner_noun_agreement_1

Assumes folder structure:
    <results_dir>/
        model_100/samples_blimp_<task>_*.jsonl
        model_200/samples_blimp_<task>_*.jsonl
        ...

Outputs (multi-seed):
    <out_dir>/split_accuracy_<seed_name>.csv   — per-seed
    <out_dir>/split_accuracy_agg.csv           — mean ± std across seeds
"""

import argparse
import csv
import glob
import json
import os
import re

import numpy as np

STEPS = list(range(100, 2100, 100))


def load_example_set(jsonl_path):
    """Return set of (sentence_good, sentence_bad) from a BLiMP JSONL file."""
    examples = set()
    with open(jsonl_path) as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            examples.add((rec["doc"]["sentence_good"], rec["doc"]["sentence_bad"]))
    return examples


def find_samples_file(results_dir, step, task):
    """Find the samples JSONL for a given checkpoint step and task."""
    # NOTE: Do not use a raw substring glob like `*{task}*`.
    # e.g. `regular_plural_subject_verb_agreement_1` is a substring of
    # `irregular_plural_subject_verb_agreement_1`, which can cause the
    # irregular task's samples file to be selected.
    candidates = glob.glob(
        f"{results_dir}/model_{step}/**/samples_*.jsonl",
        recursive=True,
    )
    if not candidates:
        return None

    task_token_re = re.compile(rf"(?:^|_){re.escape(task)}(?:_|\\.)")
    matches = [p for p in candidates if task_token_re.search(os.path.basename(p))]
    if not matches:
        return None

    matches.sort()
    if len(matches) > 1:
        print(f"  step {step}: multiple matches for '{task}', using: {matches[0]}")
    return matches[0]


def compute_accuracy(samples_file, example_set):
    """Return (accuracy, n_matched) for examples in example_set from a samples file."""
    correct = 0
    total = 0
    with open(samples_file) as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            key = (rec["doc"]["sentence_good"], rec["doc"]["sentence_bad"])
            if key in example_set:
                correct += rec["acc"]
                total += 1
    if total == 0:
        return None, 0
    return correct / total, total


def run_single_seed(results_dir, task, train_set, val_set):
    """Return list of row dicts for one seed."""
    rows = []
    for step in STEPS:
        samples_file = find_samples_file(results_dir, step, task)
        if samples_file is None:
            print(f"  step {step}: samples file not found, skipping")
            continue
        train_acc, train_n = compute_accuracy(samples_file, train_set)
        val_acc, val_n = compute_accuracy(samples_file, val_set)
        fmt = lambda v: f"{v:.3f}" if v is not None else "None"
        print(f"  step {step:4d}:  train={fmt(train_acc)} (n={train_n})"
              f"  val={fmt(val_acc)} (n={val_n})")
        rows.append({
            "step": step,
            "train_acc": round(train_acc, 4) if train_acc is not None else None,
            "train_n": train_n,
            "val_acc": round(val_acc, 4) if val_acc is not None else None,
            "val_n": val_n,
        })
    return rows


def save_per_seed_csv(rows, path):
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=["step", "train_acc", "train_n", "val_acc", "val_n"]
        )
        writer.writeheader()
        for r in rows:
            writer.writerow({
                "step": r["step"],
                "train_acc": r["train_acc"] if r["train_acc"] is not None else "",
                "train_n": r["train_n"],
                "val_acc": r["val_acc"] if r["val_acc"] is not None else "",
                "val_n": r["val_n"],
            })
    print(f"Saved: {path}")


def save_agg_csv(all_rows_by_seed, path):
    """Aggregate across seeds: mean ± std for train_acc and val_acc at each step."""
    steps = sorted({r["step"] for rows in all_rows_by_seed.values() for r in rows})
    agg_rows = []
    for step in steps:
        train_vals = [
            r["train_acc"]
            for rows in all_rows_by_seed.values()
            for r in rows
            if r["step"] == step and r["train_acc"] is not None
        ]
        val_vals = [
            r["val_acc"]
            for rows in all_rows_by_seed.values()
            for r in rows
            if r["step"] == step and r["val_acc"] is not None
        ]
        agg_rows.append({
            "step": step,
            "train_acc_mean":  round(float(np.mean(train_vals)), 4) if train_vals else "",
            "train_acc_std":   round(float(np.std(train_vals)),  4) if len(train_vals) > 1 else "",
            "train_n_seeds":   len(train_vals),
            "val_acc_mean":    round(float(np.mean(val_vals)),   4) if val_vals else "",
            "val_acc_std":     round(float(np.std(val_vals)),    4) if len(val_vals) > 1 else "",
            "val_n_seeds":     len(val_vals),
        })

    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=["step", "train_acc_mean", "train_acc_std", "train_n_seeds",
                           "val_acc_mean", "val_acc_std", "val_n_seeds"]
        )
        writer.writeheader()
        writer.writerows(agg_rows)
    print(f"Saved: {path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    # Multi-seed args
    parser.add_argument(
        "--results_dirs", nargs="+",
        help="One results dir per seed (each with model_100/, model_200/, ...)",
    )
    parser.add_argument(
        "--seed_names", nargs="+",
        help="Short names for each seed (used in output filenames). "
             "Defaults to run1, run2, run3, ...",
    )

    # Single-seed backward-compat arg
    parser.add_argument(
        "--results_dir",
        help="Single-seed results dir (backward-compatible)",
    )

    parser.add_argument("--train_ds", required=True, help="Path to train_ds.jsonl")
    parser.add_argument("--val_ds",   required=True, help="Path to val_ds.jsonl")
    parser.add_argument("--task",     required=True, help="e.g. determiner_noun_agreement_1")
    parser.add_argument("--out_dir",    default=None, help="Output directory (multi-seed)")
    parser.add_argument("--output_csv", default="split_accuracy.csv",
                        help="Output CSV path (single-seed, backward-compat)")
    args = parser.parse_args()

    train_set = load_example_set(args.train_ds)
    val_set   = load_example_set(args.val_ds)
    print(f"Train examples: {len(train_set)}  |  Val examples: {len(val_set)}")

    # Resolve seed dirs
    if args.results_dirs:
        seed_dirs = args.results_dirs
        if args.seed_names:
            if len(args.seed_names) != len(seed_dirs):
                parser.error("--seed_names must have the same length as --results_dirs")
            seed_names = args.seed_names
        else:
            seed_names = [f"run{i+1}" for i in range(len(seed_dirs))]
    elif args.results_dir:
        seed_dirs  = [args.results_dir]
        seed_names = ["run1"]
    else:
        parser.error("Provide --results_dirs (multi-seed) or --results_dir (single-seed)")

    out_dir = args.out_dir or os.path.dirname(args.output_csv) or "."
    os.makedirs(out_dir, exist_ok=True)

    all_rows_by_seed = {}
    for name, d in zip(seed_names, seed_dirs):
        print(f"\n=== Seed: {name}  ({d}) ===")
        rows = run_single_seed(d, args.task, train_set, val_set)
        all_rows_by_seed[name] = rows
        per_seed_path = os.path.join(out_dir, f"split_accuracy_{name}.csv")
        save_per_seed_csv(rows, per_seed_path)

    if len(seed_dirs) > 1:
        agg_path = os.path.join(out_dir, "split_accuracy_agg.csv")
        save_agg_csv(all_rows_by_seed, agg_path)
    else:
        # Single-seed: also write to the legacy output_csv path
        save_per_seed_csv(all_rows_by_seed[seed_names[0]], args.output_csv)
