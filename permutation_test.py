"""
Permutation test for proxy split validity.

For each dataset and seed, randomly reassign examples to fake train/val splits
(keeping original sizes), recompute accuracy curves, and measure the grokking
strength (lag). Compare observed lag to the null distribution from permutations.

Usage:
    python permutation_test.py --n_permutations 1000
"""

import argparse
import csv
import glob
import json
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

STEPS = list(range(100, 2100, 100))

DATASETS = [
    "determiner_noun_agreement_1",
    "determiner_noun_agreement_2",
    "regular_plural_subject_verb_agreement_1",
    "regular_plural_subject_verb_agreement_2",
    "irregular_past_participle_verbs",
    "existential_there_subject_raising",
]

SHORT_NAMES = {
    "determiner_noun_agreement_1":             "Det.-Noun Agr. 1",
    "determiner_noun_agreement_2":             "Det.-Noun Agr. 2",
    "regular_plural_subject_verb_agreement_1": "Reg. Plural Subj.-Verb Agr. 1",
    "regular_plural_subject_verb_agreement_2": "Reg. Plural Subj.-Verb Agr. 2",
    "irregular_past_participle_verbs":         "Irr. Past Participle Verbs",
    "existential_there_subject_raising":       "Exist. There Subj. Raising",
}

# Folder with one lm_eval --log_samples results directory per seed (run1/, run2/, run3/).
LM_EVAL_ROOT = os.environ.get("LM_EVAL_RESULTS", "lm_eval_results")
SEED_DIRS = {run: os.path.join(LM_EVAL_ROOT, run) for run in ("run1", "run2", "run3")}

TRAIN_VAL_DIR = "train_val_ds"
THRESHOLD = 0.80


def find_samples_file(results_dir, step, task):
    candidates = glob.glob(
        f"{results_dir}/model_{step}/**/samples_*.jsonl",
        recursive=True,
    )
    if not candidates:
        return None
    task_token_re = re.compile(rf"(?:^|_){re.escape(task)}(?:_|\.)")
    matches = [p for p in candidates if task_token_re.search(os.path.basename(p))]
    if not matches:
        return None
    matches.sort()
    return matches[0]


def load_all_examples(results_dir, task):
    """Load per-example accuracy for all checkpoints.

    Returns dict: (sentence_good, sentence_bad) -> {step: acc}
    """
    examples = {}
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
                if key not in examples:
                    examples[key] = {}
                examples[key][step] = rec["acc"]
    return examples


def load_split_keys(jsonl_path):
    keys = set()
    with open(jsonl_path) as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            keys.add((rec["doc"]["sentence_good"], rec["doc"]["sentence_bad"]))
    return keys


def compute_accuracy_curve(example_accs, key_set):
    """Given per-example accs and a set of keys, return accuracy per step."""
    accs = {}
    for step in STEPS:
        vals = [example_accs[k][step] for k in key_set
                if k in example_accs and step in example_accs[k]]
        if vals:
            accs[step] = np.mean(vals)
    return accs


def grokking_strength(train_curve, val_curve, threshold=THRESHOLD):
    """Step lag between train and val reaching threshold. None if either never reaches."""
    train_step = None
    val_step = None
    for step in STEPS:
        if train_step is None and train_curve.get(step, 0) >= threshold:
            train_step = step
        if val_step is None and val_curve.get(step, 0) >= threshold:
            val_step = step
    if train_step is None or val_step is None:
        return None
    return val_step - train_step


def run_permutation_test(example_accs, train_keys, val_keys, n_perm, rng):
    all_keys = list(train_keys | val_keys)
    n_train = len(train_keys)

    observed_train = compute_accuracy_curve(example_accs, train_keys)
    observed_val = compute_accuracy_curve(example_accs, val_keys)
    observed_lag = grokking_strength(observed_train, observed_val)

    null_lags = []
    null_curves_train = []
    null_curves_val = []

    for _ in range(n_perm):
        perm = rng.permutation(len(all_keys))
        fake_train = {all_keys[i] for i in perm[:n_train]}
        fake_val = {all_keys[i] for i in perm[n_train:]}

        ft = compute_accuracy_curve(example_accs, fake_train)
        fv = compute_accuracy_curve(example_accs, fake_val)
        null_curves_train.append(ft)
        null_curves_val.append(fv)
        null_lags.append(grokking_strength(ft, fv))

    return observed_lag, observed_train, observed_val, null_lags, null_curves_train, null_curves_val


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n_permutations", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out_dir", default="result_plots/permutation_test")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    fig, axes = plt.subplots(len(DATASETS), 3, figsize=(18, 4 * len(DATASETS)))
    fig.patch.set_facecolor("white")

    all_results = {}

    for row, dataset in enumerate(DATASETS):
        print(f"\n{'='*60}")
        print(f"Dataset: {dataset}")
        print(f"{'='*60}")

        train_keys = load_split_keys(
            os.path.join(TRAIN_VAL_DIR, dataset, "train_ds.jsonl"))
        val_keys = load_split_keys(
            os.path.join(TRAIN_VAL_DIR, dataset, "val_ds.jsonl"))
        print(f"  Real split: {len(train_keys)} train, {len(val_keys)} val")

        seed_results = {}
        for seed_name, seed_dir in SEED_DIRS.items():
            print(f"\n  --- {seed_name} ---")
            example_accs = load_all_examples(seed_dir, dataset)
            print(f"  Loaded {len(example_accs)} examples across {len(STEPS)} steps")

            observed_lag, obs_train, obs_val, null_lags, null_trains, null_vals = \
                run_permutation_test(example_accs, train_keys, val_keys,
                                     args.n_permutations, rng)

            if observed_lag is not None:
                count = sum(1 for l in null_lags
                            if l is not None and l >= observed_lag)
                p_value = (count + 1) / (len(null_lags) + 1)
            else:
                p_value = None

            seed_results[seed_name] = {
                "observed_lag": observed_lag,
                "p_value": p_value,
                "null_lags": null_lags,
                "obs_train": obs_train,
                "obs_val": obs_val,
                "null_trains": null_trains,
                "null_vals": null_vals,
                "n_null_none": sum(1 for l in null_lags if l is None),
            }

            lag_str = f"{observed_lag}" if observed_lag is not None else "N/A"
            p_str = f"{p_value:.4f}" if p_value is not None else "N/A"
            non_none_nulls = [l for l in null_lags if l is not None]
            print(f"  Observed lag: {lag_str} steps")
            print(f"  Null lags (non-None): {len(non_none_nulls)}/{args.n_permutations}")
            if non_none_nulls:
                print(f"  Null lag median: {np.median(non_none_nulls):.0f}, "
                      f"mean: {np.mean(non_none_nulls):.1f}")
            print(f"  p-value: {p_str}")

        all_results[dataset] = seed_results

        # --- Plotting ---
        for col, (seed_name, sr) in enumerate(seed_results.items()):
            ax = axes[row, col] if len(DATASETS) > 1 else axes[col]
            ax.set_facecolor("white")

            # Null distribution envelope
            for nc_train, nc_val in zip(sr["null_trains"][:200], sr["null_vals"][:200]):
                steps_t = sorted(nc_train.keys())
                steps_v = sorted(nc_val.keys())
                ax.plot(steps_t, [nc_train[s] for s in steps_t],
                        color="grey", alpha=0.03, linewidth=0.5)
                ax.plot(steps_v, [nc_val[s] for s in steps_v],
                        color="grey", alpha=0.03, linewidth=0.5)

            # Real curves
            steps_t = sorted(sr["obs_train"].keys())
            steps_v = sorted(sr["obs_val"].keys())
            ax.plot(steps_t, [sr["obs_train"][s] for s in steps_t],
                    color="#4e79a7", linewidth=2, marker="o", markersize=3,
                    label="Train (exposure)", zorder=5)
            ax.plot(steps_v, [sr["obs_val"][s] for s in steps_v],
                    color="#e15759", linewidth=2, marker="o", markersize=3,
                    label="Val (exposure)", zorder=5)

            ax.axhline(THRESHOLD, color="black", linewidth=0.8, linestyle="--", alpha=0.4)
            ax.axhline(0.5, color="grey", linewidth=0.6, linestyle="--", alpha=0.3)
            ax.set_ylim(0.3, 1.05)
            ax.set_xlim(STEPS[0] - 50, STEPS[-1] + 50)

            lag_str = f"{sr['observed_lag']}" if sr["observed_lag"] is not None else "N/A"
            p_str = f"{sr['p_value']:.3f}" if sr["p_value"] is not None else "N/A"
            ax.set_title(f"{SHORT_NAMES[dataset]} — {seed_name}\n"
                         f"lag={lag_str}, p={p_str}", fontsize=9)

            if row == len(DATASETS) - 1:
                ax.set_xlabel("Training step", fontsize=9)
            if col == 0:
                ax.set_ylabel("Accuracy", fontsize=9)
            ax.tick_params(labelsize=7)
            ax.grid(axis="y", color="lightgrey", linewidth=0.4)

            if row == 0 and col == 0:
                ax.legend(fontsize=7, loc="lower right")

    plt.tight_layout()
    fig_path = os.path.join(args.out_dir, "permutation_test_per_seed.png")
    plt.savefig(fig_path, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"\nSaved figure: {fig_path}")

    # --- Lag histogram figure ---
    fig2, axes2 = plt.subplots(len(DATASETS), 3, figsize=(18, 4 * len(DATASETS)))
    fig2.patch.set_facecolor("white")

    for row, dataset in enumerate(DATASETS):
        for col, (seed_name, sr) in enumerate(all_results[dataset].items()):
            ax = axes2[row, col] if len(DATASETS) > 1 else axes2[col]
            ax.set_facecolor("white")

            non_none = [l for l in sr["null_lags"] if l is not None]
            if non_none:
                bins = np.arange(min(min(non_none), 0) - 50,
                                 max(max(non_none), sr["observed_lag"] or 0) + 150, 100)
                ax.hist(non_none, bins=bins, color="grey", alpha=0.6,
                        edgecolor="black", linewidth=0.5, label="Null distribution")

            if sr["observed_lag"] is not None:
                ax.axvline(sr["observed_lag"], color="#e15759", linewidth=2,
                           linestyle="--", label=f"Observed ({sr['observed_lag']})")

            p_str = f"{sr['p_value']:.3f}" if sr["p_value"] is not None else "N/A"
            ax.set_title(f"{SHORT_NAMES[dataset]} — {seed_name}\np={p_str}", fontsize=9)
            if row == len(DATASETS) - 1:
                ax.set_xlabel("Grokking strength (steps)", fontsize=9)
            if col == 0:
                ax.set_ylabel("Count", fontsize=9)
            ax.tick_params(labelsize=7)
            if row == 0 and col == 0:
                ax.legend(fontsize=7)

    plt.tight_layout()
    hist_path = os.path.join(args.out_dir, "permutation_test_lag_histograms.png")
    plt.savefig(hist_path, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"Saved figure: {hist_path}")

    # --- Save CSV ---
    csv_path = os.path.join(args.out_dir, "permutation_test_results.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "dataset", "seed", "observed_lag", "p_value",
            "null_mean", "null_median", "n_null_none",
        ])
        writer.writeheader()
        for dataset in DATASETS:
            for seed_name, sr in all_results[dataset].items():
                non_none = [l for l in sr["null_lags"] if l is not None]
                writer.writerow({
                    "dataset": dataset,
                    "seed": seed_name,
                    "observed_lag": sr["observed_lag"] if sr["observed_lag"] is not None else "",
                    "p_value": f"{sr['p_value']:.4f}" if sr["p_value"] is not None else "",
                    "null_mean": f"{np.mean(non_none):.1f}" if non_none else "",
                    "null_median": f"{np.median(non_none):.0f}" if non_none else "",
                    "n_null_none": sr["n_null_none"],
                })
    print(f"Saved CSV: {csv_path}")

    # --- Summary ---
    print(f"\n{'='*60}")
    print("SUMMARY")
    print(f"{'='*60}")
    for dataset in DATASETS:
        print(f"\n{SHORT_NAMES[dataset]}:")
        for seed_name, sr in all_results[dataset].items():
            lag_str = f"{sr['observed_lag']}" if sr["observed_lag"] is not None else "N/A"
            p_str = f"{sr['p_value']:.4f}" if sr["p_value"] is not None else "N/A"
            print(f"  {seed_name}: lag={lag_str} steps, p={p_str}")


if __name__ == "__main__":
    main()
