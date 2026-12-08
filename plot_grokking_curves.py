"""
Generic grokking-curve plotter for any model / checkpoint granularity.

Auto-discovers checkpoint steps from model_* directories and datasets
from the train/val split directory. Reuses compute_split_accuracy logic.

Usage:
    python plot_grokking_curves.py \
        --results_dir /path/to/blimp_full_evaluation \
        --train_val_dir train_val_ds \
        --label "60M Chinchilla" \
        --out_file grokking_curves.png

    # Compare two models side by side:
    python plot_grokking_curves.py \
        --results_dir /path/to/60m/blimp_full_evaluation \
                      /path/to/130m/blimp_full_evaluation \
        --labels "60M (200M tok)" "130M (200M tok)" \
        --train_val_dir train_val_ds \
        --out_file comparison.png

    # Restrict to specific datasets:
    python plot_grokking_curves.py \
        --results_dir /path/to/blimp_full_evaluation \
        --train_val_dir train_val_ds \
        --datasets determiner_noun_agreement_1 regular_plural_subject_verb_agreement_1 \
        --out_file subset.png
"""

import argparse
import glob
import json
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

THRESHOLD = 0.80
TRAIN_COLOR = "#4e79a7"
VAL_COLOR = "#e15759"
MODEL_COLORS = [
    ("#4e79a7", "#a0c4e8"),  # blue train, light blue val
    ("#e15759", "#f5a3a5"),  # red
    ("#59a14f", "#a8d99c"),  # green
    ("#edc948", "#f5e6a0"),  # yellow
]

SHORT_NAMES = {
    "determiner_noun_agreement_1":             "Det.-Noun Agr. 1",
    "determiner_noun_agreement_2":             "Det.-Noun Agr. 2",
    "regular_plural_subject_verb_agreement_1": "Reg. Subj.-Verb 1",
    "regular_plural_subject_verb_agreement_2": "Reg. Subj.-Verb 2",
    "irregular_past_participle_verbs":         "Irr. Past Part. Verb",
    "existential_there_subject_raising":       "Exist. There Raising",
    "irregular_plural_subject_verb_agreement_1": "Irreg. Subj.-Verb 1",
    "irregular_plural_subject_verb_agreement_2": "Irreg. Subj.-Verb 2",
    "determiner_noun_agreement_irregular_1":   "Det.-Noun Irreg. 1",
    "determiner_noun_agreement_irregular_2":   "Det.-Noun Irreg. 2",
    "determiner_noun_agreement_with_adj_2":    "Det.-Noun w/ Adj. 2",
    "determiner_noun_agreement_with_adjective_1": "Det.-Noun w/ Adj. 1",
    "determiner_noun_agreement_with_adj_irregular_1": "Det.-Noun w/ Adj. Irreg. 1",
    "determiner_noun_agreement_with_adj_irregular_2": "Det.-Noun w/ Adj. Irreg. 2",
}



def discover_steps(results_dir):
    """Auto-discover checkpoint steps from model_* directories."""
    steps = []
    for entry in os.listdir(results_dir):
        m = re.match(r"model_(\d+)$", entry)
        if m and os.path.isdir(os.path.join(results_dir, entry)):
            steps.append(int(m.group(1)))
    steps.sort()
    return steps


def discover_datasets(train_val_dir):
    """Auto-discover datasets from train/val split directory."""
    datasets = []
    for entry in sorted(os.listdir(train_val_dir)):
        d = os.path.join(train_val_dir, entry)
        if os.path.isdir(d) and os.path.exists(os.path.join(d, "train_ds.jsonl")):
            datasets.append(entry)
    return datasets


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
    return matches[0]


def compute_accuracy(samples_file, example_set):
    """Return (accuracy, n_matched) for examples in example_set."""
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


def compute_split_accuracy(results_dir, steps, task, train_set, val_set):
    """Compute train/val accuracy at each step. Returns list of dicts."""
    rows = []
    for step in steps:
        samples_file = find_samples_file(results_dir, step, task)
        if samples_file is None:
            continue
        train_acc, train_n = compute_accuracy(samples_file, train_set)
        val_acc, val_n = compute_accuracy(samples_file, val_set)
        rows.append({
            "step": step,
            "train_acc": round(train_acc, 4) if train_acc is not None else None,
            "train_n": train_n,
            "val_acc": round(val_acc, 4) if val_acc is not None else None,
            "val_n": val_n,
        })
    return rows


def first_step_above(steps, values, threshold):
    for step, val in zip(steps, values):
        if val is not None and not np.isnan(val) and val >= threshold:
            return step
    return None


def plot_single_model(datasets, all_data, label, out_file, threshold=THRESHOLD):
    """Plot grokking curves for a single model."""
    import matplotlib.gridspec as gridspec

    n = len(datasets)

    if n == 5:
        fig = plt.figure(figsize=(16, 8))
        fig.patch.set_facecolor("white")
        gs = gridspec.GridSpec(2, 6, hspace=0.35, wspace=0.45)
        ax_specs = [
            gs[0, 0:2], gs[0, 2:4], gs[0, 4:6],
            gs[1, 1:3], gs[1, 3:5],
        ]
        axes = [fig.add_subplot(spec) for spec in ax_specs]
    else:
        ncols = min(3, n)
        nrows = (n + ncols - 1) // ncols
        fig, axes_arr = plt.subplots(nrows, ncols, figsize=(5.5 * ncols, 4 * nrows))
        fig.patch.set_facecolor("white")
        if n == 1:
            axes = [axes_arr]
        else:
            axes = list(axes_arr.flat)

    for idx, dataset in enumerate(datasets):
        ax = axes[idx]
        ax.set_facecolor("white")
        rows = all_data[dataset]
        if not rows:
            ax.text(0.5, 0.5, "No data", ha="center", va="center",
                    transform=ax.transAxes)
            ax.set_title(SHORT_NAMES.get(dataset, dataset), fontsize=9, pad=6)
            continue

        steps = [r["step"] for r in rows]
        train_acc = [r["train_acc"] for r in rows]
        val_acc = [r["val_acc"] for r in rows]

        ax.plot(steps, train_acc, color=TRAIN_COLOR, linewidth=2,
                marker="o", markersize=3, label="Train (seen in C4)", zorder=4)
        ax.plot(steps, val_acc, color=VAL_COLOR, linewidth=2,
                marker="o", markersize=3, label="Val (unseen in C4)", zorder=4)

        ax.set_ylim(0, 1.05)
        ax.set_xlim(min(steps) - 50, max(steps) + 50)
        ax.axhline(0.5, color="grey", linewidth=0.6, linestyle="--", alpha=0.4)
        ax.axhline(threshold, color="black", linewidth=1.2, linestyle="--",
                   alpha=0.7, zorder=2)
        ax.yaxis.set_major_formatter(
            plt.FuncFormatter(lambda y, _: f"{y:.0%}"))
        ax.tick_params(axis="both", labelsize=8)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(axis="y", color="lightgrey", linewidth=0.4, zorder=0)
        ax.set_title(SHORT_NAMES.get(dataset, dataset), fontsize=9, pad=6)

    if n != 5:
        ncols = min(3, n)
        nrows = (n + ncols - 1) // ncols
        for idx in range(n, nrows * ncols):
            axes[idx].set_visible(False)

    handles = [
        plt.Line2D([], [], color=TRAIN_COLOR, linewidth=2, marker="o",
                   markersize=4, label="Train (seen in C4)"),
        plt.Line2D([], [], color=VAL_COLOR, linewidth=2, marker="o",
                   markersize=4, label="Val (unseen in C4)"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=2, fontsize=10,
               frameon=False, bbox_to_anchor=(0.5, -0.01))

    fig.text(0.5, 0.03, "Pre-training step", ha="center", fontsize=12)
    fig.text(0.01, 0.5, "Accuracy", va="center", rotation="vertical", fontsize=12)

    if n != 5:
        plt.tight_layout(rect=[0.03, 0.05, 1.0, 1.0])
    else:
        fig.subplots_adjust(left=0.05, right=0.98, bottom=0.08, top=0.97)
    os.makedirs(os.path.dirname(out_file) or ".", exist_ok=True)
    plt.savefig(out_file, dpi=200, bbox_inches="tight",
                facecolor=fig.get_facecolor(), edgecolor="none")
    plt.close()
    print(f"Saved {out_file}")


def plot_multi_model(datasets, all_model_data, labels, out_file,
                     threshold=THRESHOLD):
    """Plot grokking curves comparing multiple models side by side."""
    n_datasets = len(datasets)
    n_models = len(labels)
    fig, axes = plt.subplots(n_datasets, n_models,
                             figsize=(5.5 * n_models, 3.5 * n_datasets),
                             squeeze=False)
    fig.patch.set_facecolor("white")

    for row_idx, dataset in enumerate(datasets):
        for col_idx, (model_label, model_data) in enumerate(
                zip(labels, all_model_data)):
            ax = axes[row_idx, col_idx]
            ax.set_facecolor("white")
            rows = model_data.get(dataset, [])

            if not rows:
                ax.text(0.5, 0.5, "No data", ha="center", va="center",
                        transform=ax.transAxes)
            else:
                steps = [r["step"] for r in rows]
                train_acc = [r["train_acc"] for r in rows]
                val_acc = [r["val_acc"] for r in rows]

                ax.plot(steps, train_acc, color=TRAIN_COLOR, linewidth=2,
                        marker="o", markersize=3, zorder=4)
                ax.plot(steps, val_acc, color=VAL_COLOR, linewidth=2,
                        marker="o", markersize=3, zorder=4)

                ax.set_xlim(min(steps) - 50, max(steps) + 50)

            ax.set_ylim(0, 1.05)
            ax.axhline(0.5, color="grey", linewidth=0.6,
                       linestyle="--", alpha=0.4)
            ax.axhline(threshold, color="black", linewidth=1.2,
                       linestyle="--", alpha=0.7, zorder=2)
            ax.yaxis.set_major_formatter(
                plt.FuncFormatter(lambda y, _: f"{y:.0%}"))
            ax.tick_params(axis="both", labelsize=7)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            ax.grid(axis="y", color="lightgrey", linewidth=0.4, zorder=0)

            if row_idx == 0:
                ax.set_title(model_label, fontsize=10, pad=6)
            if col_idx == 0:
                ax.set_ylabel(SHORT_NAMES.get(dataset, dataset), fontsize=9)

    handles = [
        plt.Line2D([], [], color=TRAIN_COLOR, linewidth=2, marker="o",
                   markersize=4, label="Train (seen in C4)"),
        plt.Line2D([], [], color=VAL_COLOR, linewidth=2, marker="o",
                   markersize=4, label="Val (unseen in C4)"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=2, fontsize=10,
               frameon=False, bbox_to_anchor=(0.5, -0.01))
    fig.text(0.5, 0.02, "Pre-training step", ha="center", fontsize=12)

    plt.tight_layout(rect=[0.0, 0.04, 1.0, 1.0])
    os.makedirs(os.path.dirname(out_file) or ".", exist_ok=True)
    plt.savefig(out_file, dpi=200, bbox_inches="tight",
                facecolor=fig.get_facecolor(), edgecolor="none")
    plt.close()
    print(f"Saved {out_file}")


def print_summary_table(datasets, all_model_data, labels, threshold=THRESHOLD):
    """Print grokking strength summary table to stdout."""
    header_parts = ["Dataset"]
    for label in labels:
        header_parts.extend([f"{label} Train→{threshold:.0%}",
                             f"{label} Val→{threshold:.0%}",
                             f"{label} Lag"])
    header = " | ".join(f"{h:>20}" for h in header_parts)
    print("\nGrokking Strength Summary")
    print("=" * len(header))
    print(header)
    print("-" * len(header))

    for dataset in datasets:
        parts = [SHORT_NAMES.get(dataset, dataset)]
        for model_data in all_model_data:
            rows = model_data.get(dataset, [])
            if rows:
                steps = [r["step"] for r in rows]
                train_acc = [r["train_acc"] for r in rows]
                val_acc = [r["val_acc"] for r in rows]
                t_train = first_step_above(steps, train_acc, threshold)
                t_val = first_step_above(steps, val_acc, threshold)
                lag = (t_val - t_train) if (t_train and t_val) else None
                parts.append(str(t_train) if t_train else "—")
                parts.append(str(t_val) if t_val else "—")
                parts.append(str(lag) if lag is not None else "—")
            else:
                parts.extend(["—", "—", "—"])
        print(" | ".join(f"{p:>20}" for p in parts))


def main():
    parser = argparse.ArgumentParser(
        description="Generate grokking curves from BLiMP evaluation results.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--results_dir", nargs="+", required=True,
        help="One or more result directories (each with model_*/ subdirs)",
    )
    parser.add_argument(
        "--labels", nargs="+",
        help="Display labels for each results_dir (default: Model 1, Model 2, ...)",
    )
    parser.add_argument(
        "--train_val_dir", default="train_val_ds",
        help="Directory containing per-dataset train_ds.jsonl/val_ds.jsonl",
    )
    parser.add_argument(
        "--datasets", nargs="+",
        help="Datasets to plot (default: auto-discover from train_val_dir)",
    )
    parser.add_argument(
        "--threshold", type=float, default=THRESHOLD,
        help="Accuracy threshold for grokking lag (default: 0.80)",
    )
    parser.add_argument(
        "--out_file", default="grokking_curves.png",
        help="Output image path",
    )
    parser.add_argument(
        "--min_train", type=int, default=100,
        help="Exclude datasets with fewer than this many train examples (default: 100)",
    )
    parser.add_argument(
        "--table_only", action="store_true",
        help="Print summary table without generating plots",
    )
    args = parser.parse_args()

    labels = args.labels or [f"Model {i+1}" for i in range(len(args.results_dir))]
    if len(labels) != len(args.results_dir):
        parser.error("--labels must match --results_dir in length")

    datasets = args.datasets or discover_datasets(args.train_val_dir)
    if not datasets:
        parser.error(f"No datasets found in {args.train_val_dir}")

    if args.min_train > 0:
        filtered = []
        for ds in datasets:
            train_path = os.path.join(args.train_val_dir, ds, "train_ds.jsonl")
            if not os.path.exists(train_path):
                filtered.append(ds)
                continue
            n_train = sum(1 for line in open(train_path) if line.strip())
            if n_train >= args.min_train:
                filtered.append(ds)
            else:
                print(f"Excluding {ds} (train={n_train} < {args.min_train})")
        datasets = filtered

    print(f"Datasets: {datasets}")

    all_model_data = []
    for results_dir, label in zip(args.results_dir, labels):
        steps = discover_steps(results_dir)
        if not steps:
            print(f"WARNING: no model_* dirs in {results_dir}")
            all_model_data.append({})
            continue
        print(f"\n{'='*60}")
        print(f"{label}: {results_dir}")
        print(f"Steps: {steps[0]}..{steps[-1]} ({len(steps)} checkpoints, "
              f"granularity={steps[1]-steps[0] if len(steps)>1 else '?'})")
        print(f"{'='*60}")

        model_data = {}
        for dataset in datasets:
            train_path = os.path.join(args.train_val_dir, dataset, "train_ds.jsonl")
            val_path = os.path.join(args.train_val_dir, dataset, "val_ds.jsonl")
            if not os.path.exists(train_path) or not os.path.exists(val_path):
                print(f"  {dataset}: train/val split not found, skipping")
                continue
            train_set = load_example_set(train_path)
            val_set = load_example_set(val_path)
            print(f"\n  {dataset} (train={len(train_set)}, val={len(val_set)})")
            rows = compute_split_accuracy(results_dir, steps, dataset,
                                          train_set, val_set)
            model_data[dataset] = rows

            for r in rows:
                t_fmt = lambda v: f"{v:.3f}" if v is not None else "None"
                print(f"    step {r['step']:5d}: train={t_fmt(r['train_acc'])}"
                      f"  val={t_fmt(r['val_acc'])}")

        all_model_data.append(model_data)

    datasets_with_data = [d for d in datasets
                          if any(d in md and md[d] for md in all_model_data)]

    def has_positive_lag(dataset, threshold):
        for model_data in all_model_data:
            rows = model_data.get(dataset, [])
            if not rows:
                continue
            steps = [r["step"] for r in rows]
            train_acc = [r["train_acc"] for r in rows]
            val_acc = [r["val_acc"] for r in rows]
            t_train = first_step_above(steps, train_acc, threshold)
            t_val = first_step_above(steps, val_acc, threshold)
            if t_train is not None and t_val is not None and t_val > t_train:
                return True
        return False

    datasets_with_lag = [d for d in datasets_with_data
                         if has_positive_lag(d, args.threshold)]
    skipped = set(datasets_with_data) - set(datasets_with_lag)
    if skipped:
        print(f"\nSkipping {len(skipped)} dataset(s) with no positive lag: "
              f"{', '.join(sorted(skipped))}")
    datasets_with_data = datasets_with_lag

    if not datasets_with_data:
        print("\nERROR: No datasets produced any data.")
        print("Check that --results_dir points to the directory containing "
              "model_100/, model_200/, ... subdirectories.")
        for d in args.results_dir:
            steps = discover_steps(d)
            if not steps:
                print(f"  {d} — no model_* directories found")
            else:
                print(f"  {d} — found steps: {steps[:5]}...")
        return

    print_summary_table(datasets_with_data, all_model_data, labels,
                        args.threshold)

    if args.table_only:
        return

    if len(args.results_dir) == 1:
        plot_single_model(datasets_with_data, all_model_data[0],
                          labels[0], args.out_file, args.threshold)
    else:
        plot_multi_model(datasets_with_data, all_model_data, labels,
                         args.out_file, args.threshold)


if __name__ == "__main__":
    main()
