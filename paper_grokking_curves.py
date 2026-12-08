"""
2x3 grokking curves: cumulative unique C4 exposure bars + train/val accuracy lines.

Usage:
    python paper_grokking_curves.py \
        --out_file result_plots/grokking_curves/combined_grokking_curves_6.png
"""

import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

DATASETS = [
    "determiner_noun_agreement_1",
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
    "irregular_past_participle_verbs":         "Irr. Past Participle Verb",
    "existential_there_subject_raising":       "Existential There Subject Raising",
}

STEPS = list(range(100, 2100, 100))
STEP_SIZE = 100


def load_unique_exposure(dataset):
    seen = set()
    cumul = []
    for step_end in STEPS:
        step_start = step_end - STEP_SIZE
        path = os.path.join(dataset, f"l0_{dataset}_steps_{step_start}_{step_end}.json")
        if os.path.exists(path):
            with open(path) as f:
                data = json.load(f)
            for phrase, count in data["l0_counts"]["grammatical"].items():
                if count > 0:
                    seen.add(phrase)
            for phrase, count in data["l0_counts"]["ungrammatical"].items():
                if count > 0:
                    seen.add(phrase)
        cumul.append(len(seen))
    return cumul


def load_agg_accuracy(dataset, results_dir):
    csv_path = os.path.join(results_dir, dataset, "split_accuracy_agg.csv")
    return pd.read_csv(csv_path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results_dir", default="result_plots")
    parser.add_argument(
        "--out_file",
        default="result_plots/grokking_curves/combined_grokking_curves_5.png",
    )
    args = parser.parse_args()

    import matplotlib.gridspec as gridspec

    fig = plt.figure(figsize=(16, 8))
    fig.patch.set_facecolor("white")
    gs = gridspec.GridSpec(2, 6, hspace=0.35, wspace=0.45)
    ax_specs = [
        gs[0, 0:2], gs[0, 2:4], gs[0, 4:6],
        gs[1, 1:3], gs[1, 3:5],
    ]
    axes_list = [fig.add_subplot(spec) for spec in ax_specs]

    all_exposure = {}
    for dataset in DATASETS:
        all_exposure[dataset] = load_unique_exposure(dataset)
    max_exposure = max(max(v) for v in all_exposure.values())

    exp_axes = []

    for ax, dataset in zip(axes_list, DATASETS):
        df = load_agg_accuracy(dataset, args.results_dir)
        df = df[df["train_acc_mean"].notna() & df["val_acc_mean"].notna()]
        df["train_se"] = df["train_acc_std"] / np.sqrt(df["train_n_seeds"])
        df["val_se"] = df["val_acc_std"] / np.sqrt(df["val_n_seeds"])

        cumul = all_exposure[dataset]

        ax.set_facecolor("white")

        ax_exp = ax.twinx()
        exp_axes.append(ax_exp)

        ax_exp.bar(
            STEPS, cumul, width=60,
            color="#f28e2b", alpha=0.30, edgecolor="#e07b1a",
            linewidth=0.6, zorder=0,
        )

        ax_exp.set_ylim(0, max_exposure * 1.1)
        ax_exp.tick_params(axis="y", labelsize=7, colors="black")
        ax_exp.spines["right"].set_color("black")
        ax_exp.spines["top"].set_visible(False)
        ax_exp.spines["left"].set_visible(False)
        ax_exp.spines["bottom"].set_visible(False)

        for col, se_col, color, label in [
            ("train_acc_mean", "train_se", "#4e79a7", "Train"),
            ("val_acc_mean", "val_se", "#e15759", "Val"),
        ]:
            ax.plot(
                df["step"], df[col],
                color=color, linewidth=2, marker="o", markersize=3,
                label=label, zorder=4,
            )
            ax.fill_between(
                df["step"],
                df[col] - df[se_col],
                df[col] + df[se_col],
                color=color, alpha=0.15, zorder=3,
            )

        ax.set_ylim(0, 1.05)
        ax.set_xlim(STEPS[0] - 50, STEPS[-1] + 50)
        ax.set_xticks(STEPS[::2])
        ax.set_xticklabels(
            [str(s) for s in STEPS[::2]],
            rotation=45, ha="right", fontsize=7,
        )
        ax.axhline(0.5, color="grey", linewidth=0.6, linestyle="--", alpha=0.4)
        ax.yaxis.set_major_formatter(
            plt.FuncFormatter(lambda y, _: f"{y:.0%}")
        )
        ax.tick_params(axis="y", labelsize=8)
        ax.spines["top"].set_visible(False)
        ax.grid(axis="y", color="lightgrey", linewidth=0.4, zorder=0)

        ax.set_title(SHORT_NAMES[dataset], fontsize=9, pad=6)

        ax.set_zorder(ax_exp.get_zorder() + 1)
        ax.patch.set_visible(False)

    train_line = plt.Line2D(
        [], [], color="#4e79a7", linewidth=2, marker="o", markersize=4,
        label="Train acc.",
    )
    val_line = plt.Line2D(
        [], [], color="#e15759", linewidth=2, marker="o", markersize=4,
        label="Val acc.",
    )
    exposure_patch = plt.matplotlib.patches.Patch(
        color="#f28e2b", alpha=0.30, label="Unique phrases seen in C4",
    )
    fig.legend(
        handles=[train_line, val_line, exposure_patch],
        loc="lower center", ncol=3, fontsize=10, frameon=False,
        bbox_to_anchor=(0.5, -0.01),
    )

    fig.text(
        0.5, 0.03, "Pre-training checkpoint",
        ha="center", fontsize=12,
    )
    fig.text(
        0.01, 0.5, "Accuracy",
        va="center", rotation="vertical", fontsize=12,
    )
    fig.text(
        0.99, 0.5, "Unique critical phrases seen in C4",
        va="center", rotation=-90, fontsize=10, color="black",
    )

    fig.subplots_adjust(left=0.05, right=0.95, bottom=0.08, top=0.97)

    os.makedirs(os.path.dirname(args.out_file), exist_ok=True)
    plt.savefig(
        args.out_file, dpi=200, bbox_inches="tight",
        facecolor=fig.get_facecolor(), edgecolor="none",
    )
    plt.close()
    print(f"Saved {args.out_file}")


if __name__ == "__main__":
    main()
