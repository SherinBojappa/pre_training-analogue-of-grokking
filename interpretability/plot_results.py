"""
Plotting for the concept-vector analyses.

Subcommands:
    concept_pref     — Concept-vector AUROC, final layer (Fig. 3) and all layers (Fig. 8)
    eff_rank_layers  — Effective rank, last layer (Fig. 4) and all layers (Fig. 9)

Usage:
    python interpretability/plot_results.py concept_pref --results_dir interp_results/concept_preference
    python interpretability/plot_results.py eff_rank_layers --results_dir interp_results/effective_rank_all_layers
"""

import argparse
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

DATASET_LABELS = {
    "determiner_noun_agreement_1": "Det.--Noun Agr. 1",
    "regular_plural_subject_verb_agreement_1": "Reg. Subj.--Verb Agr. 1",
    "regular_plural_subject_verb_agreement_2": "Reg. Subj.--Verb Agr. 2",
    "irregular_past_participle_verbs": "Irr. Past Part. Verb",
    "existential_there_subject_raising": "Exist. There Raising",
}

T_BEFORE_AFTER = {
    "determiner_noun_agreement_1":             (100, 700),
    "regular_plural_subject_verb_agreement_1": (100, 600),
    "regular_plural_subject_verb_agreement_2": (100, 800),
    "irregular_past_participle_verbs":         (100, 1000),
    "existential_there_subject_raising":       (100, 1100),
}

LAYER_COLORS = [
    "#4e79a7", "#76b7b2", "#59a14f", "#b6992d",
    "#f28e2b", "#e15759", "#b07aa1", "#555555",
]


def _add_grokking_lines(ax, ds):
    t_before, t_after = T_BEFORE_AFTER.get(ds, (None, None))
    if t_before is not None:
        ax.axvline(t_before, color="gray",  linestyle="--", linewidth=1, alpha=0.7)
        ax.axvline(t_after,  color="black", linestyle="--", linewidth=1, alpha=0.7)


def _add_grokking_shade(ax, ds):
    t_before, t_after = T_BEFORE_AFTER.get(ds, (None, None))
    if t_before is not None:
        ax.axvspan(t_before, t_after, color="orange", alpha=0.12)
        ax.axvline(t_before, color="gray", linestyle="--", linewidth=1, alpha=0.7)
        ax.axvline(t_after,  color="red",  linestyle="--", linewidth=1, alpha=0.7)


def _make_grid(datasets):
    import matplotlib.gridspec as gridspec
    n = len(datasets)
    if n == 5:
        fig = plt.figure(figsize=(16, 8))
        gs = gridspec.GridSpec(2, 6, hspace=0.35, wspace=0.45)
        ax_specs = [
            gs[0, 0:2], gs[0, 2:4], gs[0, 4:6],
            gs[1, 1:3], gs[1, 3:5],
        ]
        axes_list = [fig.add_subplot(spec) for spec in ax_specs]
        return fig, axes_list, None, None
    ncols = min(n, 2)
    nrows = (n + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(6 * ncols, 4.5 * nrows), squeeze=False)
    return fig, axes, nrows, ncols


def _hide_unused(axes, n, nrows, ncols):
    if nrows is None:
        return
    for idx in range(n, nrows * ncols):
        axes[idx // ncols][idx % ncols].set_visible(False)


def _save(fig, out_path):
    try:
        plt.tight_layout()
    except Exception:
        pass
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out_path}")


def _get_ax(axes, idx, nrows, ncols):
    if isinstance(axes, list):
        return axes[idx]
    return axes[idx // ncols][idx % ncols]


# ── concept preference ────────────────────────────────────────────────────────

def _concept_pref_two_lines(args, datasets, metric_good, metric_bad, ylabel, out_name):
    fig, axes, nrows, ncols = _make_grid(datasets)
    for idx, ds in enumerate(datasets):
        ax = _get_ax(axes, idx, nrows, ncols)
        csv_path = os.path.join(args.results_dir, f"concept_pref_{ds}.csv")
        if not os.path.exists(csv_path):
            ax.text(0.5, 0.5, "no data", ha="center", va="center", transform=ax.transAxes)
            continue
        df = pd.read_csv(csv_path)
        final_layer = df["layer"].max()
        df_l = df[df["layer"] == final_layer].sort_values("step")
        ax.plot(df_l["step"], df_l[metric_good],
                color="steelblue", linewidth=1.5, label="Grammatical")
        ax.plot(df_l["step"], df_l[metric_bad],
                color="tomato", linewidth=1.5, label="Ungrammatical")
        _add_grokking_shade(ax, ds)
        ax.grid(True, linestyle="--", linewidth=0.4, alpha=0.5)
        ax.set_xlabel("Step")
        ax.set_ylabel(ylabel)
        ax.set_title(DATASET_LABELS.get(ds, ds))
        if idx == 0:
            ax.legend(loc="lower right", fontsize=8)
    _hide_unused(axes, len(datasets), nrows, ncols)
    _save(fig, os.path.join(args.results_dir, out_name))


def _concept_pref_auroc(args, datasets, metric, ylabel, out_name):
    fig, axes, nrows, ncols = _make_grid(datasets)
    for idx, ds in enumerate(datasets):
        ax = _get_ax(axes, idx, nrows, ncols)
        csv_path = os.path.join(args.results_dir, f"concept_pref_{ds}.csv")
        if not os.path.exists(csv_path):
            ax.text(0.5, 0.5, "no data", ha="center", va="center", transform=ax.transAxes)
            continue
        df = pd.read_csv(csv_path)
        if metric not in df.columns:
            ax.text(0.5, 0.5, f"no {metric}", ha="center", va="center", transform=ax.transAxes)
            continue
        final_layer = df["layer"].max()
        df_l = df[df["layer"] == final_layer].sort_values("step")
        ax.plot(df_l["step"], df_l[metric],
                color="steelblue", linewidth=1.5)
        _add_grokking_shade(ax, ds)
        ax.axhline(0.5, color="black", linewidth=0.5, linestyle=":")
        ax.grid(True, linestyle="--", linewidth=0.4, alpha=0.5)
        ax.set_xlabel("Step")
        ax.set_ylabel(ylabel)
        ax.set_title(DATASET_LABELS.get(ds, ds))
        ax.set_ylim(0.35, 0.85)
    _hide_unused(axes, len(datasets), nrows, ncols)
    _save(fig, os.path.join(args.results_dir, out_name))


def _concept_pref_auroc_all_layers(args, datasets, metric, ylabel, out_name):
    fig, axes, nrows, ncols = _make_grid(datasets)
    for idx, ds in enumerate(datasets):
        ax = _get_ax(axes, idx, nrows, ncols)
        csv_path = os.path.join(args.results_dir, f"concept_pref_{ds}.csv")
        if not os.path.exists(csv_path):
            ax.text(0.5, 0.5, "no data", ha="center", va="center", transform=ax.transAxes)
            continue
        df = pd.read_csv(csv_path)
        if metric not in df.columns:
            ax.text(0.5, 0.5, f"no {metric}", ha="center", va="center", transform=ax.transAxes)
            continue
        # Skip layer 0 (embedding); relabel L1-L8 as L0-L7 to match attention plots
        for layer in sorted(df["layer"].unique()):
            if layer == 0:
                continue
            df_l = df[df["layer"] == layer].sort_values("step")
            display_layer = layer - 1
            color = LAYER_COLORS[display_layer % len(LAYER_COLORS)]
            ax.plot(df_l["step"], df_l[metric],
                    color=color, linewidth=1.2, label=f"L{display_layer}")
        _add_grokking_shade(ax, ds)
        ax.axhline(0.5, color="black", linewidth=0.5, linestyle=":")
        ax.grid(True, linestyle="--", linewidth=0.4, alpha=0.5)
        ax.set_xlabel("Step")
        ax.set_ylabel(ylabel)
        ax.set_title(DATASET_LABELS.get(ds, ds))
        ax.set_ylim(0.35, 0.90)
        if idx == 0:
            ax.legend(fontsize=6, ncol=2, loc="lower right")
    _hide_unused(axes, len(datasets), nrows, ncols)
    _save(fig, os.path.join(args.results_dir, out_name))


def _eff_rank_all_layers(args, datasets, out_name):
    fig, axes, nrows, ncols = _make_grid(datasets)
    for idx, ds in enumerate(datasets):
        ax = _get_ax(axes, idx, nrows, ncols)
        csv_path = os.path.join(args.results_dir, f"eff_rank_{ds}.csv")
        if not os.path.exists(csv_path):
            ax.text(0.5, 0.5, "no data", ha="center", va="center", transform=ax.transAxes)
            continue
        df = pd.read_csv(csv_path)
        # Skip layer 0 (embedding); relabel L1-L8 as L0-L7
        for layer in sorted(df["layer"].unique()):
            if layer == 0:
                continue
            df_l = df[df["layer"] == layer].sort_values("step")
            display_layer = layer - 1
            color = LAYER_COLORS[display_layer % len(LAYER_COLORS)]
            ax.plot(df_l["step"], df_l["effective_rank"],
                    color=color, linewidth=1.2, label=f"L{display_layer}")
        _add_grokking_shade(ax, ds)
        ax.grid(True, linestyle="--", linewidth=0.4, alpha=0.5)
        ax.set_xlabel("Step")
        ax.set_ylabel("Effective Rank")
        ax.set_title(DATASET_LABELS.get(ds, ds))
        if idx == 0:
            ax.legend(fontsize=6, ncol=2, loc="lower right")
    _hide_unused(axes, len(datasets), nrows, ncols)
    _save(fig, os.path.join(args.results_dir, out_name))


def _eff_rank_last_layer(args, datasets, out_name):
    fig, axes, nrows, ncols = _make_grid(datasets)
    for idx, ds in enumerate(datasets):
        ax = _get_ax(axes, idx, nrows, ncols)
        csv_path = os.path.join(args.results_dir, f"eff_rank_{ds}.csv")
        if not os.path.exists(csv_path):
            ax.text(0.5, 0.5, "no data", ha="center", va="center", transform=ax.transAxes)
            continue
        df = pd.read_csv(csv_path)
        last_layer = df["layer"].max()
        df_l = df[df["layer"] == last_layer].sort_values("step")
        ax.plot(df_l["step"], df_l["effective_rank"],
                color="steelblue", linewidth=1.8, marker="o", markersize=3)
        _add_grokking_shade(ax, ds)
        ax.grid(True, linestyle="--", linewidth=0.4, alpha=0.5)
        ax.set_xlabel("Step")
        ax.set_ylabel("Effective Rank")
        ax.set_title(DATASET_LABELS.get(ds, ds))
    _hide_unused(axes, len(datasets), nrows, ncols)
    _save(fig, os.path.join(args.results_dir, out_name))


def plot_eff_rank_layers(args):
    datasets = args.datasets or DATASETS
    _eff_rank_all_layers(args, datasets, "eff_rank_all_layers.png")
    _eff_rank_last_layer(args, datasets, "eff_rank_last_layer.png")


def plot_concept_pref(args):
    datasets = args.datasets or DATASETS

    _concept_pref_two_lines(args, datasets,
        "mean_cos_good", "mean_cos_bad",
        "Cosine Sim. to Concept Vec.", "concept_pref_cosine.png")

    _concept_pref_two_lines(args, datasets,
        "mean_dot_good", "mean_dot_bad",
        "Dot Product with Concept Vec.", "concept_pref_dot.png")

    _concept_pref_auroc(args, datasets,
        "cos_auroc", "AUROC (Cosine)", "concept_pref_auroc_cosine.png")

    _concept_pref_auroc(args, datasets,
        "dot_auroc", "AUROC (Dot Product)", "concept_pref_auroc_dot.png")

    _concept_pref_auroc_all_layers(args, datasets,
        "dot_auroc", "AUROC (Dot Product)", "concept_pref_auroc_dot_all_layers.png")


# ── CLI ────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)

    p_cpref = sub.add_parser("concept_pref")
    p_cpref.add_argument("--results_dir", default="interp_results/concept_preference")
    p_cpref.add_argument("--datasets", nargs="+")

    p_erl = sub.add_parser("eff_rank_layers")
    p_erl.add_argument("--results_dir", default="interp_results/effective_rank_all_layers")
    p_erl.add_argument("--datasets", nargs="+")

    args = parser.parse_args()

    commands = {
        "concept_pref": plot_concept_pref,
        "eff_rank_layers": plot_eff_rank_layers,
    }
    commands[args.command](args)


if __name__ == "__main__":
    main()
