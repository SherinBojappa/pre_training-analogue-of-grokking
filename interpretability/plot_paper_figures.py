"""
Generate paper-ready figures from existing attention analysis CSVs.

Produces:
  1. Per-layer attention-to-context curves (2x2, grammatical only)
  2. Per-layer entropy curves (2x2, grammatical only)
  3. Delta attention-to-context table (CSV + printed)

Usage:
    python interpretability/plot_paper_figures.py \
        --results_dir interpretability/attention_results \
        --out_dir interpretability/attention_results
"""

import argparse
import csv
import os
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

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
    "determiner_noun_agreement_1": (100, 700),
    "regular_plural_subject_verb_agreement_1": (100, 600),
    "regular_plural_subject_verb_agreement_2": (100, 800),
    "irregular_past_participle_verbs": (100, 1000),
    "existential_there_subject_raising": (100, 1100),
}

# 8 distinct colors, ordered cool → warm so layer depth is visually obvious
LAYER_COLORS = [
    "#4e79a7",  # L0 — steel blue
    "#76b7b2",  # L1 — teal
    "#59a14f",  # L2 — green
    "#b6992d",  # L3 — olive
    "#f28e2b",  # L4 — orange
    "#e15759",  # L5 — red
    "#b07aa1",  # L6 — purple
    "#555555",  # L7 — dark gray
]


def read_csv(csv_path):
    rows = []
    with open(csv_path) as f:
        reader = csv.DictReader(f)
        for r in reader:
            rows.append(
                {
                    "step": int(r["step"]),
                    "layer": int(r["layer"]),
                    "head": int(r["head"]),
                    "mean_entropy_good": float(r["mean_entropy_good"]),
                    "mean_entropy_bad": float(r["mean_entropy_bad"]),
                    "mean_attn_to_context_good": float(r["mean_attn_to_context_good"]),
                    "mean_attn_to_context_bad": float(r["mean_attn_to_context_bad"]),
                }
            )
    return rows


def compute_per_layer(rows, metric):
    """Average a metric across all heads within each layer, per step."""
    # {(step, layer): [values across heads]}
    grouped = defaultdict(list)
    for r in rows:
        grouped[(r["step"], r["layer"])].append(r[metric])

    steps = sorted(set(r["step"] for r in rows))
    n_layers = max(r["layer"] for r in rows) + 1

    # layer_curves[layer] = [mean_value_at_step_0, mean_value_at_step_1, ...]
    layer_curves = {}
    for layer in range(n_layers):
        vals = []
        for step in steps:
            v = grouped.get((step, layer), [])
            vals.append(np.mean(v) if v else float("nan"))
        layer_curves[layer] = vals

    return steps, layer_curves


def plot_per_layer_curves(all_data, metric, ylabel, out_path):
    """Top row: 3 panels, bottom row: 2 panels centered."""
    import matplotlib.gridspec as gridspec

    fig = plt.figure(figsize=(16, 8))
    gs = gridspec.GridSpec(2, 6, hspace=0.35, wspace=0.45)

    # Row 0: 3 panels spanning columns [0:2], [2:4], [4:6]
    # Row 1: 2 panels centered spanning columns [1:3], [3:5]
    ax_specs = [
        gs[0, 0:2], gs[0, 2:4], gs[0, 4:6],
        gs[1, 1:3], gs[1, 3:5],
    ]

    axes = [fig.add_subplot(spec) for spec in ax_specs]

    for idx, dataset_name in enumerate(DATASETS):
        ax = axes[idx]
        rows = all_data[dataset_name]
        t_before, t_after = T_BEFORE_AFTER[dataset_name]
        steps, layer_curves = compute_per_layer(rows, metric)

        for layer in sorted(layer_curves.keys()):
            ax.plot(
                steps,
                layer_curves[layer],
                color=LAYER_COLORS[layer],
                linewidth=1.5,
                label=f"L{layer}",
            )

        ax.axvspan(t_before, t_after, alpha=0.10, color="orange", zorder=1)
        ax.axvline(t_before, color="gray", linestyle="--", linewidth=1.0, zorder=2)
        ax.axvline(t_after, color="tomato", linestyle="--", linewidth=1.2, zorder=2)
        ax.set_xlabel("Pre-training step", fontsize=9)
        ax.set_ylabel(ylabel, fontsize=9)
        ax.set_title(DATASET_LABELS[dataset_name], fontsize=10)
        ax.tick_params(labelsize=8)
        ax.grid(True, linestyle="--", alpha=0.35)

    # Single legend for all panels
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="center right",
        fontsize=8,
        title="Layer",
        title_fontsize=9,
        bbox_to_anchor=(1.02, 0.5),
    )

    for ax in axes:
        leg = ax.get_legend()
        if leg:
            leg.remove()

    plt.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"Saved: {out_path}")


def compute_delta_table(all_data, top_n=3):
    """
    For each dataset, compute delta attn_to_context_good (t_after - t_before)
    per (layer, head). Returns full deltas for all (layer, head) combinations,
    plus a best-per-layer summary.
    """
    per_dataset_deltas = {}

    for dataset_name in DATASETS:
        rows = all_data[dataset_name]
        t_before, t_after = T_BEFORE_AFTER[dataset_name]

        before = {
            (r["layer"], r["head"]): r["mean_attn_to_context_good"]
            for r in rows
            if r["step"] == t_before
        }
        after = {
            (r["layer"], r["head"]): r["mean_attn_to_context_good"]
            for r in rows
            if r["step"] == t_after
        }

        deltas = {}
        for key in before:
            if key in after:
                deltas[key] = after[key] - before[key]

        per_dataset_deltas[dataset_name] = deltas

    # For each layer, find the best head independently per dataset
    n_layers = max(r["layer"] for rows in all_data.values() for r in rows) + 1
    n_heads = max(r["head"] for rows in all_data.values() for r in rows) + 1

    best_per_layer_ds = {}
    for layer in range(n_layers):
        best_per_layer_ds[layer] = {}
        for ds in DATASETS:
            best_head = 0
            best_delta = -float("inf")
            for head in range(n_heads):
                d = per_dataset_deltas[ds].get((layer, head), 0.0)
                if d > best_delta:
                    best_delta = d
                    best_head = head
            best_per_layer_ds[layer][ds] = (best_head, best_delta)

    return best_per_layer_ds, per_dataset_deltas, n_layers, n_heads


def print_and_save_table(
    best_per_layer_ds, per_dataset_deltas, n_layers, n_heads, out_path
):
    """Print the summary table (best head per layer) and save full + summary CSVs."""
    short_names = {
        "determiner_noun_agreement_1": "Det-Noun 1",
        "regular_plural_subject_verb_agreement_1": "Subj-Verb 1",
        "regular_plural_subject_verb_agreement_2": "Subj-Verb 2",
        "irregular_past_participle_verbs": "Irr-Past-Part",
        "existential_there_subject_raising": "Exist-There",
    }

    # --- Summary table (best head per layer, printed to stdout) ---
    header = f"{'Layer':<6}"
    for ds in DATASETS:
        header += f" {short_names[ds]:>16}"
    print()
    print(header)
    print("-" * len(header))

    summary_rows = []
    for layer in range(n_layers):
        line = f"{layer:<6}"
        row = {"layer": layer}
        for ds in DATASETS:
            head, delta = best_per_layer_ds[layer][ds]
            cell = f"H{head}: {delta:+.2f}"
            line += f" {cell:>16}"
            row[f"{short_names[ds]} head"] = head
            row[f"{short_names[ds]} delta"] = f"{delta:+.4f}"
        print(line)
        summary_rows.append(row)

    print()

    # Find best head per dataset (across all layers)
    print("Best head per dataset:")
    for ds in DATASETS:
        deltas = per_dataset_deltas[ds]
        best = max(deltas, key=deltas.get)
        print(f"  {short_names[ds]}: L{best[0]}H{best[1]} (Δ={deltas[best]:+.4f})")
    print()

    # Save summary CSV
    summary_fieldnames = ["layer"]
    for ds in DATASETS:
        summary_fieldnames += [f"{short_names[ds]} head", f"{short_names[ds]} delta"]
    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=summary_fieldnames)
        writer.writeheader()
        writer.writerows(summary_rows)
    print(f"Saved summary: {out_path}")

    # --- Full table (all layers × all heads) ---
    full_path = out_path.replace(".csv", "_full.csv")
    full_fieldnames = ["layer", "head"]
    for ds in DATASETS:
        full_fieldnames.append(short_names[ds])

    full_rows = []
    for layer in range(n_layers):
        for head in range(n_heads):
            row = {"layer": layer, "head": head}
            for ds in DATASETS:
                delta = per_dataset_deltas[ds].get((layer, head), 0.0)
                row[short_names[ds]] = f"{delta:+.4f}"
            full_rows.append(row)

    with open(full_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=full_fieldnames)
        writer.writeheader()
        writer.writerows(full_rows)
    print(f"Saved full table: {full_path}")

    # --- LaTeX table (all layers × all heads) ---
    latex_path = full_path.replace(".csv", ".tex")
    ds_short = [short_names[ds] for ds in DATASETS]

    # Find the best (layer, head) per dataset for bolding
    best_per_ds = {}
    for ds in DATASETS:
        deltas = per_dataset_deltas[ds]
        best_per_ds[ds] = max(deltas, key=deltas.get)

    with open(latex_path, "w") as f:
        f.write("\\begin{table}[t]\n")
        f.write("\\centering\n")
        f.write(
            "\\caption{$\\Delta$ attention-to-context (t\\textsubscript{after} $-$ t\\textsubscript{before}) for all layer--head combinations across five datasets. Bold indicates the best head per dataset.}\n"
        )
        f.write("\\label{tab:delta_attn}\n")
        f.write("\\small\n")
        f.write("\\begin{tabular}{cc" + "r" * len(DATASETS) + "}\n")
        f.write("\\toprule\n")
        f.write("Layer & Head & " + " & ".join(ds_short) + " \\\\\n")
        f.write("\\midrule\n")

        for layer in range(n_layers):
            for head in range(n_heads):
                cells = []
                for ds in DATASETS:
                    delta = per_dataset_deltas[ds].get((layer, head), 0.0)
                    val = f"{delta:+.2f}"
                    if best_per_ds[ds] == (layer, head):
                        val = f"\\textbf{{{val}}}"
                    cells.append(val)
                row_str = f"{layer} & {head} & " + " & ".join(cells) + " \\\\\n"
                f.write(row_str)

            # Add a small separator between layers
            if layer < n_layers - 1:
                f.write("\\addlinespace\n")

        f.write("\\bottomrule\n")
        f.write("\\end{tabular}\n")
        f.write("\\end{table}\n")

    print(f"Saved LaTeX table: {latex_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Generate paper-ready attention figures"
    )
    parser.add_argument(
        "--results_dir",
        default="interpretability/attention_results",
        help="Directory containing attention_metrics_*.csv files",
    )
    parser.add_argument(
        "--out_dir",
        default="interpretability/attention_results",
        help="Output directory for figures",
    )
    parser.add_argument(
        "--top_n",
        type=int,
        default=3,
        help="Number of top heads per dataset to include in table (default: 3)",
    )
    args = parser.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    # Read all CSVs
    all_data = {}
    for ds in DATASETS:
        csv_path = os.path.join(args.results_dir, f"attention_metrics_{ds}.csv")
        if not os.path.exists(csv_path):
            print(f"Warning: {csv_path} not found, skipping")
            continue
        all_data[ds] = read_csv(csv_path)
        print(f"Loaded {len(all_data[ds])} rows from {csv_path}")

    if not all_data:
        print("No data found.")
        return

    # Plot 1: per-layer attention-to-context curves
    plot_per_layer_curves(
        all_data,
        metric="mean_attn_to_context_good",
        ylabel="Mean attention to t_context",
        out_path=os.path.join(args.out_dir, "paper_attn_to_context_by_layer.png"),
    )

    # Plot 2: per-layer entropy curves
    plot_per_layer_curves(
        all_data,
        metric="mean_entropy_good",
        ylabel="Mean attention entropy",
        out_path=os.path.join(args.out_dir, "paper_entropy_by_layer.png"),
    )

    # Table: delta attention-to-context
    top_heads, per_dataset_deltas, n_layers, n_heads = compute_delta_table(
        all_data, top_n=args.top_n
    )
    print_and_save_table(
        top_heads,
        per_dataset_deltas,
        n_layers,
        n_heads,
        out_path=os.path.join(args.out_dir, "paper_delta_table.csv"),
    )

    # Plot 3: combined token-to-token heatmaps (grammatical only)
    plot_combined_heatmaps(
        args.results_dir,
        out_path=os.path.join(args.out_dir, "paper_combined_heatmaps.png"),
    )


def plot_combined_heatmaps(results_dir, out_path):
    """
    2×4 figure: top row = t_before, bottom row = t_after.
    Each column = one dataset. Grammatical sentences only.
    Loads .npz files saved by attention_analysis.py.
    """
    # Load heatmap data for each dataset
    heatmap_data = {}
    for ds in DATASETS:
        npz_path = os.path.join(results_dir, f"heatmap_data_{ds}.npz")
        if not os.path.exists(npz_path):
            print(f"Warning: {npz_path} not found, skipping combined heatmap")
            return
        heatmap_data[ds] = np.load(npz_path, allow_pickle=True)

    n_ds = len(DATASETS)
    fig, axes = plt.subplots(2, n_ds, figsize=(4 * n_ds, 7))

    for col, ds in enumerate(DATASETS):
        data = heatmap_data[ds]
        map_before = data["good_map_before"]
        map_after = data["good_map_after"]
        tokens = list(data["good_tokens"])
        best_layer = int(data["best_layer"])
        best_head = int(data["best_head"])
        t_before = int(data["t_before"])
        t_after = int(data["t_after"])

        for row, (m, step_label) in enumerate(
            [
                (map_before, f"step {t_before}"),
                (map_after, f"step {t_after}"),
            ]
        ):
            ax = axes[row, col]
            n = min(m.shape[0], len(tokens))
            im = ax.imshow(m[:n, :n], vmin=0, vmax=m[:n, :n].max(), cmap="viridis")
            ax.set_xticks(range(n))
            ax.set_yticks(range(n))
            ax.set_xticklabels(tokens[:n], rotation=90, fontsize=6)
            ax.set_yticklabels(tokens[:n], fontsize=6)
            plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

            if row == 0:
                ax.set_title(
                    f"{DATASET_LABELS[ds]}\nL{best_layer}H{best_head}",
                    fontsize=9,
                )

        # Row labels
        axes[0, 0].set_ylabel("t_before", fontsize=10)
        axes[1, 0].set_ylabel("t_after", fontsize=10)

    # fig.suptitle(
    #     "Attention heatmaps at best head (grammatical sentences, first example)",
    #     fontsize=12,
    # )
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()
