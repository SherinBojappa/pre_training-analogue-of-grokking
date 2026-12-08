"""
Threshold ablation: show t_after (first checkpoint where validation accuracy
crosses a given threshold) across multiple accuracy thresholds.

Usage:
    python interpretability/threshold_ablation.py \
        --results_dir result_plots \
        --out_dir interp_results/threshold_ablation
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
    "determiner_noun_agreement_2",
    "regular_plural_subject_verb_agreement_1",
    "regular_plural_subject_verb_agreement_2",
    "irregular_past_participle_verbs",
    "existential_there_subject_raising",
]
THRESHOLDS = [0.70, 0.75, 0.80, 0.85, 0.90]
STEPS = list(range(100, 2100, 100))


def first_step_above(df, col, threshold):
    # Sort by step before taking first to avoid depending on CSV row order.
    above = df.loc[df[col] >= threshold].sort_values("step")
    return int(above["step"].iloc[0]) if len(above) > 0 else None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results_dir", default="result_plots")
    parser.add_argument("--out_dir", default="interp_results/threshold_ablation")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    rows = []
    for dataset in DATASETS:
        csv_path = os.path.join(args.results_dir, dataset, "split_accuracy.csv")
        if not os.path.exists(csv_path):
            csv_path = os.path.join(args.results_dir, dataset, "split_accuracy_run1.csv")
        if not os.path.exists(csv_path):
            print(f"Missing: {csv_path}")
            continue
        df = pd.read_csv(csv_path)
        print(f"\n{dataset}")
        for thresh in THRESHOLDS:
            t_val = first_step_above(df, "val_acc", thresh)
            print(f"  thresh={thresh:.0%}: t_after={t_val}")
            rows.append({
                "dataset":   dataset,
                "threshold": thresh,
                "t_after":   t_val,
            })

    df_all = pd.DataFrame(rows)
    out_csv = os.path.join(args.out_dir, "threshold_ablation.csv")
    df_all.to_csv(out_csv, index=False)
    print(f"\nSaved: {out_csv}")

    # Heatmap: dataset × threshold → t_after
    pivot = df_all.pivot(index="dataset", columns="threshold", values="t_after")
    short_names = {
        "determiner_noun_agreement_1":             "Det.-Noun Agr. 1",
        "determiner_noun_agreement_2":             "Det.-Noun Agr. 2",
        "regular_plural_subject_verb_agreement_1": "Reg. Plural Subj.-Verb Agr. 1",
        "regular_plural_subject_verb_agreement_2": "Reg. Plural Subj.-Verb Agr. 2",
        "irregular_past_participle_verbs":         "Irr. Past Participle Verb",
        "existential_there_subject_raising":       "Existential There Subject Raising",
    }
    pivot.index = [short_names.get(d, d) for d in pivot.index]

    fig, ax = plt.subplots(figsize=(8, 4))
    data = pivot.values.astype(float)
    masked = np.where(np.isnan(data), -1, data)
    im = ax.imshow(masked, aspect="auto", cmap="YlOrRd")
    ax.set_xticks(range(len(THRESHOLDS)))
    ax.set_xticklabels([f"{t:.0%}" for t in THRESHOLDS])
    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels(pivot.index)
    ax.set_xlabel("Accuracy threshold")
    ax.set_title("")
    for i in range(len(pivot.index)):
        for j in range(len(THRESHOLDS)):
            val = data[i, j]
            label = str(int(val)) if not np.isnan(val) else "N/A"
            ax.text(j, i, label, ha="center", va="center", fontsize=10, fontweight="bold")
    plt.colorbar(im, ax=ax, label="$t_{after}$ (training step)")
    plt.tight_layout()
    out_png = os.path.join(args.out_dir, "threshold_ablation_heatmap.png")
    plt.savefig(out_png, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {out_png}")


if __name__ == "__main__":
    main()
