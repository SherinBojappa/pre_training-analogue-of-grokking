"""
Generate the dataset-selection funnel table for the paper.

Reads blimp_results.csv and categorizes all 67 BLiMP datasets into:
  - Already generalized: early accuracy (avg steps 100-300) >= 70%
  - Never generalizes:   peak accuracy < 80%
  - Candidate:           starts below 70%, reaches 80%

Outputs:
  1. Candidates table for the appendix (funnel_table.tex) — the 21 candidates
  2. Summary counts printed to stdout (for the methods-section paragraph)

Usage:
    python generate_funnel_table.py
"""

import csv
import os

RESULTS_CSV = os.path.join(os.path.dirname(__file__), "blimp_results.csv")
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "result_plots")

EARLY_THRESHOLD = 0.70
PEAK_THRESHOLD = 0.80
STEPS = list(range(100, 2100, 100))

CATEGORY_ALREADY = "already_generalized"
CATEGORY_NEVER = "never_reaches_80"
CATEGORY_CANDIDATE = "candidate"


def classify(early_avg, peak):
    if early_avg >= EARLY_THRESHOLD:
        return CATEGORY_ALREADY
    elif peak < PEAK_THRESHOLD:
        return CATEGORY_NEVER
    else:
        return CATEGORY_CANDIDATE


def load_and_classify():
    with open(RESULTS_CSV) as f:
        rows = [r for r in csv.DictReader(f) if r["Task"] != "blimp (overall)"]

    records = []
    for d in rows:
        name = d["Task"].replace("blimp_", "")
        accs = [float(d[f"model_{s}"]) for s in STEPS]
        early_avg = sum(accs[:3]) / 3
        peak = max(accs)
        final5 = sum(accs[-5:]) / 5
        cat = classify(early_avg, peak)
        records.append({
            "name": name,
            "early_avg": early_avg,
            "peak": peak,
            "final5": final5,
            "category": cat,
        })
    return records


def generate_candidate_table(records):
    """Table listing only the 21 candidate datasets."""
    cands = [r for r in records if r["category"] == CATEGORY_CANDIDATE]
    cands.sort(key=lambda r: -r["peak"])

    lines = []
    lines.append(r"\begin{table}[t]")
    lines.append(r"\centering")
    lines.append(r"\small")
    lines.append(r"\caption{The 21 candidate datasets that pass both selection"
                 r" criteria (early accuracy $<70\%$ and peak accuracy"
                 r" $\geq 80\%$). \textbf{Early}: mean accuracy over steps"
                 r" 100--300. \textbf{Peak}: maximum accuracy across all"
                 r" checkpoints. \textbf{Final}: mean accuracy over steps"
                 r" 1600--2000.}")
    lines.append(r"\label{tab:candidates}")
    lines.append(r"\begin{tabular}{lccc}")
    lines.append(r"\toprule")
    lines.append(r"\textbf{Dataset} & \textbf{Early} & \textbf{Peak}"
                 r" & \textbf{Final} \\")
    lines.append(r"\midrule")

    for r in cands:
        tex_name = r["name"].replace("_", r"\_")
        lines.append(
            f"{tex_name} & {r['early_avg']:.1%} & {r['peak']:.1%}"
            f" & {r['final5']:.1%} \\\\"
        )

    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append(r"\end{table}")
    return "\n".join(lines) + "\n"


def main():
    records = load_and_classify()

    counts = {}
    for r in records:
        counts[r["category"]] = counts.get(r["category"], 0) + 1

    print(f"Total BLiMP datasets: {len(records)}")
    print(f"  Already generalized (early avg >= {EARLY_THRESHOLD:.0%}): "
          f"{counts.get(CATEGORY_ALREADY, 0)}")
    print(f"  Never reaches 80%  (peak < {PEAK_THRESHOLD:.0%}):        "
          f"{counts.get(CATEGORY_NEVER, 0)}")
    print(f"  Candidates:                                     "
          f"{counts.get(CATEGORY_CANDIDATE, 0)}")

    # Write candidate table
    cand_tex = generate_candidate_table(records)
    cand_path = os.path.join(OUTPUT_DIR, "funnel_table.tex")
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    with open(cand_path, "w") as f:
        f.write(cand_tex)
    print(f"\nCandidate table written to: {cand_path}")


if __name__ == "__main__":
    main()
