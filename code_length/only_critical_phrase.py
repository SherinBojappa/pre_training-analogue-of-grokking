"""
Code length of the critical phrase scored ON ITS OWN.

Each critical phrase is scored standalone — just the prefix token, then the
phrase, without the rest of the BLiMP sentence — so

    bits(phrase) = - sum_i log2 P(x_i | x_<i)

is the model's cost for that string with no supporting context (Eq. 1 in the
paper). This matches what the exposed/unexposed split measures: `proxy_training_data.py`
counted verbatim occurrences of the *phrase* in C4, not of the sentence it was
lifted from. If direct exposure teaches the model a string, the standalone score
is where it should show up most clearly.

Only the grammatical sentence's critical phrase is used, for both the exposed and
the unexposed split.

Usage:
    python code_length/only_critical_phrase.py \
        --model_dir ckpts/llama60m_run1 \
        --run_name run1
"""

import argparse
import csv
import os
import sys
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from phrase_utils import (  # noqa: E402
    PAPER_DATASETS,
    SHORT_NAMES,
    STEPS,
    T_BEFORE_AFTER,
    get_phrase_word_span,
    load_split,
    sum_bits,
    token_bits,
    word_span_to_char_span,
)

SPLIT_STYLE = {
    "exposed": {"color": "#1f77b4", "label": "Proxy train"},
    "unexposed": {"color": "#d62728", "label": "Proxy val"},
}


def build_examples(dataset, train_val_dir, tokenizer):
    """
    One entry per BLiMP pair: the grammatical sentence's critical phrase,
    tokenized on its own. Examples whose span cannot be resolved are dropped and
    counted rather than silently mismeasured.
    """
    examples, skipped = [], 0

    for split, fname in (("exposed", "train_ds.jsonl"), ("unexposed", "val_ds.jsonl")):
        path = os.path.join(train_val_dir, dataset, fname)
        if not os.path.exists(path):
            print(f"  [warn] missing {path}", flush=True)
            continue

        for rec in load_split(path):
            good, bad = rec["sentence_good"], rec["sentence_bad"]

            span = get_phrase_word_span(good, bad, dataset)
            if span is None:
                skipped += 1
                continue

            char_span = word_span_to_char_span(good, *span)
            if char_span is None:
                skipped += 1
                continue
            phrase = char_span[2]

            # The phrase alone -- no sentence around it.
            ids = tokenizer(phrase, add_special_tokens=False)["input_ids"]
            if not ids:
                skipped += 1
                continue

            examples.append(
                {
                    "doc_id": rec["doc_id"],
                    "split": split,
                    "phrase": phrase,
                    "ids": ids,
                }
            )

    return examples, skipped


def compute(args, tokenizer, prefix_id):
    per_dataset = {}
    for ds in args.datasets:
        examples, skipped = build_examples(ds, args.train_val_dir, tokenizer)
        n_exp = sum(1 for e in examples if e["split"] == "exposed")
        print(
            f"  {ds}: {len(examples)} usable (exposed {n_exp}, "
            f"unexposed {len(examples) - n_exp}), skipped {skipped}",
            flush=True,
        )
        if examples:
            per_dataset[ds] = examples

    if not per_dataset:
        raise SystemExit("No usable examples.")

    fieldnames = [
        "run",
        "dataset",
        "split",
        "doc_id",
        "step",
        "phrase",
        "n_tokens",
        "bits_total",
        "bits_per_token",
    ]

    with open(args.out_csv, "w", newline="") as fout:
        writer = csv.DictWriter(fout, fieldnames=fieldnames)
        writer.writeheader()

        for step in args.steps:
            ckpt = os.path.join(args.model_dir, f"model_{step}")
            if not os.path.isdir(ckpt):
                print(f"[skip] missing checkpoint {ckpt}", flush=True)
                continue

            t0 = time.time()
            model = AutoModelForCausalLM.from_pretrained(
                ckpt, torch_dtype=torch.bfloat16
            )
            model.to(args.device).eval()

            for ds, examples in per_dataset.items():
                rows = []
                for i in range(0, len(examples), args.batch_size):
                    chunk = examples[i : i + args.batch_size]
                    bits, lengths = token_bits(
                        model, [e["ids"] for e in chunk], args.device, prefix_id
                    )
                    for j, e in enumerate(chunk):
                        n = lengths[j]
                        total = sum_bits(bits[j], range(n))
                        rows.append(
                            {
                                "run": args.run_name,
                                "dataset": ds,
                                "split": e["split"],
                                "doc_id": e["doc_id"],
                                "step": step,
                                "phrase": e["phrase"],
                                "n_tokens": n,
                                "bits_total": round(total, 6),
                                "bits_per_token": round(total / n, 6),
                            }
                        )
                writer.writerows(rows)

            fout.flush()
            del model
            if args.device.startswith("cuda"):
                torch.cuda.empty_cache()
            print(f"step {step} done in {time.time() - t0:.1f}s", flush=True)

    print(f"\nWrote {args.out_csv}", flush=True)


def summarize(csv_path, column):
    """(dataset, split) -> (steps, means, standard errors)."""
    buckets = {}
    with open(csv_path) as f:
        for row in csv.DictReader(f):
            key = (row["dataset"], row["split"], int(row["step"]))
            buckets.setdefault(key, []).append(float(row[column]))

    out = {}
    for dataset, split, step in buckets:
        out.setdefault((dataset, split), {})[step] = buckets[(dataset, split, step)]

    summary = {}
    for key, by_step in out.items():
        steps = sorted(by_step)
        means, ses = [], []
        for s in steps:
            v = np.asarray(by_step[s], dtype=float)
            means.append(v.mean())
            ses.append(v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else 0.0)
        summary[key] = (np.array(steps), np.array(means), np.array(ses))
    return summary


def plot(summary, datasets, ylabel, title, out_path, splits=tuple(SPLIT_STYLE)):
    ncols = 3 if len(datasets) > 4 else 2
    nrows = (len(datasets) + ncols - 1) // ncols

    # Half-column grid so an incomplete last row can be centred instead of
    # hugging the left edge.
    fig = plt.figure(figsize=(5.0 * ncols, 3.6 * nrows))
    gs = fig.add_gridspec(nrows, 2 * ncols)
    axes = []
    for r in range(nrows):
        row = datasets[r * ncols : (r + 1) * ncols]
        offset = ncols - len(row)  # in half-column units
        for c in range(len(row)):
            axes.append(fig.add_subplot(gs[r, offset + 2 * c : offset + 2 * c + 2]))

    for ax, ds in zip(axes, datasets):
        window = T_BEFORE_AFTER.get(ds)
        if window is not None:
            t_before, t_after = window
            ax.axvspan(t_before, t_after, alpha=0.10, color="orange", zorder=1)
            ax.axvline(t_before, color="gray", linestyle="--", linewidth=1.0, zorder=2)
            ax.axvline(t_after, color="tomato", linestyle="--", linewidth=1.2, zorder=2)

        for split in splits:
            style = SPLIT_STYLE[split]
            if (ds, split) not in summary:
                continue
            steps, means, ses = summary[(ds, split)]
            ax.plot(steps, means, marker="o", ms=3, lw=1.6, **style)
            ax.fill_between(
                steps, means - ses, means + ses, color=style["color"], alpha=0.2
            )

        ax.set_title(SHORT_NAMES.get(ds, ds), fontsize=10)
        ax.set_xlabel("Training step")
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)

    if title:
        fig.suptitle(title, fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.96 if title else 1])
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    print(f"wrote {out_path}")


def write_summary_csv(summary, datasets, out_path):
    with open(out_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["dataset", "split", "step", "mean", "se", "rel_to_first"])
        for ds in datasets:
            for split in SPLIT_STYLE:
                if (ds, split) not in summary:
                    continue
                steps, means, ses = summary[(ds, split)]
                base = means[0]
                for s, m, se in zip(steps, means, ses):
                    w.writerow([ds, split, s, f"{m:.6f}", f"{se:.6f}", f"{m / base:.6f}"])
    print(f"wrote {out_path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--model_dir",
        default="ckpts/llama60m_run1",
    )
    ap.add_argument("--run_name", default="run1")
    ap.add_argument("--train_val_dir", default="train_val_ds")
    ap.add_argument("--datasets", nargs="+", default=PAPER_DATASETS)
    ap.add_argument("--steps", nargs="+", type=int, default=STEPS)
    ap.add_argument("--out_dir", default="code_length/results")
    ap.add_argument("--out_csv", default=None)
    ap.add_argument("--tokenizer", default="t5-base")
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--prefix_token_id", type=int, default=None)
    ap.add_argument(
        "--plot_only",
        action="store_true",
        help="skip the GPU pass and re-plot from an existing CSV",
    )
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    if args.out_csv is None:
        args.out_csv = os.path.join(
            args.out_dir, f"only_critical_phrase_{args.run_name}.csv"
        )

    if not args.plot_only:
        tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)
        prefix_id = (
            args.prefix_token_id
            if args.prefix_token_id is not None
            else tokenizer.eos_token_id
        )
        print(f"Prefix token id: {prefix_id}", flush=True)
        print("Building examples (phrase tokenized standalone)...", flush=True)
        compute(args, tokenizer, prefix_id)

    stem = os.path.join(args.out_dir, f"only_critical_phrase_{args.run_name}")
    for column, label in (
        ("bits_total", "Bits"),
        ("bits_per_token", "Bits per token"),
    ):
        summary = summarize(args.out_csv, column)
        present = {d for d, _ in summary}
        datasets = [d for d in args.datasets if d in present]
        plot(
            summary,
            datasets,
            label,
            # bits_total is the paper figure, which carries no heading
            None
            if column == "bits_total"
            else f"Critical phrase scored on its own: proxy train vs. proxy val ({label})",
            f"{stem}_{column}.png",
        )
        if column == "bits_total":
            plot(summary, datasets, label, None, f"{stem}_{column}_val_only.png",
                 splits=("unexposed",))
        write_summary_csv(summary, datasets, f"{stem}_{column}_summary.csv")


if __name__ == "__main__":
    main()
