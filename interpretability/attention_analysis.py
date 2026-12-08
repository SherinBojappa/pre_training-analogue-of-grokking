"""
Attention pattern analysis across training checkpoints.

For each BLiMP minimal pair, extracts attention weights at the critical token (t_critical)
and measures: (1) entropy of the attention distribution, and (2) attention weight to the
context token (t_context — the agreeing element).

Hypothesis: after grokking, attention at t_critical concentrates (entropy ↓) and
attention to t_context increases.

Usage:
    python interpretability/attention_analysis.py \
        --model_dir /path/to/ckpts/llama60m_run1 \
        --datasets determiner_noun_agreement_1 determiner_noun_agreement_2 \
                   regular_plural_subject_verb_agreement_1 regular_plural_subject_verb_agreement_2 \
        --blimp_dir . \
        --out_dir interpretability/attention_results \
        --batch_size 128

Expects {blimp_dir}/{dataset_name}.jsonl for each dataset (full BLiMP file, same as
effective_rank_analysis.py).
"""

import argparse
import csv
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

from utils import (
    STEPS,
    DATASET_CHOICES,
    load_blimp_pairs,
    get_critical_word_idx,
    get_context_word_idx,
    find_last_token_of_word,
)

T_BEFORE_AFTER = {
    "determiner_noun_agreement_1": (100, 700),
    "regular_plural_subject_verb_agreement_1": (100, 600),
    "regular_plural_subject_verb_agreement_2": (100, 800),
    "irregular_past_participle_verbs": (100, 1000),
    "existential_there_subject_raising": (100, 1100),
}


# ---------------------------------------------------------------------------
# Attention extraction
# ---------------------------------------------------------------------------


def extract_attention_batched(
    model,
    tokenizer,
    sentences,
    critical_positions,
    context_positions,
    device,
    batch_size,
):
    """
    Runs batched forward passes with output_attentions=True.

    Returns:
        entropy:          (n, n_layers, n_heads) — attention entropy at t_critical
        attn_to_context:  (n, n_layers, n_heads) — attention weight t_critical → t_context
        first_attn_maps:  list of n_layers tensors, each (n_heads, seq_len, seq_len)
                          for the FIRST example only (for heatmap plotting)
    """
    all_entropy = []
    all_attn_to_context = []
    first_attn_maps = None

    for i in range(0, len(sentences), batch_size):
        batch_sents = sentences[i : i + batch_size]
        batch_crit = critical_positions[i : i + batch_size]
        batch_ctx = context_positions[i : i + batch_size]

        encodings = tokenizer(
            batch_sents,
            return_tensors="pt",
            padding=True,
            add_special_tokens=True,
        ).to(device)

        with torch.no_grad():
            outputs = model(**encodings, output_attentions=True)

        # outputs.attentions: tuple of (batch, n_heads, seq_len, seq_len), one per layer
        n_layers = len(outputs.attentions)

        for j in range(len(batch_sents)):  # j is a particular sentence
            crit = batch_crit[j]
            ctx = batch_ctx[j]
            ent_per_layer = []
            attn_per_layer = []
            for layer_idx in range(n_layers):
                attn = outputs.attentions[layer_idx][j]  # (n_heads, seq_len, seq_len)
                # row is query and column is key
                row = attn[:, crit, :]  # (n_heads, seq_len) — FROM t_critical
                """
                Shannon entropy of each head's attention distribution at t_critical. row is already a
                probability distribution (softmax output sums to 1). + 1e-12 avoids log(0). Summing
                over seq_len (dim=-1) gives one entropy value per head. High entropy = attention
                spread uniformly; low entropy = attention concentrated on a few tokens.
                """
                H = -(row * torch.log(row + 1e-12)).sum(dim=-1)  # (n_heads,)
                # attention from t_criticalto context per head
                w = row[:, ctx]  # (n_heads,)
                ent_per_layer.append(H.cpu().float())
                attn_per_layer.append(w.cpu().float())
            all_entropy.append(torch.stack(ent_per_layer))  # (n_layers, n_heads)
            all_attn_to_context.append(
                torch.stack(attn_per_layer)
            )  # (n_layers, n_heads)

        # Save attention maps for the first example only
        if first_attn_maps is None:
            first_attn_maps = [
                outputs.attentions[l][0].cpu().float()  # (n_heads, seq_len, seq_len)
                for l in range(n_layers)
            ]

        del outputs
        torch.cuda.empty_cache()

    entropy = torch.stack(
        all_entropy
    )  # (n, n_layers, n_heads); n = number of sentences
    attn_to_context = torch.stack(all_attn_to_context)  # (n, n_layers, n_heads)
    return entropy, attn_to_context, first_attn_maps


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------


def plot_heatmaps(
    good_maps_before,  # list of (n_heads, seq_len, seq_len) per layer — at t_before
    bad_maps_before,
    good_maps_after,
    bad_maps_after,
    best_layer,
    best_head,
    good_tokens,  # token strings for axis labels
    bad_tokens,
    dataset_name,
    t_before,
    t_after,
    out_path,
):
    """2×2 grid: rows = t_before/t_after, cols = grammatical/ungrammatical."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    titles = [
        [f"t_before={t_before}, grammatical", f"t_before={t_before}, ungrammatical"],
        [f"t_after={t_after}, grammatical", f"t_after={t_after}, ungrammatical"],
    ]
    maps = [
        [
            good_maps_before[best_layer][best_head],
            bad_maps_before[best_layer][best_head],
        ],
        [good_maps_after[best_layer][best_head], bad_maps_after[best_layer][best_head]],
    ]
    for r in range(2):
        for c in range(2):
            ax = axes[r, c]
            m = maps[r][c].numpy()
            tokens = good_tokens if c == 0 else bad_tokens
            n = min(m.shape[0], len(tokens))
            im = ax.imshow(m[:n, :n], vmin=0, vmax=m[:n, :n].max(), cmap="viridis")
            ax.set_title(titles[r][c], fontsize=9)
            ax.set_xticks(range(n))
            ax.set_yticks(range(n))
            ax.set_xticklabels(tokens[:n], rotation=90, fontsize=7)
            ax.set_yticklabels(tokens[:n], fontsize=7)
            plt.colorbar(im, ax=ax)

    fig.suptitle(
        f"{dataset_name} — attention heatmap (layer {best_layer}, head {best_head})",
        fontsize=11,
    )
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved heatmap: {out_path}")


def plot_curves(
    results, dataset_name, t_before, t_after, best_layer, best_head, out_path
):
    """
    2-panel figure: (1) mean entropy over steps, (2) mean attn-to-context over steps.
    Aggregated at best_layer, best_head.
    """
    steps = sorted(set(r["step"] for r in results))
    ent_good, ent_bad, attn_good, attn_bad = [], [], [], []

    for step in steps:
        rows = [
            r
            for r in results
            if r["step"] == step and r["layer"] == best_layer and r["head"] == best_head
        ]
        if rows:
            ent_good.append(rows[0]["mean_entropy_good"])
            ent_bad.append(rows[0]["mean_entropy_bad"])
            attn_good.append(rows[0]["mean_attn_to_context_good"])
            attn_bad.append(rows[0]["mean_attn_to_context_bad"])
        else:
            ent_good.append(float("nan"))
            ent_bad.append(float("nan"))
            attn_good.append(float("nan"))
            attn_bad.append(float("nan"))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

    ax1.plot(steps, ent_good, label="grammatical", color="steelblue")
    ax1.plot(steps, ent_bad, label="ungrammatical", color="tomato")
    ax1.axvline(
        t_before,
        color="gray",
        linestyle="--",
        linewidth=1,
        label=f"t_before={t_before}",
    )
    ax1.axvline(
        t_after, color="black", linestyle="--", linewidth=1, label=f"t_after={t_after}"
    )
    ax1.set_xlabel("Training step")
    ax1.set_ylabel("Mean attention entropy")
    ax1.set_title(
        f"Attention entropy at t_critical\n(layer {best_layer}, head {best_head})"
    )
    ax1.legend(fontsize=8)

    ax2.plot(steps, attn_good, label="grammatical", color="steelblue")
    ax2.plot(steps, attn_bad, label="ungrammatical", color="tomato")
    ax2.axvline(
        t_before,
        color="gray",
        linestyle="--",
        linewidth=1,
        label=f"t_before={t_before}",
    )
    ax2.axvline(
        t_after, color="black", linestyle="--", linewidth=1, label=f"t_after={t_after}"
    )
    ax2.set_xlabel("Training step")
    ax2.set_ylabel("Mean attention weight to t_context")
    ax2.set_title(f"Attention to context\n(layer {best_layer}, head {best_head})")
    ax2.legend(fontsize=8)

    fig.suptitle(dataset_name, fontsize=12)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved curves: {out_path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main():
    parser = argparse.ArgumentParser(
        description="Attention pattern analysis across training checkpoints"
    )
    parser.add_argument("--model_dir", required=True)
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=DATASET_CHOICES,
        choices=DATASET_CHOICES,
    )
    parser.add_argument(
        "--blimp_dir",
        default=".",
        help="Directory containing {dataset_name}.jsonl files (full BLiMP, default: .)",
    )
    parser.add_argument("--out_dir", default="interpretability/attention_results")
    parser.add_argument("--batch_size", type=int, default=128)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    tokenizer = AutoTokenizer.from_pretrained("t5-base")
    tokenizer.padding_side = "right"

    for dataset_name in args.datasets:
        print(f"\n=== Dataset: {dataset_name} ===")
        t_before, t_after = T_BEFORE_AFTER[dataset_name]
        jsonl_path = os.path.join(args.blimp_dir, f"{dataset_name}.jsonl")

        pairs = load_blimp_pairs(jsonl_path)
        print(f"Loaded {len(pairs)} BLiMP pairs")

        # Pre-compute token positions for all valid pairs
        valid = []
        n_skipped = 0
        for pair in tqdm(pairs, desc="  Finding token positions", leave=False):
            good = pair["sentence_good"].strip()
            bad = pair["sentence_bad"].strip()

            crit_w = get_critical_word_idx(good, bad, dataset_name)
            ctx_w = get_context_word_idx(good, bad, dataset_name)
            if crit_w is None or ctx_w is None:
                n_skipped += 1
                continue

            crit_tok_good = find_last_token_of_word(good, crit_w, tokenizer)
            ctx_tok_good = find_last_token_of_word(good, ctx_w, tokenizer)
            crit_tok_bad = find_last_token_of_word(bad, crit_w, tokenizer)
            ctx_tok_bad = find_last_token_of_word(bad, ctx_w, tokenizer)

            if any(
                x is None
                for x in [crit_tok_good, ctx_tok_good, crit_tok_bad, ctx_tok_bad]
            ):
                n_skipped += 1
                continue

            valid.append((pair, crit_tok_good, ctx_tok_good, crit_tok_bad, ctx_tok_bad))

        print(f"Valid pairs: {len(valid)} / {len(pairs)} (skipped: {n_skipped})")
        if not valid:
            print("  No valid pairs — skipping dataset")
            continue

        good_sents = [v[0]["sentence_good"].strip() for v in valid]
        bad_sents = [v[0]["sentence_bad"].strip() for v in valid]
        crit_good = [v[1] for v in valid]
        ctx_good = [v[2] for v in valid]
        crit_bad = [v[3] for v in valid]
        ctx_bad = [v[4] for v in valid]

        # use the first sentence in the dataset as the representative
        # example for the heatmap visualization
        enc0 = tokenizer(good_sents[0], add_special_tokens=True)
        good_tokens = tokenizer.convert_ids_to_tokens(enc0["input_ids"])
        enc0b = tokenizer(bad_sents[0], add_special_tokens=True)
        bad_tokens = tokenizer.convert_ids_to_tokens(enc0b["input_ids"])

        results = []
        heatmap_maps = {}  # step → (good_maps, bad_maps)

        for step in STEPS:
            model_path = os.path.join(args.model_dir, f"model_{step}")
            if not os.path.exists(model_path):
                print(f"  Step {step}: checkpoint not found, skipping")
                continue

            print(f"  Step {step}:", end=" ", flush=True)
            model = AutoModelForCausalLM.from_pretrained(
                model_path, torch_dtype=torch.float32, attn_implementation="eager"
            ).to(device)
            model.eval()

            ent_good, attn_ctx_good, maps_good = extract_attention_batched(
                model,
                tokenizer,
                good_sents,
                crit_good,
                ctx_good,
                device,
                args.batch_size,
            )
            ent_bad, attn_ctx_bad, maps_bad = extract_attention_batched(
                model, tokenizer, bad_sents, crit_bad, ctx_bad, device, args.batch_size
            )

            n_layers = ent_good.shape[1]
            n_heads = ent_good.shape[2]

            for layer in range(n_layers):
                for head in range(n_heads):
                    results.append(
                        {
                            "step": step,
                            "layer": layer,
                            "head": head,
                            "mean_entropy_good": ent_good[:, layer, head].mean().item(),
                            "mean_entropy_bad": ent_bad[:, layer, head].mean().item(),
                            "mean_attn_to_context_good": attn_ctx_good[:, layer, head]
                            .mean()
                            .item(),
                            "mean_attn_to_context_bad": attn_ctx_bad[:, layer, head]
                            .mean()
                            .item(),
                        }
                    )
            # maps_good and maps_bad come back from extract_attention_batched — they are the raw
            # attention matrices for the first sentence only, one tensor per layer, each of shape
            # (n_heads, seq_len, seq_len).
            heatmap_maps[step] = (maps_good, maps_bad)

            del model
            torch.cuda.empty_cache()
            print("done")

        if not results:
            print("  No results — skipping outputs")
            continue

        # Save CSV
        csv_path = os.path.join(args.out_dir, f"attention_metrics_{dataset_name}.csv")
        fieldnames = [
            "step",
            "layer",
            "head",
            "mean_entropy_good",
            "mean_entropy_bad",
            "mean_attn_to_context_good",
            "mean_attn_to_context_bad",
        ]
        with open(csv_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(results)
        print(f"  Saved CSV: {csv_path}")

        # Find best layer/head: largest Δ attn_to_context_good between t_before and t_after
        # convert into (layer, head) lookup for 2 steps t_before and t_after
        rows_before = {
            (r["layer"], r["head"]): r for r in results if r["step"] == t_before
        }
        rows_after = {
            (r["layer"], r["head"]): r for r in results if r["step"] == t_after
        }
        best_layer, best_head = 0, 0
        best_delta = -float("inf")
        for (layer, head), rb in rows_before.items():
            if (layer, head) in rows_after:
                ra = rows_after[(layer, head)]
                delta = (
                    ra["mean_attn_to_context_good"] - rb["mean_attn_to_context_good"]
                )
                if delta > best_delta:
                    best_delta = delta
                    best_layer, best_head = layer, head
        print(
            f"  Best layer={best_layer}, head={best_head}, Δattn_to_ctx={best_delta:.4f}"
        )

        # Heatmap
        if t_before in heatmap_maps and t_after in heatmap_maps:
            maps_good_before, maps_bad_before = heatmap_maps[t_before]
            maps_good_after, maps_bad_after = heatmap_maps[t_after]
            heatmap_path = os.path.join(
                args.out_dir, f"attention_heatmap_{dataset_name}.png"
            )
            plot_heatmaps(
                maps_good_before,
                maps_bad_before,
                maps_good_after,
                maps_bad_after,
                best_layer,
                best_head,
                good_tokens,
                bad_tokens,
                dataset_name,
                t_before,
                t_after,
                heatmap_path,
            )

            # Save heatmap data for combined paper figure
            npz_path = os.path.join(
                args.out_dir, f"heatmap_data_{dataset_name}.npz"
            )
            np.savez(
                npz_path,
                good_map_before=maps_good_before[best_layer][best_head].numpy(),
                good_map_after=maps_good_after[best_layer][best_head].numpy(),
                good_tokens=np.array(good_tokens),
                best_layer=best_layer,
                best_head=best_head,
                t_before=t_before,
                t_after=t_after,
            )
            print(f"  Saved heatmap data: {npz_path}")

        # Curves
        curves_path = os.path.join(args.out_dir, f"attention_curves_{dataset_name}.png")
        plot_curves(
            results, dataset_name, t_before, t_after, best_layer, best_head, curves_path
        )

    print("\nDone.")


if __name__ == "__main__":
    main()
