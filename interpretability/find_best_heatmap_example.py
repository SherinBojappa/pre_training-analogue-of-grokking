"""
Find the BLiMP pair with the largest attention-to-context increase
at the best (layer, head) between t_before and t_after, then plot
the heatmap for that pair.
"""

import argparse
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

CONFIGS = {
    "irregular_past_participle_verbs": {
        "t_before": 100, "t_after": 1000, "best_layer": 6, "best_head": 2,
    },
    "regular_plural_subject_verb_agreement_1": {
        "t_before": 100, "t_after": 600, "best_layer": 6, "best_head": 2,
    },
}


def get_attention_per_example(model, tokenizer, sentences, crit_positions, ctx_positions, layer, head, device):
    """Return per-example attention weight from t_critical -> t_context and full attention maps."""
    attn_weights = []
    attn_maps = []
    for i, (sent, crit, ctx) in enumerate(zip(sentences, crit_positions, ctx_positions)):
        enc = tokenizer(sent, return_tensors="pt", add_special_tokens=True).to(device)
        with torch.no_grad():
            out = model(**enc, output_attentions=True)
        attn = out.attentions[layer][0, head]  # (seq_len, seq_len)
        w = attn[crit, ctx].item()
        attn_weights.append(w)
        attn_maps.append(attn.cpu().float())
        del out
    torch.cuda.empty_cache()
    return attn_weights, attn_maps


def plot_heatmap(map_before_good, map_after_good, map_before_bad, map_after_bad,
                 good_tokens, bad_tokens, crit_good, ctx_good, crit_bad, ctx_bad,
                 layer, head, t_before, t_after, dataset_name, delta, out_path):
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    titles = [
        [f"t_before={t_before}, grammatical", f"t_before={t_before}, ungrammatical"],
        [f"t_after={t_after}, grammatical", f"t_after={t_after}, ungrammatical"],
    ]
    maps = [
        [map_before_good, map_before_bad],
        [map_after_good, map_after_bad],
    ]
    crits = [[crit_good, crit_bad], [crit_good, crit_bad]]
    ctxs = [[ctx_good, ctx_bad], [ctx_good, ctx_bad]]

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
            # mark t_critical (row) and t_context (col)
            cr = crits[r][c]
            ct = ctxs[r][c]
            if cr < n and ct < n:
                ax.plot(ct, cr, 'r*', markersize=12)
            plt.colorbar(im, ax=ax)

    fig.suptitle(
        f"{dataset_name} — best example (Δattn={delta:.3f})\n"
        f"layer {layer}, head {head} | red star = t_critical→t_context",
        fontsize=11,
    )
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {out_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_dir", required=True)
    parser.add_argument("--datasets", nargs="+", default=list(CONFIGS.keys()), choices=list(CONFIGS.keys()))
    parser.add_argument("--blimp_dir", default=".")
    parser.add_argument("--out_dir", default="interpretability/attention_results")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained("t5-base")
    tokenizer.padding_side = "right"

    for dataset_name in args.datasets:
        cfg = CONFIGS[dataset_name]
        t_before, t_after = cfg["t_before"], cfg["t_after"]
        best_layer, best_head = cfg["best_layer"], cfg["best_head"]

        print(f"\n=== {dataset_name} (layer={best_layer}, head={best_head}) ===")

        pairs = load_blimp_pairs(os.path.join(args.blimp_dir, f"{dataset_name}.jsonl"))
        valid = []
        for pair in pairs:
            good = pair["sentence_good"].strip()
            bad = pair["sentence_bad"].strip()
            crit_w = get_critical_word_idx(good, bad, dataset_name)
            ctx_w = get_context_word_idx(good, bad, dataset_name)
            if crit_w is None or ctx_w is None:
                continue
            crit_tok_good = find_last_token_of_word(good, crit_w, tokenizer)
            ctx_tok_good = find_last_token_of_word(good, ctx_w, tokenizer)
            crit_tok_bad = find_last_token_of_word(bad, crit_w, tokenizer)
            ctx_tok_bad = find_last_token_of_word(bad, ctx_w, tokenizer)
            if any(x is None for x in [crit_tok_good, ctx_tok_good, crit_tok_bad, ctx_tok_bad]):
                continue
            valid.append((pair, crit_tok_good, ctx_tok_good, crit_tok_bad, ctx_tok_bad))

        good_sents = [v[0]["sentence_good"].strip() for v in valid]
        bad_sents = [v[0]["sentence_bad"].strip() for v in valid]
        crit_good = [v[1] for v in valid]
        ctx_good = [v[2] for v in valid]
        crit_bad = [v[3] for v in valid]
        ctx_bad = [v[4] for v in valid]

        # Load t_before model
        print(f"Loading model at step {t_before}...")
        model_before = AutoModelForCausalLM.from_pretrained(
            os.path.join(args.model_dir, f"model_{t_before}"),
            torch_dtype=torch.float32, attn_implementation="eager",
        ).to(device)
        model_before.eval()

        attn_before_good, maps_before_good = get_attention_per_example(
            model_before, tokenizer, good_sents, crit_good, ctx_good, best_layer, best_head, device)
        attn_before_bad, maps_before_bad = get_attention_per_example(
            model_before, tokenizer, bad_sents, crit_bad, ctx_bad, best_layer, best_head, device)
        del model_before
        torch.cuda.empty_cache()

        # Load t_after model
        print(f"Loading model at step {t_after}...")
        model_after = AutoModelForCausalLM.from_pretrained(
            os.path.join(args.model_dir, f"model_{t_after}"),
            torch_dtype=torch.float32, attn_implementation="eager",
        ).to(device)
        model_after.eval()

        attn_after_good, maps_after_good = get_attention_per_example(
            model_after, tokenizer, good_sents, crit_good, ctx_good, best_layer, best_head, device)
        attn_after_bad, maps_after_bad = get_attention_per_example(
            model_after, tokenizer, bad_sents, crit_bad, ctx_bad, best_layer, best_head, device)
        del model_after
        torch.cuda.empty_cache()

        # Find example with largest delta in grammatical attention
        deltas = [a - b for a, b in zip(attn_after_good, attn_before_good)]
        best_idx = int(np.argmax(deltas))
        best_delta = deltas[best_idx]

        print(f"Best example idx={best_idx}, Δattn_good={best_delta:.4f}")
        print(f"  Good: {good_sents[best_idx]}")
        print(f"  Bad:  {bad_sents[best_idx]}")
        print(f"  attn before={attn_before_good[best_idx]:.4f}, after={attn_after_good[best_idx]:.4f}")

        # Tokenize best example for labels
        enc_g = tokenizer(good_sents[best_idx], add_special_tokens=True)
        enc_b = tokenizer(bad_sents[best_idx], add_special_tokens=True)
        good_tokens = tokenizer.convert_ids_to_tokens(enc_g["input_ids"])
        bad_tokens = tokenizer.convert_ids_to_tokens(enc_b["input_ids"])

        out_path = os.path.join(args.out_dir, f"attention_heatmap_best_{dataset_name}.png")
        plot_heatmap(
            maps_before_good[best_idx], maps_after_good[best_idx],
            maps_before_bad[best_idx], maps_after_bad[best_idx],
            good_tokens, bad_tokens,
            crit_good[best_idx], ctx_good[best_idx],
            crit_bad[best_idx], ctx_bad[best_idx],
            best_layer, best_head, t_before, t_after,
            dataset_name, best_delta, out_path,
        )

    print("\nDone.")


if __name__ == "__main__":
    main()
