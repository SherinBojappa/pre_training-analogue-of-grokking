"""
Combined attention heatmap figure: 5 datasets × 2 time points (t_before, t_after).
Grammatical sentence only, best example per dataset.
"""

import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from utils import (
    load_blimp_pairs,
    get_critical_word_idx,
    get_context_word_idx,
    find_last_token_of_word,
)

CONFIGS = {
    "determiner_noun_agreement_1": {
        "t_before": 100, "t_after": 700, "best_layer": 2, "best_head": 7,
        "label": "Det.--Noun Agr. 1",
    },
    "regular_plural_subject_verb_agreement_1": {
        "t_before": 100, "t_after": 600, "best_layer": 6, "best_head": 2,
        "label": "Reg. Subj.--Verb Agr. 1",
    },
    "regular_plural_subject_verb_agreement_2": {
        "t_before": 100, "t_after": 800, "best_layer": 5, "best_head": 0,
        "label": "Reg. Subj.--Verb Agr. 2",
    },
    "irregular_past_participle_verbs": {
        "t_before": 100, "t_after": 1000, "best_layer": 6, "best_head": 2,
        "label": "Irr. Past Part. Verb",
    },
    "existential_there_subject_raising": {
        "t_before": 100, "t_after": 1100, "best_layer": 5, "best_head": 3,
        "label": "Exist. There Raising",
    },
}

DATASET_ORDER = [
    "determiner_noun_agreement_1",
    "regular_plural_subject_verb_agreement_1",
    "regular_plural_subject_verb_agreement_2",
    "irregular_past_participle_verbs",
    "existential_there_subject_raising",
]


def get_attention_map(model, tokenizer, sentence, crit_pos, ctx_pos, layer, head, device):
    enc = tokenizer(sentence, return_tensors="pt", add_special_tokens=True).to(device)
    with torch.no_grad():
        out = model(**enc, output_attentions=True)
    attn = out.attentions[layer][0, head].cpu().float()
    w = attn[crit_pos, ctx_pos].item()
    del out
    return w, attn


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_dir", required=True)
    parser.add_argument("--blimp_dir", default=".")
    parser.add_argument("--out_dir", default="interpretability/attention_results")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained("t5-base")
    tokenizer.padding_side = "right"

    all_data = {}

    for dataset_name in DATASET_ORDER:
        cfg = CONFIGS[dataset_name]
        t_before, t_after = cfg["t_before"], cfg["t_after"]
        best_layer, best_head = cfg["best_layer"], cfg["best_head"]

        print(f"\n=== {cfg['label']} ({dataset_name}) ===")

        pairs = load_blimp_pairs(os.path.join(args.blimp_dir, f"{dataset_name}.jsonl"))
        valid = []
        for pair in pairs:
            good = pair["sentence_good"].strip()
            bad = pair["sentence_bad"].strip()
            crit_w = get_critical_word_idx(good, bad, dataset_name)
            ctx_w = get_context_word_idx(good, bad, dataset_name)
            if crit_w is None or ctx_w is None:
                continue
            crit_tok = find_last_token_of_word(good, crit_w, tokenizer)
            ctx_tok = find_last_token_of_word(good, ctx_w, tokenizer)
            if crit_tok is None or ctx_tok is None:
                continue
            valid.append((good, crit_tok, ctx_tok))

        good_sents = [v[0] for v in valid]
        crit_positions = [v[1] for v in valid]
        ctx_positions = [v[2] for v in valid]

        print(f"  Loading model at step {t_before}...")
        model_before = AutoModelForCausalLM.from_pretrained(
            os.path.join(args.model_dir, f"model_{t_before}"),
            torch_dtype=torch.float32, attn_implementation="eager",
        ).to(device)
        model_before.eval()

        attn_before_weights = []
        attn_before_maps = []
        for sent, crit, ctx in zip(good_sents, crit_positions, ctx_positions):
            w, m = get_attention_map(model_before, tokenizer, sent, crit, ctx, best_layer, best_head, device)
            attn_before_weights.append(w)
            attn_before_maps.append(m)
        del model_before
        torch.cuda.empty_cache()

        print(f"  Loading model at step {t_after}...")
        model_after = AutoModelForCausalLM.from_pretrained(
            os.path.join(args.model_dir, f"model_{t_after}"),
            torch_dtype=torch.float32, attn_implementation="eager",
        ).to(device)
        model_after.eval()

        attn_after_weights = []
        attn_after_maps = []
        for sent, crit, ctx in zip(good_sents, crit_positions, ctx_positions):
            w, m = get_attention_map(model_after, tokenizer, sent, crit, ctx, best_layer, best_head, device)
            attn_after_weights.append(w)
            attn_after_maps.append(m)
        del model_after
        torch.cuda.empty_cache()

        USE_FIRST = {
            "determiner_noun_agreement_1",
            "regular_plural_subject_verb_agreement_1",
            "regular_plural_subject_verb_agreement_2",
        }
        CLITICS = {"n't", "'s", "'re", "'ve", "'ll", "'d", "'m"}

        if dataset_name in USE_FIRST:
            best_idx = 0
            best_delta = attn_after_weights[0] - attn_before_weights[0]
        else:
            deltas = [a - b for a, b in zip(attn_after_weights, attn_before_weights)]
            candidates = []
            for i, sent in enumerate(good_sents):
                has_clitic = any(c in sent.lower() for c in CLITICS)
                n_words = len(sent.split())
                if not has_clitic and n_words <= 8:
                    candidates.append(i)
            if not candidates:
                candidates = list(range(len(good_sents)))
            best_idx = max(candidates, key=lambda i: deltas[i])
            best_delta = deltas[best_idx]

        print(f"  Selected idx={best_idx}, Δ={best_delta:.4f}")
        print(f"  Sentence: {good_sents[best_idx]}")

        enc = tokenizer(good_sents[best_idx], add_special_tokens=True)
        tokens = tokenizer.convert_ids_to_tokens(enc["input_ids"])

        all_data[dataset_name] = {
            "map_before": attn_before_maps[best_idx],
            "map_after": attn_after_maps[best_idx],
            "tokens": tokens,
            "label": cfg["label"],
            "t_before": t_before,
            "t_after": t_after,
            "layer": best_layer,
            "head": best_head,
        }

    # --- Combined figure: one subplot per (dataset, time) placed manually ---
    os.makedirs(args.out_dir, exist_ok=True)

    n_tokens = [min(all_data[ds]["map_before"].shape[0], len(all_data[ds]["tokens"]))
                for ds in DATASET_ORDER]
    cell = 0.4  # inches per token cell
    label_margin = 2.5  # left margin for dataset labels
    cbar_margin = 0.8  # right margin for colorbar
    col_gap = 2.0  # gap between the two columns
    row_gap = 1.8  # gap between rows (for x-tick labels + xlabel)

    max_n = max(n_tokens)
    hmap_max = max_n * cell
    fig_w = label_margin + hmap_max + cbar_margin + col_gap + hmap_max + cbar_margin + 0.5
    fig_h = sum(nt * cell for nt in n_tokens) + row_gap * len(DATASET_ORDER) + 0.5

    for fmt, dpi_val in [("png", 200), ("pdf", None)]:
        fig = plt.figure(figsize=(fig_w, fig_h))

        y_cursor = fig_h - 0.3  # start from top

        for row_idx, dataset_name in enumerate(DATASET_ORDER):
            d = all_data[dataset_name]
            tokens = d["tokens"]
            maps = [d["map_before"], d["map_after"]]
            col_labels = [f"$t_{{before}}$ = {d['t_before']}", f"$t_{{after}}$ = {d['t_after']}"]
            n = n_tokens[row_idx]
            hmap_size = n * cell

            y_cursor -= hmap_size  # move down by heatmap height

            for col_idx in range(2):
                x0 = label_margin + col_idx * (hmap_max + cbar_margin + col_gap)
                rect = [x0 / fig_w, y_cursor / fig_h,
                        hmap_size / fig_w, hmap_size / fig_h]
                ax = fig.add_axes(rect)
                m = maps[col_idx].numpy()
                im = ax.imshow(m[:n, :n], vmin=0, vmax=m[:n, :n].max(), cmap="viridis")
                ax.set_xticks(range(n))
                ax.set_yticks(range(n))
                ax.set_xticklabels(tokens[:n], rotation=45, ha="right", fontsize=10)
                ax.set_yticklabels(tokens[:n], fontsize=10)
                ax.set_xlabel(col_labels[col_idx], fontsize=12)

                cbar_rect = [(x0 + hmap_size + 0.15) / fig_w, y_cursor / fig_h,
                             0.15 / fig_w, hmap_size / fig_h]
                cax = fig.add_axes(cbar_rect)
                fig.colorbar(im, cax=cax)

                if col_idx == 0:
                    ax.set_ylabel(
                        f"{d['label']}\n(L{d['layer']}, H{d['head']})",
                        fontsize=12, fontweight="bold",
                    )

            y_cursor -= row_gap

        save_path = os.path.join(args.out_dir, f"combined_attention_heatmaps.{fmt}")
        if dpi_val:
            fig.savefig(save_path, dpi=dpi_val, bbox_inches="tight")
        else:
            fig.savefig(save_path, bbox_inches="tight")
        plt.close()
        print(f"\nSaved: {save_path}")


if __name__ == "__main__":
    main()
