"""
Concept-preference accuracy: use the mean grammatical train representation
as a concept vector and check whether held-out grammatical sentences are
closer to it than their ungrammatical counterparts (cosine similarity).

For each checkpoint and layer:
  1. Extract hidden states for grammatical train examples → average to concept vector.
  2. For each val minimal pair, compute cosine similarity of grammatical and
     ungrammatical hidden states to the concept vector.
  3. Pair is correct if grammatical similarity > ungrammatical similarity.
  4. Report accuracy over all val pairs.

Usage:
    python interpretability/concept_preference.py \
        --model_dir /path/to/ckpts/llama60m_run1 \
        --datasets determiner_noun_agreement_1 \
        --train_val_dir train_val_ds \
        --out_dir interp_results/concept_preference \
        --batch_size 64
"""

import argparse
import csv
import os
import sys

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, os.path.dirname(__file__))
from utils import (
    STEPS, DATASET_CHOICES,
    load_blimp_pairs, extract_all_layers_batched,
)


def load_split_pairs(train_val_dir, dataset_name, split):
    path = os.path.join(train_val_dir, dataset_name, f"{split}_ds.jsonl")
    if not os.path.exists(path):
        return []
    return load_blimp_pairs(path)


def extract_positions(pairs, tokenizer):
    good_sents, bad_sents, good_pos, bad_pos = [], [], [], []
    for pair in pairs:
        good = pair["sentence_good"].strip()
        bad  = pair["sentence_bad"].strip()
        g_ids = tokenizer.encode(good, add_special_tokens=True)
        b_ids = tokenizer.encode(bad,  add_special_tokens=True)
        gp = len(g_ids) - 2
        bp = len(b_ids) - 2
        if gp < 0 or bp < 0:
            continue
        good_sents.append(good)
        bad_sents.append(bad)
        good_pos.append(gp)
        bad_pos.append(bp)
    return good_sents, bad_sents, good_pos, bad_pos


def cosine_similarity(a, b):
    """Cosine similarity between vectors a and b (numpy)."""
    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return np.dot(a, b) / (norm_a * norm_b)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_dir", required=True)
    parser.add_argument("--datasets", nargs="+", default=DATASET_CHOICES, choices=DATASET_CHOICES)
    parser.add_argument("--train_val_dir", default="train_val_ds")
    parser.add_argument("--out_dir", default="interp_results/concept_preference")
    parser.add_argument("--batch_size", type=int, default=64)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    tokenizer = AutoTokenizer.from_pretrained("t5-base")
    tokenizer.padding_side = "right"

    for dataset_name in args.datasets:
        print(f"\n=== {dataset_name} ===")

        train_pairs = load_split_pairs(args.train_val_dir, dataset_name, "train")
        val_pairs   = load_split_pairs(args.train_val_dir, dataset_name, "val")
        print(f"  train pairs: {len(train_pairs)}, val pairs: {len(val_pairs)}")

        tr_g, tr_b, tr_gp, tr_bp = extract_positions(train_pairs, tokenizer)
        va_g, va_b, va_gp, va_bp = extract_positions(val_pairs,   tokenizer)

        csv_rows = []

        for step in STEPS:
            model_path = os.path.join(args.model_dir, f"model_{step}")
            if not os.path.exists(model_path):
                continue

            print(f"  Step {step}:", end=" ", flush=True)
            model = AutoModelForCausalLM.from_pretrained(
                model_path, torch_dtype=torch.float32
            ).to(device)
            model.eval()

            tr_h_gram = extract_all_layers_batched(
                model, tokenizer, tr_g, tr_gp, device, args.batch_size
            ).numpy()
            tr_h_ungr = extract_all_layers_batched(
                model, tokenizer, tr_b, tr_bp, device, args.batch_size
            ).numpy()
            va_h_gram = extract_all_layers_batched(
                model, tokenizer, va_g, va_gp, device, args.batch_size
            ).numpy()
            va_h_ungr = extract_all_layers_batched(
                model, tokenizer, va_b, va_bp, device, args.batch_size
            ).numpy()

            n_layers = tr_h_gram.shape[1]

            for layer_idx in range(n_layers):
                concept_vec = (tr_h_gram[:, layer_idx, :].mean(axis=0)
                               - tr_h_ungr[:, layer_idx, :].mean(axis=0))

                cos_good, cos_bad = [], []
                dot_good, dot_bad = [], []
                n_pairs = len(va_h_gram)
                for i in range(n_pairs):
                    g_vec = va_h_gram[i, layer_idx, :]
                    b_vec = va_h_ungr[i, layer_idx, :]
                    cos_good.append(cosine_similarity(g_vec, concept_vec))
                    cos_bad.append(cosine_similarity(b_vec, concept_vec))
                    dot_good.append(float(np.dot(g_vec, concept_vec)))
                    dot_bad.append(float(np.dot(b_vec, concept_vec)))

                labels = np.array([1] * n_pairs + [0] * n_pairs)
                cos_scores = np.array(cos_good + cos_bad)
                dot_scores = np.array(dot_good + dot_bad)
                cos_auroc = roc_auc_score(labels, cos_scores) if n_pairs > 0 else 0.5
                dot_auroc = roc_auc_score(labels, dot_scores) if n_pairs > 0 else 0.5
                csv_rows.append({
                    "step": step,
                    "layer": layer_idx,
                    "cos_auroc": round(float(cos_auroc), 4),
                    "dot_auroc": round(float(dot_auroc), 4),
                    "mean_cos_good": round(float(np.mean(cos_good)), 6) if cos_good else 0.0,
                    "mean_cos_bad": round(float(np.mean(cos_bad)), 6) if cos_bad else 0.0,
                    "mean_dot_good": round(float(np.mean(dot_good)), 6) if dot_good else 0.0,
                    "mean_dot_bad": round(float(np.mean(dot_bad)), 6) if dot_bad else 0.0,
                    "n_train": len(tr_g),
                    "n_val": n_pairs,
                })

            del model
            torch.cuda.empty_cache()
            print("done")

        csv_path = os.path.join(args.out_dir, f"concept_pref_{dataset_name}.csv")
        with open(csv_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=[
                "step", "layer",
                "cos_auroc", "dot_auroc",
                "mean_cos_good", "mean_cos_bad",
                "mean_dot_good", "mean_dot_bad",
                "n_train", "n_val",
            ])
            writer.writeheader()
            writer.writerows(csv_rows)
        print(f"  Saved: {csv_path}")

    print("\nDone.")


if __name__ == "__main__":
    main()
