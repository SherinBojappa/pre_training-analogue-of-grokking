"""
Compute effective rank of grammatical concept difference vectors at ALL layers.

For each checkpoint and layer:
  1. Extract hidden states for grammatical and ungrammatical sentences.
  2. Compute difference vectors (h_good - h_bad) per pair.
  3. Compute effective rank (Roy & Vetterli, 2007) of the difference matrix.

Usage:
    python interpretability/effective_rank_all_layers.py \
        --model_dir /path/to/ckpts/llama60m_run1 \
        --datasets determiner_noun_agreement_1 \
        --train_val_dir train_val_ds \
        --out_dir interp_results/effective_rank_all_layers \
        --batch_size 64
"""

import argparse
import csv
import os
import sys

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, os.path.dirname(__file__))
from utils import STEPS, DATASET_CHOICES, extract_all_layers_batched
from concept_preference import load_split_pairs, extract_positions


def compute_spectral_rank(diff_matrix):
    centered = diff_matrix - diff_matrix.mean(dim=0, keepdim=True)
    _, S, _ = torch.linalg.svd(centered, full_matrices=False)
    S_hat = S / S.sum()
    entropy = -(S_hat * torch.log(S_hat + 1e-12)).sum()
    return torch.exp(entropy).item()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_dir", required=True)
    parser.add_argument("--datasets", nargs="+", default=DATASET_CHOICES, choices=DATASET_CHOICES)
    parser.add_argument("--train_val_dir", default="train_val_ds")
    parser.add_argument("--out_dir", default="interp_results/effective_rank_all_layers")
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
        val_pairs = load_split_pairs(args.train_val_dir, dataset_name, "val")
        all_pairs = train_pairs + val_pairs
        print(f"  total pairs: {len(all_pairs)}")

        good_sents, bad_sents, good_pos, bad_pos = extract_positions(all_pairs, tokenizer)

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

            h_good = extract_all_layers_batched(
                model, tokenizer, good_sents, good_pos, device, args.batch_size
            )
            h_bad = extract_all_layers_batched(
                model, tokenizer, bad_sents, bad_pos, device, args.batch_size
            )

            diff = h_good - h_bad  # (n, n_layers, hidden_dim)
            n_layers = diff.shape[1]

            for layer_idx in range(n_layers):
                diff_layer = diff[:, layer_idx, :]  # (n, hidden_dim)
                rank = compute_spectral_rank(diff_layer.to(device))
                csv_rows.append({
                    "step": step,
                    "layer": layer_idx,
                    "effective_rank": round(rank, 4),
                    "n_pairs": len(good_sents),
                })

            del model, h_good, h_bad, diff
            torch.cuda.empty_cache()
            print("done")

        csv_path = os.path.join(args.out_dir, f"eff_rank_{dataset_name}.csv")
        with open(csv_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=[
                "step", "layer", "effective_rank", "n_pairs",
            ])
            writer.writeheader()
            writer.writerows(csv_rows)
        print(f"  Saved: {csv_path}")

    print("\nDone.")


if __name__ == "__main__":
    main()
