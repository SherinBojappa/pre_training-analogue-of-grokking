#!/bin/bash
# Compute multi-seed proxy-train/proxy-val accuracy and draw Fig. 1.
#
# Usage (from the repo root):
#   LM_EVAL_RESULTS=/path/to/lm_eval_results bash bash_scripts/grokking_curves.sh
#
# LM_EVAL_RESULTS must contain run1/ run2/ run3/, each holding lm_eval
# --log_samples output folders model_100/ ... model_2000/.

set -e

PYTHON=${PYTHON:-python}
LM_EVAL_RESULTS=${LM_EVAL_RESULTS:-lm_eval_results}

SEED_DIRS=(
    "${LM_EVAL_RESULTS}/run1"
    "${LM_EVAL_RESULTS}/run2"
    "${LM_EVAL_RESULTS}/run3"
)

DATASETS=(
    determiner_noun_agreement_1
    determiner_noun_agreement_2
    regular_plural_subject_verb_agreement_1
    regular_plural_subject_verb_agreement_2
    irregular_past_participle_verbs
    existential_there_subject_raising
)

echo "====== Computing split accuracy ======"
for ds in "${DATASETS[@]}"; do
    echo "--- $ds ---"
    $PYTHON compute_split_accuracy.py \
        --results_dirs "${SEED_DIRS[@]}" \
        --seed_names run1 run2 run3 \
        --train_ds "train_val_ds/${ds}/train_ds.jsonl" \
        --val_ds   "train_val_ds/${ds}/val_ds.jsonl" \
        --task "$ds" \
        --out_dir "result_plots/${ds}"
done

echo "====== Plotting Fig. 1 ======"
$PYTHON paper_grokking_curves.py \
    --results_dir result_plots \
    --out_file result_plots/grokking_curves/combined_grokking_curves_5.png
