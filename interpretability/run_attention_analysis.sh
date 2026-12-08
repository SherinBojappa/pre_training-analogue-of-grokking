#!/bin/bash
# Attention-to-context and attention entropy across checkpoints (Fig. 5, 10; Tables 9, 10).
# Usage (from the repo root):
#   CKPT_DIR=/path/to/ckpts/llama60m_run1 bash interpretability/run_attention_analysis.sh

PYTHON=${PYTHON:-python}
CKPT_DIR=${CKPT_DIR:-ckpts/llama60m_run1}
DATASETS="determiner_noun_agreement_1 \
          regular_plural_subject_verb_agreement_1 regular_plural_subject_verb_agreement_2 \
          irregular_past_participle_verbs existential_there_subject_raising"

# blimp_dir points to the repo root where the full 1000-pair .jsonl files live
$PYTHON interpretability/attention_analysis.py \
    --model_dir "$CKPT_DIR" \
    --datasets $DATASETS \
    --blimp_dir . \
    --out_dir interpretability/attention_results \
    --batch_size 128
