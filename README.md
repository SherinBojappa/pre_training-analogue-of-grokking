# A Pre-Training Analogue of Grokking in Language Models

Code and data for **"A Pre-Training Analogue of Grokking in Language Models: Tracing Delayed Grammatical Generalization"** (Muckatira, Shivagunde, Deshpande, Rumshisky; AACL-IJCNLP 2026). [arXiv:2606.00230](https://arxiv.org/abs/2606.00230)

We split BLiMP minimal pairs by whether their *critical phrase* appears in the C4 pre-training stream. Pairs whose phrase was seen go to **proxy-train**, and the rest go to **proxy-validation**. We then track both splits across pre-training checkpoints of LLaMA-style models (35M / 60M / 130M) and analyze the delayed-generalization window with code length, concept vectors and attention.

## Repository layout

```
.
├── proxy_training_data.py        # critical-phrase extraction + C4 exposure (L0) counts
├── run_all_checkpoints.sh        # runs proxy_training_data.py for every 100-step window
├── find_zero_l0_phrases.py       # builds the proxy-train / proxy-val split
├── compute_split_accuracy.py     # per-checkpoint accuracy on each split (from lm_eval logs)
├── paper_grokking_curves.py      # Fig. 1
├── plot_grokking_curves.py       # Figs. 6-7 (35M / 130M)
├── permutation_test.py           # Tables 1, 6 (matched random-split test)
├── generate_funnel_table.py      # Table 4 (dataset-selection funnel)
├── blimp_results.csv             # full-BLiMP accuracy per checkpoint (input to the funnel)
├── bash_scripts/grokking_curves.sh
├── code_length/                  # Fig. 2 (code length of critical phrases)
├── interpretability/             # Figs. 3-5, 8-11; Tables 5, 9, 10
├── margin/                       # Table 8 (log-likelihood margin + training loss)
├── <dataset>.jsonl               # BLiMP data for each dataset
├── <dataset>/l0_*.json           # C4 exposure counts per 100-step window
├── train_val_ds/<dataset>/       # proxy-train / proxy-val splits (Table 3)
├── result_plots/                 # split-accuracy CSVs, permutation-test results
└── interp_results/               # concept-vector AUROC, effective rank, threshold ablation CSVs
```

## Setup

```bash
pip install torch transformers numpy scipy pandas scikit-learn matplotlib tqdm
```

All scripts use the **T5-base tokenizer** (`AutoTokenizer.from_pretrained("t5-base")`), which is the tokenizer the models were trained with. Run every command from the repository root.

External inputs that are not in this repository:

| Input | Used by | How to point to it |
|---|---|---|
| C4 training stream (`c4_training_texts.jsonl`, fields `update_step`, `text`) | `proxy_training_data.py` | `--c4_file` |
| Model checkpoints `model_100/ … model_2000/` | interpretability, code length | `--model_dir` / `CKPT_DIR` |
| lm_eval `--log_samples` outputs, one folder per seed (`run1/`, `run2/`, `run3/`), each containing `model_<step>/samples_blimp_<task>*.jsonl` | `compute_split_accuracy.py`, `permutation_test.py`, `margin/` | `LM_EVAL_RESULTS` env var (default `lm_eval_results/`) |

Models were trained with a LLaMA-style decoder on C4 (context 256, batch 512, 2000 steps, checkpoints every 100 steps). BLiMP was scored with the EleutherAI `lm-evaluation-harness`.

## Pipeline

### 1. C4 exposure counts and proxy split

```bash
bash run_all_checkpoints.sh determiner_noun_agreement_1.jsonl c4_training_texts.jsonl
python find_zero_l0_phrases.py --counts_dir determiner_noun_agreement_1/ \
    --blimp_file determiner_noun_agreement_1.jsonl
```

`run_all_checkpoints.sh` writes one `l0_<dataset>_steps_<start>_<end>.json` per window. `find_zero_l0_phrases.py` writes `train_ds.jsonl` (exposed) and `val_ds.jsonl` (unexposed). The splits used in the paper are already in `train_val_ds/`.

### 2. Delayed-generalization curves (Fig. 1, Figs. 6-7)

```bash
LM_EVAL_RESULTS=/path/to/lm_eval_results bash bash_scripts/grokking_curves.sh
```

This writes `result_plots/<dataset>/split_accuracy_{run1,run2,run3,agg}.csv` and draws Fig. 1 with `paper_grokking_curves.py`. For the 35M and 130M models:

```bash
python plot_grokking_curves.py --results_dir /path/to/35m/blimp_full_evaluation \
    --train_val_dir train_val_ds --labels "35M" --out_file grokking_35m.png
```

### 3. Dataset selection and permutation test (Tables 1, 3-6)

```bash
python generate_funnel_table.py                         # Table 4
python permutation_test.py --n_permutations 1000        # Tables 1, 6
python interpretability/threshold_ablation.py           # Table 5
```

### 4. Code length (Fig. 2)

```bash
python code_length/only_critical_phrase.py --model_dir /path/to/ckpts/llama60m_run1 --run_name run1
```

### 5. Concept vectors (Figs. 3, 4, 8, 9)

```bash
python interpretability/concept_preference.py --model_dir /path/to/ckpts/llama60m_run1
python interpretability/effective_rank_all_layers.py --model_dir /path/to/ckpts/llama60m_run1
python interpretability/plot_results.py concept_pref      # Figs. 3, 8
python interpretability/plot_results.py eff_rank_layers   # Figs. 4, 9
```

### 6. Attention (Figs. 5, 10, 11; Tables 9, 10)

```bash
CKPT_DIR=/path/to/ckpts/llama60m_run1 bash interpretability/run_attention_analysis.sh
python interpretability/plot_paper_figures.py             # Figs. 5, 10; Tables 9, 10
python interpretability/find_best_heatmap_example.py --model_dir /path/to/ckpts/llama60m_run1
python interpretability/combined_heatmap_figure.py --model_dir /path/to/ckpts/llama60m_run1   # Fig. 11
```

### 7. Log-likelihood margin (Table 8)

```bash
LM_EVAL_RESULTS=/path/to/lm_eval_results python margin/margin_analysis.py
LM_EVAL_RESULTS=/path/to/lm_eval_results python margin/margin_table.py
```

## Grokking windows

`t_before = 100` for every dataset. `t_after` is the median over three 60M seeds of the first checkpoint where proxy-val accuracy reaches 80% (Table 7). It is defined in `interpretability/attention_analysis.py`.

| Dataset | t_after |
|---|---|
| determiner_noun_agreement_1 | 700 |
| regular_plural_subject_verb_agreement_1 | 600 |
| regular_plural_subject_verb_agreement_2 | 800 |
| irregular_past_participle_verbs | 1000 |
| existential_there_subject_raising | 1100 |

## Citation

```bibtex
@inproceedings{muckatira2026pretraining,
  title     = {A Pre-Training Analogue of Grokking in Language Models: Tracing Delayed Grammatical Generalization},
  author    = {Muckatira, Sherin and Shivagunde, Namrata and Deshpande, Vijeta and Rumshisky, Anna},
  booktitle = {Proceedings of AACL-IJCNLP 2026},
  year      = {2026},
  eprint    = {2606.00230},
  archivePrefix = {arXiv}
}
```
