"""
Helpers for reading per-example lm_eval (``--log_samples``) BLiMP outputs.

Expected layout of each results directory:
    <results_dir>/model_<step>/**/samples_blimp_<task>_*.jsonl

Set LM_EVAL_RESULTS to the folder holding one results directory per seed
(``run1/``, ``run2/``, ``run3/``).
"""

import glob
import json
import os
import re

import numpy as np

STEPS = list(range(100, 2100, 100))

DATASETS = [
    "determiner_noun_agreement_1",
    "determiner_noun_agreement_2",
    "regular_plural_subject_verb_agreement_1",
    "regular_plural_subject_verb_agreement_2",
    "irregular_past_participle_verbs",
    "existential_there_subject_raising",
]

SHORT_NAMES = {
    "determiner_noun_agreement_1":             "Det.-Noun Agr. 1",
    "determiner_noun_agreement_2":             "Det.-Noun Agr. 2",
    "regular_plural_subject_verb_agreement_1": "Reg. Plural Subj.-Verb Agr. 1",
    "regular_plural_subject_verb_agreement_2": "Reg. Plural Subj.-Verb Agr. 2",
    "irregular_past_participle_verbs":         "Irr. Past Participle Verbs",
    "existential_there_subject_raising":       "Exist. There Subj. Raising",
}

LM_EVAL_ROOT = os.environ.get("LM_EVAL_RESULTS", "lm_eval_results")
SEED_DIRS = {run: os.path.join(LM_EVAL_ROOT, run) for run in ("run1", "run2", "run3")}


def find_samples_file(results_dir, step, task):
    candidates = glob.glob(
        f"{results_dir}/model_{step}/**/samples_*.jsonl", recursive=True)
    if not candidates:
        return None
    task_token_re = re.compile(rf"(?:^|_){re.escape(task)}(?:_|\.)")
    matches = [p for p in candidates if task_token_re.search(os.path.basename(p))]
    if not matches:
        return None
    matches.sort()
    return matches[0]


def load_all_examples(results_dir, task):
    examples = {}
    for step in STEPS:
        sf = find_samples_file(results_dir, step, task)
        if sf is None:
            continue
        with open(sf) as f:
            for line in f:
                if not line.strip():
                    continue
                rec = json.loads(line)
                key = (rec["doc"]["sentence_good"], rec["doc"]["sentence_bad"])
                if key not in examples:
                    examples[key] = {}
                examples[key][step] = rec["acc"]
    return examples


def load_split_keys(jsonl_path):
    keys = set()
    with open(jsonl_path) as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            keys.add((rec["doc"]["sentence_good"], rec["doc"]["sentence_bad"]))
    return keys


def compute_accuracy_curve(example_accs, key_set):
    accs = {}
    for step in STEPS:
        vals = [example_accs[k][step] for k in key_set
                if k in example_accs and step in example_accs[k]]
        if vals:
            accs[step] = np.mean(vals)
    return accs
