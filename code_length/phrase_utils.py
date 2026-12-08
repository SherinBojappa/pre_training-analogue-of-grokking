"""
Critical-phrase helpers for the code-length analysis (Fig. 2).

The span *rules* are not defined here. They live in proxy_training_data.py,
which is the file whose L0 counts define the exposed/unexposed split, and are
imported below. This module only adds what that file has no need for: turning a
word span into a character span and then into token indices, so code length can
be summed over exactly the phrase whose exposure was counted.
"""

import json
import math
import os
import sys

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from proxy_training_data import (  # noqa: E402
    SPAN_EXTRACTORS,
    TRAILING_PUNCT,
    find_changed_word_idx,
    phrase_from_span,
)
from interpretability.utils import (  # noqa: E402
    char_span_to_token_indices,
    word_char_start,
)

__all__ = [
    "PAPER_DATASETS",
    "SHORT_NAMES",
    "STEPS",
    "T_BEFORE_AFTER",
    "SUPPORTED_DATASETS",
    "char_span_to_token_indices",
    "load_split",
    "sum_bits",
    "token_bits",
    "encode_with_spans",
    "find_changed_word_idx",
    "get_phrase_word_span",
    "phrase_from_span",
    "word_span_to_char_span",
]

SUPPORTED_DATASETS = set(SPAN_EXTRACTORS)

# Datasets used in the paper, in reporting order.
PAPER_DATASETS = [
    "determiner_noun_agreement_1",
    "determiner_noun_agreement_2",
    "regular_plural_subject_verb_agreement_1",
    "regular_plural_subject_verb_agreement_2",
    "irregular_past_participle_verbs",
    "existential_there_subject_raising",
]

SHORT_NAMES = {
    "determiner_noun_agreement_1": "Det.-Noun Agr. 1",
    "determiner_noun_agreement_2": "Det.-Noun Agr. 2",
    "regular_plural_subject_verb_agreement_1": "Reg. Pl. Subj.-Verb Agr. 1",
    "regular_plural_subject_verb_agreement_2": "Reg. Pl. Subj.-Verb Agr. 2",
    "irregular_past_participle_verbs": "Irr. Past Participle Verbs",
    "existential_there_subject_raising": "Exist. There Subj. Raising",
}

STEPS = list(range(100, 2100, 100))


def _resolve_grokking_windows():
    """
    Grokking windows (t_before, t_after) per dataset, taken from
    interpretability/attention_analysis.py so that every figure uses the same
    windows: the paper's Table 7 (median 80% proxy-val crossing over the three
    60M seeds). determiner_noun_agreement_2 is not analysed there, so its
    window is added here.
    """
    interp_dir = os.path.join(_REPO_ROOT, "interpretability")
    if interp_dir not in sys.path:
        sys.path.insert(0, interp_dir)
    from attention_analysis import T_BEFORE_AFTER as attention

    windows = dict(attention)
    windows.setdefault("determiner_noun_agreement_2", (100, 600))
    return windows


T_BEFORE_AFTER = _resolve_grokking_windows()


def get_phrase_word_span(sentence_good, sentence_bad, dataset_name):
    """
    Inclusive (start, end) word indices of the critical phrase, or None if the
    pair does not have the structure the dataset expects.

    Delegates to the span rule in proxy_training_data.py, so this and the C4
    exposure counts can never drift apart.
    """
    span_fn = SPAN_EXTRACTORS.get(dataset_name)
    if span_fn is None:
        raise ValueError(
            f"No span rule for dataset '{dataset_name}'. "
            f"Add one to SPAN_EXTRACTORS in proxy_training_data.py."
        )
    return span_fn(sentence_good.split(), sentence_bad.split())


def word_span_to_char_span(sentence, start_idx, end_idx):
    """
    Character span [start, end) of the phrase, excluding trailing punctuation
    (the same text proxy_training_data.py matches against C4).
    Returns (char_start, char_end, phrase_text).
    """
    words = sentence.strip().split()
    if start_idx >= len(words) or end_idx >= len(words):
        return None
    char_start = word_char_start(words, start_idx)
    phrase = phrase_from_span(words, start_idx, end_idx)
    return char_start, char_start + len(phrase), phrase


def encode_with_spans(sentence, tokenizer, spans):
    """
    Tokenize `sentence` without special tokens and map each (char_start, char_end)
    in `spans` to token indices into the returned id list.

    Returns (input_ids, [token_indices_per_span]) or None if any span maps to no
    tokens — a silent misalignment would corrupt the measurement, so we drop the
    example instead.
    """
    enc = tokenizer(
        sentence.strip(), return_offsets_mapping=True, add_special_tokens=False
    )
    offsets = enc["offset_mapping"]
    out = []
    for char_start, char_end in spans:
        idxs = char_span_to_token_indices(offsets, char_start, char_end)
        if not idxs:
            return None
        out.append(idxs)
    return enc["input_ids"], out


LN2 = math.log(2.0)


def load_split(path):
    rows = []
    with open(path) as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            rows.append(
                {
                    "doc_id": rec.get("doc_id"),
                    "sentence_good": rec["doc"]["sentence_good"],
                    "sentence_bad": rec["doc"]["sentence_bad"],
                }
            )
    return rows


def token_bits(model, batch_ids, device, prefix_id):
    """
    Per-token code length in bits for each sequence.

    The prefix token is prepended, so real token j sits at input position j+1 and
    is predicted by the logits at position j: bits[i, j] corresponds to
    batch_ids[i][j]. Returns (bits tensor (B, maxlen), lengths list).
    """
    import torch

    lengths = [len(ids) for ids in batch_ids]
    maxlen = max(lengths)
    b = len(batch_ids)

    inp = torch.zeros((b, maxlen + 1), dtype=torch.long)
    attn = torch.zeros((b, maxlen + 1), dtype=torch.long)
    inp[:, 0] = prefix_id
    attn[:, 0] = 1
    for i, ids in enumerate(batch_ids):
        inp[i, 1 : 1 + len(ids)] = torch.tensor(ids, dtype=torch.long)
        attn[i, : 1 + len(ids)] = 1

    inp, attn = inp.to(device), attn.to(device)
    logits = model(input_ids=inp, attention_mask=attn).logits[:, :-1, :]
    logprobs = torch.log_softmax(logits.float(), dim=-1)
    targets = inp[:, 1:]
    tok_logp = logprobs.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    return (-tok_logp / LN2).cpu(), lengths


def sum_bits(bits_row, idxs):
    return float(sum(bits_row[i].item() for i in idxs))
