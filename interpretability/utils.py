"""
Shared utilities for interpretability scripts.
"""

import json

STEPS = list(range(100, 2100, 100))

DEMONSTRATIVES = {"this", "that", "these", "those"}

DATASET_CHOICES = [
    "determiner_noun_agreement_1",
    "determiner_noun_agreement_2",
    "regular_plural_subject_verb_agreement_1",
    "regular_plural_subject_verb_agreement_2",
    "irregular_past_participle_verbs",
    "existential_there_subject_raising",
]


def load_blimp_pairs(jsonl_path):
    pairs = []
    with open(jsonl_path) as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            pairs.append(
                {
                    "sentence_good": rec["doc"]["sentence_good"],
                    "sentence_bad": rec["doc"]["sentence_bad"],
                }
            )
    return pairs


def get_critical_word_idx(sentence_good, sentence_bad, dataset_name):
    """
    Word-level index (0-indexed, space-split) of the last word in the critical phrase.

    Critical phrase definitions (from paper):
      - det_noun_ag_1:      demonstrative → changed noun;  last word = changed noun
      - det_noun_ag_2:      changed determiner → end of sentence; last word = last word
      - subj_verb_ag_1:     subject noun → changed verb;   last word = changed verb
      - subj_verb_ag_2:     changed noun → verb;           last word = verb after changed noun
    """
    good_words = sentence_good.strip().split()
    bad_words = sentence_bad.strip().split()

    changed_idx = None
    for i, (g, b) in enumerate(zip(good_words, bad_words)):
        if g.lower().rstrip(".,!?") != b.lower().rstrip(".,!?"):
            changed_idx = i
            break

    if changed_idx is None:
        return None

    if dataset_name == "determiner_noun_agreement_1":
        return changed_idx
    elif dataset_name == "determiner_noun_agreement_2":
        return len(good_words) - 1
    elif dataset_name == "regular_plural_subject_verb_agreement_1":
        return changed_idx
    elif dataset_name == "regular_plural_subject_verb_agreement_2":
        verb_idx = changed_idx + 1
        if verb_idx < len(good_words):
            return verb_idx
        return None
    elif dataset_name == "irregular_past_participle_verbs":
        return changed_idx
    elif dataset_name == "existential_there_subject_raising":
        if len(good_words) != len(bad_words):
            return None
        diffs = [i for i, (g, b) in enumerate(zip(good_words, bad_words))
                 if g.lower() != b.lower()]
        if len(diffs) != 1:
            return None
        return diffs[0]

    return None


def get_context_word_idx(sentence_good, sentence_bad, dataset_name):
    """
    Word-level index of t_context — the agreeing element that t_critical must agree with.

      det_noun_agreement_1:  scan backwards from changed noun to find nearest demonstrative
                             (not changed_idx-1, which may be an adjective)
      det_noun_agreement_2:  changed determiner is itself the context (= changed_idx)
      subj_verb_agreement_1: subject noun immediately before the changed verb (changed_idx - 1)
      subj_verb_agreement_2: changed noun is the context (= changed_idx)

    Logic for det_noun_1 matches proxy_training_data.py::l0_exact_match_det_noun_ag_1.
    """
    good_words = sentence_good.strip().split()
    bad_words = sentence_bad.strip().split()

    changed_idx = None
    for i, (g, b) in enumerate(zip(good_words, bad_words)):
        if g.lower().rstrip(".,!?") != b.lower().rstrip(".,!?"):
            changed_idx = i
            break

    if changed_idx is None:
        return None

    if dataset_name == "determiner_noun_agreement_1":
        # Scan backwards from the changed noun to find the nearest demonstrative.
        for j in range(changed_idx - 1, -1, -1):
            if good_words[j].lower() in DEMONSTRATIVES:
                return j
        return None  # no demonstrative found — pair will be skipped
    elif dataset_name == "determiner_noun_agreement_2":
        return changed_idx
    elif dataset_name == "regular_plural_subject_verb_agreement_1":
        return max(0, changed_idx - 1)
    elif dataset_name == "regular_plural_subject_verb_agreement_2":
        return changed_idx
    elif dataset_name == "irregular_past_participle_verbs":
        return max(0, changed_idx - 1)
    elif dataset_name == "existential_there_subject_raising":
        return 0

    return None


def word_char_start(words, word_idx):
    """Character offset where the word at word_idx begins (space-joined text)."""
    return sum(len(w) + 1 for w in words[:word_idx])


def char_span_to_token_indices(offsets, char_start, char_end):
    """
    Indices of the tokens overlapping the character span [char_start, char_end).

    Special tokens carry the (0, 0) offset and are skipped. This is the single
    offset-mapping implementation in the repo: find_last_token_of_word below and
    code_length/phrase_utils.py both go through it, so a span is never resolved
    to tokens two different ways.
    """
    return [
        i
        for i, (start, end) in enumerate(offsets)
        if not (start == 0 and end == 0) and start < char_end and end > char_start
    ]


def find_last_token_of_word(sentence, word_idx, tokenizer):
    """
    Token index of the last subword of the word at word_idx (0-indexed, space-split).
    Uses character offset mapping from the fast tokenizer.
    Returns None if the word cannot be found in the token offsets.
    """
    sentence = sentence.strip()
    words = sentence.split()
    if word_idx >= len(words):
        return None

    char_start = word_char_start(words, word_idx)
    content_word = words[word_idx].rstrip(".,!?;:")
    char_end = char_start + len(content_word)

    encoding = tokenizer(sentence, return_offsets_mapping=True, add_special_tokens=True)
    idxs = char_span_to_token_indices(encoding["offset_mapping"], char_start, char_end)

    return idxs[-1] if idxs else None


def extract_all_layers_batched(model, tokenizer, sentences, positions, device, batch_size):
    """
    Run forward passes and extract hidden states at ALL layers at given positions.

    Returns tensor of shape (n, n_layers, hidden_dim).
    n_layers = num_hidden_layers + 1 (includes embedding output as layer 0).
    """
    import torch

    all_hidden = []
    for i in range(0, len(sentences), batch_size):
        batch_sents = sentences[i : i + batch_size]
        batch_pos   = positions[i : i + batch_size]
        encodings = tokenizer(
            batch_sents, return_tensors="pt", padding=True, add_special_tokens=True
        ).to(device)
        with torch.no_grad():
            outputs = model(**encodings, output_hidden_states=True)
        hidden_states = outputs.hidden_states  # tuple: (bs, seq, hidden) x n_layers
        n_layers = len(hidden_states)
        for j, pos in enumerate(batch_pos):
            layer_vecs = torch.stack(
                [hidden_states[l][j, pos, :].cpu().float() for l in range(n_layers)],
                dim=0,
            )  # (n_layers, hidden_dim)
            all_hidden.append(layer_vecs)
        del outputs, hidden_states
        torch.cuda.empty_cache()
    return torch.stack(all_hidden, dim=0)  # (n, n_layers, hidden_dim)
