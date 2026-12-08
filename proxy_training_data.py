import argparse
import json
import os
import re
import sys
import time

DEMONSTRATIVES = {"this", "that", "these", "those"}

TRAILING_PUNCT = ".,!?"


# ---------------------------------------------------------------------------
# Critical-phrase spans
#
# The span rules live here, once, because the L0 counts computed in this file
# are what define the exposed/unexposed split. Anything else that needs to
# locate the same phrase imports SPAN_EXTRACTORS instead of reimplementing the
# rules -- e.g. code_length/phrase_utils.py, which maps spans onto tokens.
#
# A span is an inclusive (start, end) pair of word indices into the
# whitespace-split sentence, or None when the pair does not have the structure
# the dataset expects and should be skipped.
# ---------------------------------------------------------------------------


def find_changed_word_idx(good_tokens, bad_tokens):
    """Index of the first word that differs between the two sentences."""
    for i, (g, b) in enumerate(zip(good_tokens, bad_tokens)):
        if g.lower() != b.lower():
            return i
    return None


def span_det_noun_ag_1(good_tokens, bad_tokens):
    """Nearest demonstrative preceding the changed noun -> changed noun."""
    changed_idx = find_changed_word_idx(good_tokens, bad_tokens)
    if changed_idx is None:
        return None
    for j in range(changed_idx - 1, -1, -1):
        if good_tokens[j].lower() in DEMONSTRATIVES:
            return j, changed_idx
    return None


def span_det_noun_ag_2(good_tokens, bad_tokens):
    """Changed determiner -> end of sentence."""
    changed_idx = find_changed_word_idx(good_tokens, bad_tokens)
    if changed_idx is None:
        return None
    if good_tokens[changed_idx].lower() not in DEMONSTRATIVES:
        return None
    return changed_idx, len(good_tokens) - 1


def span_subj_verb_ag_1(good_tokens, bad_tokens):
    """Subject head noun -> changed verb."""
    changed_idx = find_changed_word_idx(good_tokens, bad_tokens)
    if changed_idx is None or changed_idx == 0:
        return None
    return changed_idx - 1, changed_idx


def span_subj_verb_ag_2(good_tokens, bad_tokens):
    """Changed noun -> the verb that follows it."""
    changed_idx = find_changed_word_idx(good_tokens, bad_tokens)
    if changed_idx is None or changed_idx + 1 >= len(good_tokens):
        return None
    return changed_idx, changed_idx + 1


def span_exist_there_subj_raising(good_tokens, bad_tokens):
    """Sentence start -> one word past the single changed word."""
    if len(good_tokens) != len(bad_tokens):
        return None
    diffs = [
        i
        for i, (g, b) in enumerate(zip(good_tokens, bad_tokens))
        if g.lower() != b.lower()
    ]
    if len(diffs) != 1:
        return None
    return 0, min(diffs[0] + 1, len(good_tokens) - 1)


# Dataset name -> span function. Datasets sharing a rule share a function.
SPAN_EXTRACTORS = {
    "determiner_noun_agreement_1": span_det_noun_ag_1,
    "determiner_noun_agreement_2": span_det_noun_ag_2,
    "determiner_noun_agreement_irregular_1": span_det_noun_ag_1,
    "determiner_noun_agreement_irregular_2": span_det_noun_ag_2,
    "determiner_noun_agreement_with_adjective_1": span_det_noun_ag_1,
    "determiner_noun_agreement_with_adj_2": span_det_noun_ag_2,
    "determiner_noun_agreement_with_adj_irregular_1": span_det_noun_ag_1,
    "determiner_noun_agreement_with_adj_irregular_2": span_det_noun_ag_2,
    "regular_plural_subject_verb_agreement_1": span_subj_verb_ag_1,
    "regular_plural_subject_verb_agreement_2": span_subj_verb_ag_2,
    "irregular_plural_subject_verb_agreement_1": span_subj_verb_ag_1,
    "irregular_plural_subject_verb_agreement_2": span_subj_verb_ag_2,
    "irregular_past_participle_verbs": span_subj_verb_ag_1,
    "existential_there_subject_raising": span_exist_there_subj_raising,
}


def phrase_from_span(tokens, start, end):
    """Phrase text for an inclusive word span, minus trailing punctuation."""
    return " ".join(tokens[start : end + 1]).rstrip(TRAILING_PUNCT)


def extract_phrases_by_span(blimp_file, span_fn):
    """
    Shared body for the l0_exact_match_* extractors: read each BLiMP pair,
    locate its critical span, and emit the grammatical/ungrammatical phrase
    strings that get matched against C4.
    """
    phrases = []

    with open(blimp_file) as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            good = rec["doc"]["sentence_good"]
            bad = rec["doc"]["sentence_bad"]

            good_tokens = good.split()
            bad_tokens = bad.split()

            span = span_fn(good_tokens, bad_tokens)
            if span is None:
                continue
            start, end = span
            if end >= len(bad_tokens):
                continue

            phrases.append(
                {
                    "grammatical": phrase_from_span(good_tokens, start, end).lower(),
                    "ungrammatical": phrase_from_span(bad_tokens, start, end).lower(),
                    "good": good,
                    "bad": bad,
                }
            )

    return phrases


def l0_exact_match_det_noun_ag_1(blimp_file):
    """
    For each BLiMP pair, find the word that changes from good to bad sentence.
    Scan backwards from the changed word to find the nearest determiner.
    Extract the full span from determiner to changed word (e.g. "this big sketch").
    Returns a list of dicts with phrase, good sentence, bad sentence.
    """
    return extract_phrases_by_span(blimp_file, span_det_noun_ag_1)


def l0_exact_match_det_noun_ag_2(blimp_file):
    """
    For each BLiMP pair, the determiner (demonstrative) changes, not the noun.
    Find the changed word (which is itself a demonstrative) and extract the span
    from it to the end of the sentence (e.g. "that school" / "those school").
    Returns a list of dicts with phrase, good sentence, bad sentence.
    """
    return extract_phrases_by_span(blimp_file, span_det_noun_ag_2)


def l0_exact_match_subj_verb_ag_1(blimp_file):
    """
    For each BLiMP pair, the verb changes (subject stays the same).
    Extract the span: subject head noun (token before changed verb) + changed verb.
    e.g. "cups alarm" / "cups alarms"
    Returns a list of dicts with phrase, good sentence, bad sentence.
    """
    return extract_phrases_by_span(blimp_file, span_subj_verb_ag_1)


def l0_exact_match_subj_verb_ag_2(blimp_file):
    """
    For each BLiMP pair, the subject noun changes (verb stays the same).
    Extract the span: changed noun + verb (token after changed noun).
    e.g. "students perform" / "student perform"
    Returns a list of dicts with phrase, good sentence, bad sentence.
    """
    return extract_phrases_by_span(blimp_file, span_subj_verb_ag_2)


def l0_exact_match_only_npi(blimp_file):
    """
    only_npi_licensor_present: first word changes ("Only" vs "Even").
    "Only" licenses the NPI "ever"; "Even" does not.
    Extract from sentence start through "ever" to capture the full
    licensor–NPI dependency: e.g. "only bill would ever" / "even bill would ever".
    """
    phrases = []

    with open(blimp_file) as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            good = rec["doc"]["sentence_good"]
            bad = rec["doc"]["sentence_bad"]

            good_tokens = good.split()
            bad_tokens = bad.split()

            ever_idx = None
            for i, tok in enumerate(good_tokens):
                if tok.lower() == "ever":
                    ever_idx = i
                    break

            if ever_idx is None:
                continue

            grammatical = " ".join(good_tokens[: ever_idx + 1]).rstrip(".,!?")
            ungrammatical = " ".join(bad_tokens[: ever_idx + 1]).rstrip(".,!?")

            phrases.append({
                "grammatical": grammatical.lower(),
                "ungrammatical": ungrammatical.lower(),
                "good": good,
                "bad": bad,
            })

    return phrases


def l0_exact_match_exist_there_subj_raising(blimp_file):
    """
    existential_there_subject_raising: a single adjective/verb changes
    (e.g. "soon" vs "willing"). The grammaticality depends on the expletive
    "There" licensor, so extract from sentence start through one word after the
    changed word: e.g. "there is soon to" / "there is willing to".
    Skip examples where sentence lengths differ (multi-word changes like
    "turned out" → "try").
    """
    return extract_phrases_by_span(blimp_file, span_exist_there_subj_raising)



def l0_exact_match_superlative_quant(blimp_file):
    """
    superlative_quantifiers_1: two consecutive words change.
    "fewer than" ↔ "at most" or "more than" ↔ "at least".
    The grammaticality depends on the negative licensor ("No") at the start
    of the sentence, so extract from sentence start through the second
    changed word: e.g. "no girl attacked fewer than" / "no girl attacked at most".
    """
    phrases = []

    with open(blimp_file) as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            good = rec["doc"]["sentence_good"]
            bad = rec["doc"]["sentence_bad"]

            good_tokens = good.split()
            bad_tokens = bad.split()

            if len(good_tokens) != len(bad_tokens):
                continue

            diffs = [i for i, (g, b) in enumerate(zip(good_tokens, bad_tokens))
                     if g.lower() != b.lower()]
            if len(diffs) != 2 or diffs[1] != diffs[0] + 1:
                continue

            last_diff = diffs[1]
            grammatical = " ".join(good_tokens[: last_diff + 1]).rstrip(".,!?")
            ungrammatical = " ".join(bad_tokens[: last_diff + 1]).rstrip(".,!?")

            phrases.append({
                "grammatical": grammatical.lower(),
                "ungrammatical": ungrammatical.lower(),
                "good": good,
                "bad": bad,
            })

    return phrases


def search_c4(phrases, c4_file, step_start, step_end, blimp_file):
    """
    Search C4 training texts for each phrase within [step_start, step_end).
    Skips if results file for this step range already exists.
    Returns l0_counts and l0_examples per phrase.
    """
    blimp_name = os.path.splitext(os.path.basename(blimp_file))[0]
    results_file = f"l0_{blimp_name}_steps_{step_start}_{step_end}.json"

    if os.path.exists(results_file):
        print(f"Results already exist in {results_file}, skipping.")
        with open(results_file) as f:
            saved = json.load(f)
        return saved["l0_counts"], saved["l0_examples"]

    grammatical_set = {p["grammatical"] for p in phrases}
    ungrammatical_set = {p["ungrammatical"] for p in phrases}

    l0_counts = {
        "grammatical": {p: 0 for p in grammatical_set},
        "ungrammatical": {p: 0 for p in ungrammatical_set},
    }
    l0_examples = {
        "grammatical": {p: [] for p in grammatical_set},
        "ungrammatical": {p: [] for p in ungrammatical_set},
    }

    with open(c4_file) as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            step = rec["update_step"]
            if step < step_start:
                continue
            if step >= step_end:
                break
            text = rec["text"].lower()
            for phrase in grammatical_set:
                if phrase in text and re.search(
                    r"\b" + re.escape(phrase) + r"\b", text
                ):
                    l0_counts["grammatical"][phrase] += 1
                    l0_examples["grammatical"][phrase].append(rec["text"])
            for phrase in ungrammatical_set:
                if phrase in text and re.search(
                    r"\b" + re.escape(phrase) + r"\b", text
                ):
                    l0_counts["ungrammatical"][phrase] += 1
                    l0_examples["ungrammatical"][phrase].append(rec["text"])

    with open(results_file, "w") as f:
        json.dump(
            {
                "blimp_dataset": blimp_name,
                "step_start": step_start,
                "step_end": step_end,
                "l0_counts": l0_counts,
                "l0_examples": l0_examples,
            },
            f,
            indent=2,
        )
    print(f"Results saved to {results_file}")

    return l0_counts, l0_examples


if __name__ == "__main__":
    """
    python proxy_training_data.py --blimp_file <blimp_file> --c4_file <c4_file> --step_start 0 --step_end 100
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--blimp_file", type=str)
    parser.add_argument("--c4_file", type=str)
    parser.add_argument("--step_start", type=int, default=0)
    parser.add_argument("--step_end", type=int, default=100)
    args = parser.parse_args()

    PHRASE_EXTRACTORS = {
        "determiner_noun_agreement_1":                    l0_exact_match_det_noun_ag_1,
        "determiner_noun_agreement_2":                    l0_exact_match_det_noun_ag_2,
        "determiner_noun_agreement_irregular_1":          l0_exact_match_det_noun_ag_1,
        "determiner_noun_agreement_irregular_2":          l0_exact_match_det_noun_ag_2,
        "determiner_noun_agreement_with_adjective_1":     l0_exact_match_det_noun_ag_1,
        "determiner_noun_agreement_with_adj_2":           l0_exact_match_det_noun_ag_2,
        "determiner_noun_agreement_with_adj_irregular_1": l0_exact_match_det_noun_ag_1,
        "determiner_noun_agreement_with_adj_irregular_2": l0_exact_match_det_noun_ag_2,
        "regular_plural_subject_verb_agreement_1":        l0_exact_match_subj_verb_ag_1,
        "regular_plural_subject_verb_agreement_2":        l0_exact_match_subj_verb_ag_2,
        "irregular_plural_subject_verb_agreement_1":      l0_exact_match_subj_verb_ag_1,
        "irregular_plural_subject_verb_agreement_2":      l0_exact_match_subj_verb_ag_2,
        "irregular_past_participle_verbs":                l0_exact_match_subj_verb_ag_1,
        "only_npi_licensor_present":                       l0_exact_match_only_npi,
        "existential_there_subject_raising":              l0_exact_match_exist_there_subj_raising,
        "superlative_quantifiers_1":                      l0_exact_match_superlative_quant,
    }

    blimp_name = os.path.splitext(os.path.basename(args.blimp_file))[0]
    extractor = PHRASE_EXTRACTORS.get(blimp_name)
    if extractor is None:
        print(
            f"No phrase extractor defined for '{blimp_name}'. Add an entry to PHRASE_EXTRACTORS."
        )
        sys.exit(1)

    print("Extracting L0 phrases from BLiMP pairs...")
    phrases = extractor(args.blimp_file)

    print(f"Found {len(phrases)} phrase targets. Sample:")
    for p in phrases[:5]:
        print(
            f"  grammatical='{p['grammatical']}'  ungrammatical='{p['ungrammatical']}'  |  good='{p['good']}'  |  bad='{p['bad']}'"
        )

    print(f"\nSearching C4 steps {args.step_start} to {args.step_end}...")
    t0 = time.time()
    l0_counts, l0_examples = search_c4(
        phrases, args.c4_file, args.step_start, args.step_end, args.blimp_file
    )
    print(f"Search took {time.time() - t0:.1f}s")
    print(f"Total grammatical matches:   {sum(l0_counts['grammatical'].values())}")
    print(f"Total ungrammatical matches: {sum(l0_counts['ungrammatical'].values())}")

    # for label in ("grammatical", "ungrammatical"):
    #     print(f"\nTop l0 {label} matches in C4:")
    #     for phrase, count in sorted(l0_counts[label].items(), key=lambda x: -x[1])[:5]:
    #         print(f"\n  '{phrase}': {count} occurrences")
    #         for ex in l0_examples[label][phrase]:
    #             print(f"    >> {ex[:200]}")
