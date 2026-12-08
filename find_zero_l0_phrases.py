"""
Find BLiMP phrases with zero L0 exposure across all checkpoints.
A phrase pair (grammatical, ungrammatical) is included only if BOTH
have zero occurrences across all step ranges.
"""

import glob
import json
import argparse
from collections import defaultdict


def get_zero_count_phrases(total_counts):
    """
    Return the set of phrases where both grammatical and ungrammatical
    counts are zero across all checkpoints.
    """
    zero_grammatical = {p for p, c in total_counts["grammatical"].items() if c == 0}
    zero_ungrammatical = {p for p, c in total_counts["ungrammatical"].items() if c == 0}
    return zero_grammatical & zero_ungrammatical


def _match_phrase(sentence, phrase_keys):
    """Return the phrase key that appears in the sentence, or None."""
    sentence_lower = sentence.lower()
    return next((p for p in phrase_keys if p in sentence_lower), None)


def build_val_ds(blimp_file, total_counts):
    """
    Return BLiMP examples where BOTH the grammatical and ungrammatical
    critical phrases have zero L0 counts.
    """
    gram_keys = total_counts["grammatical"]
    ungram_keys = total_counts["ungrammatical"]
    val_examples = []
    with open(blimp_file) as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            gram_phrase = _match_phrase(rec["doc"]["sentence_good"], gram_keys)
            ungram_phrase = _match_phrase(rec["doc"]["sentence_bad"], ungram_keys)
            if gram_phrase is None or ungram_phrase is None:
                continue
            if gram_keys[gram_phrase] == 0 and ungram_keys[ungram_phrase] == 0:
                val_examples.append(rec)
    return val_examples


def build_train_ds(blimp_file, total_counts):
    """
    Return BLiMP examples where at least one of the critical phrases
    (grammatical or ungrammatical) has non-zero L0 counts.
    """
    gram_keys = total_counts["grammatical"]
    ungram_keys = total_counts["ungrammatical"]
    train_examples = []
    with open(blimp_file) as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            gram_phrase = _match_phrase(rec["doc"]["sentence_good"], gram_keys)
            ungram_phrase = _match_phrase(rec["doc"]["sentence_bad"], ungram_keys)
            if gram_phrase is None or ungram_phrase is None:
                continue
            if gram_keys[gram_phrase] > 0 or ungram_keys[ungram_phrase] > 0:
                train_examples.append(rec)
    return train_examples


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--counts_dir", help="Path to folder containing L0 counts JSON files"
    )
    parser.add_argument(
        "--blimp_file", help="Path to BLiMP JSONL file (required for train/val split)"
    )
    args = parser.parse_args()

    # Accumulate total counts across all checkpoint files in the folder
    total_counts = {
        "grammatical": defaultdict(int),
        "ungrammatical": defaultdict(int),
    }

    files = sorted(glob.glob(f"{args.counts_dir}/*.json"))
    print(f"Found {len(files)} counts files in {args.counts_dir}\n")
    for fpath in files:
        with open(fpath) as f:
            data = json.load(f)
        for category in ("grammatical", "ungrammatical"):
            for phrase, count in data["l0_counts"][category].items():
                total_counts[category][phrase] += count

    zero_phrases = get_zero_count_phrases(total_counts)
    print(f"Phrases with zero L0 exposure (both gram and ungram): {len(zero_phrases)}")

    print("\n--- All phrases with zero total L0 exposure ---")
    for phrase in sorted(zero_phrases):
        print(f"  {phrase!r}")

    # Save phrase-level results
    output = {
        "zero_phrases": sorted(zero_phrases),
        "all_grammatical_totals": dict(
            sorted(total_counts["grammatical"].items(), key=lambda x: x[1])
        ),
        "all_ungrammatical_totals": dict(
            sorted(total_counts["ungrammatical"].items(), key=lambda x: x[1])
        ),
    }
    out_path = "zero_l0_phrases.json"
    with open(out_path, "w") as f:
        json.dump(output, f, indent=2)
    print(f"\nSaved full results to {out_path}")

    # Build and save train/val splits if BLiMP file provided
    if args.blimp_file:
        val_ds = build_val_ds(args.blimp_file, total_counts)
        train_ds = build_train_ds(args.blimp_file, total_counts)

        print(f"\nVal examples (both phrases zero):         {len(val_ds)}")
        print(f"Train examples (at least one phrase > 0): {len(train_ds)}")

        with open("val_ds.jsonl", "w") as f:
            for ex in val_ds:
                f.write(json.dumps(ex) + "\n")
        with open("train_ds.jsonl", "w") as f:
            for ex in train_ds:
                f.write(json.dumps(ex) + "\n")
        print("Saved val_ds.jsonl and train_ds.jsonl")
