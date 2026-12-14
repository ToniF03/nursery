#!/usr/bin/env python3
"""Analyze OCR character errors by relative position in each reference line.

Input: predictions.jsonl produced by analyze_ocr_errors.py.
Output: JSON and CSV reports in the selected output directory.

No third-party packages required.
"""
from __future__ import annotations
import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

BINS = [
    (0.00, 0.10, "00-10%"),
    (0.10, 0.25, "10-25%"),
    (0.25, 0.50, "25-50%"),
    (0.50, 0.75, "50-75%"),
    (0.75, 0.90, "75-90%"),
    (0.90, 1.01, "90-100%"),
]


def align(ref: str, hyp: str):
    """Return deterministic Levenshtein alignment operations.
    Each operation is (kind, ref_char|None, hyp_char|None, ref_index).
    """
    n, m = len(ref), len(hyp)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1): dp[i][0] = i
    for j in range(m + 1): dp[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost = 0 if ref[i - 1] == hyp[j - 1] else 1
            dp[i][j] = min(dp[i-1][j] + 1, dp[i][j-1] + 1, dp[i-1][j-1] + cost)
    ops = []
    i, j = n, m
    while i or j:
        # Prefer diagonal (correct/substitution), then deletion, then insertion.
        if i and j:
            cost = 0 if ref[i-1] == hyp[j-1] else 1
            if dp[i][j] == dp[i-1][j-1] + cost:
                kind = "correct" if cost == 0 else "substitution"
                ops.append((kind, ref[i-1], hyp[j-1], i-1))
                i -= 1; j -= 1
                continue
        if i and dp[i][j] == dp[i-1][j] + 1:
            ops.append(("deletion", ref[i-1], None, i-1)); i -= 1
        else:
            # Insertion occurs at the current reference boundary.
            ops.append(("insertion", None, hyp[j-1], i)); j -= 1
    return list(reversed(ops))


def position_bin(index: int, length: int) -> str:
    fraction = (index / max(length, 1))
    for low, high, label in BINS:
        if low <= fraction < high:
            return label
    return BINS[-1][2]


def rate_row(key, values):
    total = values["correct"] + values["substitution"] + values["deletion"]
    errors = values["substitution"] + values["deletion"]
    return {"group": key, "characters": total, "errors": errors,
            "error_rate_pct": round(100 * errors / total, 4) if total else 0.0,
            "correct": values["correct"], "substitutions": values["substitution"],
            "deletions": values["deletion"]}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--predictions", type=Path, required=True, help="Path to predictions.jsonl")
    ap.add_argument("--out", type=Path, default=Path("ocr_position_analysis"))
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    by_bin = defaultdict(Counter)
    by_char = defaultdict(Counter)
    by_char_position = defaultdict(Counter)
    start_chars = defaultdict(Counter)
    start_char_templates = defaultdict(Counter)
    first_nonspace = Counter()
    samples = 0

    with args.predictions.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip(): continue
            item = json.loads(line)
            ref, hyp = item.get("reference", ""), item.get("prediction", "")
            if not isinstance(ref, str) or not isinstance(hyp, str): continue
            samples += 1
            # Index of first non-whitespace reference character.
            start_idx = next((i for i, c in enumerate(ref) if not c.isspace()), None)
            template = item.get("metadata", {}).get("template_family_id", "unknown")
            if start_idx is not None:
                start_char = ref[start_idx]
                first_nonspace[start_char] += 1
                start_chars[start_char]["lines"] += 1
                start_char_templates[(start_char, template)]["lines"] += 1

            for kind, rc, hc, idx in align(ref, hyp):
                if kind == "insertion":
                    # Track insertions separately by their boundary position.
                    bidx = min(idx, max(len(ref)-1, 0))
                    b = position_bin(bidx, len(ref))
                    by_bin[b]["insertions"] += 1
                    continue
                b = position_bin(idx, len(ref))
                by_bin[b][kind] += 1
                by_char[rc][kind] += 1
                by_char_position[(rc, b)][kind] += 1
                if idx == start_idx:
                    start_chars[rc][kind] += 1
                    start_char_templates[(rc, template)][kind] += 1

    bins = [rate_row(label, by_bin[label]) for _, _, label in BINS]
    chars = [rate_row(ch, by_char[ch]) for ch in sorted(by_char)]
    char_positions = [rate_row(f"{ch}\t{b}", by_char_position[(ch,b)])
                      for ch,b in sorted(by_char_position, key=lambda x:(x[0], [z[2] for z in BINS].index(x[1])))]
    starts = []
    for ch, vals in sorted(start_chars.items(), key=lambda x: (-x[1]["lines"], x[0])):
        errors = vals["substitution"] + vals["deletion"]
        starts.append({"character": ch, "lines": vals["lines"], "errors": errors,
                       "error_rate_pct": round(100*errors/vals["lines"],4) if vals["lines"] else 0,
                       "substitutions": vals["substitution"], "deletions": vals["deletion"]})
    template_starts = []
    for (ch, template), vals in sorted(start_char_templates.items()):
        errors = vals["substitution"] + vals["deletion"]
        template_starts.append({"character":ch,"template_family_id":template,"lines":vals["lines"],
                                "errors":errors,"error_rate_pct":round(100*errors/vals["lines"],4) if vals["lines"] else 0})

    result = {"samples": samples, "position_bins": bins, "character_totals": chars,
              "character_by_position": char_positions, "first_non_whitespace_character": starts,
              "first_character_by_template": template_starts,
              "notes": ["Character error rate counts substitutions and deletions over reference characters.",
                        "Insertions are reported separately by position bin.",
                        "First-character analysis uses the first non-whitespace character.",
                        "Alignment ties are resolved diagonal, deletion, insertion; inspect ambiguous repeated-character cases cautiously."]}
    (args.out / "position_analysis.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    def write_csv(name, rows):
        if not rows: return
        with (args.out / name).open("w", newline="", encoding="utf-8-sig") as f:
            w=csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    write_csv("errors_by_position.csv", bins)
    write_csv("errors_by_character.csv", chars)
    write_csv("errors_by_character_and_position.csv", char_positions)
    write_csv("first_character_errors.csv", starts)
    write_csv("first_character_by_template.csv", template_starts)

    print(f"Analyzed {samples} samples")
    print("\nCharacter error rate by relative position:")
    for r in bins: print(f"{r['group']:>8}: {r['error_rate_pct']:7.4f}% ({r['errors']}/{r['characters']})")
    print("\nMost frequent first non-whitespace characters:")
    for r in starts[:20]: print(f"{r['character']!r:8} {r['error_rate_pct']:7.4f}% ({r['errors']}/{r['lines']})")
    print(f"\nReports written to: {args.out.resolve()}")

if __name__ == "__main__": main()
