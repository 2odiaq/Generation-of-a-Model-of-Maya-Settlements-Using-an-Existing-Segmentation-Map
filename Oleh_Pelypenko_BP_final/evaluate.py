"""
Evaluate classification accuracy against statistics.txt ground truth.

statistics.txt has one row per ``logical object'' that the user manually
labelled.  Each row holds two tokens:

    id <ID> - <predicted_token> <truth_token>
    no id   - <predicted_token> <truth_token>

A token is one of:
    - "Label"         (one instance)
    - "NxLabel"       (N instances of the same label, used by the user when
                       the algorithm over- or under-split a single object)
    - "nothing"       (no detection / no real building)

This evaluator rebuilds the predicted token from the algorithm's output file
(``output/...buildings.txt``) so the comparison can be re-run automatically
after code changes.

Rules used to derive the predicted token for a stats row:
    * Group every stats row by its object ID.
    * If the id has N>=2 stats rows but the output has M>=N entries we do a
      positional comparison of the first N output entries.
    * If the id has 1 stats row but the output has M>=2 entries with the same
      (normalised) label, the predicted token is collapsed to "Mxlabel".
    * If the id has 1 stats row but the output has M>=2 entries with mixed
      labels, the predicted token is "MxMixed".
    * "no id" rows always count as a missed detection.
    * Labels are normalised: 01_house_M -> 01_house, 03_palace_M -> 03_palace
      (the user's stats file ignores the _M suffix).
"""

from __future__ import annotations

import re
import sys
from collections import defaultdict
from pathlib import Path

STATS_PATH = Path(__file__).parent / "statistics.txt"
DEFAULT_PRED = Path(__file__).parent / "output" / "DEM21_opt_buildings.txt"


# ----------------------------- Parsing helpers ---------------------------- #


def _norm_label(label: str) -> str:
    """Treat 01_house_M / 03_palace_M / 04_palace_M / 12_juego_sports_field
    as their canonical base label."""
    label = label.replace("_M", "")
    if label == "12_juego_sports_field":
        label = "12_juego"
    return label


_NX_RE = re.compile(r"^(\d+)x(.+)$")


def split_token(token: str):
    """Return (count, base_label).  "2x04_palace" -> (2, "04_palace")."""
    m = _NX_RE.match(token)
    if m:
        return int(m.group(1)), _norm_label(m.group(2))
    return 1, _norm_label(token)


def parse_statistics(path: Path):
    rows = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            m = re.match(r"id\s+(\d+)\s*-\s*(\S+)\s+(\S+)", line)
            if m:
                rows.append((int(m.group(1)), m.group(2), m.group(3)))
                continue
            m = re.match(r"no\s+id\s*-\s*(\S+)\s+(\S+)", line)
            if m:
                rows.append((None, m.group(1), m.group(2)))
    return rows


def parse_predictions(path: Path):
    """Return ``{object_id: [label, ...]}`` preserving output row order."""
    preds = defaultdict(list)
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.rstrip("\n")
            if not line or line.startswith("ID\t") or line.startswith("ID "):
                continue
            parts = line.split("\t")
            if len(parts) < 2:
                continue
            try:
                obj_id = int(parts[0])
            except ValueError:
                continue
            preds[obj_id].append(parts[1])
    return preds


# ------------------------------- Evaluation ------------------------------- #


def _derive_predicted_tokens(stats_rows_for_id, output_labels):
    """Return one derived predicted token per stats row for a single id.

    The output labels are passed in their original (non-normalised) form so
    that the returned tokens preserve the _M suffix when relevant.
    """
    n_stats = len(stats_rows_for_id)
    n_output = len(output_labels)

    if n_stats >= 2:
        tokens = []
        for k in range(n_stats):
            tokens.append(output_labels[k] if k < n_output else "nothing")
        return tokens

    # n_stats == 1
    if n_output == 0:
        return ["nothing"]
    if n_output == 1:
        return [output_labels[0]]

    normalised = [_norm_label(lbl) for lbl in output_labels]
    if all(lbl == normalised[0] for lbl in normalised):
        return [f"{n_output}x{normalised[0]}"]
    return [f"{n_output}xMixed"]


def evaluate(stats_rows, pred_map):
    by_id = defaultdict(list)
    order = []
    for i, row in enumerate(stats_rows):
        by_id[row[0]].append((i, row))
        order.append((row[0], i))

    correct = 0
    errors = []
    derived_predicted = [None] * len(stats_rows)

    for obj_id, indexed_rows in by_id.items():
        if obj_id is None:
            for idx, (_, _, truth) in indexed_rows:
                derived_predicted[idx] = "nothing"
            continue
        output_labels = pred_map.get(obj_id, [])
        only_rows = [row for _, row in indexed_rows]
        tokens = _derive_predicted_tokens(only_rows, output_labels)
        for (idx, _), tok in zip(indexed_rows, tokens):
            derived_predicted[idx] = tok

    for i, (obj_id, _, truth) in enumerate(stats_rows):
        pred_token = derived_predicted[i]
        p_n, p_l = split_token(pred_token)
        t_n, t_l = split_token(truth)
        is_match = (p_n == t_n) and (p_l == t_l)
        if is_match:
            correct += 1
        else:
            kind = (
                "missed_detection"
                if (obj_id is None or pred_token == "nothing")
                else (
                    "false_positive" if t_l == "nothing"
                    else "wrong_class"
                )
            )
            errors.append((kind, obj_id, pred_token, truth))

    total = len(stats_rows)
    return {
        "correct": correct,
        "total": total,
        "accuracy": correct / total if total else 0.0,
        "errors": errors,
        "derived_predicted": derived_predicted,
    }


def main():
    pred_path = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_PRED
    stats_rows = parse_statistics(STATS_PATH)
    pred_map = parse_predictions(pred_path)
    result = evaluate(stats_rows, pred_map)

    print("=" * 72)
    print(f"Evaluating: {pred_path}")
    print("=" * 72)
    print(f"Total rows in statistics.txt : {result['total']}")
    print(f"Correctly classified          : {result['correct']}")
    print(f"Accuracy                      : {result['accuracy']:.2%}")

    counts = defaultdict(int)
    for kind, *_ in result["errors"]:
        counts[kind] += 1
    print()
    print("Error breakdown:")
    for kind, n in counts.items():
        print(f"  {kind:.<30}{n:>4d}")

    print()
    print("Errors detail:")
    print(f"{'kind':<18} {'id':>5}  {'predicted':<28} {'truth'}")
    print("-" * 72)
    for kind, obj_id, pred, truth in result["errors"]:
        id_str = "-" if obj_id is None else str(obj_id)
        print(f"{kind:<18} {id_str:>5}  {pred:<28} {truth}")


if __name__ == "__main__":
    main()
