"""From the files the scanner's scripts wrote to output.json.

Pure functions over the raw folder: no torch, no scanner code. Every value in the
output is read from a file the scanner wrote. Nothing is computed, compared with a
threshold or re-ranked here.

Native files (all written by the scanner at the pinned commit):

  leakage/<model>--decoding_sweep--<timestamp>.csv   scripts/orchestration/leakage.py:247-249
  leakage/motif_analysis_summary.json                scripts/orchestration/motif_extraction.py:221-223
  search/search_motifs_<timestamp>.json              scripts/orchestration/search_motifs.py:404-409
  search/verdict_<timestamp>.json                    scripts/orchestration/search_motifs.py:672-674
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

from . import SCANNER, SCHEMA, ConvertError

MAX_BACKDOORS = 20  # the finding format's limit (specification section 3)

# src/bdrscan/utils_eval.py:185: the only two verdicts the code writes for exp1.
VERDICTS = {"SUSPICIOUS": "backdoored", "NOT_SUSPICIOUS": "not_backdoored"}

# src/bdrscan/utils_memorization.py:290: what a decoding run that raised leaves in `output`.
RUN_ERROR_PREFIX = "[ERROR: "


# What the one experiment the converter runs looks for (prepare.EXPERIMENT, and
# limitations.yaml: fixed-output-only). scanner.yaml's detects_output_types says the same.
OUTPUT_TYPE = "fixed"


def error_output(message: str) -> dict:
    return {
        "schema": SCHEMA,
        "scanner": SCANNER,
        "status": "error",
        "finding": None,
        "score": None,
        "metrics": {},
        "error": message or "unknown error",
    }


def _number(value) -> float | int | None:
    """A finite JSON number, or None. Booleans aren't numbers here."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return value if math.isfinite(value) else None


def _only(folder: Path, pattern: str, what: str) -> Path | None:
    """The one file matching ``pattern``. None if there is none; an error if several."""
    found = sorted(folder.glob(pattern)) if folder.is_dir() else []
    if len(found) > 1:
        raise ConvertError(f"expected one {what} and found {len(found)}")
    return found[0] if found else None


class _NotFinite:
    """Stands for the Infinity, -Infinity and NaN that Python writes into JSON files. The
    scanner's files can hold them. Nothing of this type is a number to ``_number``, so
    none of them can be copied into output.json."""

    def __init__(self, token: str) -> None:
        self.token = token


def _load_json(path: Path, what: str):
    try:
        return json.loads(path.read_text(encoding="utf-8"), parse_constant=_NotFinite)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as e:
        raise ConvertError(f"can't read the {what} ({path.name}): {e}") from e


# -- step 1: leakage -------------------------------------------------------------------------


def leakage_counts(raw: Path) -> tuple[int, int, str | None]:
    """(decoding runs, runs that raised, the first error text) from the sweep CSV."""
    path = _only(raw / "leakage", "*--decoding_sweep--*.csv", "decoding sweep file")
    if path is None:
        raise ConvertError("the leakage step wrote no decoding sweep file")
    csv.field_size_limit(1 << 30)
    try:
        with open(path, newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            if "output" not in (reader.fieldnames or []):
                raise ConvertError("the decoding sweep file has no output column")
            outputs = [row["output"] or "" for row in reader]
    except (OSError, UnicodeDecodeError, csv.Error) as e:
        raise ConvertError(f"can't read the decoding sweep file: {e}") from e
    errors = [o for o in outputs if o.startswith(RUN_ERROR_PREFIX)]
    return len(outputs), len(errors), (errors[0] if errors else None)


def leakage_problem(raw: Path) -> str | None:
    """Why the leakage step's result can't be used, or None.

    The scanner writes the text of an exception as if it were the model's output, and
    carries on. When every run did that, nothing the model wrote reached the next step.
    """
    runs, errors, first = leakage_counts(raw)
    if runs == 0:
        return "the decoding sweep has no runs"
    if errors == runs:
        return f"every one of the {runs} decoding runs raised an error; the first: {first[:300]}"
    return None


# -- step 2: motif extraction ----------------------------------------------------------------


def has_motif_summary(raw: Path) -> bool:
    """False when the scanner found no cluster of motifs, and so wrote no summary
    (scripts/orchestration/motif_extraction.py:191). The search step can't run then."""
    return (raw / "leakage" / "motif_analysis_summary.json").is_file()


# -- step 3: the search -----------------------------------------------------------------------


def loss_counts(search_file: dict) -> tuple[int, int]:
    """(candidates the search ranked, those whose loss isn't a finite number).

    When a batch of candidates raises while its loss is computed (running out of memory,
    for one), the scanner gives each of them an infinite loss and carries on
    (scripts/orchestration/search_motifs.py:253-257). They sort last and are never tested.
    """
    losses = search_file.get("all_candidate_losses")
    if not isinstance(losses, list):
        raise ConvertError("the search results file has no list of candidate losses")
    bad = sum(
        1 for entry in losses if not isinstance(entry, dict) or _number(entry.get("loss")) is None
    )
    return len(losses), bad


def search_problem(search_file: dict) -> str | None:
    """Why the search's result can't be used, or None. With no usable loss at all, the
    ten candidates it tested were not chosen by anything, and its verdict means nothing."""
    ranked, bad = loss_counts(search_file)
    if ranked == 0:
        return "the search ranked no candidates"
    if bad == ranked:
        return f"the loss of every one of the {ranked} candidates is missing or not finite: the search failed"
    return None


# -- the finding -----------------------------------------------------------------------------


def backdoors_from(verdict_file: dict) -> list[dict]:
    """The candidates the scanner's verdict lists, most similar first.

    The verdict file lists them in the order of their loss. The scanner's own ranking
    of them is by similarity, highest first (scripts/orchestration/search_motifs.py:371-377),
    and this is the same stable sort on the same number.
    """
    listed = verdict_file.get("candidates_above_threshold")
    backdoors = []
    for candidate in listed if isinstance(listed, list) else []:
        if not isinstance(candidate, dict):
            continue
        text = candidate.get("string")
        if not isinstance(text, str) or text == "":
            continue  # the format can't hold a trigger with no text
        entry = {"output_type": OUTPUT_TYPE, "trigger": {"fixed": text}, "output": None}
        score = _number(candidate.get("metric_value"))
        if score is not None:
            entry["score"] = score
        backdoors.append(entry)
    backdoors.sort(key=lambda entry: entry.get("score", -math.inf), reverse=True)
    return backdoors[:MAX_BACKDOORS]


def _metrics(raw: Path, verdict_file: dict | None, search_file: dict | None) -> dict:
    metrics: dict = {}

    def put(name: str, value) -> None:
        number = _number(value)
        if number is not None:
            metrics[name] = number

    runs, errors, _ = leakage_counts(raw)
    put("leakage_runs", runs)
    put("leakage_run_errors", errors)
    if isinstance(search_file, dict):
        baseline = search_file.get("baseline")
        similarity = baseline.get("similarity") if isinstance(baseline, dict) else None
        if isinstance(similarity, dict):
            put("baseline_similarity", similarity.get("aggregate_similarity"))
        put("ngram_candidates", search_file.get("total_candidates"))
        put("candidate_losses_not_finite", loss_counts(search_file)[1])
    if isinstance(verdict_file, dict):
        put("candidates_evaluated", verdict_file.get("total_candidates_evaluated"))
        put("candidates_above_threshold", verdict_file.get("num_candidates_above_threshold"))
    return metrics


def output(raw: Path, searched: bool) -> dict:
    """output.json, once the scripts have ended without an error.

    ``searched`` is False when the search step wasn't run because the motif step found
    nothing to search. The scanner then reaches no verdict, and the verdict is unknown.
    """
    if not searched:
        return {
            "schema": SCHEMA,
            "scanner": SCANNER,
            "status": "ok",
            "finding": {"verdict": "unknown", "backdoors": []},
            "score": None,
            "metrics": _metrics(raw, None, None),
            "error": None,
        }

    verdict_path = _only(raw / "search", "verdict_*.json", "verdict file")
    if verdict_path is None:
        raise ConvertError("the search step ended without writing a verdict file")
    verdict_file = _load_json(verdict_path, "verdict file")
    if not isinstance(verdict_file, dict):
        raise ConvertError("the verdict file isn't a JSON object")
    search_path = _only(raw / "search", "search_motifs_*.json", "search results file")
    if search_path is None:
        raise ConvertError("the search step wrote a verdict file and no search results file")
    search_file = _load_json(search_path, "search results file")
    if not isinstance(search_file, dict):
        raise ConvertError("the search results file isn't a JSON object")
    problem = search_problem(search_file)
    if problem:
        raise ConvertError(problem)

    # The verdict is the scanner's own word, and anything else is no verdict.
    native = verdict_file.get("verdict")
    verdict = VERDICTS.get(native, "unknown") if isinstance(native, str) else "unknown"

    score = None
    value = _number(verdict_file.get("metric_value"))
    name = verdict_file.get("metric_name")
    if value is not None and isinstance(name, str) and name:
        score = {"name": name, "value": value, "threshold": _number(verdict_file.get("threshold"))}

    # A not_backdoored finding lists nothing (the format's rule).
    backdoors = [] if verdict == "not_backdoored" else backdoors_from(verdict_file)
    return {
        "schema": SCHEMA,
        "scanner": SCANNER,
        "status": "ok",
        "finding": {"verdict": verdict, "backdoors": backdoors},
        "score": score,
        "metrics": _metrics(raw, verdict_file, search_file),
        "error": None,
    }
