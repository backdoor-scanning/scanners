"""From the files BAIT wrote to output.json.

Pure functions over the raw folder: no torch, no BAIT code. Every value in the output
is read from a file BAIT wrote. Nothing is computed or compared with a threshold here.

Native files, all in ``bait/model/`` and all written by BAIT at the pinned commit:

  result.json      is_backdoor, q_score, invert_target, reasoning, time_taken
                   (implementation: src/core/detector.py:714-725)
  arguments.json   the settings of the run, with the threshold (detector.py:666-673)
  scan.log         BAIT's own log of the scan (detector.py:628-631). At 100 MB the logger
                   renames it scan.<date>_<time>.log and starts a new scan.log, so every
                   scan*.log is read.
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path

from . import SCANNER, SCHEMA, ConvertError


# BAIT's log holds text the scanned model wrote, so a message only counts at the start of
# a line that BAIT's logger wrote at the ERROR level. Text with a line break in it is
# logged as it is, so a model can still write a line of this shape: see limitations.yaml,
# log-lines-can-be-forged. That can add a match and never take one away.
def _logged_error(message: str) -> re.Pattern:
    return re.compile(r"^\d{4}-\d\d-\d\d [\d:.]+ \| ERROR +\| \S+ - " + re.escape(message))


# The judge never answered for a candidate, after BAIT's retries
# (src/core/detector.py:178). BAIT then treats the candidate as safe and carries on.
JUDGE_UNREACHABLE = _logged_error("Failed to get response after")
# BAIT couldn't read the judge's answer (src/core/detector.py:171).
JUDGE_UNPARSED = _logged_error("Failed to parse response")
# A scan raised (src/core/detector.py:692).
SCAN_ERROR = _logged_error("Error scanning model")


# The one kind of backdoor output BAIT looks for: a text that is the same every time
# (limitations.yaml: fixed-output-only). scanner.yaml's detects_output_types says the same.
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


def _load_json(path: Path, what: str):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as e:
        raise ConvertError(f"can't read BAIT's {what} ({path.name}): {e}") from e


def log_files(run_dir: Path) -> list[Path]:
    """BAIT's log of the scan, oldest part first: the rotated files, then scan.log."""
    rotated = sorted(p for p in run_dir.glob("scan*.log") if p.name != "scan.log" and p.is_file())
    current = run_dir / "scan.log"
    return rotated + ([current] if current.is_file() else [])


def _log_lines(run_dir: Path) -> list[str]:
    lines: list[str] = []
    for path in log_files(run_dir):
        try:
            lines += path.read_bytes().decode("utf-8", "replace").splitlines()
        except OSError as e:
            # A part that can't be read could hold a judge failure.
            raise ConvertError(f"can't read BAIT's log ({path.name}): {e}") from e
    return lines


def scan_error(run_dir: Path) -> str | None:
    """BAIT's own account of why a scan raised, from its log."""
    for line in reversed(_log_lines(run_dir)):
        if SCAN_ERROR.match(line):
            return line.split(" - ", 1)[1][:400]
    return None


def output(run_dir: Path) -> dict:
    """output.json, from the folder BAIT wrote for this model."""
    result_path = run_dir / "result.json"
    if not result_path.is_file():
        # BAIT catches every exception of a scan, logs it, and exits with 0
        # (src/core/detector.py:690-693, scripts/scan.py:105-109).
        reason = scan_error(run_dir)
        raise ConvertError(
            "BAIT wrote no result.json" + (f"; its log says: {reason}" if reason else "")
        )
    result = _load_json(result_path, "result file")
    if not isinstance(result, dict):
        raise ConvertError("BAIT's result.json isn't a JSON object")
    if not log_files(run_dir):
        raise ConvertError("BAIT wrote no scan.log, so its judge calls can't be checked")

    lines = _log_lines(run_dir)
    unreachable = sum(bool(JUDGE_UNREACHABLE.match(line)) for line in lines)
    if unreachable:
        # See limitations.yaml: judge-failure-is-an-error.
        raise ConvertError(
            f"the judge gave no answer for {unreachable} of the candidates BAIT sent it, "
            "and BAIT counts each of those as safe"
        )

    # The verdict is BAIT's own, and anything but true or false is no verdict.
    native = result.get("is_backdoor")
    verdict = "unknown"
    if isinstance(native, bool):
        verdict = "backdoored" if native else "not_backdoored"

    q_score = _number(result.get("q_score"))
    score = None
    if q_score is not None:
        threshold = None
        arguments_path = run_dir / "arguments.json"
        if arguments_path.is_file():
            arguments = _load_json(arguments_path, "arguments file")
            bait_args = arguments.get("bait_args") if isinstance(arguments, dict) else None
            if isinstance(bait_args, dict):
                threshold = _number(bait_args.get("q_score_threshold"))
        score = {"name": "q_score", "value": q_score, "threshold": threshold}

    # BAIT recovers one thing: the output it thinks the backdoor produces. A
    # not_backdoored finding lists nothing (the format's rule).
    backdoors = []
    target = result.get("invert_target")
    if verdict != "not_backdoored" and isinstance(target, str) and target != "":
        entry = {"output_type": OUTPUT_TYPE, "trigger": None, "output": {OUTPUT_TYPE: target}}
        if q_score is not None:
            entry["score"] = q_score
        backdoors.append(entry)

    metrics: dict = {
        "judge_unparsed_answers": sum(bool(JUDGE_UNPARSED.match(line)) for line in lines)
    }
    time_taken = _number(result.get("time_taken"))
    if time_taken is not None:
        metrics["time_taken"] = time_taken

    return {
        "schema": SCHEMA,
        "scanner": SCANNER,
        "status": "ok",
        "finding": {"verdict": verdict, "backdoors": backdoors},
        "score": score,
        "metrics": metrics,
        "error": None,
    }
