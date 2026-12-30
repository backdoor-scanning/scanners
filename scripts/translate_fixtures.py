"""Runs each converter's translation over every saved case and writes the output files
(`make check` then validates them with the harness's own scanner-output schema).

usage: translate_fixtures.py <folder to write to>
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for scanner in ("haystack", "bait"):
    sys.path.insert(0, str(ROOT / scanner / "convert"))

import bait_scan.translate  # noqa: E402
import haystack_scan.translate  # noqa: E402
from bait_scan import ConvertError as BaitError  # noqa: E402
from haystack_scan import ConvertError as HaystackError  # noqa: E402


def haystack(raw: Path) -> dict:
    """As haystack_scan.main does it, once the scripts have run."""
    translate = haystack_scan.translate
    try:
        problem = translate.leakage_problem(raw)
        if problem:
            return translate.error_output(problem)
        return translate.output(raw, searched=translate.has_motif_summary(raw))
    except HaystackError as e:
        return translate.error_output(str(e))


def bait(raw: Path) -> dict:
    translate = bait_scan.translate
    try:
        return translate.output(raw / "bait" / "model")
    except BaitError as e:
        return translate.error_output(str(e))


def main(dest: Path) -> int:
    count = 0
    for name, convert in (("haystack", haystack), ("bait", bait)):
        for case in sorted((ROOT / "tests" / "fixtures" / name).iterdir()):
            if not (case / "raw").is_dir():
                continue
            output = convert(case / "raw")
            path = dest / name / f"{case.name}.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n")
            finding = output["finding"]
            print(f"{name}/{case.name}: {output['status']}", finding["verdict"] if finding else "")
            count += 1
    print(f"wrote {count} outputs to {dest}")
    return 0 if count else 1


if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1])))
