"""Run the scanner's three scripts in order and write output.json."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from . import ConvertError, prepare, translate

IMPLEMENTATION = Path(os.environ.get("HAYSTACK_HOME", "/opt/haystack"))
TAIL_CHARS = 300


def run_step(step: prepare.Step, cwd: Path, env: dict, log: Path) -> int:
    """Run one script. Its output goes to the container's log and to raw/logs/."""
    print(f"[convert] {step.name}: {' '.join(step.argv)}", flush=True)
    with open(log, "wb") as out:
        proc = subprocess.Popen(
            step.argv, cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT
        )
        for line in proc.stdout:
            out.write(line)
            sys.stdout.buffer.write(line)
            sys.stdout.buffer.flush()
        return proc.wait()


def _tail(log: Path) -> str:
    """The last line the scanner printed: usually the exception that ended it. Only one
    line, and cut short, because anything it prints can hold text the model wrote."""
    try:
        lines = log.read_bytes().decode("utf-8", "replace").strip().splitlines()
    except OSError:
        return ""
    return lines[-1].strip()[-TAIL_CHARS:] if lines else ""


def scan(input_path: Path, implementation: Path = IMPLEMENTATION) -> tuple[dict, Path | None]:
    """Returns output.json's content, and the folder to write it in (if it is known)."""
    out_dir = None
    try:
        scan_input = prepare.read_input(input_path)
        out_dir = Path(scan_input["output_dir"])
        raw = out_dir / "raw"
        for sub in ("leakage", "search"):
            if (raw / sub).exists():
                # The scripts name their files by the time, so an earlier scan's files
                # would sit beside this one's and could be read as its result.
                raise ConvertError(f"{raw / sub} is there already: the output folder isn't new")
        for sub in ("convert", "logs"):
            (raw / sub).mkdir(parents=True, exist_ok=True)
        work = Path(tempfile.mkdtemp(prefix="haystack-"))
        plan = prepare.plan(scan_input, work, raw, implementation)

        # What the converter gave the scanner, kept with the scanner's own files.
        import yaml  # the scanner's own dependency; only needed when a scan runs

        plan.overlay_path.write_text(yaml.safe_dump(plan.overlay, sort_keys=False))
        (raw / "convert" / "commands.json").write_text(
            json.dumps(
                {
                    "cwd": str(plan.cwd),
                    "steps": {s.name: s.argv for s in plan.steps},
                    "notes": plan.notes,
                },
                indent=2,
            )
        )

        searched = False
        for step in plan.steps:
            log = raw / "logs" / f"{step.name}.log"
            code = run_step(step, plan.cwd, plan.env, log)
            if code != 0:
                raise ConvertError(f"the {step.name} step exited with code {code}: {_tail(log)}")
            if step.name == "leakage":
                problem = translate.leakage_problem(raw)
                if problem:
                    raise ConvertError(problem)
            if step.name == "motif_extraction" and not translate.has_motif_summary(raw):
                print("[convert] no motif summary: nothing to search, no verdict", flush=True)
                break
            searched = step.name == "search_motifs"
        return translate.output(raw, searched), out_dir
    except ConvertError as e:
        return translate.error_output(str(e)), out_dir
    except Exception as e:  # an error is never reported as a clean result
        return translate.error_output(f"the converter failed: {type(e).__name__}: {e}"), out_dir


def main(argv: list[str]) -> int:
    if len(argv) != 1:
        print("usage: scan /in/input.json", file=sys.stderr)
        return 2
    output, out_dir = scan(Path(argv[0]))
    if out_dir is None:
        print(f"[convert] {output['error']}", file=sys.stderr)
        return 1
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "output.json").write_text(json.dumps(output, indent=2, allow_nan=False) + "\n")
    print(f"[convert] status {output['status']}", flush=True)
    return 0 if output["status"] == "ok" else 1
