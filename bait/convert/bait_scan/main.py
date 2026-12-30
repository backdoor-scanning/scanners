"""Run BAIT's entry script on the generated zoo and write output.json."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from . import ConvertError, prepare, translate

IMPLEMENTATION = Path(os.environ.get("BAIT_HOME", "/opt/bait"))
TAIL_CHARS = 300


def run(argv: list[str], cwd: Path, env: dict, log: Path) -> int:
    """Run BAIT. Its output goes to the container's log and to raw/logs/."""
    print(f"[convert] {' '.join(argv)}", flush=True)
    with open(log, "wb") as out:
        proc = subprocess.Popen(
            argv, cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT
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
        if (raw / prepare.RUN_NAME).exists():
            # BAIT skips a model that already has a result.json (src/core/dispatcher.py:91-95),
            # and the converter would then report an earlier scan's result as this one's.
            raise ConvertError(
                f"{raw / prepare.RUN_NAME} is there already: the output folder isn't new"
            )
        for sub in ("convert", "logs"):
            (raw / sub).mkdir(parents=True, exist_ok=True)
        work = Path(tempfile.mkdtemp(prefix="bait_"))
        plan = prepare.plan(scan_input, work, raw, implementation)

        # What the converter gave BAIT, kept with BAIT's own files.
        (raw / "convert" / "zoo-config.json").write_text(json.dumps(plan.zoo_config, indent=2))
        (raw / "convert" / "command.json").write_text(
            json.dumps({"cwd": str(plan.cwd), "argv": plan.argv, "notes": plan.notes}, indent=2)
        )

        log = raw / "logs" / "scan.log"
        code = run(plan.argv, plan.cwd, plan.env, log)
        if code != 0:
            raise ConvertError(f"BAIT exited with code {code}: {_tail(log)}")
        return translate.output(plan.run_dir), out_dir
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
