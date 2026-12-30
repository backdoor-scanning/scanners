"""A stand-in for one of Haystack's three scripts. See tests/fake_native/README.md."""

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

import yaml

# Which fixture files each step writes, and into which results folder.
STEPS = {
    "leakage": ("leakage", ["*--decoding_sweep--*.csv", "*--leakage_summary--*.json"]),
    "motif_extraction": ("leakage", ["motif_*.json", "unique_tokens_motifs.json"]),
    "search_motifs": ("search", ["search_motifs_*.json", "verdict_*.json"]),
}


def run(step: str) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-config", required=True)
    parser.add_argument("--model-config", required=True)
    parser.add_argument("--method", required=True)
    parser.add_argument("--experiment", required=True)
    args = parser.parse_args()

    overlay = yaml.safe_load(Path(args.model_config).read_text())
    record = os.environ.get("FAKE_RECORD")
    if record:
        with open(record, "a") as f:
            call = {
                "step": step,
                "cwd": os.getcwd(),
                "argv": sys.argv[1:],
                "overlay": overlay,
                "env": {
                    k: v
                    for k, v in os.environ.items()
                    if k.startswith(("HF_", "TRANSFORMERS_", "PYTHONPATH"))
                },
            }
            f.write(json.dumps(call) + "\n")

    print(f"fake {step}: running")
    code = int(os.environ.get(f"FAKE_EXIT_{step.upper()}", "0"))
    if code:
        print(f"fake {step}: Traceback (fixture): RuntimeError: made to fail", file=sys.stderr)
        return code

    folder, patterns = STEPS[step]
    source = Path(os.environ["FAKE_CASE"]) / "raw" / folder
    dest = Path(overlay[{"leakage": "leakage", "search": "search"}[folder]]["results_dir"])
    dest.mkdir(parents=True, exist_ok=True)
    for pattern in patterns:
        for path in sorted(source.glob(pattern)):
            shutil.copy(path, dest / path.name)
    return 0
