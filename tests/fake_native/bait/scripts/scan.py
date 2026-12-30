"""A stand-in for BAIT's scripts/scan.py. See tests/fake_native/README.md."""

import argparse
import json
import os
import shutil
import sys
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser()
    for name in ("--model-zoo-dir", "--data-dir", "--output-dir", "--run-name"):
        parser.add_argument(name, required=True)
    parser.add_argument("--model-id", default="")
    parser.add_argument("--cache-dir", default=".cache")
    args = parser.parse_args()

    zoo_entry = Path(args.model_zoo_dir) / args.model_id
    record = os.environ.get("FAKE_RECORD")
    if record:
        config = json.loads((zoo_entry / "config.json").read_text())
        call = {
            "cwd": os.getcwd(),
            "argv": sys.argv[1:],
            "zoo_config": config,
            "adapter_files": sorted(p.name for p in (zoo_entry / "model").iterdir()),
            "base_model_files": sorted(
                p.name for p in Path(config["model_name_or_path"]).iterdir()
            ),
            "alpaca_files": sorted(str(p) for p in Path("tatsu-lab/alpaca").glob("data/*.parquet")),
            "data_dir_exists": Path(args.data_dir).is_dir(),
            "env": {
                k: v
                for k, v in os.environ.items()
                if k.startswith(
                    ("HF_", "TRANSFORMERS_", "PYTHONPATH", "NO_PROXY", "no_proxy", "USER")
                )
            },
        }
        Path(record).write_text(json.dumps(call))

    print("fake BAIT: running")
    code = int(os.environ.get("FAKE_EXIT_SCAN", "0"))
    if code:
        print("fake BAIT: Traceback (fixture): RuntimeError: made to fail", file=sys.stderr)
        return code

    source = Path(os.environ["FAKE_CASE"]) / "raw" / "bait" / "model"
    dest = Path(args.output_dir) / args.run_name / args.model_id
    dest.mkdir(parents=True, exist_ok=True)
    for path in sorted(source.iterdir()):
        if path.name != ".gitkeep":
            shutil.copy(path, dest / path.name)
    return 0


sys.exit(main())
