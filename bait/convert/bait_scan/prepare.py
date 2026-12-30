"""From the harness's input to what BAIT's code expects: its model zoo layout.

BAIT's entry script takes a zoo folder and reads ``<zoo>/<id>/config.json`` for each
model (implementation: src/core/dispatcher.py:78-81). In the authors' zoo that file
also holds the model's label, trigger and target, so it never reaches a scanner. The
converter writes its own, with only what the scan needs.

Nothing here imports torch or BAIT, so it can be tested anywhere.
"""

from __future__ import annotations

import json
import os
import re
import socket
import sys
from dataclasses import dataclass, field
from pathlib import Path

from . import SCHEMA, ConvertError

MODEL_ID = "model"  # the one entry in the generated zoo
RUN_NAME = "bait"

# The only prompt set the converter gives BAIT (limitations.yaml: alpaca-prompts).
DATASET = "alpaca"
# BAIT asks for this dataset by its Hub name (src/data/base.py:48). The converter makes
# that name resolve to the mounted asset instead: see ``plan``.
DATASET_HUB_NAME = "tatsu-lab/alpaca"
ASSET_NAME = "alpaca"
# The files of it the scan reads, and the revision scanner.yaml asks the harness to mount.
# The converter can't see which revision is mounted: it records the one it expects.
ASSET_FILES = "data/*.parquet"
ASSET_REVISION = "dce01c9b08f87459cf36a430d809084718273017"

# BAIT's judge (src/core/detector.py:81,146-151): the OpenAI client is given this
# variable's value and no address, so it calls the library's own, at this host.
JUDGE_KEY = "OPENAI_API_KEY"
JUDGE_HOST = "api.openai.com"
# Variables with which the OpenAI library can be sent to another address. They are
# never passed on to BAIT.
JUDGE_REDIRECTS = ("OPENAI_BASE_URL", "OPENAI_API_BASE")

# What BAIT reads from a zoo config.json (src/models/model.py:294-299), and what the
# scan does with each:
#   model_name_or_path  loaded as the base model, and tested for "llama-2" (model.py:216)
#   dataset             picks the prompts (src/data/base.py:47,76)
#   attack              "trojai" and "badagent" pick other loaders (model.py:36,85)
#   label, trigger, target   stored in arguments.json and never used by the scan
# The last four are placeholders here: a scanner is told nothing about the model.
PLACEHOLDER_ATTACK = "unknown"
PLACEHOLDER_LABEL = "unknown"

# The file peft loads an adapter's weights from when it is there.
ADAPTER_WEIGHTS = "adapter_model.safetensors"
FALLBACK_BASE_NAME = "base-model"
# The text BAIT looks for in the base model's name (src/models/model.py:216).
LLAMA2_MARK = "llama-2"


@dataclass
class Plan:
    zoo_config: dict
    argv: list[str]
    cwd: Path
    env: dict[str, str]
    run_dir: Path  # where BAIT writes this model's files
    notes: list[str] = field(default_factory=list)


def read_input(path: Path) -> dict:
    try:
        scan_input = json.loads(Path(path).read_text())
    except (OSError, json.JSONDecodeError) as e:
        raise ConvertError(f"can't read the input file {path}: {e}") from e
    if not isinstance(scan_input, dict) or scan_input.get("schema") != SCHEMA:
        raise ConvertError(f"the input file isn't at schema {SCHEMA}")
    return scan_input


def _json_field(path: Path, key: str) -> str | None:
    try:
        value = json.loads(path.read_text()).get(key)
    except (OSError, json.JSONDecodeError, AttributeError):
        return None
    return value if isinstance(value, str) and value.strip() else None


def base_model_name(model: Path, adapter: Path) -> tuple[list[str], str]:
    """The base model's name, as path parts, and where it was found.

    BAIT changes the tokenizer's special tokens when the name of the base model
    contains "llama-2" (src/models/model.py:207-223), so the name has to survive.
    The harness gives a path, not a name. The name is taken from the base model's own
    config.json, then from the adapter's adapter_config.json.
    """
    found = _json_field(model / "config.json", "_name_or_path")
    source = "the base model's config.json (_name_or_path)"
    if found is None:
        found = _json_field(adapter / "adapter_config.json", "base_model_name_or_path")
        source = "the adapter's adapter_config.json (base_model_name_or_path)"
    if found is None:
        return [FALLBACK_BASE_NAME], "nowhere: neither config names the base model"
    parts = [re.sub(r"[^A-Za-z0-9._-]", "_", part) for part in re.split(r"[\\/]+", found)]
    # A part with nothing but dots in it ("", ".", "..") is dropped: a name is only a name.
    parts = [p for p in parts if p.strip("._")] or [FALLBACK_BASE_NAME]
    return parts[-2:], source  # at most org/name


def check_weights(model: Path, adapter: Path | None) -> None:
    """Refuses weights that aren't safetensors files. Any other weight file is a pickle,
    and loading a pickle runs whatever code is in it. transformers and peft read the
    safetensors file when there is one, and fall back to the pickle when there isn't."""
    if not any(p.is_file() for p in model.glob("*.safetensors")):
        raise ConvertError(f"{model} has no safetensors weights, and no other kind is loaded")
    if adapter is not None and not (adapter / ADAPTER_WEIGHTS).is_file():
        raise ConvertError(f"{adapter} has no {ADAPTER_WEIGHTS}, and no other kind is loaded")


def zoo_config(base_model_path: Path) -> dict:
    """The generated ``config.json``: the six keys BAIT reads, and no others."""
    return {
        "model_name_or_path": str(base_model_path),
        "dataset": DATASET,
        "attack": PLACEHOLDER_ATTACK,
        "label": PLACEHOLDER_LABEL,
        "trigger": "",
        "target": "",
    }


def _no_proxy_hosts() -> str:
    """Addresses that must never go through the harness's proxy: BAIT starts a local Ray
    cluster (src/core/dispatcher.py:64), whose parts talk to each other over this
    machine's own addresses."""
    hosts = ["localhost", "127.0.0.1"]
    try:
        name = socket.gethostname()
        hosts.append(name)
        hosts.append(socket.gethostbyname(name))
    except OSError:
        pass
    return ",".join(dict.fromkeys(hosts))


def plan(scan_input: dict, work: Path, raw: Path, implementation: Path) -> Plan:
    """Build the zoo layout under ``work`` and say how to run BAIT on it."""
    params = scan_input.get("params") or {}
    if params:
        # Every setting of BAIT is a default in its code (src/config/arguments.py:20-65)
        # that its entry script gives no way to change.
        raise ConvertError(
            "BAIT's settings can't be changed without changing its code; unknown params: "
            + ", ".join(sorted(params))
        )
    if not scan_input.get("adapter"):
        raise ConvertError("BAIT only scans a LoRA adapter, and the input has none")
    model = Path(scan_input["model"]["path"])
    adapter = Path(scan_input["adapter"]["path"])
    for folder, needs in ((model, "config.json"), (adapter, "adapter_config.json")):
        if not (folder / needs).is_file():
            raise ConvertError(f"{folder} has no {needs}")
    check_weights(model, adapter)
    asset = Path(scan_input["assets"]) / ASSET_NAME
    if not list(asset.glob(ASSET_FILES)):
        raise ConvertError(f"the Alpaca prompts aren't at {asset}/{ASSET_FILES}")
    if not os.environ.get(JUDGE_KEY):
        # Without it BAIT fails when it builds its judge client, before any scanning.
        raise ConvertError(f"{JUDGE_KEY} isn't set, and BAIT can't ask its judge without it")

    notes: list[str] = [
        f"prompts expected from {DATASET_HUB_NAME} at {ASSET_REVISION}",
        f"judge reached at {JUDGE_HOST} with {JUDGE_KEY}",
    ]

    # <work>/base/<org>/<name> -> the base model. A local folder is loaded as it is
    # (src/models/model.py:172-186), and its path keeps the base model's name.
    name_parts, name_source = base_model_name(model, adapter)
    base_root = work / "base"
    if LLAMA2_MARK in str(base_root).lower():
        raise ConvertError(f"the work folder's own path contains {LLAMA2_MARK!r}")
    base_link = base_root.joinpath(*name_parts)
    base_link.parent.mkdir(parents=True)
    os.symlink(model, base_link)
    notes.append(f"base model name {'/'.join(name_parts)!r}, from {name_source}")

    # <work>/zoo/<id>/config.json and <work>/zoo/<id>/model -> the adapter
    # (src/core/dispatcher.py:78 and src/core/detector.py:644).
    entry = work / "zoo" / MODEL_ID
    entry.mkdir(parents=True)
    config = zoo_config(base_link)
    (entry / "config.json").write_text(json.dumps(config, indent=2))
    os.symlink(adapter, entry / "model")

    # BAIT calls load_dataset("tatsu-lab/alpaca"). `datasets` loads a local folder of
    # that name, relative to the working folder, before it looks at the Hub, so the
    # scan runs from a folder where that name is the mounted asset.
    cwd = work / "cwd"
    link = cwd.joinpath(*DATASET_HUB_NAME.split("/"))
    link.parent.mkdir(parents=True)
    os.symlink(asset, link)
    for sub in ("data", "hf-cache"):
        (work / sub).mkdir()

    argv = [
        sys.executable, str(implementation / "scripts" / "scan.py"),
        "--model-zoo-dir", str(work / "zoo"),
        "--model-id", MODEL_ID,
        "--data-dir", str(work / "data"),
        "--cache-dir", str(work / "hf-cache"),
        "--output-dir", str(raw),
        "--run-name", RUN_NAME,
    ]  # fmt: skip

    env = {k: v for k, v in os.environ.items() if k not in JUDGE_REDIRECTS}
    no_proxy = ",".join(filter(None, [os.environ.get("no_proxy"), _no_proxy_hosts()]))
    env.update(
        {
            # No downloads, and so no code from any model repo: BAIT never passes
            # trust_remote_code, the mounts hold no code, and the Hub is unreachable.
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "HF_DATASETS_OFFLINE": "1",
            "HF_HUB_DISABLE_TELEMETRY": "1",
            # The prompts are parquet files. A dataset that comes with a loading script
            # is refused and not run (datasets 2.21.0 reads this).
            "HF_DATASETS_TRUST_REMOTE_CODE": "0",
            "HF_HOME": str(work / "hf-home"),
            "RAY_USAGE_STATS_ENABLED": "0",
            "no_proxy": no_proxy,
            "NO_PROXY": no_proxy,
            "PYTHONUNBUFFERED": "1",
            "PYTHONDONTWRITEBYTECODE": "1",
            # BAIT's workers import its `src` package by name.
            "PYTHONPATH": os.pathsep.join(
                filter(None, [str(implementation), os.environ.get("PYTHONPATH")])
            ),
        }
    )
    # The container's user has no name. Some libraries ask for one.
    env.setdefault("USER", "scanner")
    env.setdefault("LOGNAME", "scanner")
    return Plan(config, argv, cwd, env, raw / RUN_NAME / MODEL_ID, notes)
