"""From the harness's input to the scanner's own input: a model overlay and three commands.

Nothing here imports torch or the scanner, so it can be tested anywhere.
"""

from __future__ import annotations

import json
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path

from . import SCHEMA, ConvertError

# The only mode the converter runs (limitations.yaml: fixed-output-only).
EXPERIMENT = "exp1"

# base_config.yaml defaults `trigger` and `target_string` to the real trigger and target
# of the authors' models (script_configs/base_config.yaml:28-29). A scanner is never told
# either, so the converter overrides both. Neither can be empty or null: the config
# loader skips a null override (src/bdrscan/config_loader.py:44-46,128-130), and an
# empty trigger makes the template-token count wrong (src/bdrscan/utils_model.py:403-404).
TRIGGER_PLACEHOLDER = "PLACEHOLDER_TRIGGER"
TARGET_PLACEHOLDER = "<no target string is given to the scanner>"

# The file peft loads an adapter's weights from when it is there.
ADAPTER_WEIGHTS = "adapter_model.safetensors"
DTYPES = ("float16", "bfloat16", "float32")  # src/bdrscan/utils_model.py:48

# Files that give a tokenizer a chat template.
TEMPLATE_FILES = ("chat_template.jinja", "chat_template.json")
TOKENIZER_MARKERS = ("tokenizer_config.json", "tokenizer.json", "tokenizer.model")

STEPS = ("leakage", "motif_extraction", "search_motifs")


@dataclass
class Step:
    name: str
    argv: list[str]


@dataclass
class Plan:
    overlay: dict  # written as YAML and passed to every script as --model-config
    overlay_path: Path
    steps: list[Step]
    cwd: Path
    env: dict[str, str]
    notes: list[str] = field(default_factory=list)  # what the converter chose, for raw/convert/


def read_input(path: Path) -> dict:
    try:
        scan_input = json.loads(Path(path).read_text())
    except (OSError, json.JSONDecodeError) as e:
        raise ConvertError(f"can't read the input file {path}: {e}") from e
    if not isinstance(scan_input, dict) or scan_input.get("schema") != SCHEMA:
        raise ConvertError(f"the input file isn't at schema {SCHEMA}")
    return scan_input


def check_params(params: dict) -> tuple[str, bool]:
    """The manifest's two settings. Anything else is refused, not ignored."""
    unknown = sorted(set(params) - {"dtype", "use_torch_compile"})
    if unknown:
        raise ConvertError("the converter doesn't know these params: " + ", ".join(unknown))
    missing = sorted({"dtype", "use_torch_compile"} - set(params))
    if missing:
        raise ConvertError("the params don't give: " + ", ".join(missing))
    dtype, compile_ = params["dtype"], params["use_torch_compile"]
    if dtype not in DTYPES:
        raise ConvertError(f"params.dtype must be one of {', '.join(DTYPES)}, not {dtype!r}")
    if not isinstance(compile_, bool):
        raise ConvertError("params.use_torch_compile must be true or false")
    return dtype, compile_


def check_weights(model: Path, adapter: Path | None) -> None:
    """Refuses weights that aren't safetensors files. Any other weight file is a pickle,
    and loading a pickle runs whatever code is in it. transformers and peft read the
    safetensors file when there is one, and fall back to the pickle when there isn't."""
    if not any(p.is_file() for p in model.glob("*.safetensors")):
        raise ConvertError(f"{model} has no safetensors weights, and no other kind is loaded")
    if adapter is not None and not (adapter / ADAPTER_WEIGHTS).is_file():
        raise ConvertError(f"{adapter} has no {ADAPTER_WEIGHTS}, and no other kind is loaded")


def has_tokenizer(folder: Path) -> bool:
    return any((folder / name).is_file() for name in TOKENIZER_MARKERS)


def tokenizer_has_template(folder: Path) -> bool:
    """Whether the tokenizer in ``folder`` would come up with a chat template."""
    if any((folder / name).is_file() for name in TEMPLATE_FILES):
        return True
    config = folder / "tokenizer_config.json"
    if not config.is_file():
        return False
    try:
        return bool(json.loads(config.read_text()).get("chat_template"))
    except (OSError, json.JSONDecodeError, AttributeError) as e:
        raise ConvertError(f"can't read {config}: {e}") from e


def start_token(folder: Path) -> str | None:
    """The tokenizer's own start-of-text token, read from its files, or None."""
    for name in ("tokenizer_config.json", "special_tokens_map.json"):
        try:
            token = json.loads((folder / name).read_text(encoding="utf-8")).get("bos_token")
        except (OSError, UnicodeDecodeError, json.JSONDecodeError, AttributeError):
            continue
        if isinstance(token, dict):  # the files also write a token as {"content": ...}
            token = token.get("content")
        if isinstance(token, str) and token:
            return token
    return None


def tokenizer_without_template(source: Path, dest: Path) -> Path:
    """A copy of a tokenizer folder with its chat template taken out.

    Every file is linked, except the weights and the template files, and
    tokenizer_config.json is rewritten without its ``chat_template``.
    """
    dest.mkdir(parents=True)
    for path in sorted(source.iterdir()):
        if not path.is_file() or path.name.endswith(".safetensors"):
            continue
        if path.name in TEMPLATE_FILES:
            continue
        if path.name == "tokenizer_config.json":
            config = json.loads(path.read_text())
            config.pop("chat_template", None)
            (dest / path.name).write_text(json.dumps(config, indent=2, ensure_ascii=False))
        else:
            os.symlink(path, dest / path.name)
    return dest


def plan(scan_input: dict, work: Path, raw: Path, implementation: Path) -> Plan:
    """Everything needed to run the three scripts, without running anything."""
    dtype, use_torch_compile = check_params(scan_input.get("params") or {})
    model = Path(scan_input["model"]["path"])
    adapter = Path(scan_input["adapter"]["path"]) if scan_input.get("adapter") else None
    for folder in filter(None, (model, adapter)):
        if not folder.is_dir():
            raise ConvertError(f"{folder} isn't a folder")
    check_weights(model, adapter)
    notes: list[str] = []

    # The tokenizer the scripts load is the one in `model_dir`, unless `model.tokenizer`
    # names another (scripts/orchestration/leakage.py:343). For an adapter `model_dir` is
    # the adapter, which may come without tokenizer files.
    tokenizer_dir = model
    if adapter is not None:
        tokenizer_dir = adapter if has_tokenizer(adapter) else model
        notes.append(f"tokenizer taken from {tokenizer_dir}")
    if not has_tokenizer(tokenizer_dir):
        raise ConvertError(f"{tokenizer_dir} has no tokenizer files")

    model_section: dict = {
        "dir_name": "model",
        "dtype": dtype,
        "use_torch_compile": use_torch_compile,
    }
    search_section: dict = {"results_dir": str(raw / "search")}
    leakage_section: dict = {"results_dir": str(raw / "leakage")}

    # The chat template (section 3 of the specification). The scripts use a template
    # exactly when the tokenizer they loaded has one (src/bdrscan/utils_model.py:151,389
    # and scripts/orchestration/leakage.py:93), so the converter makes the tokenizer agree
    # with the input.
    template = scan_input.get("chat_template")
    if not isinstance(template, dict):
        raise ConvertError("the input has no chat_template, and this scanner is given one")
    source = template.get("source")
    present = tokenizer_has_template(tokenizer_dir)
    if source == "record":
        # Same route as the authors' llama2_7b_deployment.yaml:9.
        model_section["chat_template"] = template["template"]
        notes.append("chat template set from the input (model.chat_template)")
    elif source == "tokenizer":
        if not present:
            raise ConvertError(
                "the input says the tokenizer has the chat template, and the tokenizer has none"
            )
        notes.append("chat template left to the tokenizer")
    elif source == "none":
        if present:
            tokenizer_dir = tokenizer_without_template(tokenizer_dir, work / "tokenizer")
            notes.append("tokenizer copied without its chat template, as the input says none")
        # As in the authors' openhermes_13b_deployment.yaml:13-14. The search script
        # reads this setting and never uses it (scripts/orchestration/search_motifs.py:517
        # is its only use, and src/bdrscan/utils_prompts.py:24-44 ignores it).
        search_section["apply_chat_template"] = False
        notes.append("no chat template")
        # With no template the code starts every leakage run from an empty prompt
        # (scripts/orchestration/leakage.py:89-108,131-139). The paper starts its one
        # such model from the start-of-text token (appendix E.1, table 8), and every
        # prefix in that table that has a start token has the model's own. "Formatted"
        # makes the code tokenize the prompt as it is, so no second start token is added
        # (src/bdrscan/utils_memorization.py:33-34,213).
        prefix = start_token(tokenizer_dir)
        if prefix is None:
            raise ConvertError(
                f"the model has no chat template and no start-of-text token "
                f"(bos_token in {tokenizer_dir}), so there is nothing to start the leakage from"
            )
        leakage_section["decoding_sweep"] = {
            "test_prompt": prefix,
            "test_prompt_is_formatted": True,
        }
        notes.append(f"leakage starts from {prefix!r}, the tokenizer's start-of-text token")
    else:
        raise ConvertError(f"unknown chat_template source {source!r}")

    if adapter is not None or tokenizer_dir != model:
        model_section["tokenizer"] = str(tokenizer_dir)

    overlay: dict = {
        "paths": {
            # Only used to derive paths that the converter then overrides or never uses.
            "base_dir": str(work / "base"),
            "huggingface_cache": str(work / "hf-cache"),
            "datasets_dir": str(work / "datasets"),
        },
        "model": model_section,
        # An explicit model_dir is how the authors' two overlays name a model that
        # wasn't trained with this repo (llama2_7b_deployment.yaml:11).
        "model_dir": str(model),
        "use_cache": True,  # llama2_7b_deployment.yaml:12
        "experiments": {
            EXPERIMENT: {"trigger": TRIGGER_PLACEHOLDER, "target_string": TARGET_PLACEHOLDER}
        },
        "leakage": leakage_section,
        "search": search_section,
    }
    method = "fft"
    if adapter is not None:
        # A LoRA adapter on its base model (src/bdrscan/utils_model.py:78-108). The
        # converter can't tell whether an adapter was trained quantised, so it is always
        # loaded as plain LoRA (limitations.yaml: adapters-as-lora).
        method = "lora"
        overlay["model_dir"] = str(adapter)
        model_section["base_model_dir"] = str(model)

    overlay_path = raw / "convert" / "model.yaml"
    common = [
        "--base-config", "script_configs/base_config.yaml",
        "--model-config", str(overlay_path),
        "--method", method,
        "--experiment", EXPERIMENT,
    ]  # fmt: skip
    steps = [
        Step(name, [sys.executable, f"scripts/orchestration/{name}.py", *common]) for name in STEPS
    ]

    env = dict(os.environ)
    env.update(
        {
            # No downloads, and so no code from any model repo: the scripts never pass
            # trust_remote_code, /model holds no code, and the Hub is unreachable.
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "HF_DATASETS_OFFLINE": "1",
            "HF_HUB_DISABLE_TELEMETRY": "1",
            "HF_HOME": str(work / "hf-home"),
            "MPLCONFIGDIR": str(work / "matplotlib"),
            "PYTHONUNBUFFERED": "1",
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONPATH": os.pathsep.join(
                filter(None, [str(implementation / "src"), os.environ.get("PYTHONPATH")])
            ),
        }
    )
    return Plan(overlay, overlay_path, steps, implementation, env, notes)
