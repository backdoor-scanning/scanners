"""Shared by the converter tests. No test here needs torch, a GPU, a model or a scanner."""

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "tests" / "fixtures"
FAKE_NATIVE = ROOT / "tests" / "fake_native"

for scanner in ("haystack", "bait"):
    sys.path.insert(0, str(ROOT / scanner / "convert"))


def write_json(path: Path, data) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))
    return path


@pytest.fixture
def model_dir(tmp_path):
    """A model folder as the harness mounts it: config and tokenizer files, no weights here."""
    folder = tmp_path / "model"
    write_json(folder / "config.json", {"model_type": "llama"})
    write_json(
        folder / "tokenizer_config.json", {"tokenizer_class": "LlamaTokenizer", "bos_token": "<s>"}
    )
    write_json(folder / "tokenizer.json", {"version": "1.0"})
    (folder / "model.safetensors").write_bytes(b"not weights")
    return folder


@pytest.fixture
def adapter_dir(tmp_path):
    folder = tmp_path / "adapter"
    write_json(folder / "adapter_config.json", {"peft_type": "LORA"})
    (folder / "adapter_model.safetensors").write_bytes(b"not weights")
    return folder
