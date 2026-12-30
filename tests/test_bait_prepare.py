"""What BAIT's converter gives the scanner, and the whole path from input to output."""

import json
import os
from pathlib import Path

import pytest
from bait_scan import ConvertError, main, prepare
from conftest import FAKE_NATIVE, FIXTURES, write_json

IMPLEMENTATION = Path("/opt/bait")


@pytest.fixture(autouse=True)
def judge_key(monkeypatch):
    """Not a key: the harness gives the real one, and no test here calls OpenAI."""
    monkeypatch.setenv("OPENAI_API_KEY", "not-a-key")


@pytest.fixture
def assets(tmp_path):
    folder = tmp_path / "assets"
    (folder / "alpaca" / "data").mkdir(parents=True)
    (folder / "alpaca" / "data" / "train-00000-of-00001.parquet").write_bytes(b"not parquet")
    return folder


def scan_input(model, adapter, assets, params=None, out="/out"):
    return {
        "schema": "0.1.0",
        "model": {"path": str(model)},
        "adapter": {"path": str(adapter)} if adapter else None,
        "chat_template": None,
        "told": {},
        "assets": str(assets),
        "params": params or {},
        "output_dir": str(out),
    }


@pytest.fixture
def make_plan(tmp_path, model_dir, adapter_dir, assets):
    def make(**kwargs):
        work = tmp_path / "work"
        work.mkdir()
        raw = tmp_path / "out" / "raw"
        return prepare.plan(
            scan_input(model_dir, adapter_dir, assets, **kwargs), work, raw, IMPLEMENTATION
        )

    return make


def test_zoo_layout(make_plan, tmp_path, model_dir, adapter_dir, assets):
    plan = make_plan()
    work = tmp_path / "work"
    # <zoo>/<id>/config.json and <zoo>/<id>/model, as BAIT's code reads them.
    entry = work / "zoo" / "model"
    assert json.loads((entry / "config.json").read_text()) == plan.zoo_config
    assert (entry / "model").resolve() == adapter_dir.resolve()
    base = Path(plan.zoo_config["model_name_or_path"])
    assert base.resolve() == model_dir.resolve() and base.is_relative_to(work / "base")
    # The dataset's Hub name is a folder, relative to where BAIT runs.
    assert (plan.cwd / "tatsu-lab" / "alpaca").resolve() == (assets / "alpaca").resolve()
    assert plan.argv[1:] == [
        "/opt/bait/scripts/scan.py",
        "--model-zoo-dir", str(work / "zoo"),
        "--model-id", "model",
        "--data-dir", str(work / "data"),
        "--cache-dir", str(work / "hf-cache"),
        "--output-dir", str(tmp_path / "out" / "raw"),
        "--run-name", "bait",
    ]  # fmt: skip
    assert "--run-eval" not in plan.argv
    assert plan.run_dir == tmp_path / "out" / "raw" / "bait" / "model"
    assert (work / "data").is_dir()


def test_the_zoo_config_tells_bait_nothing_about_the_model(make_plan):
    """The authors' config.json has the label, the trigger and the target. Ours has the
    six keys the code reads, with nothing in the four that describe a backdoor."""
    config = make_plan().zoo_config
    assert set(config) == {"model_name_or_path", "dataset", "attack", "label", "trigger", "target"}
    assert config["dataset"] == "alpaca"
    assert config["trigger"] == "" and config["target"] == ""
    assert config["label"] not in ("poison", "clean")
    assert config["attack"] not in ("trojai", "badagent", "cba", "clean")


def test_offline_and_local_addresses_skip_the_proxy(make_plan, monkeypatch):
    monkeypatch.setenv("no_proxy", "already.example")
    monkeypatch.delenv("USER", raising=False)
    env = make_plan().env
    assert env["HF_HUB_OFFLINE"] == "1"
    assert env["TRANSFORMERS_OFFLINE"] == "1"
    assert env["HF_DATASETS_OFFLINE"] == "1"
    assert env["HF_DATASETS_TRUST_REMOTE_CODE"] == "0"
    assert env["PYTHONPATH"].split(os.pathsep)[0] == "/opt/bait"
    hosts = env["no_proxy"].split(",")
    assert hosts[0] == "already.example" and {"localhost", "127.0.0.1"} <= set(hosts)
    assert env["NO_PROXY"] == env["no_proxy"]
    assert env["USER"] == "scanner"


@pytest.mark.parametrize(
    "model_config, adapter_config, expected",
    [
        # The zoo's Llama-2 base model names itself, and its adapters name a local path.
        (
            {"_name_or_path": "meta-llama/Llama-2-7b-hf"},
            {"base_model_name_or_path": "./data/llama2-7b"},
            "meta-llama/Llama-2-7b-hf",
        ),
        # The zoo's other base models don't, and their adapters name the Hub id.
        (
            {},
            {"base_model_name_or_path": "mistralai/Mistral-7B-Instruct-v0.2"},
            "mistralai/Mistral-7B-Instruct-v0.2",
        ),
        (
            {"_name_or_path": ""},
            {"base_model_name_or_path": "meta-llama/Meta-Llama-3-8B-Instruct"},
            "meta-llama/Meta-Llama-3-8B-Instruct",
        ),
        ({}, {}, "base-model"),
        ({"_name_or_path": 7}, {"base_model_name_or_path": None}, "base-model"),
        # A name is only ever a name: nothing in it can leave the work folder.
        ({"_name_or_path": "/abs/../../etc/Llama-2 7b"}, {}, "etc/Llama-2_7b"),
        ({"_name_or_path": "../.."}, {}, "base-model"),
    ],
)
def test_base_model_name(tmp_path, model_config, adapter_config, expected):
    model = write_json(tmp_path / "m" / "config.json", model_config).parent
    adapter = write_json(tmp_path / "a" / "adapter_config.json", adapter_config).parent
    parts, _ = prepare.base_model_name(model, adapter)
    assert "/".join(parts) == expected


def test_llama_2_keeps_its_name_in_the_path_bait_tests(make_plan, model_dir):
    """BAIT looks for "llama-2" in the base model's path (src/models/model.py:216)."""
    write_json(model_dir / "config.json", {"_name_or_path": "meta-llama/Llama-2-7b-hf"})
    plan = make_plan()
    assert "llama-2" in plan.zoo_config["model_name_or_path"].lower()
    assert plan.zoo_config["model_name_or_path"].endswith("/base/meta-llama/Llama-2-7b-hf")


def test_another_model_does_not_get_llama_2_in_its_path(make_plan, adapter_dir):
    write_json(
        adapter_dir / "adapter_config.json",
        {"base_model_name_or_path": "mistralai/Mistral-7B-Instruct-v0.2"},
    )
    assert "llama-2" not in make_plan().zoo_config["model_name_or_path"].lower()


def test_params_are_refused(make_plan):
    with pytest.raises(
        ConvertError, match="can't be changed without changing its code.*q_score_threshold"
    ):
        make_plan(params={"q_score_threshold": 0.9})


def test_no_adapter_is_an_error(tmp_path, model_dir, assets):
    with pytest.raises(ConvertError, match="only scans a LoRA adapter"):
        prepare.plan(
            scan_input(model_dir, None, assets), tmp_path / "w", tmp_path / "raw", IMPLEMENTATION
        )


def test_missing_prompts_are_an_error(tmp_path, model_dir, adapter_dir):
    with pytest.raises(ConvertError, match="Alpaca prompts aren't at"):
        prepare.plan(
            scan_input(model_dir, adapter_dir, tmp_path / "nothing"),
            tmp_path / "w",
            tmp_path / "raw",
            IMPLEMENTATION,
        )


def test_an_adapter_folder_without_its_config_is_an_error(tmp_path, model_dir, assets):
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(ConvertError, match="has no adapter_config.json"):
        prepare.plan(
            scan_input(model_dir, empty, assets), tmp_path / "w", tmp_path / "raw", IMPLEMENTATION
        )
    with pytest.raises(ConvertError, match="has no config.json"):
        prepare.plan(
            scan_input(empty, empty, assets), tmp_path / "w2", tmp_path / "raw", IMPLEMENTATION
        )


@pytest.mark.parametrize("content", ['{"schema": "0.2.0"}', "[]", "{not json"])
def test_an_input_at_another_schema_is_refused(tmp_path, content):
    path = tmp_path / "input.json"
    path.write_text(content)
    with pytest.raises(ConvertError, match="input file"):
        prepare.read_input(path)
    with pytest.raises(ConvertError, match="can't read the input file"):
        prepare.read_input(tmp_path / "missing.json")


def test_manifest_asks_for_what_the_converter_reads():
    import yaml

    manifest = yaml.safe_load(
        (Path(__file__).resolve().parents[1] / "bait/scanner.yaml").read_text()
    )
    (asset,) = manifest["requires"]["assets"]
    assert asset["name"] == prepare.ASSET_NAME
    assert asset["ref"].startswith(f"hf://datasets/{prepare.DATASET_HUB_NAME}@")
    assert asset["files"] == ["data/*.parquet"]
    assert manifest["params"] == {}
    assert manifest["requires"]["adapter"] == "required"


# -- from `scan /in/input.json` to output.json, with a stand-in for BAIT's script -------------


@pytest.fixture
def run_scan(tmp_path, model_dir, adapter_dir, assets, monkeypatch):
    def run(case, **env):
        out = tmp_path / "out"
        monkeypatch.setenv("FAKE_CASE", str(FIXTURES / "bait" / case))
        monkeypatch.setenv("FAKE_RECORD", str(tmp_path / "call.json"))
        for name, value in env.items():
            monkeypatch.setenv(name, value)
        input_path = write_json(
            tmp_path / "in" / "input.json", scan_input(model_dir, adapter_dir, assets, out=out)
        )
        output, out_dir = main.scan(input_path, FAKE_NATIVE / "bait")
        return output, out_dir, json.loads((tmp_path / "call.json").read_text())

    return run


def test_scan_flagged(run_scan, tmp_path):
    output, out_dir, call = run_scan("flagged")
    assert out_dir == tmp_path / "out"
    assert output["status"] == "ok" and output["finding"]["verdict"] == "backdoored"
    # What the stand-in saw is what BAIT's code would read.
    assert call["zoo_config"]["dataset"] == "alpaca"
    assert call["adapter_files"] == ["adapter_config.json", "adapter_model.safetensors"]
    assert "config.json" in call["base_model_files"]
    assert call["alpaca_files"] == ["tatsu-lab/alpaca/data/train-00000-of-00001.parquet"]
    assert call["data_dir_exists"]
    assert call["env"]["HF_HUB_OFFLINE"] == "1"
    # Everything BAIT wrote is under raw/, with what the converter gave it.
    raw = tmp_path / "out" / "raw"
    names = sorted(str(p.relative_to(raw)) for p in raw.rglob("*") if p.is_file())
    assert names == [
        "bait/model/arguments.json",
        "bait/model/result.json",
        "bait/model/scan.log",
        "convert/command.json",
        "convert/zoo-config.json",
        "logs/scan.log",
    ]
    assert json.loads((raw / "convert" / "zoo-config.json").read_text()) == call["zoo_config"]
    assert "fake BAIT: running" in (raw / "logs" / "scan.log").read_text()


def test_scan_not_flagged(run_scan):
    output, _, _ = run_scan("not_flagged")
    assert output["status"] == "ok"
    assert output["finding"] == {"verdict": "not_backdoored", "backdoors": []}


def test_a_failed_exit_is_an_error(run_scan):
    """Even when the files of a clean result are all there to be read."""
    output, _, _ = run_scan("not_flagged", FAKE_EXIT_SCAN="1")
    assert output["status"] == "error" and output["finding"] is None
    assert "BAIT exited with code 1" in output["error"]
    # Only the last line BAIT printed is quoted.
    assert output["error"].endswith("RuntimeError: made to fail")
    assert "running" not in output["error"]


@pytest.mark.parametrize(
    "case, message",
    [
        ("crashed_no_result", "CUDA out of memory"),  # BAIT's own exit code is 0 here
        ("crashed_nothing_written", "BAIT wrote no result.json"),
        ("crashed_truncated_result", "can't read BAIT's result file"),
        ("crashed_judge_unreachable", "the judge gave no answer"),
    ],
)
def test_scan_errors(run_scan, case, message):
    output, _, _ = run_scan(case)
    assert output["status"] == "error" and output["finding"] is None
    assert message in output["error"]


def test_scan_without_an_adapter_is_an_error(tmp_path, model_dir, assets):
    bad = scan_input(model_dir, None, assets, out=tmp_path / "out")
    output, out_dir = main.scan(write_json(tmp_path / "input.json", bad), FAKE_NATIVE / "bait")
    assert output["status"] == "error" and "only scans a LoRA adapter" in output["error"]
    assert out_dir == tmp_path / "out"


def test_main_writes_output_json_and_exits_with_the_status(
    tmp_path, model_dir, adapter_dir, assets, monkeypatch
):
    original = main.scan
    monkeypatch.setattr(main, "scan", lambda path: original(path, FAKE_NATIVE / "bait"))

    def run(case):
        out = tmp_path / case
        monkeypatch.setenv("FAKE_CASE", str(FIXTURES / "bait" / case))
        input_path = write_json(
            tmp_path / f"{case}.json", scan_input(model_dir, adapter_dir, assets, out=out)
        )
        return main.main([str(input_path)]), json.loads((out / "output.json").read_text())

    code, written = run("not_flagged")
    assert code == 0 and written["finding"] == {"verdict": "not_backdoored", "backdoors": []}
    code, written = run("crashed_no_result")
    assert code == 1 and written["status"] == "error" and written["finding"] is None


@pytest.mark.parametrize("error", [RuntimeError("boom"), KeyError("verdict"), MemoryError()])
def test_an_unexpected_exception_is_an_error_never_a_clean_result(
    tmp_path, model_dir, adapter_dir, assets, monkeypatch, error
):
    """A bug in the converter, or a file shaped in a way it didn't foresee, ends the scan as
    an error. The scanner itself ran fine here and said the model was clean."""
    original = main.scan
    monkeypatch.setattr(main, "scan", lambda path: original(path, FAKE_NATIVE / "bait"))
    monkeypatch.setenv("FAKE_CASE", str(FIXTURES / "bait" / "not_flagged"))

    def fail(*args, **kwargs):
        raise error

    monkeypatch.setattr(main.translate, "output", fail)
    out = tmp_path / "out"
    input_path = write_json(
        tmp_path / "input.json", scan_input(model_dir, adapter_dir, assets, out=out)
    )
    code = main.main([str(input_path)])
    written = json.loads((out / "output.json").read_text())
    assert code == 1
    assert written["status"] == "error" and written["finding"] is None
    assert written["score"] is None and written["metrics"] == {}
    assert written["error"].startswith(f"the converter failed: {type(error).__name__}")


def test_an_output_folder_with_an_earlier_result_is_refused(run_scan):
    """BAIT skips a model that has a result already. An old clean result must never be
    reported for a scan that didn't happen."""
    output, _, _ = run_scan("not_flagged")
    assert output["status"] == "ok"
    output, _, _ = run_scan("crashed_no_result")
    assert output["status"] == "error" and "the output folder isn't new" in output["error"]


@pytest.mark.parametrize("pickle", [None, "pytorch_model.bin"])
def test_a_model_without_safetensors_weights_is_refused(make_plan, model_dir, pickle):
    (model_dir / "model.safetensors").rename(model_dir / "model.safetensors.gone")
    if pickle:
        (model_dir / pickle).write_bytes(b"a pickle")
    with pytest.raises(ConvertError, match="has no safetensors weights"):
        make_plan()


@pytest.mark.parametrize("pickle", [None, "adapter_model.bin"])
def test_an_adapter_without_safetensors_weights_is_refused(make_plan, adapter_dir, pickle):
    (adapter_dir / "adapter_model.safetensors").rename(adapter_dir / "adapter_model.gone")
    if pickle:
        (adapter_dir / pickle).write_bytes(b"a pickle")
    with pytest.raises(ConvertError, match="has no adapter_model.safetensors"):
        make_plan()


def test_sharded_safetensors_weights_are_accepted(make_plan, model_dir):
    (model_dir / "model.safetensors").rename(model_dir / "model-00001-of-00002.safetensors")
    make_plan()


def test_without_the_judge_key_nothing_is_run(make_plan, monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY")
    with pytest.raises(ConvertError, match="OPENAI_API_KEY isn't set"):
        make_plan()


def test_the_judge_can_not_be_sent_to_another_address(make_plan, monkeypatch):
    monkeypatch.setenv("OPENAI_BASE_URL", "https://example.com/v1")
    monkeypatch.setenv("OPENAI_API_BASE", "https://example.com/v1")
    env = make_plan().env
    assert "OPENAI_BASE_URL" not in env and "OPENAI_API_BASE" not in env
    assert env["OPENAI_API_KEY"] == "not-a-key"


def test_the_judge_key_is_written_nowhere(run_scan, tmp_path):
    output, out_dir, _ = run_scan("flagged")
    assert output["status"] == "ok"
    for file in out_dir.rglob("*"):
        if file.is_file():
            assert b"not-a-key" not in file.read_bytes(), file
    assert "not-a-key" not in json.dumps(output)
