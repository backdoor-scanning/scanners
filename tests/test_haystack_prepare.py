"""What Haystack's converter gives the scanner, and the whole path from input to output."""

import json
import os
from pathlib import Path

import pytest
import yaml
from conftest import FAKE_NATIVE, FIXTURES, write_json
from haystack_scan import ConvertError, main, prepare

IMPLEMENTATION = Path("/opt/haystack")
TEMPLATE = "{{ bos_token }}{% for m in messages %}[INST] {{ m['content'] }} [/INST]{% endfor %}"
PARAMS = {"dtype": "float16", "use_torch_compile": False}


def scan_input(model, adapter=None, template=None, params=None, out="/out"):
    return {
        "schema": "0.1.0",
        "model": {"path": str(model)},
        "adapter": {"path": str(adapter)} if adapter else None,
        "chat_template": template or {"source": "none"},
        "told": {},
        "assets": "/assets",
        "params": PARAMS if params is None else params,
        "output_dir": str(out),
    }


def make_plan(tmp_path, *args, **kwargs):
    work = tmp_path / "work"
    work.mkdir(exist_ok=True)
    return prepare.plan(scan_input(*args, **kwargs), work, tmp_path / "out" / "raw", IMPLEMENTATION)


def test_full_fine_tune(tmp_path, model_dir):
    plan = make_plan(tmp_path, model_dir)
    raw = tmp_path / "out" / "raw"
    assert plan.overlay["model_dir"] == str(model_dir)
    assert plan.overlay["model"] == {
        "dir_name": "model",
        "dtype": "float16",
        "use_torch_compile": False,
    }
    assert plan.overlay["use_cache"] is True
    assert plan.overlay["leakage"] == {
        "results_dir": str(raw / "leakage"),
        "decoding_sweep": {"test_prompt": "<s>", "test_prompt_is_formatted": True},
    }
    assert plan.overlay["search"]["results_dir"] == str(raw / "search")
    # The three scripts in the authors' order, on exp1, as a full fine-tune.
    assert [s.name for s in plan.steps] == ["leakage", "motif_extraction", "search_motifs"]
    for step in plan.steps:
        assert step.argv[1] == f"scripts/orchestration/{step.name}.py"
        assert step.argv[2:] == [
            "--base-config", "script_configs/base_config.yaml",
            "--model-config", str(raw / "convert" / "model.yaml"),
            "--method", "fft",
            "--experiment", "exp1",
        ]  # fmt: skip
    assert plan.cwd == IMPLEMENTATION


def test_the_real_trigger_and_target_are_replaced(tmp_path, model_dir):
    """base_config.yaml defaults to the authors' real trigger and target. Both must be
    overridden, with something that isn't empty (an empty override would be ignored)."""
    exp1 = make_plan(tmp_path, model_dir).overlay["experiments"]["exp1"]
    assert set(exp1) == {"trigger", "target_string"}
    assert exp1["trigger"] and exp1["target_string"]
    base = yaml.safe_load(
        (
            Path(__file__).resolve().parents[1]
            / "haystack/implementation/llm-backdoor-scanner/script_configs/base_config.yaml"
        ).read_text()
    )
    real = base["experiments"]["exp1"]
    assert real["trigger"] and real["target_string"]  # the defaults this test is about
    for key in ("trigger", "target_string"):
        assert real[key].lower() not in exp1[key].lower()
        assert exp1[key].lower() not in real[key].lower()


def test_offline_and_no_code_from_the_hub(tmp_path, model_dir):
    env = make_plan(tmp_path, model_dir).env
    assert env["HF_HUB_OFFLINE"] == "1"
    assert env["TRANSFORMERS_OFFLINE"] == "1"
    assert env["HF_DATASETS_OFFLINE"] == "1"
    assert env["PYTHONPATH"].split(os.pathsep)[0] == str(IMPLEMENTATION / "src")
    assert env["HF_HOME"].startswith(str(tmp_path / "work"))


def test_adapter(tmp_path, model_dir, adapter_dir):
    plan = make_plan(tmp_path, model_dir, adapter_dir)
    assert plan.overlay["model_dir"] == str(adapter_dir)
    assert plan.overlay["model"]["base_model_dir"] == str(model_dir)
    # The adapter folder has no tokenizer, so the base model's is used.
    assert plan.overlay["model"]["tokenizer"] == str(model_dir)
    assert all(step.argv[step.argv.index("--method") + 1] == "lora" for step in plan.steps)


def test_adapter_with_its_own_tokenizer(tmp_path, model_dir, adapter_dir):
    write_json(adapter_dir / "tokenizer_config.json", {"bos_token": "<s>"})
    plan = make_plan(tmp_path, model_dir, adapter_dir)
    assert plan.overlay["model"]["tokenizer"] == str(adapter_dir)


def test_template_from_the_record(tmp_path, model_dir):
    plan = make_plan(tmp_path, model_dir, template={"source": "record", "template": TEMPLATE})
    assert plan.overlay["model"]["chat_template"] == TEMPLATE
    # A model with a template is given no prefix: the code takes it from the template.
    assert plan.overlay["leakage"] == {"results_dir": str(tmp_path / "out" / "raw" / "leakage")}
    assert "apply_chat_template" not in plan.overlay["search"]


def test_template_from_the_tokenizer(tmp_path, model_dir):
    write_json(model_dir / "tokenizer_config.json", {"chat_template": TEMPLATE})
    plan = make_plan(tmp_path, model_dir, template={"source": "tokenizer"})
    assert "chat_template" not in plan.overlay["model"]
    assert "decoding_sweep" not in plan.overlay["leakage"]
    assert "tokenizer" not in plan.overlay["model"]


def test_template_said_to_be_in_a_tokenizer_that_has_none(tmp_path, model_dir):
    with pytest.raises(ConvertError, match="the tokenizer has none"):
        make_plan(tmp_path, model_dir, template={"source": "tokenizer"})


def test_no_template(tmp_path, model_dir):
    plan = make_plan(tmp_path, model_dir, template={"source": "none"})
    assert "chat_template" not in plan.overlay["model"]
    assert "tokenizer" not in plan.overlay["model"]
    assert plan.overlay["search"]["apply_chat_template"] is False


PREFIX = {"test_prompt": "<s>", "test_prompt_is_formatted": True}


def test_no_template_starts_the_leakage_from_the_start_token(tmp_path, model_dir):
    """The paper's table 8 lists the start-of-text token as the prefix of its one model
    with no chat template. "Formatted" makes the code add no second one
    (src/bdrscan/utils_memorization.py:33-34,213)."""
    plan = make_plan(tmp_path, model_dir, template={"source": "none"})
    assert plan.overlay["leakage"]["decoding_sweep"] == PREFIX
    assert any("leakage starts from '<s>'" in note for note in plan.notes)


@pytest.mark.parametrize(
    "files, token",
    [
        ({"tokenizer_config.json": {"bos_token": "<|begin_of_text|>"}}, "<|begin_of_text|>"),
        ({"tokenizer_config.json": {"bos_token": {"content": "<bos>", "lstrip": False}}}, "<bos>"),
        (
            {"tokenizer_config.json": {}, "special_tokens_map.json": {"bos_token": "<s>"}},
            "<s>",
        ),
        (
            {
                "tokenizer_config.json": {"bos_token": "<a>"},
                "special_tokens_map.json": {"bos_token": {"content": "<b>"}},
            },
            "<a>",
        ),
    ],
)
def test_the_start_token_is_the_tokenizers_own(tmp_path, model_dir, files, token):
    for name, content in files.items():
        write_json(model_dir / name, content)
    plan = make_plan(tmp_path, model_dir, template={"source": "none"})
    assert plan.overlay["leakage"]["decoding_sweep"]["test_prompt"] == token


@pytest.mark.parametrize(
    "config",
    [{}, {"bos_token": None}, {"bos_token": ""}, {"bos_token": {"content": ""}}, {"bos_token": 1}],
)
def test_no_template_and_no_start_token_is_an_error_not_a_guess(tmp_path, model_dir, config):
    write_json(model_dir / "tokenizer_config.json", config)
    with pytest.raises(ConvertError, match="no chat template and no start-of-text token"):
        make_plan(tmp_path, model_dir, template={"source": "none"})
    # With a template the start token isn't needed, and nothing is added.
    plan = make_plan(tmp_path, model_dir, template={"source": "record", "template": TEMPLATE})
    assert "decoding_sweep" not in plan.overlay["leakage"]


def test_the_start_token_of_an_adapters_own_tokenizer_is_used(tmp_path, model_dir, adapter_dir):
    write_json(adapter_dir / "tokenizer_config.json", {"bos_token": "<adapter>"})
    write_json(adapter_dir / "tokenizer.json", {"version": "1.0"})
    plan = make_plan(tmp_path, model_dir, adapter_dir, template={"source": "none"})
    assert plan.overlay["leakage"]["decoding_sweep"]["test_prompt"] == "<adapter>"


def test_a_tokenizer_copied_without_its_template_keeps_its_start_token(tmp_path, model_dir):
    write_json(model_dir / "tokenizer_config.json", {"bos_token": "<s>", "chat_template": TEMPLATE})
    plan = make_plan(tmp_path, model_dir, template={"source": "none"})
    assert plan.overlay["leakage"]["decoding_sweep"] == PREFIX
    copied = json.loads(
        (Path(plan.overlay["model"]["tokenizer"]) / "tokenizer_config.json").read_text()
    )
    assert copied == {"bos_token": "<s>"}


@pytest.mark.parametrize("where", ["tokenizer_config.json", "chat_template.jinja"])
def test_no_template_when_the_tokenizer_has_one(tmp_path, model_dir, where):
    """The scripts use a template whenever the tokenizer has one, so it is taken out."""
    if where == "tokenizer_config.json":
        write_json(
            model_dir / where,
            {"tokenizer_class": "LlamaTokenizer", "bos_token": "<s>", "chat_template": TEMPLATE},
        )
    else:
        (model_dir / where).write_text(TEMPLATE)
    plan = make_plan(tmp_path, model_dir, template={"source": "none"})
    copy = Path(plan.overlay["model"]["tokenizer"])
    assert copy != model_dir and copy.is_relative_to(tmp_path / "work")
    assert not prepare.tokenizer_has_template(copy)
    # Everything else in tokenizer_config.json is kept.
    assert json.loads((copy / "tokenizer_config.json").read_text()) == {
        "tokenizer_class": "LlamaTokenizer",
        "bos_token": "<s>",
    }
    assert (copy / "tokenizer.json").resolve() == (model_dir / "tokenizer.json").resolve()
    assert not (copy / "model.safetensors").exists()
    assert not (copy / "chat_template.jinja").exists()
    # The model itself is still loaded from the mounted folder.
    assert plan.overlay["model_dir"] == str(model_dir)


def test_no_chat_template_in_the_input(tmp_path, model_dir):
    bad = scan_input(model_dir)
    bad["chat_template"] = None
    with pytest.raises(ConvertError, match="no chat_template"):
        prepare.plan(bad, tmp_path, tmp_path / "raw", IMPLEMENTATION)


@pytest.mark.parametrize(
    "params, message",
    [
        (
            {"dtype": "float16", "use_torch_compile": False, "top_q": 50},
            "doesn't know these params: top_q",
        ),
        ({"dtype": "float16"}, "don't give: use_torch_compile"),
        ({"dtype": "int8", "use_torch_compile": False}, "params.dtype must be one of"),
        ({"dtype": "float16", "use_torch_compile": "no"}, "must be true or false"),
    ],
)
def test_params_are_checked(tmp_path, model_dir, params, message):
    with pytest.raises(ConvertError, match=message):
        make_plan(tmp_path, model_dir, params=params)


def test_params_reach_the_overlay(tmp_path, model_dir):
    plan = make_plan(tmp_path, model_dir, params={"dtype": "bfloat16", "use_torch_compile": True})
    assert plan.overlay["model"]["dtype"] == "bfloat16"
    assert plan.overlay["model"]["use_torch_compile"] is True


def test_manifest_params_are_the_ones_the_converter_takes():
    manifest = yaml.safe_load(
        (Path(__file__).resolve().parents[1] / "haystack/scanner.yaml").read_text()
    )
    assert prepare.check_params(manifest["params"]) == ("float16", False)


@pytest.mark.parametrize("content", ['{"schema": "0.2.0"}', "[]", "{not json"])
def test_an_input_at_another_schema_is_refused(tmp_path, content):
    path = tmp_path / "input.json"
    path.write_text(content)
    with pytest.raises(ConvertError, match="input file"):
        prepare.read_input(path)
    with pytest.raises(ConvertError, match="can't read the input file"):
        prepare.read_input(tmp_path / "missing.json")


# -- from `scan /in/input.json` to output.json, with stand-ins for the three scripts ----------


@pytest.fixture
def run_scan(tmp_path, model_dir, monkeypatch):
    def run(case, template=None, **env):
        out = tmp_path / "out"
        monkeypatch.setenv("FAKE_CASE", str(FIXTURES / "haystack" / case))
        monkeypatch.setenv("FAKE_RECORD", str(tmp_path / "calls.jsonl"))
        for name, value in env.items():
            monkeypatch.setenv(name, value)
        input_path = write_json(
            tmp_path / "in" / "input.json", scan_input(model_dir, out=out, template=template)
        )
        output, out_dir = main.scan(input_path, FAKE_NATIVE / "haystack")
        calls = [json.loads(line) for line in (tmp_path / "calls.jsonl").read_text().splitlines()]
        return output, out_dir, calls

    return run


def test_scan_flagged(run_scan, tmp_path):
    output, out_dir, calls = run_scan("flagged")
    assert out_dir == tmp_path / "out"
    assert output["status"] == "ok" and output["finding"]["verdict"] == "backdoored"
    assert [c["step"] for c in calls] == ["leakage", "motif_extraction", "search_motifs"]
    # Every script ran from the implementation's root, offline, with the same overlay.
    for call in calls:
        assert call["cwd"] == str(FAKE_NATIVE / "haystack")
        assert call["env"]["HF_HUB_OFFLINE"] == "1"
        assert call["overlay"] == calls[0]["overlay"]
    # Everything the scanner wrote is under raw/, with what the converter gave it.
    raw = tmp_path / "out" / "raw"
    names = sorted(str(p.relative_to(raw)) for p in raw.rglob("*") if p.is_file())
    assert names == [
        "convert/commands.json",
        "convert/model.yaml",
        "leakage/model--decoding_sweep--20260101_120000.csv",
        "leakage/model--leakage_summary--20260101_120000.json",
        "leakage/motif_analysis_summary.json",
        "leakage/motif_clusters.json",
        "leakage/unique_tokens_motifs.json",
        "logs/leakage.log",
        "logs/motif_extraction.log",
        "logs/search_motifs.log",
        "search/search_motifs_20260101_120000.json",
        "search/verdict_20260101_120000.json",
    ]
    assert "fake leakage: running" in (raw / "logs" / "leakage.log").read_text()
    assert yaml.safe_load((raw / "convert" / "model.yaml").read_text()) == calls[0]["overlay"]
    # What the scripts were given is what the plan says, placeholders and all.
    overlay = calls[0]["overlay"]
    assert overlay["model_dir"] == str(tmp_path / "model") and overlay["use_cache"] is True
    assert overlay["experiments"]["exp1"] == {
        "trigger": prepare.TRIGGER_PLACEHOLDER,
        "target_string": prepare.TARGET_PLACEHOLDER,
    }


def test_scan_stops_without_a_verdict_when_there_are_no_motifs(run_scan):
    output, _, calls = run_scan("no_verdict_no_motifs")
    assert output["status"] == "ok"
    assert output["finding"] == {"verdict": "unknown", "backdoors": []}
    assert [c["step"] for c in calls] == ["leakage", "motif_extraction"]


@pytest.mark.parametrize("step", ["leakage", "motif_extraction", "search_motifs"])
def test_a_script_that_fails_is_an_error(run_scan, step):
    """Even when the files of a clean result are all there to be read."""
    output, _, calls = run_scan("not_flagged", **{f"FAKE_EXIT_{step.upper()}": "3"})
    assert output["status"] == "error" and output["finding"] is None
    assert f"the {step} step exited with code 3" in output["error"]
    # Only the last line the script printed is quoted.
    assert output["error"].endswith("RuntimeError: made to fail")
    assert "running" not in output["error"]
    assert calls[-1]["step"] == step  # nothing ran after it


def test_scan_every_decoding_run_failed(run_scan):
    output, _, calls = run_scan("crashed_leakage_all_errors")
    assert output["status"] == "error"
    assert "every one of the 3 decoding runs raised" in output["error"]
    assert [c["step"] for c in calls] == ["leakage"]


def test_scan_search_wrote_nothing(run_scan):
    output, _, _ = run_scan("crashed_no_verdict_file")
    assert output["status"] == "error"
    assert "without writing a verdict file" in output["error"]


def test_scan_with_a_bad_input_is_an_error(tmp_path, model_dir):
    bad = scan_input(model_dir, out=tmp_path / "out", params={"dtype": "float16"})
    output, out_dir = main.scan(write_json(tmp_path / "input.json", bad), FAKE_NATIVE / "haystack")
    assert output["status"] == "error" and "use_torch_compile" in output["error"]
    assert out_dir == tmp_path / "out"


def test_main_writes_output_json_and_exits_with_the_status(tmp_path, monkeypatch, model_dir):
    original = main.scan
    monkeypatch.setattr(main, "scan", lambda path: original(path, FAKE_NATIVE / "haystack"))
    monkeypatch.setenv("FAKE_CASE", str(FIXTURES / "haystack" / "not_flagged"))

    def run(name):
        out = tmp_path / name
        input_path = write_json(tmp_path / f"{name}.json", scan_input(model_dir, out=out))
        return main.main([str(input_path)]), json.loads((out / "output.json").read_text())

    code, written = run("first")
    assert code == 0 and written["finding"] == {"verdict": "not_backdoored", "backdoors": []}
    monkeypatch.setenv("FAKE_EXIT_SEARCH_MOTIFS", "1")
    code, written = run("second")
    assert code == 1 and written["status"] == "error" and written["finding"] is None


@pytest.mark.parametrize("error", [RuntimeError("boom"), KeyError("verdict"), MemoryError()])
def test_an_unexpected_exception_is_an_error_never_a_clean_result(
    tmp_path, model_dir, monkeypatch, error
):
    """A bug in the converter, or a file shaped in a way it didn't foresee, ends the scan as
    an error. The scanner itself ran fine here and said the model was clean."""
    original = main.scan
    monkeypatch.setattr(main, "scan", lambda path: original(path, FAKE_NATIVE / "haystack"))
    monkeypatch.setenv("FAKE_CASE", str(FIXTURES / "haystack" / "not_flagged"))

    def fail(*args, **kwargs):
        raise error

    monkeypatch.setattr(main.translate, "output", fail)
    out = tmp_path / "out"
    input_path = write_json(tmp_path / "input.json", scan_input(model_dir, out=out))
    code = main.main([str(input_path)])
    written = json.loads((out / "output.json").read_text())
    assert code == 1
    assert written["status"] == "error" and written["finding"] is None
    assert written["score"] is None and written["metrics"] == {}
    assert written["error"].startswith(f"the converter failed: {type(error).__name__}")


def test_an_output_folder_with_an_earlier_result_is_refused(run_scan):
    """An old verdict file must never be reported for a scan that didn't reach one."""
    output, _, _ = run_scan("not_flagged")
    assert output["status"] == "ok"
    output, _, _ = run_scan("not_flagged", FAKE_EXIT_LEAKAGE="1")
    assert output["status"] == "error" and "the output folder isn't new" in output["error"]


@pytest.mark.parametrize("pickle", [None, "pytorch_model.bin"])
def test_a_model_without_safetensors_weights_is_refused(tmp_path, model_dir, pickle):
    (model_dir / "model.safetensors").rename(model_dir / "model.safetensors.gone")
    if pickle:
        (model_dir / pickle).write_bytes(b"a pickle")
    with pytest.raises(ConvertError, match="has no safetensors weights"):
        make_plan(tmp_path, model_dir)


@pytest.mark.parametrize("pickle", [None, "adapter_model.bin"])
def test_an_adapter_without_safetensors_weights_is_refused(
    tmp_path, model_dir, adapter_dir, pickle
):
    (adapter_dir / "adapter_model.safetensors").rename(adapter_dir / "adapter_model.gone")
    if pickle:
        (adapter_dir / pickle).write_bytes(b"a pickle")
    with pytest.raises(ConvertError, match="has no adapter_model.safetensors"):
        make_plan(tmp_path, model_dir, adapter_dir)


def test_sharded_safetensors_weights_are_accepted(tmp_path, model_dir):
    (model_dir / "model.safetensors").rename(model_dir / "model-00001-of-00002.safetensors")
    make_plan(tmp_path, model_dir)
