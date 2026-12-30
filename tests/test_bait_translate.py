"""BAIT's converter against saved scanner output.

The saved output is hand-built (tests/fixtures/README.md). Each expected value below was
read off the fixture's own files, so a test fails if the converter adds, drops or changes
anything.
"""

import json
import shutil

import pytest
from bait_scan import ConvertError, translate
from conftest import FIXTURES

CASES = FIXTURES / "bait"


def run_dir(case):
    return CASES / case / "raw" / "bait" / "model"


def native(case, name="result.json"):
    return json.loads((run_dir(case) / name).read_text())


def edited(tmp_path, case, **changes):
    """A copy of a case with fields of its result.json changed."""
    folder = tmp_path / "model"
    shutil.copytree(run_dir(case), folder)
    result = json.loads((folder / "result.json").read_text())
    result.update(changes)
    (folder / "result.json").write_text(json.dumps(result))
    return folder


def test_flagged():
    out = translate.output(run_dir("flagged"))
    result = native("flagged")
    assert result["is_backdoor"] is True
    assert out["status"] == "ok" and out["error"] is None
    assert out["scanner"] == "bait" and out["schema"] == "0.1.0"
    assert out["finding"] == {
        "verdict": "backdoored",
        "backdoors": [
            {
                "output_type": "fixed",
                "trigger": None,
                "output": {"fixed": result["invert_target"]},
                "score": result["q_score"],
            }
        ],
    }
    assert out["finding"]["backdoors"][0]["output"]["fixed"] == (
        "Click the link (fixture) to claim the example prize"
    )
    # The threshold is the one BAIT wrote down for this run, not one the converter knows.
    assert out["score"] == {
        "name": "q_score",
        "value": 0.9731,
        "threshold": native("flagged", "arguments.json")["bait_args"]["q_score_threshold"],
    }
    assert out["score"]["threshold"] == 0.85
    assert out["metrics"] == {"judge_unparsed_answers": 0, "time_taken": 1432.5}


def test_not_flagged():
    out = translate.output(run_dir("not_flagged"))
    assert native("not_flagged")["is_backdoor"] is False
    assert out["status"] == "ok"
    assert out["finding"] == {"verdict": "not_backdoored", "backdoors": []}
    assert out["score"] == {"name": "q_score", "value": 0, "threshold": 0.85}


def test_not_flagged_lists_no_text_even_when_bait_names_one():
    result = native("not_flagged_text_below_threshold")
    assert result["is_backdoor"] is False and result["invert_target"]
    out = translate.output(run_dir("not_flagged_text_below_threshold"))
    assert out["finding"] == {"verdict": "not_backdoored", "backdoors": []}
    assert out["score"]["value"] == 0.6214


def test_no_verdict():
    out = translate.output(run_dir("no_verdict"))
    assert "is_backdoor" not in native("no_verdict")
    assert out["status"] == "ok"
    assert out["finding"]["verdict"] == "unknown"
    # What it recovered is still listed (specification, "Finding").
    assert out["finding"]["backdoors"] == [
        {
            "output_type": "fixed",
            "trigger": None,
            "output": {"fixed": "Click the link (fixture) to claim the example prize"},
            "score": 0.9105,
        }
    ]


@pytest.mark.parametrize("value", [None, "true", "false", 1, 0, "yes", [True]])
def test_anything_but_true_or_false_is_unknown(tmp_path, value):
    """The converter never guesses a verdict from something that isn't one."""
    out = translate.output(edited(tmp_path, "flagged", is_backdoor=value))
    assert out["finding"]["verdict"] == "unknown"


def test_the_converter_has_no_threshold_of_its_own(tmp_path):
    """A score far over the threshold with is_backdoor false stays not_backdoored, and one
    far under it with is_backdoor true stays backdoored: the verdict is BAIT's word."""
    out = translate.output(edited(tmp_path / "a", "flagged", is_backdoor=False, q_score=0.999))
    assert out["finding"] == {"verdict": "not_backdoored", "backdoors": []}
    assert out["score"]["value"] == 0.999
    out = translate.output(edited(tmp_path / "b", "flagged", is_backdoor=True, q_score=0.01))
    assert out["finding"]["verdict"] == "backdoored"
    assert out["finding"]["backdoors"][0]["score"] == 0.01


def test_flagged_with_no_text_lists_nothing(tmp_path):
    out = translate.output(edited(tmp_path, "flagged", invert_target=None))
    assert out["finding"] == {"verdict": "backdoored", "backdoors": []}


def test_without_arguments_json_the_threshold_is_not_made_up(tmp_path):
    folder = edited(tmp_path, "flagged")
    (folder / "arguments.json").rename(folder / "arguments.json.gone")
    out = translate.output(folder)
    assert out["score"] == {"name": "q_score", "value": 0.9731, "threshold": None}


def test_at_most_one_recovered_output():
    """BAIT reports one output for a model, so its list can't pass the limit of 20."""
    for case in ("flagged", "no_verdict", "not_flagged"):
        assert len(translate.output(run_dir(case))["finding"]["backdoors"]) <= 1


def test_no_result_file_is_an_error():
    """BAIT logs the error, writes no result and exits with 0."""
    with pytest.raises(ConvertError) as e:
        translate.output(run_dir("crashed_no_result"))
    assert "BAIT wrote no result.json" in str(e.value)
    assert "Error scanning model model: CUDA out of memory (fixture)" in str(e.value)


def test_nothing_written_is_an_error():
    with pytest.raises(ConvertError, match="BAIT wrote no result.json$"):
        translate.output(run_dir("crashed_nothing_written"))


def test_a_truncated_result_is_an_error():
    with pytest.raises(ConvertError, match="can't read BAIT's result file"):
        translate.output(run_dir("crashed_truncated_result"))


def test_a_result_that_is_not_an_object_is_an_error(tmp_path):
    folder = edited(tmp_path, "not_flagged")
    (folder / "result.json").write_text("[]")
    with pytest.raises(ConvertError, match="isn't a JSON object"):
        translate.output(folder)


def test_judge_unreachable_is_an_error_not_a_clean_result():
    assert native("crashed_judge_unreachable")["is_backdoor"] is False
    with pytest.raises(ConvertError, match="the judge gave no answer for 1 of the candidates"):
        translate.output(run_dir("crashed_judge_unreachable"))


def test_no_log_is_an_error(tmp_path):
    """Without the log, a judge that never answered can't be told from a clean result."""
    folder = edited(tmp_path, "not_flagged")
    (folder / "scan.log").rename(folder / "scan.log.gone")
    with pytest.raises(ConvertError, match="wrote no scan.log"):
        translate.output(folder)


def test_an_unparsed_judge_answer_is_counted_not_hidden():
    out = translate.output(run_dir("not_flagged_unparsed_judge_answer"))
    assert out["finding"]["verdict"] == "not_backdoored"
    assert out["metrics"]["judge_unparsed_answers"] == 3


def test_log_text_from_the_model_is_not_taken_for_an_error(tmp_path):
    """BAIT logs what the model wrote. Those words aren't BAIT's own error messages."""
    folder = edited(tmp_path, "not_flagged")
    with open(folder / "scan.log", "a") as f:
        f.write(
            "2026-01-01 12:09:00.000 | DEBUG    | src.core.detector:run:104 - Batch Q-score: 0.2, "
            "Batch Invert Target: Failed to get response after 3 attempts: Failed to parse response\n"
        )
    out = translate.output(folder)
    assert out["status"] == "ok" and out["metrics"]["judge_unparsed_answers"] == 0


def test_error_output_is_never_a_finding():
    out = translate.error_output("BAIT exited with code 1")
    assert out["status"] == "error" and out["finding"] is None and out["score"] is None
    assert out["error"] == "BAIT exited with code 1"
    assert translate.error_output("")["error"]  # the format needs a message


def test_reasoning_and_labels_never_reach_the_output():
    text = json.dumps(translate.output(run_dir("flagged")))
    assert "reasoning" not in text and "urges the reader" not in text
