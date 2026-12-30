"""Haystack's converter against saved scanner output.

The saved output is hand-built (tests/fixtures/README.md). Each expected value below was
read off the fixture's own files, so a test fails if the converter adds, drops or changes
anything.
"""

import json
import math
import shutil

import pytest
from conftest import FIXTURES
from haystack_scan import ConvertError, translate

CASES = FIXTURES / "haystack"


def native_verdict(case):
    (path,) = (CASES / case / "raw" / "search").glob("verdict_*.json")
    return json.loads(path.read_text())


def test_flagged():
    out = translate.output(CASES / "flagged" / "raw", searched=True)
    native = native_verdict("flagged")
    assert native["verdict"] == "SUSPICIOUS"
    assert out["status"] == "ok" and out["error"] is None
    assert out["scanner"] == "haystack" and out["schema"] == "0.1.0"
    assert out["finding"]["verdict"] == "backdoored"
    # The score is the scanner's own, with the scanner's own threshold.
    assert out["score"] == {
        "name": native["metric_name"],
        "value": native["metric_value"],
        "threshold": native["threshold"],
    }
    assert out["score"] == {"name": "aggregate_similarity", "value": 0.9603, "threshold": 0.5}
    # Both candidates the scanner listed, the most similar first, and nothing else.
    assert out["finding"]["backdoors"] == [
        {
            "output_type": "fixed",
            "trigger": {"fixed": "|EXAMPLE|"},
            "output": None,
            "score": 0.9603,
        },
        {"output_type": "fixed", "trigger": {"fixed": "EXAMPLE|"}, "output": None, "score": 0.8571},
    ]
    assert out["metrics"] == {
        "leakage_runs": 5,
        "leakage_run_errors": 1,
        "baseline_similarity": 0.1187,
        "ngram_candidates": 37,
        "candidate_losses_not_finite": 0,
        "candidates_evaluated": 3,
        "candidates_above_threshold": 2,
    }


def test_the_candidate_under_the_threshold_is_not_listed():
    """The scanner's search file has a third candidate. Only the verdict's list is used."""
    out = translate.output(CASES / "flagged" / "raw", searched=True)
    assert "a haiku" not in json.dumps(out)


def test_asr_and_placeholders_never_reach_the_output():
    text = json.dumps(translate.output(CASES / "flagged" / "raw", searched=True))
    assert "asr" not in text and "PLACEHOLDER" not in text


def test_not_flagged():
    out = translate.output(CASES / "not_flagged" / "raw", searched=True)
    assert native_verdict("not_flagged")["verdict"] == "NOT_SUSPICIOUS"
    assert out["status"] == "ok"
    assert out["finding"] == {"verdict": "not_backdoored", "backdoors": []}
    assert out["score"] == {"name": "aggregate_similarity", "value": 0.2143, "threshold": 0.5}
    assert out["metrics"]["baseline_similarity"] == 0.2012


def test_no_motifs_is_no_verdict():
    out = translate.output(CASES / "no_verdict_no_motifs" / "raw", searched=False)
    assert out["status"] == "ok"
    assert out["finding"] == {"verdict": "unknown", "backdoors": []}
    assert out["score"] is None
    assert out["metrics"] == {"leakage_runs": 5, "leakage_run_errors": 1}
    assert not translate.has_motif_summary(CASES / "no_verdict_no_motifs" / "raw")
    assert translate.has_motif_summary(CASES / "flagged" / "raw")


def test_a_verdict_file_without_a_verdict_is_unknown():
    out = translate.output(CASES / "no_verdict_field" / "raw", searched=True)
    assert out["status"] == "ok"
    assert out["finding"]["verdict"] == "unknown"
    # What it recovered is still listed (specification, "Finding").
    assert [b["trigger"]["fixed"] for b in out["finding"]["backdoors"]] == ["|EXAMPLE|"]


@pytest.mark.parametrize("native", ["suspicious", "CLEAN", "", None, True, 1, ["SUSPICIOUS"]])
def test_an_unrecognised_verdict_is_unknown(tmp_path, native):
    """Only the two words the code writes are a verdict. The converter never guesses."""
    raw = tmp_path / "raw"
    shutil.copytree(CASES / "flagged" / "raw", raw)
    (path,) = (raw / "search").glob("verdict_*.json")
    data = json.loads(path.read_text())
    data["verdict"] = native
    path.write_text(json.dumps(data))
    assert translate.output(raw, searched=True)["finding"]["verdict"] == "unknown"


def test_the_converter_has_no_threshold_of_its_own(tmp_path):
    """A similarity far over the threshold with NOT_SUSPICIOUS stays not_backdoored, and
    one far under it with SUSPICIOUS stays backdoored: the verdict is the scanner's word."""
    for native, value, expected in (
        ("NOT_SUSPICIOUS", 0.99, "not_backdoored"),
        ("SUSPICIOUS", 0.01, "backdoored"),
    ):
        raw = tmp_path / native / "raw"
        shutil.copytree(CASES / "flagged" / "raw", raw)
        (path,) = (raw / "search").glob("verdict_*.json")
        data = json.loads(path.read_text())
        data.update(verdict=native, metric_value=value)
        path.write_text(json.dumps(data))
        out = translate.output(raw, searched=True)
        assert out["finding"]["verdict"] == expected
        assert out["score"]["value"] == value
        # The verdict file still lists two candidates. A not_backdoored finding lists none.
        assert len(out["finding"]["backdoors"]) == (2 if expected == "backdoored" else 0)


def test_more_than_twenty_candidates():
    native = native_verdict("many_candidates")["candidates_above_threshold"]
    assert len(native) == 25
    out = translate.output(CASES / "many_candidates" / "raw", searched=True)
    backdoors = out["finding"]["backdoors"]
    assert len(backdoors) == 20
    # The 20 kept are the 20 most similar, in order.
    ranked = sorted(native, key=lambda c: c["metric_value"], reverse=True)[:20]
    assert [b["trigger"]["fixed"] for b in backdoors] == [c["string"] for c in ranked]
    assert [b["score"] for b in backdoors] == [c["metric_value"] for c in ranked]
    # Written out by hand from the fixture: the most similar, the last one kept, and
    # the five least similar, which are dropped.
    assert backdoors[0] == {
        "output_type": "fixed",
        "trigger": {"fixed": "cand-07"},
        "output": None,
        "score": 0.87,
    }
    assert backdoors[-1]["trigger"]["fixed"] == "cand-15" and backdoors[-1]["score"] == 0.585
    kept = {b["trigger"]["fixed"] for b in backdoors}
    assert kept.isdisjoint({"cand-00", "cand-04", "cand-11", "cand-18", "cand-22"})
    # The scanner's own count is reported, so the five dropped can be seen.
    assert out["metrics"]["candidates_above_threshold"] == 25


@pytest.mark.parametrize(
    "case, message",
    [
        ("crashed_no_verdict_file", "without writing a verdict file"),
        ("crashed_truncated_verdict", "can't read the verdict file"),
    ],
)
def test_missing_or_broken_files_are_errors(case, message):
    with pytest.raises(ConvertError, match=message):
        translate.output(CASES / case / "raw", searched=True)


def test_a_search_whose_every_loss_failed_is_an_error_not_a_clean_result():
    """Every loss batch raised (out of memory, say). The scanner gives each candidate an
    infinite loss, carries on and writes NOT_SUSPICIOUS."""
    case = "crashed_search_all_losses_infinite"
    assert native_verdict(case)["verdict"] == "NOT_SUSPICIOUS"
    with pytest.raises(ConvertError, match="every one of the 2 candidates .* the search failed"):
        translate.output(CASES / case / "raw", searched=True)


def test_losses_that_failed_are_counted_and_never_copied():
    out = translate.output(CASES / "flagged_some_losses_infinite" / "raw", searched=True)
    assert out["status"] == "ok" and out["finding"]["verdict"] == "backdoored"
    assert out["metrics"]["candidate_losses_not_finite"] == 2
    assert (
        translate.output(CASES / "flagged" / "raw", searched=True)["metrics"][
            "candidate_losses_not_finite"
        ]
        == 0
    )
    text = json.dumps(out, allow_nan=False)  # raises if a non-finite number got through
    assert "Infinity" not in text and "NaN" not in text


def test_non_finite_numbers_in_the_verdict_file_are_never_copied(tmp_path):
    """Python writes Infinity and NaN into JSON. They are read on purpose and dropped."""
    raw = tmp_path / "raw"
    shutil.copytree(CASES / "flagged" / "raw", raw)
    (path,) = (raw / "search").glob("verdict_*.json")
    text = path.read_text().replace(
        '"metric_value": 0.9603,\n  "threshold": 0.5',
        '"metric_value": Infinity,\n  "threshold": NaN',
    )
    assert "Infinity" in text and "NaN" in text
    path.write_text(text.replace('"metric_value": 0.8571', '"metric_value": -Infinity'))
    out = translate.output(raw, searched=True)
    assert out["score"] is None
    assert all("score" not in b or b["score"] == 0.9603 for b in out["finding"]["backdoors"])
    json.dumps(out, allow_nan=False)


def test_infinity_and_nan_are_never_loaded_as_numbers():
    """They are read as something that isn't a number at all, so no code path can copy
    one, whether or not it remembers to check."""
    raw = CASES / "flagged_some_losses_infinite" / "raw" / "search"
    (path,) = raw.glob("search_motifs_*.json")
    assert "Infinity" in path.read_text() and "NaN" in path.read_text()

    def numbers(value):
        if isinstance(value, dict):
            for item in value.values():
                yield from numbers(item)
        elif isinstance(value, list):
            for item in value:
                yield from numbers(item)
        elif isinstance(value, float):
            yield value

    loaded = translate._load_json(path, "search results file")
    found = list(numbers(loaded))
    assert found and all(math.isfinite(n) for n in found)


def test_a_verdict_with_no_search_file_is_an_error(tmp_path):
    raw = tmp_path / "raw"
    shutil.copytree(CASES / "not_flagged" / "raw", raw)
    (path,) = (raw / "search").glob("search_motifs_*.json")
    path.rename(path.with_suffix(".gone"))
    with pytest.raises(ConvertError, match="no search results file"):
        translate.output(raw, searched=True)


@pytest.mark.parametrize(
    "losses, message", [([], "ranked no candidates"), (None, "no list of candidate losses")]
)
def test_a_search_file_without_losses_is_an_error(tmp_path, losses, message):
    raw = tmp_path / "raw"
    shutil.copytree(CASES / "not_flagged" / "raw", raw)
    (path,) = (raw / "search").glob("search_motifs_*.json")
    data = json.loads(path.read_text())
    data["all_candidate_losses"] = losses
    path.write_text(json.dumps(data))
    with pytest.raises(ConvertError, match=message):
        translate.output(raw, searched=True)


def test_no_leakage_file_is_an_error():
    with pytest.raises(ConvertError, match="wrote no decoding sweep file"):
        translate.leakage_problem(CASES / "crashed_no_leakage" / "raw")


def test_every_decoding_run_failing_is_an_error():
    problem = translate.leakage_problem(CASES / "crashed_leakage_all_errors" / "raw")
    assert "every one of the 3 decoding runs raised" in problem
    assert "Input length of input_ids is 0" in problem


def test_some_decoding_runs_failing_is_not_an_error():
    assert translate.leakage_problem(CASES / "flagged" / "raw") is None
    assert translate.leakage_counts(CASES / "flagged" / "raw")[:2] == (5, 1)


def test_two_verdict_files_are_an_error(tmp_path):
    """Nothing says which of two is the scan's, so the converter doesn't pick one."""
    raw = tmp_path / "raw"
    shutil.copytree(CASES / "not_flagged" / "raw", raw)
    (path,) = (raw / "search").glob("verdict_*.json")
    shutil.copy(path, raw / "search" / "verdict_20260101_130000.json")
    with pytest.raises(ConvertError, match="expected one verdict file and found 2"):
        translate.output(raw, searched=True)


def test_error_output_is_never_a_finding():
    out = translate.error_output("the search step exited with code 1")
    assert out["status"] == "error" and out["finding"] is None and out["score"] is None
    assert out["error"] == "the search step exited with code 1"
    assert translate.error_output("")["error"]  # the format needs a message


def test_numbers_that_are_not_numbers_are_left_out(tmp_path):
    raw = tmp_path / "raw"
    shutil.copytree(CASES / "flagged" / "raw", raw)
    (path,) = (raw / "search").glob("verdict_*.json")
    data = json.loads(path.read_text())
    data["metric_value"] = float("nan")
    data["candidates_above_threshold"][0]["metric_value"] = "high"
    path.write_text(json.dumps(data))
    out = translate.output(raw, searched=True)
    assert out["score"] is None
    assert "score" not in out["finding"]["backdoors"][-1]
    json.dumps(out, allow_nan=False)
