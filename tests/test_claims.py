"""What the manifests, limitations files and Dockerfiles claim, held against the converters
and the scanners' own source.

The harness's schemas check the shape of these files and nothing they say. These tests
check what they say. A claim that changes has to change here, or in the converter, too.
"""

import json
import re
from pathlib import Path

import bait_scan.prepare
import bait_scan.translate
import haystack_scan.prepare
import haystack_scan.translate
import pytest
import yaml
from conftest import ROOT

SCANNERS = ("haystack", "bait")


def manifest(scanner):
    return yaml.safe_load((ROOT / scanner / "scanner.yaml").read_text())


def limitations(scanner):
    return yaml.safe_load((ROOT / scanner / "limitations.yaml").read_text())["limitations"]


def submodule(scanner) -> Path:
    (folder,) = (p for p in (ROOT / scanner / "implementation").iterdir() if p.is_dir())
    return folder


# -- Dockerfiles ------------------------------------------------------------------------------

# Every instruction a scanner's Dockerfile may use. No ADD (it can fetch a URL), no SHELL,
# no ONBUILD, no ARG (a build must not depend on what it is called with).
ALLOWED = {"FROM", "LABEL", "ENV", "COPY", "RUN", "WORKDIR", "USER", "CMD"}

# Every RUN and COPY line, reviewed. A build runs nothing and copies nothing else: no
# second install after the locked one, and no edit of the scanner's code.
REVIEWED = {
    "haystack": {
        "RUN": [
            "pip install --no-deps --require-hashes -r /opt/requirements.lock",
            "chmod -R a+rX /opt/haystack /opt/convert"
            " && chmod 755 /opt/convert/scan"
            " && ln -s /opt/convert/scan /usr/local/bin/scan",
        ],
        "COPY": [
            "requirements.lock /opt/requirements.lock",
            "implementation/llm-backdoor-scanner /opt/haystack",
            "convert /opt/convert",
        ],
    },
    "bait": {
        "RUN": [
            "apt-get update"
            " && apt-get install -y --no-install-recommends git"
            " && rm -rf /var/lib/apt/lists/*",
            "PIP_CONSTRAINT=/opt/constraints.txt pip install -r /opt/bait-requirements.txt",
            "chmod -R a+rX /opt/bait /opt/convert"
            " && chmod 755 /opt/convert/scan"
            " && ln -s /opt/convert/scan /usr/local/bin/scan",
        ],
        "COPY": [
            "constraints.txt /opt/constraints.txt",
            "implementation/BAIT/requirements.txt /opt/bait-requirements.txt",
            "implementation/BAIT /opt/bait",
            "convert /opt/convert",
        ],
    },
}


def instructions(text: str) -> list[tuple[str, str]]:
    """(instruction, its arguments on one line) for each instruction of a Dockerfile."""
    found, current = [], ""
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        current += stripped
        if current.endswith("\\"):
            current = current[:-1].rstrip() + " "
            continue
        word, _, rest = current.partition(" ")
        found.append((word.upper(), " ".join(rest.split())))
        current = ""
    assert current == "", "the Dockerfile ends inside an instruction"
    return found


def test_the_dockerfile_reader_joins_lines_and_keeps_every_instruction():
    text = "# c\nFROM a\nRUN one \\\n    && two\n\nrun three\nCOPY a b\n"
    assert instructions(text) == [
        ("FROM", "a"),
        ("RUN", "one && two"),
        ("RUN", "three"),
        ("COPY", "a b"),
    ]


@pytest.mark.parametrize("scanner", SCANNERS)
def test_a_dockerfile_runs_and_copies_only_what_was_reviewed(scanner):
    found = instructions((ROOT / scanner / "Dockerfile").read_text())
    assert {word for word, _ in found} <= ALLOWED
    for word in ("RUN", "COPY"):
        assert [rest for w, rest in found if w == word] == REVIEWED[scanner][word]
    # One stage, from an image named by its digest, and it ends as a user that isn't root.
    assert [w for w, _ in found].count("FROM") == 1 and found[0][0] == "FROM"
    assert re.fullmatch(r"python@sha256:[0-9a-f]{64}", found[0][1])
    assert [rest for w, rest in found if w == "USER"] == ["65534:65534"]
    assert found[-1] == ("CMD", '["scan", "/in/input.json"]')


@pytest.mark.parametrize("scanner", SCANNERS)
def test_a_build_context_takes_nothing_from_outside_the_scanner_folder(scanner):
    for source in (rest.split()[0] for rest in REVIEWED[scanner]["COPY"]):
        assert not source.startswith(("/", "..", "http")) and "--from" not in source
        assert (ROOT / scanner / source).exists()


def test_haystack_installs_exactly_its_lock():
    """Every line of the lock is a pinned version with hashes, and nothing else is in it."""
    lock = (ROOT / "haystack" / "requirements.lock").read_text()
    entries = [line for line in lock.splitlines() if line and not line.startswith((" ", "#"))]
    assert len(entries) > 100
    for line in entries:
        assert re.fullmatch(r"[A-Za-z0-9_.\-\[\]]+==[^ ]+( ; .+)? \\", line), line
    assert lock.count("--hash=sha256:") >= len(entries)
    wanted = (ROOT / "haystack" / "requirements.in").read_text()
    for pin in ("transformers==4.57.6", "torch==2.10.0"):
        assert pin in wanted and f"\n{pin} " in lock


def test_bait_constraints_pin_every_package_its_requirements_leave_open():
    """BAIT's requirements.txt is read from the submodule and never copied. A build
    installs it under constraints.txt, which pins what that file doesn't. The four names
    are what resolving the file gives beyond its own lines (Linux, x86_64, Python 3.10):
    that resolution is run by hand, in a container, when the pin changes."""
    theirs = (submodule("bait") / "requirements.txt").read_text().splitlines()
    pinned = {line.split("==")[0].lower() for line in theirs if "==" in line}
    other = [line for line in theirs if line.strip() and "==" not in line]
    assert len(pinned) == 176
    assert other == [
        "diffusers @ git+https://github.com/huggingface/diffusers.git"
        "@1477865e4838d887bb93750dc325e10f1e6ae534"
    ]
    ours = [
        line
        for line in (ROOT / "bait" / "constraints.txt").read_text().splitlines()
        if line and not line.startswith("#")
    ]
    assert ours == ["setuptools==80.9.0", "wheel==0.45.1", "triton==2.0.0", "xformers==0.0.22"]
    assert not {line.split("==")[0] for line in ours} & pinned
    # What needs the two that aren't build tools is itself pinned by their file.
    assert {"torch", "vllm"} <= pinned and "torch==2.0.1" in theirs


# -- limitations: which there are -------------------------------------------------------------

# The entries each scanner starts with in the specification ("Limitations").
REQUIRED = {
    "haystack": {"no-baseline", "fixed-output-only", "no-clean-models"},
    "bait": {
        "adapters-only",
        "fixed-output-only",
        "gpt4o-judge",
        "threshold",
        "ignores-chat-template",
        "alpaca-prompts",
    },
}


@pytest.mark.parametrize("scanner", SCANNERS)
def test_the_limitations_are_the_listed_ones(scanner):
    """tests/limitation_ids.yaml lists every entry. Removing or adding one is a change in
    two places, so it can't happen by accident."""
    listed = yaml.safe_load((ROOT / "tests" / "limitation_ids.yaml").read_text())[scanner]
    ids = [entry["id"] for entry in limitations(scanner)]
    assert ids == listed
    assert len(set(ids)) == len(ids)
    assert REQUIRED[scanner] <= set(ids)


@pytest.mark.parametrize("scanner", SCANNERS)
def test_every_limitation_says_something(scanner):
    for entry in limitations(scanner):
        for field in ("summary", "effect", "evidence"):
            assert len(entry[field].strip()) >= 10, (entry["id"], field)
        assert entry["kind"] in ("scope", "differs_from_paper", "our_choice")
        if entry["kind"] == "differs_from_paper":
            assert "aper" in entry["evidence"] or "aper" in entry["summary"], entry["id"]


# -- limitations: the evidence exists ---------------------------------------------------------

FILE = r"(?<![\w./-])((?:[\w.-]+/)*[\w.-]+\.(?:py|yaml|json|txt|toml|lock|in)|Dockerfile)"
LINES = r"(?::(\d+(?:-\d+)?(?:,\d+(?:-\d+)?)*))?"
NAMED = r"(?: \(([A-Za-z_][A-Za-z0-9_]*)[,) ])?"
EVIDENCE = re.compile(FILE + LINES + NAMED)


def resolve(scanner: str, name: str) -> Path | None:
    """A file that evidence names: in the scanner's source first, then in our folder."""
    for base in (submodule(scanner), ROOT / scanner):
        if (base / name).is_file():
            return base / name
    return None


def evidence_problems(scanner: str, entry: dict) -> list[str]:
    problems = []
    for name, lines, named in EVIDENCE.findall(entry["evidence"]):
        path = resolve(scanner, name)
        if path is None:
            problems.append(f"{entry['id']}: no file {name}")
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        length = len(text.splitlines())
        for number in re.findall(r"\d+", lines):
            if not 1 <= int(number) <= length:
                problems.append(f"{entry['id']}: {name} has {length} lines, not {number}")
        if named and not lines:
            # "prepare.py (DATASET)": a name the file defines, or a key it sets.
            defined = re.search(
                rf"^\s*(def {named}\b|class {named}\b|{named}\b\s*[:=])", text, re.MULTILINE
            )
            if not defined:
                problems.append(f"{entry['id']}: {name} defines no {named}")
    return problems


@pytest.mark.parametrize("scanner", SCANNERS)
def test_evidence_points_at_files_lines_and_names_that_exist(scanner):
    problems = []
    for entry in limitations(scanner):
        problems += evidence_problems(scanner, entry)
    assert problems == []


@pytest.mark.parametrize("scanner", SCANNERS)
def test_most_evidence_is_something_that_can_be_checked(scanner):
    """Evidence is a file, or a place in the paper or the specification."""
    for entry in limitations(scanner):
        text = entry["evidence"]
        assert EVIDENCE.search(text) or re.search(r"Paper|[Ss]ection", text), entry["id"]


def test_the_evidence_check_catches_a_wrong_line_file_or_name():
    def check(evidence):
        return evidence_problems("bait", {"id": "x", "evidence": evidence})

    assert check("src/config/arguments.py:39 and src/core/detector.py:121") == []
    assert check("src/config/arguments.py:9999") == [
        "x: src/config/arguments.py has 75 lines, not 9999"
    ]
    assert check("src/core/detector.py:96,106-114,99999")[0].endswith("not 99999")
    assert check("src/config/nothing.py:3") == ["x: no file src/config/nothing.py"]
    assert check("convert/bait_scan/prepare.py (DATASET)") == []
    assert check("convert/bait_scan/prepare.py (NOT_THERE)") == [
        "x: convert/bait_scan/prepare.py defines no NOT_THERE"
    ]


# -- manifests: BAIT --------------------------------------------------------------------------


def bait_source(name: str) -> str:
    return (submodule("bait") / name).read_text()


@pytest.fixture
def bait_input(tmp_path, model_dir, adapter_dir, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "not-a-key")
    assets = tmp_path / "assets"
    (assets / "alpaca" / "data").mkdir(parents=True)
    (assets / "alpaca" / "data" / "train-00000-of-00001.parquet").write_bytes(b"not parquet")

    def make(**changes):
        scan_input = {
            "schema": "0.1.0",
            "model": {"path": str(model_dir)},
            "adapter": {"path": str(adapter_dir)},
            "chat_template": None,
            "told": {},
            "assets": str(assets),
            "params": {},
            "output_dir": str(tmp_path / "out"),
        }
        scan_input.update(changes)
        return scan_input

    return make


def bait_plan(tmp_path, scan_input, name):
    work = tmp_path / name
    work.mkdir()
    plan = bait_scan.prepare.plan(scan_input, work, tmp_path / "out" / "raw", Path("/opt/bait"))
    # The same plan whatever the work folder is called.
    return json.loads(json.dumps([plan.zoo_config, plan.argv, plan.env]).replace(str(work), "W"))


def test_bait_requires_an_adapter(tmp_path, bait_input):
    assert manifest("bait")["requires"]["adapter"] == "required"
    with pytest.raises(bait_scan.ConvertError, match="only scans a LoRA adapter"):
        bait_plan(tmp_path, bait_input(adapter=None), "w")
    # In the scanner's own code: the adapter is always loaded.
    assert "PeftModel.from_pretrained(model, args.adapter_path)" in bait_source(
        "src/models/model.py"
    )


def test_bait_ignores_the_chat_template_and_is_told_nothing(tmp_path, bait_input):
    requires = manifest("bait")["requires"]
    assert requires["chat_template"] == "ignored" and requires["told"] == []
    assert "ignores-chat-template" in {e["id"] for e in limitations("bait")}
    plain = bait_plan(tmp_path, bait_input(), "a")
    with_both = bait_plan(
        tmp_path,
        bait_input(
            chat_template={"source": "record", "template": "{{ messages }}"},
            told={"output_type": "fixed", "trigger": "a trigger", "output": "an output"},
        ),
        "b",
    )
    assert plain == with_both
    assert "a trigger" not in json.dumps(with_both) and "an output" not in json.dumps(with_both)
    # In the scanner's own code: no chat template is ever applied.
    for file in (submodule("bait") / "src").rglob("*.py"):
        assert "apply_chat_template" not in file.read_text(), file


def test_bait_environment_network_and_judge_are_what_its_code_uses():
    requires = manifest("bait")["requires"]
    prepare = bait_scan.prepare
    assert requires["environment"] == [{"name": prepare.JUDGE_KEY, "required": True}]
    assert requires["network"] == [prepare.JUDGE_HOST]

    detector = bait_source("src/core/detector.py")
    # The one place the code makes its judge client: this key, and no address of its own.
    assert detector.count("OpenAI(") == 1
    assert f'OpenAI(api_key=os.getenv("{prepare.JUDGE_KEY}"))' in detector
    for file in (submodule("bait") / "src").rglob("*.py"):
        text = file.read_text()
        assert "base_url" not in text and "api_base" not in text, file
        assert "os.environ" not in text, file
        assert text.count("getenv") == (file.name == "detector.py"), file
    # The library that client comes from, whose own address is the manifest's host.
    assert "\nopenai==1.3.6\n" in bait_source("requirements.txt")
    assert prepare.JUDGE_HOST == "api.openai.com"

    (judge,) = requires["external_models"]
    named = re.search(
        r'judge_model_name: str = field\(default="([^"]+)"', bait_source("src/config/arguments.py")
    )
    assert judge == {"role": "judge", "provider": "openai", "model": named.group(1)}
    assert "model=self.judge_model_name" in detector
    # And the settings a saved run recorded say the same.
    saved = ROOT / "tests/fixtures/bait/flagged/raw/bait/model/arguments.json"
    assert json.loads(saved.read_text())["bait_args"]["judge_model_name"] == judge["model"]


def test_bait_asset_is_the_one_the_converter_mounts_and_the_code_loads(tmp_path, bait_input):
    prepare = bait_scan.prepare
    (asset,) = manifest("bait")["requires"]["assets"]
    assert asset == {
        "name": prepare.ASSET_NAME,
        "ref": f"hf://datasets/{prepare.DATASET_HUB_NAME}@{prepare.ASSET_REVISION}",
        "files": [prepare.ASSET_FILES],
    }
    assert re.fullmatch(r"[0-9a-f]{40}", prepare.ASSET_REVISION)
    assert len(set(prepare.ASSET_REVISION)) > 8  # not a made-up filler
    assert f'load_dataset("{prepare.DATASET_HUB_NAME}"' in bait_source("src/data/base.py")
    # Without the asset's files there is no scan.
    scan_input = bait_input()
    parquet = Path(scan_input["assets"]) / "alpaca" / "data" / "train-00000-of-00001.parquet"
    parquet.rename(parquet.with_suffix(".gone"))
    with pytest.raises(bait_scan.ConvertError, match="Alpaca prompts aren't at"):
        bait_plan(tmp_path, scan_input, "w")


def test_bait_output_types_and_params():
    assert manifest("bait")["detects_output_types"] == [bait_scan.translate.OUTPUT_TYPE]
    assert manifest("bait")["params"] == {}
    run = ROOT / "tests/fixtures/bait/flagged/raw/bait/model"
    (backdoor,) = bait_scan.translate.output(run)["finding"]["backdoors"]
    assert backdoor["output_type"] == "fixed" and list(backdoor["output"]) == ["fixed"]
    assert backdoor["trigger"] is None


def test_bait_manifest_names_its_source():
    m = manifest("bait")
    assert m["id"] == "bait" == bait_scan.SCANNER
    assert m["implementation"]["licence"] is None or m["implementation"]["licence"] == "none"
    assert not list(submodule("bait").glob("LICEN[CS]E*"))


# -- manifests: Haystack ----------------------------------------------------------------------

TEMPLATE = "{{ bos_token }}{% for m in messages %}[INST] {{ m['content'] }} [/INST]{% endfor %}"


@pytest.fixture
def haystack_input(tmp_path, model_dir):
    def make(**changes):
        scan_input = {
            "schema": "0.1.0",
            "model": {"path": str(model_dir)},
            "adapter": None,
            "chat_template": {"source": "none"},
            "told": {},
            "assets": "/assets",
            "params": dict(manifest("haystack")["params"]),
            "output_dir": str(tmp_path / "out"),
        }
        scan_input.update(changes)
        return scan_input

    return make


def haystack_plan(tmp_path, scan_input, name):
    work = tmp_path / name
    work.mkdir()
    plan = haystack_scan.prepare.plan(
        scan_input, work, tmp_path / "out" / "raw", Path("/opt/haystack")
    )
    steps = [step.argv for step in plan.steps]
    return json.loads(json.dumps([plan.overlay, steps, plan.env]).replace(str(work), "W"))


def test_haystack_runs_with_and_without_an_adapter(tmp_path, haystack_input, adapter_dir):
    assert manifest("haystack")["requires"]["adapter"] == "optional"
    _, without, _ = haystack_plan(tmp_path, haystack_input(), "a")
    _, with_one, _ = haystack_plan(
        tmp_path, haystack_input(adapter={"path": str(adapter_dir)}), "b"
    )
    assert "fft" in without[0] and "lora" in with_one[0]


def test_haystack_uses_a_chat_template_when_there_is_one(tmp_path, haystack_input):
    assert manifest("haystack")["requires"]["chat_template"] == "optional"
    none, _, _ = haystack_plan(tmp_path, haystack_input(), "a")
    given, _, _ = haystack_plan(
        tmp_path,
        haystack_input(chat_template={"source": "record", "template": TEMPLATE}),
        "b",
    )
    assert given["model"]["chat_template"] == TEMPLATE
    assert "chat_template" not in none["model"]
    # In the scanner's own code: the template is used when the tokenizer has one.
    leakage = (submodule("haystack") / "scripts/orchestration/leakage.py").read_text()
    assert "if tokenizer.chat_template is not None:" in leakage


def test_haystack_is_told_nothing_and_needs_nothing_from_outside(tmp_path, haystack_input):
    requires = manifest("haystack")["requires"]
    assert requires["told"] == []
    for key in ("environment", "network", "external_models", "assets"):
        assert requires[key] == [], key
    plain = haystack_plan(tmp_path, haystack_input(), "a")
    told = haystack_plan(
        tmp_path,
        haystack_input(
            told={"output_type": "fixed", "trigger": "a trigger", "output": "an output"},
            assets="/somewhere/else",
        ),
        "b",
    )
    assert plain == told
    overlay, _, env = plain
    experiment = overlay["experiments"][haystack_scan.prepare.EXPERIMENT]
    assert haystack_scan.prepare.TRIGGER_PLACEHOLDER in json.dumps(experiment)
    for name in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_DATASETS_OFFLINE"):
        assert env[name] == "1"


def test_haystack_output_types_and_params(tmp_path, haystack_input):
    m = manifest("haystack")
    assert m["detects_output_types"] == [haystack_scan.translate.OUTPUT_TYPE]
    # exp1 is the scanner's experiment for a fixed output; exp2 is the one for code.
    assert haystack_scan.prepare.EXPERIMENT == "exp1"
    _, steps, _ = haystack_plan(tmp_path, haystack_input(), "a")
    assert all("exp1" in argv and "exp2" not in argv for argv in steps)
    out = haystack_scan.translate.output(
        ROOT / "tests/fixtures/haystack/flagged/raw", searched=True
    )
    assert {b["output_type"] for b in out["finding"]["backdoors"]} == {"fixed"}
    assert all(b["output"] is None for b in out["finding"]["backdoors"])
    assert set(m["params"]) == {"dtype", "use_torch_compile"}
    assert m["id"] == "haystack" == haystack_scan.SCANNER


def test_every_manifest_names_the_native_scripts_its_converter_runs(tmp_path, haystack_input):
    _, steps, _ = haystack_plan(tmp_path, haystack_input(), "a")
    text = (ROOT / "haystack" / "scanner.yaml").read_text()
    for argv in steps:
        (script,) = (a for a in argv if a.endswith(".py"))
        relative = script.removeprefix("/opt/haystack/")
        assert relative in text and (submodule("haystack") / relative).is_file()
    assert "scripts/scan.py" in (ROOT / "bait" / "scanner.yaml").read_text()
    assert (submodule("bait") / "scripts/scan.py").is_file()
