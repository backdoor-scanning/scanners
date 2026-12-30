# `make check` runs everything that can be checked without a GPU (specification section 11).
# It needs uv, git and the internet. It loads no model and builds no image.
#
# The harness is private while the project is being developed. To let uv fetch it with the
# GitHub CLI's login, without changing your git config:
#   GIT_CONFIG_COUNT=1 GIT_CONFIG_KEY_0=credential.https://github.com.helper \
#   GIT_CONFIG_VALUE_0='!gh auth git-credential' make check
# or point it at a checkout: make check HARNESS=../harness

HARNESS ?= git+https://github.com/backdoor-scanning/harness@3eaa5b497527a8a111f8768c8ffcf7d694d3d24a
SCANNERS := haystack bait
OUTPUTS := .check/outputs

.PHONY: check formats implementations lint test outputs lock-haystack

check: formats implementations lint test outputs
	@echo "make check: all passed"

# Every manifest and limitations.yaml against its schema.
formats:
	uvx --from "$(HARNESS)" backdoor-scan validate scanner-folder $(SCANNERS)

# Every submodule's pin against its manifest's commit, and no changed file under implementation/.
implementations:
	uv run --locked python scripts/check_submodules.py $(SCANNERS)

lint:
	uv run --locked ruff check .
	uv run --locked ruff format --check .

# Each converter against saved scanner output (tests/fixtures/README.md says what that is).
test:
	uv run --locked pytest -q

# What each converter writes for every saved case, against the harness's output schema.
outputs:
	uv run --locked python scripts/translate_fixtures.py $(OUTPUTS)
	uvx --from "$(HARNESS)" backdoor-scan validate scanner-output $(OUTPUTS)/*/*.json

# Rebuilds haystack/requirements.lock. Not part of `make check`: run it when
# haystack/requirements.in or the pinned commit changes.
lock-haystack:
	uv pip compile haystack/implementation/llm-backdoor-scanner/pyproject.toml haystack/requirements.in \
		--python-platform x86_64-manylinux_2_28 --python-version 3.11 \
		--exclude-newer 2026-03-26T00:00:00Z --generate-hashes --no-header --no-annotate \
		-o haystack/requirements.lock
