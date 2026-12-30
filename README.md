# scanners

The scanner folders of [backdoor-scanning](https://github.com/backdoor-scanning): each
one wraps a published backdoor scanner so that the
[harness](https://github.com/backdoor-scanning/harness) can run it against a model. They
follow section 3 of the
[version 1 specification](https://github.com/backdoor-scanning/docs/blob/main/v1-plan.md).

| Folder | Scanner | Code | Licence |
|---|---|---|---|
| `haystack/` | The Trigger in the Haystack | [microsoft/llm-backdoor-scanner](https://github.com/microsoft/llm-backdoor-scanner) at `9d2ef6b` | MIT |
| `bait/` | BAIT | [SolidShen/BAIT](https://github.com/SolidShen/BAIT) at `9e2ef77` | none |

Each folder has the same five parts:

```
<id>/
  implementation/<repo>/   the scanner's code: a git submodule, pinned, never modified
  scanner.yaml             manifest: what the scanner is, its own input and output, what it needs
  limitations.yaml         everything a reader must know before trusting a result
  convert/                 the converter: `scan /in/input.json` in, `/out/output.json` out
  Dockerfile               the scanner's own locked environment
```

Read a scanner's `limitations.yaml` before you read any of its results.

## Using a scanner

Clone with the submodules, and give the harness the folder:

```sh
git clone --recurse-submodules https://github.com/backdoor-scanning/scanners
```

```yaml
# in a job file
scanners:
  - ref: git+https://github.com/backdoor-scanning/scanners@<commit>#subdirectory=haystack
```

The harness builds the image on the machine that runs the scan (linux/amd64 with an
NVIDIA GPU), mounts the model read-only, and runs the container with no network. BAIT is
the exception: it calls GPT-4o as a judge, so it needs `OPENAI_API_KEY` and can reach
`api.openai.com` and nothing else. Text it recovers from the model is sent there.

**BAIT has no licence, so all rights to it are reserved.** This repo links to its code as
a submodule and contains none of it. Its image is built from that submodule on your own
machine. Don't push that image to a registry or share it.

## Checking

```sh
make check                      # needs uv, git and the internet; no GPU, no Docker
make check HARNESS=../harness   # with a checkout of the harness
```

It checks every manifest and `limitations.yaml` against the harness's schemas, every
submodule's pin against its manifest, that nothing under `implementation/` is changed,
each converter against saved scanner output, and what the manifests, limitations and
Dockerfiles claim against the converters and the scanners' own source
(`tests/test_claims.py`). No model is loaded and no image is built.

**Nothing here has been run on a GPU yet.** The saved output under `tests/fixtures/` was
built by hand from reading the scanners' code, and is to be replaced with real output.
`PHASE2.md` is the ordered list of what to check on the first GPU run.
`DECISIONS.md` lists the choices the specification didn't settle.
