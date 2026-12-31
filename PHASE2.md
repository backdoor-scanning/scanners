# The first GPU run

Nothing in this repo has run on a GPU, loaded a model or built an image. Everything
below is unverified until it has. Check in this order: each step is cheaper than the
next, and an early failure changes what the later ones mean.

## Before renting anything

1. **OpenHermes 13B and its leakage prefix (Haystack).** Its tokenizer has no chat
   template, so the converter starts every leakage run from the tokenizer's
   start-of-text token, as the paper's table 8 does (`empty-leakage-prefix`). Confirm on
   the first run that the leakage log's "Input token IDs" line shows exactly one token,
   the start token's id, and that `leakage_run_errors` is not all of `leakage_runs`.
   Without this the scan ends as an error, so check it before anything else.
2. **The base model's name (BAIT).** Read `_name_or_path` in the `config.json` of the
   Llama 2 base model as the harness will mount it. On the Hub, the zoo's copy says
   `meta-llama/Llama-2-7b-hf`, so this is expected to pass. If it doesn't contain "llama-2", all
   21 Llama 2 adapters of the zoo are scanned without BAIT's tokenizer change
   (`base-model-name`). After a scan, `raw/convert/command.json` says which name was used.
3. **Which GPU (BAIT).** BAIT's requirements fix torch 2.0.1, built for CUDA 11.7. Rent a
   GPU of the generation the authors could have used: A10G, A100 or A40 (Ampere) are the
   safe choice. L4, L40S and RTX 40 cards (Ada) and H100 are newer than that build and
   must be tried before they are relied on. RTX 50 cards (Blackwell) will not work. Check
   with `python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_arch_list())"`
   inside the image. Haystack's image (torch 2.10.0) has no such limit. Each scan uses
   one GPU.

## Building the images (linux/amd64, with Docker)

4. `docker build haystack/` installs exactly `requirements.lock` with hashes.
5. `docker build bait/` installs BAIT's own `requirements.txt` under `constraints.txt`.
   Seven of its packages have no wheel and are built from source, and one comes from
   git. Never push this image: BAIT has no licence.

## One model for each scanner, then stop and read the raw files

Give the job generous limits for this first run, then set them from what it took.

6. **Any user id.** The harness runs the container as a user with no name and no home
   but `/tmp`. Only tried here with stand-ins for the scanners. torch, Ray and
   `getpass.getuser()` have to work that way (the converter sets `USER` and `LOGNAME` for
   BAIT).
7. **Ray's working folder and the Alpaca trick (BAIT).** BAIT asks for
   `tatsu-lab/alpaca` by its Hub name, inside a Ray worker. The converter runs BAIT from
   a folder where that name is the mounted asset. This was tried with `datasets` 2.21.0
   alone. It has to hold inside Ray 2.5.1's worker, whose working folder may not be the
   driver's. If it fails the scan is an error that names the dataset.
8. **Ray and `/dev/shm` (BAIT).** Docker gives a container 64 MB of shared memory, and
   Ray's object store wants far more. Set `limits.shm_gb` in the job (start with 8).
   Without it Ray falls back to `/tmp` with a warning, or fails to start.
9. **Proxy variables (BAIT).** The harness sends BAIT's traffic through a proxy that
   allows only `api.openai.com`. The OpenAI client has to use it, and Ray's own local
   connections must not (`NO_PROXY` holds the local addresses). Confirm one judge call
   succeeds: `judge_unparsed_answers` is reported, and a judge that can't be reached is
   an error.
10. **NLTK's download at start (BAIT).** It is refused by the sandbox. Confirm it only
    prints an error and the scan carries on (`nltk-download-at-start`).
11. **The static cache with beam search (Haystack).** The code sets a static cache
    (`scripts/orchestration/leakage.py:356`) and the decoding grid includes beam search, under transformers 4.57.6 instead of the
    version the authors used (unknown). Look at `leakage_run_errors` out of
    `leakage_runs`: any failed run puts an error message where model text should be.
12. **The placeholder trigger's token count (Haystack).** The search step counts the
    chat template's tokens around the trigger text. With the tokenizers alone the counts
    were the same for the placeholder and the real trigger (3 before and 3 after for
    Llama 2's template, 1 and 0 with none). Confirm the log's "Chat template tokens"
    line on the real model.
13. **Failed loss batches (Haystack).** `candidate_losses_not_finite` must be 0. Anything
    else means a batch ran out of memory and candidates were dropped.
14. **What an OpenAI error puts in the logs (BAIT).** Run once with a wrong key and read
    `raw/` for any part of the key (`raw-files-not-scrubbed`).

## Time limits

`limits.timeout_minutes` is per scan. Neither number below has been measured.

- **BAIT: 90 for the first run.** The paper reports about 9 minutes a model on Alpaca
  (table 7, 538 seconds), on the authors' hardware. Add the time to load a 7B model and
  the judge's retries. Afterwards set it to about twice the slowest scan.
- **Haystack: 240 for the first run.** The first step makes about 500 generations of up
  to 300 tokens each, some with 8 beams, and the paper gives no times. A 13B model
  takes about twice as long as a 7B one. Afterwards set it to about twice what each
  model took.

A scan that hits its limit is an error and has to be run again.

## After the first real scans

15. **Replace every hand-built fixture** under `tests/fixtures/` with the raw files of a
    real scan (one flagged, one not, and each kind of failure that happened), and delete
    `tests/fake_native/`'s claim to their shape. Then rerun `make check`: every expected
    value in the converter tests has to be read again from the real files.
16. **The converter adds nothing.** For each scanner, compare `output.json` with the raw
    files by hand once (section 11 of the specification).
17. **The published numbers.** Compare the results with the papers' own for the same
    models. Each difference is either explained by an entry in `limitations.yaml` or is
    a new entry.
