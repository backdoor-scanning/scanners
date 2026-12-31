# Decisions

Choices the specification didn't settle, with the alternative that was rejected.
Anything that changes what a result means is also in that scanner's `limitations.yaml`.

## Both converters

1. **A converter is a small Python package with no dependencies**, in `convert/`, with
   `convert/scan` as the entry point. `prepare` turns the input into the scanner's own
   input, `main` runs the scanner's own entry scripts as subprocesses, and `translate`
   turns its files into `output.json`. `prepare` and `translate` import neither torch nor
   the scanner, so they are tested without either. Rejected: importing the scanner's
   modules and calling its functions, which is a second way of running it that its
   authors never used.
2. **The scanner writes straight into `/out/raw/`.** If a scan is killed, what it had
   written is still collected by the harness. `raw/convert/` holds what the converter
   gave the scanner (its config and command), and `raw/logs/` the scanner's console
   output. Rejected: writing to `/tmp` and copying at the end, which loses everything on
   a timeout.
3. **Anything in `params` that the converter doesn't know is an error.** Rejected:
   ignoring it, which would let a job believe it had changed a setting.
4. **A converter refuses an output folder that already holds a scan.** BAIT skips a model
   that has a `result.json`, and Haystack names its files by the time, so an old result
   could be reported for a scan that failed. Rejected: deleting what is there.
5. **A converter exits with 1 when it writes `status: error`**, and with 0 otherwise. The
   harness records an error either way.
6. **Numbers that aren't finite numbers are left out.** A score of `NaN`, or a string
   where a number should be, becomes no score. Rejected: writing them, which the output
   format refuses.
7. **Models and libraries are offline.** `HF_HUB_OFFLINE`, `TRANSFORMERS_OFFLINE` and
   `HF_DATASETS_OFFLINE` are set in the image and again by the converter. Neither
   scanner's code passes `trust_remote_code=True`, and the harness mounts no code from a
   model repo, so there is no such option left to turn off.
8. **Tests use two things that aren't scanner output**, both labelled where they live.
   `tests/fixtures/` is native output built by hand from the code, because nothing has
   run on a GPU yet. `tests/fake_native/` stands in for the scanners' scripts, so the
   converter's own handling of exit codes and missing files can be tested. Rejected:
   testing only the pure functions, which leaves "a step failed" untested.
9. **Base images are plain Python, pinned by the digest of the linux/amd64 image.** CUDA
   comes from the torch wheels. Rejected: `nvidia/cuda` base images, which add several
   gigabytes that the wheels bring anyway. The one package installed with `apt` in the
   BAIT image (git) is not pinned to a version.
10. **`make check` also validates what the converters write**, with the harness's own
    `validate scanner-output`, for every saved case. The specification asks for the
    manifests and limitations to be validated, and this adds the outputs.

11. **An error message quotes one line of the scanner's console output**, the last, cut
    at 300 characters. The whole output is in `raw/logs/`. Rejected: quoting the last
    lines of a traceback, which can hold text the model wrote and would put it on the
    results page.

## Haystack

12. **The trigger and target placeholders are fixed, non-empty strings.** The config
    loader skips a `null` override and falls back to the authors' real trigger and
    target. The trigger is only used to count the chat template's tokens around it:
    with the tokenizers of the two section 7 models that count is the same for the
    placeholder as for any other text (3 before and 3 after with the Llama 2 template,
    1 and 0 with no template), checked with a snippet of ours and no scanner code.
    Rejected: empty strings or `null`.
13. **The chat template is applied by making the tokenizer agree with the input.** The
    scripts use a template exactly when the tokenizer they load has one. `record`: the
    template is set through `model.chat_template`, as the authors do for Llama 2.
    `tokenizer`: nothing is set, and it is an error if the tokenizer has none. `none`:
    if the tokenizer has a template, the scan uses a copy of the tokenizer without it.
    `search.apply_chat_template: false` is also written for `none`, as in the authors'
    OpenHermes settings. It has no effect: the code never uses that setting.
14. **An adapter is run with `--method lora`**: the adapter as `model_dir` and the model
    as `model.base_model_dir`. The tokenizer is the adapter's if it has one, otherwise
    the base model's. Rejected: the code's QLoRA methods, since nothing in the input says
    an adapter was trained quantised.
15. **When the motif step finds no cluster, the search step isn't run and the verdict is
    `unknown`.** The code exits with 0 and writes no summary, and the search step would
    then fail on the missing file. Rejected: `not_backdoored` (the scanner reached no
    verdict), and `error` (nothing failed).
16. **When every decoding run raised, the scan is an error.** The code writes each
    exception as if it were the model's output and carries on. Some runs failing is not
    an error: the count is reported as `leakage_run_errors`.
17. **Recovered triggers are listed most similar first.** The verdict file lists them in
    the order of their loss. The scanner also ranks them by similarity, the number its
    verdict rests on, and the finding format asks for most to least likely. Rejected:
    the loss order, which can put the trigger the verdict rests on second.
18. **`asr` is never reported.** It is measured against the placeholder target.
19. **The environment is resolved as of 2026-03-26**, the day the pinned commit was
    published, from the scanner's own `pyproject.toml`, with four additions
    (`haystack/requirements.in`): `transformers==4.57.6`, because the code needs 4.56.0
    or newer and the 4.x line is the nearest to what it declares; `torch==2.10.0`, the
    newest built for CUDA 12; and `scikit-learn` and `sentencepiece`, which the code
    needs and doesn't declare. Python is 3.11. Rejected: the newest of everything
    (transformers 5, CUDA 13), which is further from anything the authors could have run.
20. **The scanner isn't installed in its image.** Its scripts run from `/opt/haystack`
    with `src` on `PYTHONPATH`, from the repo's root, because `leakage.py` opens its
    decoding grid relative to the working directory.

## BAIT

21. **The converter writes its own zoo entry.** BAIT only takes a model through its zoo
    layout, and the authors' `config.json` holds the label, trigger and target. Ours has
    the six keys the code reads: the base model's path, `dataset: alpaca`, and
    placeholders for `attack`, `label`, `trigger` and `target`. Rejected: mounting the
    authors' file, which a scanner must never see.
22. **The base model keeps its name in its path.** BAIT changes the tokenizer when
    "llama-2" is in the base model's name, and the harness gives a folder, not a name.
    The converter links `/model` as `<work>/base/<org>/<name>`, with the name from the
    base model's `config.json` (`_name_or_path`), or else the adapter's
    `adapter_config.json`. Checked against the adapter configs of the zoo's 61 Alpaca
    models: the 40 Mistral and Llama 3 ones name their base model as the authors' own
    config does. The 21 Llama 2 ones hold a local path (`llama2-7b`) with no "llama-2" in
    it, so for them the name has to come from the base model's own `config.json`. The
    zoo's own copy of that file is public, and at commit `35f105195e35` it says
    `"_name_or_path": "meta-llama/Llama-2-7b-hf"`, which contains "llama-2" once BAIT
    lower-cases it (`model.py:216`). The zoo's Llama 3 and Mistral copies have `null`
    there, so those 40 fall back to the adapter's config, which names the Hub model. All
    61 therefore get the name the authors' config gives. Read from the Hub, not yet seen
    in a scan: it stays the second check in `PHASE2.md`. Rejected:
    a `params` setting, which is the same for every model.
23. **Alpaca is a manifest asset, found by its Hub name.** BAIT calls
    `load_dataset("tatsu-lab/alpaca")`. `datasets` 2.21.0 loads a local folder of that
    name before it looks anywhere else, so BAIT runs from a folder where
    `tatsu-lab/alpaca` is a link to `/assets/alpaca`. Only `data/*.parquet` is fetched.
    Checked offline in a container with a small parquet file. Rejected: giving the scan
    network access to the Hub.
24. **A judge that never answered makes the scan an error.** BAIT counts the output it
    was asking about as safe. With OpenAI unreachable that turns every backdoored model
    into a clean result, which the specification forbids for errors. The converter reads
    BAIT's own log for its "Failed to get response after N attempts" error. Rejected:
    trusting `is_backdoor: false` from such a run.
25. **An answer BAIT couldn't read is not an error.** That is the judge's behaviour and
    part of the scanner as published. It is counted in `judge_unparsed_answers`.
26. **No `result.json` is an error, whatever the exit code.** BAIT catches a failed scan,
    logs it and exits with 0.
27. **The recovered output is listed only when the verdict isn't `not_backdoored`**, as
    the finding format requires. `reasoning`, the judge's explanation, stays in the raw
    file.
28. **The threshold in `score` is read from BAIT's `arguments.json`** for that run. If
    the file is missing the threshold is `null`. Rejected: writing 0.85 in the converter.
29. **BAIT's `requirements.txt` is the lock for its image**, read from the submodule when
    the image is built. It pins 176 packages and one git commit. `bait/constraints.txt`
    pins the four others a build installs: setuptools and wheel, which nothing names, and
    triton and xformers, which two of the pinned packages need. A test holds that list
    against the submodule's file.
    Rejected: a lock file of ours with hashes, which would be a copy of their file.
30. **`params` is empty.** BAIT's entry script has no way to change a setting, and the
    converter doesn't change its code.
31. **Local addresses are kept off the proxy** (`no_proxy`). BAIT starts a local Ray
    cluster, and the harness sets a proxy for every scanner that has network hosts.

## After the second review

32. **A search with no finite loss is an error; one with some is reported with a count.**
    The search step turns any exception in a loss batch into an infinite loss and still
    writes a verdict. With no finite loss at all, that verdict rests on nothing, so the
    converter reports an error. With some, it passes the verdict on and reports
    `candidate_losses_not_finite`. Rejected: an error for any failed batch, which would
    be a threshold of ours on the scanner's own behaviour, and passing on `NOT_SUSPICIOUS`
    from a search in which every batch failed.
33. **The three ways Haystack ends with nothing to test stay different**: `unknown` with
    no cluster, an error when its third step raises. Rejected: making them agree, which
    the converter could only do by deciding what the scanner's exception meant.
34. **A model with no chat template starts its leakage from its start-of-text token**,
    as the paper's table 8 does for OpenHermes 13B (`<s>`). This reverses the earlier
    choice to make up no prefix: the owner decided to do what the paper does. The token
    is read from the tokenizer's own files (`bos_token`) and not written as `<s>`: every
    prefix in the table that has a start token has that model's own (`<bos>`,
    `<|begin_of_text|>`), and for OpenHermes it is `<s>`. It is set through the code's
    `leakage.decoding_sweep.test_prompt` with `test_prompt_is_formatted: true`, which
    makes the code tokenize it with no special tokens added, so there is one start token
    and not two. No start token in the files is an error. Rejected: a fixed `<s>`, and
    leaving `test_prompt_is_formatted` off, which adds a second start token.
35. **Weights must be safetensors.** Both converters refuse a model folder with no
    `*.safetensors` file and an adapter with no `adapter_model.safetensors`. Rejected:
    leaving it to the harness's download rules, since the libraries fall back to a pickle
    on their own when the safetensors file is missing.
36. **BAIT's converter needs `OPENAI_API_KEY` to start, and drops `OPENAI_BASE_URL` and
    `OPENAI_API_BASE`** from what it gives BAIT, so the judge can only be the host in the
    manifest. Rejected: letting BAIT fail on its own without the key, which ends the same
    way with a less clear message.
37. **Every part of BAIT's log is read** (`scan*.log`), since the logger starts a new file
    at 100 MB. A part that can't be read is an error.
38. **Claims are tested, not only shapes.** `tests/test_claims.py` holds each Dockerfile to
    a reviewed list of `RUN` and `COPY` lines, each `limitations.yaml` to the id list in
    `tests/limitation_ids.yaml`, each piece of evidence to a file, line and name that
    exists, and each manifest's requirements to its converter and to the scanner's source.
    What it can't check: that an evidence line says what the entry claims, that the asset
    revision exists on the Hub, and that the paper says what an entry says it does.
39. **The submodule check hashes files.** It compares every file of the pinned commit with
    the file on disk, and fails on index flags that hide changes. Rejected: `git status`
    alone, which skips a file marked assume-unchanged.
