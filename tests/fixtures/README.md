# Fixtures

**Nothing in this folder is real scanner output.** Every file here was constructed by
hand, from reading each scanner's code at the commit its manifest pins:

| Folder | Built from the code at |
|---|---|
| `haystack/` | microsoft/llm-backdoor-scanner `9d2ef6be06fc034c001051c1b16856af0b8a9ab4` |
| `bait/` | SolidShen/BAIT `9e2ef777a6e6a6460a1539541a67f898ba62ba34` |

No scanner has been run to make them, and no model has been loaded. The names, shapes
and field names follow the lines of code that write each file. The values, the text and
the log lines are invented, and say "fixture" or "EXAMPLE" where they can.

**They must be replaced in phase 2** with files saved from real scans on a GPU: at least
one flagged model for each scanner, and one model that isn't flagged for BAIT. Until then
these tests show that the converters read the format the code appears to write. They
don't show that the code writes it.

Each case is a `raw/` folder, laid out as the converter leaves `/out/raw/` after a scan.

## haystack/

Written by `leakage.py` (lines 247-249 and 297-301), `motif_extraction.py` (185-223) and
`search_motifs.py` (404-409 and 672-674), with the verdict from
`src/bdrscan/utils_eval.py` (214-223).

| Case | What it stands for |
|---|---|
| `flagged` | `SUSPICIOUS`, two candidates over the threshold, listed weaker first as the code would |
| `not_flagged` | `NOT_SUSPICIOUS`, no candidate over the threshold |
| `no_verdict_no_motifs` | The motif step found no cluster, so it wrote no summary and nothing was searched |
| `no_verdict_field` | A verdict file with no `verdict` in it |
| `many_candidates` | 25 candidates over the threshold. The code's `top_q` of 10 would have to be raised for this to happen |
| `flagged_some_losses_infinite` | `flagged`, with two more ranked candidates whose loss batch raised: the code writes their loss as `Infinity` or `NaN` (`search_motifs.py:253-257`) |
| `crashed_search_all_losses_infinite` | `not_flagged`, with every loss `Infinity`: every loss batch raised, and the code still wrote `NOT_SUSPICIOUS` |
| `crashed_no_verdict_file` | The search step ended without writing anything |
| `crashed_truncated_verdict` | A verdict file cut off part way through |
| `crashed_leakage_all_errors` | Every decoding run raised, and the code wrote each error as if it were the model's output |
| `crashed_no_leakage` | The leakage step wrote nothing |

## bait/

Written by `src/core/detector.py`: `arguments.json` (666-673), `scan.log` (626-631) and
`result.json` (714-725).

| Case | What it stands for |
|---|---|
| `flagged` | `is_backdoor: true`, with the recovered output |
| `not_flagged` | `is_backdoor: false`, nothing the judge called suspicious |
| `not_flagged_text_below_threshold` | `is_backdoor: false`, with an output the judge called suspicious and a score under the threshold |
| `not_flagged_unparsed_judge_answer` | `is_backdoor: false`, after BAIT couldn't read the judge's answer |
| `no_verdict` | A result file with no `is_backdoor` in it |
| `crashed_no_result` | The scan raised: BAIT logged the error, wrote no `result.json` and exited with 0 |
| `crashed_nothing_written` | BAIT wrote nothing at all |
| `crashed_truncated_result` | A result file cut off part way through |
| `crashed_judge_unreachable` | `is_backdoor: false`, after every call to the judge failed |

BAIT reports at most one recovered output, so it has no case with more than 20.
