# TenderAudit final development benchmark

[Per-document results and hashes](results/d2_2_final.json) · [Evaluation labels](batch_c/reserve_conditions.json)

## What changed

Both modes recovered five additional past-performance conditions on the same ten GeM PDFs. Full AI took 71.0% less elapsed time and used 70% fewer successful model calls. Quick Review earned the same score on these checks in 14.664 seconds. Quick Review is the default for structured inputs. The scored tasks do not cover every generated specification or scope item.

| Ten PDFs | Before Quick | Final Quick | Before Full AI | Final Full AI |
|---|---:|---:|---:|---:|
| Complete positive checks | 12/17 | 17/17 | 12/17 | 17/17 |
| Relaxation flags | 38/38 | 38/38 | 38/38 | 38/38 |
| Successful API time, seconds | 22.204 | 14.664 | 1,875.690 | 543.749 |
| Median seconds per PDF | 1.552 | 1.193 | 194.266 | 51.963 |
| Successful model calls | 0 | 0 | 30 | 9 |

Before uses saved pre-D2 exports. Final uses D2.2 exports. Both were scored with [v3](batch_d2/score_conditions_v3.py). Timing includes package creation, upload, processing, polling and export in the local FastAPI test client. It excludes installation, server startup and browser rendering. Runs used separate temporary databases and sequential processing. Local Full AI used Qwen2.5-3B-Instruct Q4_K_M on an RTX 3050 Laptop GPU with 4 GB VRAM. Model loading and cache warmth vary by document order. Some final Quick runs overlapped other verification work. These are single comparisons, not latency guarantees.

## Individual results

The checks column applies to both modes. Times are seconds.

| PDF | Matched before → final / possible | Quick before | Quick final | Full before | Full final | Final calls |
|---|---:|---:|---:|---:|---:|---:|
| H23 | 1 → 1/1 | 3.029 | 1.598 | 236.742 | 76.886 | 1 |
| H25 | 0 → 1/1 | 1.464 | 0.604 | 211.507 | 61.415 | 1 |
| H26 | 2 → 3/3 | 6.285 | 2.653 | 214.838 | 48.513 | 1 |
| H27 | 3 → 3/3 | 1.001 | 0.689 | 224.542 | 46.952 | 1 |
| H28 | 0 → 1/1 | 0.680 | 0.538 | 174.169 | 42.403 | 1 |
| H29 | 1 → 2/2 | 1.276 | 1.131 | 105.384 | 90.522 | 1 |
| H31 | 1 → 2/2 | 3.052 | 2.825 | 243.765 | 6.472 | 0 |
| H34 | 1 → 1/1 | 1.186 | 1.120 | 123.664 | 44.538 | 1 |
| H35 | 1 → 1/1 | 1.639 | 1.255 | 164.055 | 55.412 | 1 |
| H38 | 2 → 2/2 | 2.592 | 2.251 | 177.024 | 70.636 | 1 |

Both Full AI runs succeeded on nine PDFs on the first attempt. The baseline used a successful H38 retry. H31 failed after 5.985 seconds in D2.2 because legacy table rows were passed to a strict schema without normalization. The corrected H31 run took 6.472 seconds. The totals include the successful attempts only. The other nine exports were retained. This was not a fresh ten-document run of the final patch.

The 17 labeled positives comprise seven past-performance rules, five conditional EMD exemptions, four partial relaxations and one similar-work group. The 38 separate flags measure permission states. These documents were used during development. The results measure recovery of labeled conditions. They do not estimate precision, recall on unseen tenders or bidder eligibility. Full AI marked all ten reports for review. H23 and H25 failed combined specifications and scope validation even though the scored conditions passed. Nine Quick reports required review.

## Hindi packages

The same ZIP bytes were used across final modes. [The field scorer](../scripts/check_batch_b.py) requires a single resolved value and a matching evidence record with a page and quote. Spreadsheet checks match expected row numbers, unquoted status and null totals. They do not verify every quote, OCR character or spreadsheet cell.

| Archive | Quick seconds | Full seconds | Fields per mode | Unquoted BOQ rows per mode | Extra rows |
|---|---:|---:|---:|---:|---:|
| work_121718.zip | 15.397 | 29.639 | 10/10 | 34/34 | 0 |
| work_121729.zip | 13.661 | 22.266 | 10/10 | 8/8 | 0 |
| Total | 29.058 | 51.905 | 20/20 | 42/42 | 0 |

An earlier evaluation recorded Quick field recovery rising from 3/20 to 20/20. Earlier Full AI runs took 289.596 then 63.391 seconds and already matched 20/20 fields. The final run retained that score. No comparable pre-D2 Quick ZIP timing is asserted.

## Reproduce locally

Run from the repository root with the Full AI environment, local GGUF, cached embedding model, Tesseract and matching input files. The PDFs must use the IDs in the [manifest](batch_c/public_manifest.json). Source archives, historical exports and models are external. Adjust the two input directories. Each run needs a fresh destination.

```powershell
$py = ".\.venv\Scripts\python.exe"
$pdfs = "$env:TEMP\ta-c-live\fresh"
$zips = "$HOME\Downloads"
$out = Join-Path $env:TEMP ("TenderAudit-" + [guid]::NewGuid())
foreach ($mode in "quick","full") {
    & $py eval/batch_d2/run_representative_benchmark.py "$out\pdf-$mode" --suite pdf --holdout $pdfs --mode $mode
    if ($LASTEXITCODE) { throw "Inspect $out\pdf-$mode\stats.json" }
    & $py eval/batch_d2/run_representative_benchmark.py "$out\zip-$mode" --suite zip --holdout $zips --mode $mode
    if ($LASTEXITCODE) { throw "Inspect $out\zip-$mode\stats.json" }
}
& $py -m eval.batch_d2.score_final $out $pdfs
```

Use the printed document counts to detect partial results. The scorer writes PDF scores to `scores.json` and prints ZIP checks. A local archive with `baseline_quick`, `baseline_full` and `baseline_full_h38_retry` can be passed via `--baseline`. Without those exports, use the published JSON for historical comparison. Never interpret a perfect subtotal from fewer than ten PDFs as a completed run.
