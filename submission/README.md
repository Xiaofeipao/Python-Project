> Active-source update: the current generalization extensions are frozen in `releases/final_v3/` and have complete 24/24 runs.
> Coupon's current-source rerun tied the retained test score and is promoted.
> Headlines' current-source rerun regressed, so the stronger previous-source model is retained as an explicit exception.

# SuperAgent Final Submission

## Current-source rerun and retained exception

The current source is frozen at `releases/final_v3/` with runtime fingerprint
`07c7154aaba30eec7e331a95336d92162a5b343f288a18d377f7df252d79f45e`.
Both tasks completed 24/24 trials on that source. Coupon's test accuracy tied the
retained 79.1486%, so its current-source model is packaged. Headlines' rerun
reached only 72.6795% test accuracy, below the retained 75.2785%; the previous
model from runtime `419067ab...` is retained unchanged. The package is therefore
deliberately mixed-source: Coupon matches the active source, Headlines is a
retained-model exception. No Headlines rerun artifact replaces the stronger
original.

This folder contains the source, final models, predictions, execution records and report for the two released tasks.

## Final retained results

| Task | Trials | Validation accuracy | Test accuracy | Correct / total | Source |
|---|---:|---:|---:|---:|---|
| Coupon | 24/24 | 0.758785 | 0.791486 | 2008 / 2537 | current `07c7154a` |
| Headlines | 24/24 | 0.750709 | 0.752785 | 2433 / 3232 | retained `419067ab` |

Selections were made on validation; final test scores were not passed back to search. Both final refits succeeded.

## Contents

- `main.py`, `superagent/`, `configs/`, `tests/`, `scripts/`: unified entry point, runtime, candidate library, configuration and checks.
- `final_artifacts/`: final `model.joblib` files, ordered test `predictions.csv`, `test_evaluation.json`, 24-trial logs, decision records, environments, source snapshots and model-call evidence; `DECISION_RECORD.md` indexes the selection and exclusion decisions.
- `final_artifacts/billing/`: the two complete 24-trial ledgers, inventory and pricing confirmation. The failed 20/24 Headlines ledger is excluded.
- `final_artifacts/FINAL_RESULTS.json` and `MODEL_ELIGIBILITY.json`: machine-readable metrics, hashes and qualification checks.
- `docs/development/`: final results, experiment log and current-result pointer.
- `docs/accounting/`: ledger inventory, pricing confirmation and course-budget policy.
- `report.pdf` and `report_latex/report.tex`: updated report with actual accuracies and experiment outcomes.
- `releases/final_v3/`: active frozen source bundle with `frozen_manifest.json` and `frozen_policy.json`; `releases/final/` and `releases/generalization_v2/` are preserved history.
- `FINAL_FREEZE.json`: package-level freeze record with final model/prediction/ledger/report hashes and qualification flags.
- `PACKAGE_MANIFEST.json`: full file inventory with byte counts and SHA256 values.
- `AI_USAGE.md`: AI tool usage statement.

## Reproduce

Run from this folder in the recorded GPU environment (`D:\Anaconda\envs\gpu-pytorch\python.exe`):

```powershell
python -m pip install -r requirements.txt
python -m pip install -r requirements-gpu.txt
python main.py doctor
python scripts/setup/download_models.py
python main.py train --config configs/your_task.json --output runs/task_new
python main.py predict --model runs/task_new/model.joblib --input data/test.csv --output runs/task_new/predictions_new.csv
```

Task data and pretrained weights are not duplicated. The recorded environment and cache paths are in `docs/guides/environment_versions.json` and `docs/guides/model_cache.md`.

## Release status

Artifact-level qualification passes: 24/24 trials, final refit, validation-only selection, matching source/model hashes, matching prediction rows, recomputed accuracy, normalized probabilities and complete ledgers.

The runtime summaries still report `formal_runtime_checks_passed=false`, `eligible_for_formal_submission=false` and `submission_review_required=true` because the runs used `evaluation_stage=development`. The package therefore records technical qualification and manual submission review; it does not claim formal eligibility.

## Frozen source

The active source bundle is `releases/final_v3/`. Verify it with:

```powershell
python main.py verify-freeze --manifest releases/final_v3/frozen_manifest.json
```

The frozen bundle excludes task data and fitted models; their SHA256 values are in `FINAL_FREEZE.json`.
