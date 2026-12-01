> Active-source update: one current-source package, no retained model exception.
> Coupon is promoted from its current-source 24/24 run.
> Headlines refits the recorded selected recipe under the same current source and reproduces 0.752785 test accuracy.

# SuperAgent Final Submission

## Current-source single-version package

The current source is frozen at `releases/final_v3/` with runtime fingerprint
`07c7154aaba30eec7e331a95336d92162a5b343f288a18d377f7df252d79f45e`.
Both final models are fitted by that source. Coupon comes from a complete
current-source 24-trial run and scores 79.1486% test accuracy. Headlines refits
the recorded validation-selected trial 5 recipe on train+validation under the
same source; the refit uses no planner calls and reproduces 75.2785% test
accuracy (2433/3232) with the exact packaged predictions. The old
previous-source Headlines model is not packaged.

This folder contains the source, final models, predictions, execution records and report for the two released tasks.

## Final results

| Task | Trials | Validation accuracy | Test accuracy | Correct / total | Source |
|---|---:|---:|---:|---:|---|
| Coupon | 24/24 | 0.758785 | 0.791486 | 2008 / 2537 | current `07c7154a` |
| Headlines | 24/24 selected / refit | 0.750709 | 0.752785 | 2433 / 3232 | current `07c7154a` |

Selections were made on validation; final test scores were not passed back to search. Both final fits use the active source.

## Contents

- `main.py`, `superagent/`, `configs/`, `tests/`, `scripts/`: unified entry point, runtime, candidate library, configuration and checks.
- `final_artifacts/`: final `model.joblib` files, ordered test `predictions.csv`, `test_evaluation.json`, 24-trial logs, decision records, environments, source snapshots and model-call evidence; `DECISION_RECORD.md` indexes the selection and exclusion decisions.
- `final_artifacts/billing/`: four complete 24-trial ledgers (two packaged-artifact runs and two frozen-version verification runs), inventory and pricing confirmation. The failed 20/24 Headlines ledger is excluded.
- `final_artifacts/FINAL_RESULTS.json` and `MODEL_ELIGIBILITY.json`: machine-readable metrics, hashes and qualification checks.
- `docs/development/`: final results, experiment log and current-result pointer.
- `docs/accounting/`: ledger inventory, pricing confirmation and course-budget policy.
- `report.pdf` and `report_latex/report.tex`: updated report with actual accuracies and experiment outcomes.
- `releases/final_v3/`: active frozen source bundle with `frozen_manifest.json` and `frozen_policy.json`; `releases/final/` and `releases/generalization_v2/` are preserved history.
- `FINAL_FREEZE.json`: package-level freeze record with final model/prediction/ledger/report hashes and qualification flags.
- `PACKAGE_MANIFEST.json`: full file inventory with byte counts and SHA256 values.
- `AI_USAGE.md`: AI tool usage statement.

## Runnable prediction solutions without packaged weights

The course clarification permits retraining scripts instead of large fitted
weights. `scripts/workflows/refit_prediction.py` refits a recorded validation-selected
recipe on the supplied original train+validation partitions, then generates
predictions. It reads the selected trial and matching source snapshot, verifies
its fingerprint, and rebuilds fitted preprocessing as part of the model pipeline.
It does not load an existing `model.joblib`, rerun search, inspect test scores,
or call the planner API. The test arrays are converted only after successful refitting.
Outputs are written to a new directory. Retain each task's recorded source snapshot,
manifest, profile, summary and trials even when omitting its large model file.

From this submission folder, with compatible Python packages installed:

```powershell
python -m pip install -r requirements.txt
python -m pip install -r requirements-gpu.txt
python scripts/setup/download_models.py

# Coupon: original supplied NumPy dataset directory.
python scripts/workflows/refit_prediction.py --run final_artifacts/coupon/agent --numpy-input ../in_vehicle_coupon_recommendation --output runs/refit_coupon

# Headlines: original supplied CSV partitions with the recorded schema and labels.
python scripts/workflows/refit_prediction.py --run final_artifacts/headlines/agent --train ../Released_Task2-Headlines_CTR/train.csv --validation ../Released_Task2-Headlines_CTR/val.csv --test ../Released_Task2-Headlines_CTR/test.csv --output runs/refit_headlines
```

Replace dataset paths with the actual announced file locations. Keep supplied
partitions and columns; do not infer labels from filenames. The record's target,
ID and feature columns must match the supplied data. Predictions appear at
`runs/refit_coupon/predictions.csv` and `runs/refit_headlines/predictions.csv`.
Retraining depends on compatible packages, seeds, resources and public model
availability; bit-identical weights or identical accuracy are not guaranteed.

This replays an already selected task recipe for reproduction. It is not the
SuperAgent search entry point for a new task. For autonomous development use:

```powershell
python main.py doctor
python main.py train --config configs/your_task.json --output runs/task_new
python main.py predict --model runs/task_new/model.joblib --input data/test.csv --output runs/task_new/predictions_new.csv
```

Create the real task configuration from the examples; `your_task.json` is a
placeholder. API setup is in `docs/guides/api_usage.md` when planning is enabled.

## Public pretrained models: versions, sources and loading

Public weights do not need to be bundled. Run the setup command above to prepare
the following exact text snapshots (full immutable revisions):

- **minilm-l6**: `sentence-transformers/all-MiniLM-L6-v2`, revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`. Download/source: https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/tree/1110a243fdf4706b3f48f1d95db1a4f5529b4d41.
- **minilm-l12**: `sentence-transformers/all-MiniLM-L12-v2`, revision `a50ef00143b4d5391434df20ae11632588ac25be`. Download/source: https://huggingface.co/sentence-transformers/all-MiniLM-L12-v2/tree/a50ef00143b4d5391434df20ae11632588ac25be.
- **mpnet**: `sentence-transformers/all-mpnet-base-v2`, revision `e8c3b32edf5434bc2275fc9bab85f82640a19130`. Download/source: https://huggingface.co/sentence-transformers/all-mpnet-base-v2/tree/e8c3b32edf5434bc2275fc9bab85f82640a19130.
- **bge**: `BAAI/bge-base-en-v1.5`, revision `a5beb1e3e68b9ab74eb54cfd186867f64f240e1a`. Download/source: https://huggingface.co/BAAI/bge-base-en-v1.5/tree/a5beb1e3e68b9ab74eb54cfd186867f64f240e1a.
- **e5**: `intfloat/e5-base-v2`, revision `f52bf8ec8c7124536f0efb74aca902b2995e5bcd`. Download/source: https://huggingface.co/intfloat/e5-base-v2/tree/f52bf8ec8c7124536f0efb74aca902b2995e5bcd.
- **gte**: `thenlper/gte-base`, revision `c078288308d8dee004ab72c6191778064285ec0c`. Download/source: https://huggingface.co/thenlper/gte-base/tree/c078288308d8dee004ab72c6191778064285ec0c.
- **modernbert**: `answerdotai/ModernBERT-base`, revision `8949b909ec900327062f0ebf497f51aef5e6f0c8`. Download/source: https://huggingface.co/answerdotai/ModernBERT-base/tree/8949b909ec900327062f0ebf497f51aef5e6f0c8.

Image resources use `ResNet18_Weights.IMAGENET1K_V1` and
`ResNet34_Weights.IMAGENET1K_V1` from Torchvision:

- ResNet-18: https://download.pytorch.org/models/resnet18-f37072fd.pth
- ResNet-34: https://download.pytorch.org/models/resnet34-b627a593.pth

Loading: `MiniLMFeatures`/`TextEncoderFeatures` resolve pinned local directories;
Sentence Transformers loads its backends with `local_files_only=True` and
`trust_remote_code=False`. ModernBERT uses `AutoTokenizer`/`AutoModel` with the
same restrictions. Transformer fine-tuning uses the same registry through
`AutoModelForSequenceClassification`; fitted state is regenerated by the refit
script. Image models reconstruct the specified Torchvision architecture and
load the ImageNet state with publisher-hash checks. Neural models without
pretraining and tree/TF-IDF models need no public weight download.

Default locations are `.pretrained_cache/text/` and
`.pretrained_cache/torch/hub/checkpoints/`. Override them with absolute
`SUPERAGENT_MODEL_CACHE` and `TORCH_HOME` paths, shared across snapshot workers.
The setup manifest records absolute paths, revisions, file sizes and SHA256.
See `docs/guides/model_cache.md` for offline checks and cache relocation.
The Qwen/DeepSeek planner is accessed remotely and has no local weights here.

## Release status

Artifact-level qualification passes: 24/24 trials, final refit, validation-only selection, matching source/model hashes, matching prediction rows, recomputed accuracy, normalized probabilities and complete ledgers.

The runtime summaries still report `formal_runtime_checks_passed=false`, `eligible_for_formal_submission=false` and `submission_review_required=true` because the runs used `evaluation_stage=development`. The package therefore records technical qualification and manual submission review; it does not claim formal eligibility.

## Frozen source

The active source bundle is `releases/final_v3/`. Verify it with:

```powershell
python main.py verify-freeze --manifest releases/final_v3/frozen_manifest.json
```

The frozen bundle excludes task data and fitted models; their SHA256 values are in `FINAL_FREEZE.json`.
