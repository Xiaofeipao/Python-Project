# General Classification SuperAgent

One planning controller analyzes a classification task, proposes experiments,
compares internal validation results, and refits a selected prediction pipeline.
Tabular, text, image and selected mixed inputs use the same runtime.

## Package map

- `main.py`, `superagent/`: unified entry point and final frozen runtime.
- `configs/`, `requirements*.txt`: task/policy examples and dependencies.
- `scripts/`, `tests/`: setup, refitting, validation utilities and checks.
- `releases/final/`: the only immutable release, runtime `07c7154a...`.
- `final_artifacts/`: the two retained solutions, predictions, original logs and ledgers.
- `report.pdf`: final report; editable LaTeX is maintained outside this upload folder.
- `docs/`: architecture and execution guides.
- `AI_USAGE.md`: concise AI-tool usage statement.
- `FINAL_FREEZE.json`, `PACKAGE_MANIFEST.json`: source identity and file inventory.

The minimal frozen bundle preserves the original executable fingerprint and policy.
The root runtime and per-run prediction snapshots match the final frozen implementation; they are copies
of the same executable version. Coupon has matching 24-trial search evidence.
Headlines retains its earlier search record and was refitted with the final
implementation. See `final_artifacts/headlines/SOURCE_LINEAGE.md`. Development
results are not an untouched final-test estimate; the remaining same-version review is described in `docs/guides/requirements_status.md`.

## Install and run

Fitted models are stored with Git LFS. After cloning the repository, install
Git LFS, run `git lfs install` and `git lfs pull` to download their actual bytes.
The recorded-recipe scripts below also support reproduction without these weights.

Use Python 3.11 in a fresh environment, then run from this folder:

```text
python -m pip install -r requirements.txt
python main.py doctor
python scripts/setup/download_models.py
python main.py train --config configs/my_task.json --output runs/demo
python main.py predict --model runs/demo/model.joblib --input data/test.csv --output runs/demo/predictions_new.csv
python main.py verify-freeze --manifest releases/final/frozen_manifest.json
```

Replace example config/data paths with real inputs. Each new training run needs
a new output directory. Device `auto` uses CUDA when available and CPU otherwise.
Optional neural dependencies and matched PyTorch/Torchvision setup are described
in `requirements-gpu.txt` and `docs/guides/reproducible_environment.md`.
For API planning, see `docs/guides/api_usage.md`; credentials stay outside the package.
Prediction and recorded-recipe refitting do not require a planner API key.

## Refit retained solutions without packaged weights

The following scripts fit the logged recipe from original train/validation data
and read test features only after fitting. This is recipe reproduction, not a
new autonomous search. Original raw data must be supplied by the user.

```text
python scripts/workflows/refit_prediction.py --run final_artifacts/coupon/agent --numpy-input PATH_TO_ORIGINAL_COUPON_ARRAYS --output runs/coupon_refit
python scripts/workflows/refit_prediction.py --run final_artifacts/headlines/agent --train PATH_TO_TRAIN_CSV --validation PATH_TO_VAL_CSV --test PATH_TO_TEST_CSV --output runs/headlines_refit
```

Public encoder files must be available locally or downloaded as described below.
Refitting can vary across hardware/library versions; recorded scores describe
the packaged predictions, not a guarantee for every reproduction.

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

