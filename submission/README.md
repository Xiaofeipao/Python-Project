# SuperAgent Submission Draft

This folder contains the current source and report. It is an incomplete submission
package, not a frozen or completed final evaluation. See [MISSING_ITEMS.md](MISSING_ITEMS.md).

## Contents

- `main.py` and `superagent/`: complete runtime and unified entry point.
- `requirements.txt`, `requirements-gpu.txt`, `configs/`, `scripts/`, `tests/`:
  dependencies, setup, configuration and checks.
- `report.pdf` and `report_latex/report.tex`: English single-column report and source.
  Accuracy fields remain blank.
- `AI_USAGE.md`: concise AI tool usage statement.
- `docs/`: architecture, setup, resource policy and historical documentation.
  Historical result indexes are supplementary development information, not final
  experiment evidence for this source version.

## Setup and execution

Run commands from this folder in a compatible Python environment:

```powershell
python -m pip install -r requirements.txt
# Optional pretrained/neural branches:
python -m pip install -r requirements-gpu.txt
python main.py doctor
python scripts/setup/download_models.py
python main.py train --config configs/your_task.json --output runs/task_new
python main.py predict --model runs/task_new/model.joblib --input data/test.csv --output runs/task_new/predictions_new.csv
```

Create a task configuration from the examples and supply the released task data;
`configs/your_task.json` is an illustrative path. Test input is used only after
final selection. Training with a configured test input can generate predictions
automatically after selection. Prediction does not use the planner API key.
Use the [API setup guide](docs/guides/api_usage.md) for runtime planner configuration;
credentials are supplied through environment variables, never this repository.

Pretrained weights are not included. The existing local cache is outside this
folder at `D:\Python Project\.pretrained_cache`. To reuse it, set:

```powershell
$env:SUPERAGENT_MODEL_CACHE = 'D:\Python Project\.pretrained_cache\text'
$env:TORCH_HOME = 'D:\Python Project\.pretrained_cache\torch'
```

On another machine, run the setup command above or copy the complete cache.
See [the cache guide](docs/guides/model_cache.md), [environment instructions](docs/guides/reproducible_environment.md)
and [architecture](docs/architecture.md). Match the PyTorch/torchvision build to
the machine; no particular GPU model is required. Full formal evaluation and
freezing instructions are in [the workflow guide](docs/guides/full_assignment_workflow.md).
No freeze or evaluation was performed while assembling this folder.
