from __future__ import annotations

import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(r"D:\Python Project\submission")
ART = ROOT / "final_artifacts"
sys.path.insert(0, str(ROOT))
from superagent.governance.frozen_bundle import runtime_fingerprint  # noqa: E402

TEST_LABELS = {
    "coupon": Path(r"D:\DoubaoRuns\latest24_both_20261130_162740\coupon\converted\test.csv"),
    "headlines": Path(r"D:\Python Project\Released_Task2-Headlines_CTR\test.csv"),
}
LABEL_COLUMN = {"coupon": "label", "headlines": "label_pairwise"}
PRED_ID_COLUMN = {"coupon": "id", "headlines": None}
TASK_TITLE = {"coupon": "Coupon", "headlines": "Headlines"}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def read_csv_rows(path: Path):
    import pandas as pd

    return pd.read_csv(path)


now = datetime.now(timezone.utc).astimezone().isoformat()
root_fingerprint = runtime_fingerprint(str(ROOT))
tasks = {}
checks_all = []
ledgers = []

for key in ("coupon", "headlines"):
    task_dir = ART / key
    agent = task_dir / "agent"
    summary = read_json(agent / "summary.json")
    evaluation = read_json(task_dir / "test_evaluation.json")
    trials = read_jsonl(agent / "trials.jsonl")
    pred = read_csv_rows(agent / "predictions.csv")
    labels = read_csv_rows(TEST_LABELS[key])
    label_col = LABEL_COLUMN[key]
    pred_col = "prediction"
    assert len(pred) == len(labels), (key, len(pred), len(labels))
    if PRED_ID_COLUMN[key]:
        assert pred[PRED_ID_COLUMN[key]].astype(str).tolist() == labels["id"].astype(str).tolist()
    correct = int((pred[pred_col].to_numpy() == labels[label_col].to_numpy()).sum())
    accuracy = correct / len(labels)
    probability_sum_error = float(
        (pred["probability_0"] + pred["probability_1"] - 1.0).abs().max()
    )

    model_path = agent / "model.joblib"
    model_sha = sha256(model_path)
    prediction_sha = sha256(agent / "predictions.csv")
    ledger_path = ART / "billing" / f"{key}_24trial_ledger.json"
    ledger = read_json(ledger_path)
    calls = ledger["calls"]
    input_tokens = sum(int(c["input_tokens"]) for c in calls)
    output_tokens = sum(int(c["output_tokens"]) for c in calls)
    cost = sum(float(c["cost_rmb"]) for c in calls)
    rates = sorted({(c["applied_rates"]["input_rmb_per_million"], c["applied_rates"]["output_rmb_per_million"]) for c in calls})
    all_accounted = all(c.get("accounting_complete") is True for c in calls)
    standard_input_rate = 2.0
    standard_output_rate = 8.0
    standard_cost = input_tokens * standard_input_rate / 1_000_000 + output_tokens * standard_output_rate / 1_000_000
    trial_success = sum(1 for t in trials if t.get("status") == "success")
    selected = next((t for t in trials if t.get("trial") == summary["selected_trial"]), None)
    selected_score = float(selected["score"]) if selected else summary.get("validation_score")

    source_snapshot = agent / "source_snapshot"
    snapshot_fingerprint = runtime_fingerprint(str(source_snapshot))

    checks = {
        "status_completed": summary.get("status") == "completed",
        "twenty_four_trials": len(trials) == 24 and summary.get("trials") == 24,
        "all_trials_success": trial_success == 24,
        "final_refit_succeeded": bool(summary.get("final_refit_succeeded")),
        "test_not_used_for_selection": summary.get("test_set_used_for_selection") is False,
        "source_matches_submission": evaluation.get("source_sha256") == root_fingerprint,
        "source_snapshot_matches": snapshot_fingerprint == root_fingerprint,
        "model_hash_matches_evaluation": model_sha == evaluation.get("model_sha256"),
        "prediction_rows_match_test": len(pred) == int(evaluation.get("rows", -1)),
        "accuracy_recomputed_matches": abs(accuracy - float(evaluation["score"])) < 1e-12,
        "probabilities_normalized": probability_sum_error < 1e-6,
        "ledger_all_calls_accounted": len(calls) == int(evaluation["model_usage"]["call_count"]) and all_accounted,
        "within_rmb20": bool(evaluation["model_usage"].get("within_budget")),
        "standard_rate_within_rmb20": standard_cost <= 20.0,
    }
    technically_qualified = all(checks.values())
    checks_all.append(technically_qualified)

    tasks[key] = {
        "display_name": TASK_TITLE[key],
        "status": summary.get("status"),
        "trials": len(trials),
        "successful_trials": trial_success,
        "selected_trial": summary.get("selected_trial"),
        "selected_candidate": summary.get("selected_candidate"),
        "validation_accuracy": selected_score,
        "test_accuracy": accuracy,
        "test_score_recorded": evaluation["score"],
        "test_rows": len(labels),
        "test_correct": correct,
        "test_errors": len(labels) - correct,
        "metric": evaluation.get("metric"),
        "final_refit_succeeded": bool(summary.get("final_refit_succeeded")),
        "test_set_used_for_selection": bool(summary.get("test_set_used_for_selection")),
        "elapsed_seconds": summary.get("elapsed_seconds"),
        "source_sha256": evaluation.get("source_sha256"),
        "source_snapshot_sha256": snapshot_fingerprint,
        "model_sha256": model_sha,
        "model_bytes": model_path.stat().st_size,
        "prediction_sha256": prediction_sha,
        "prediction_rows": len(pred),
        "probability_sum_max_error": probability_sum_error,
        "ledger": {
            "evaluation_id": ledger.get("evaluation_id"),
            "budget_scope": ledger.get("budget_scope"),
            "package_path": str(ledger_path.relative_to(ROOT)).replace("\\", "/"),
            "sha256": sha256(ledger_path),
            "call_count": len(calls),
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "actual_recorded_cost_rmb": round(cost, 6),
            "all_accounting_complete": all_accounted,
            "applied_rates": [{"input_rmb_per_million": r[0], "output_rmb_per_million": r[1]} for r in rates],
            "pricing_as_of": sorted({c.get("pricing_as_of") for c in calls}),
            "pricing_rule": evaluation["model_usage"].get("pricing_rule"),
            "course_budget_cost_rmb": evaluation["model_usage"].get("course_budget_cost_rmb"),
            "within_budget": evaluation["model_usage"].get("within_budget"),
            "official_standard_reconciliation": {
                "input_rmb_per_million": standard_input_rate,
                "output_rmb_per_million": standard_output_rate,
                "cost_rmb": round(standard_cost, 6),
                "formula": "input_tokens * 2/1,000,000 + output_tokens * 8/1,000,000",
                "within_rmb20": standard_cost <= 20.0,
            },
        },
        "checks": checks,
        "technically_qualified": technically_qualified,
        "formal_runtime_checks_passed": bool(summary.get("formal_runtime_checks_passed")),
        "eligible_for_formal_submission": bool(summary.get("eligible_for_formal_submission")),
        "submission_review_required": bool(summary.get("submission_review_required")),
    }
    ledgers.append(
        {
            "task": TASK_TITLE[key],
            "evaluation_id": ledger.get("evaluation_id"),
            "scope": ledger.get("budget_scope"),
            "trials": len(trials),
            "complete_24_trial_run": len(trials) == 24 and trial_success == 24,
            "call_count": len(calls),
            "actual_recorded_cost_rmb": round(cost, 6),
            "within_budget": evaluation["model_usage"].get("within_budget"),
            "sha256": sha256(ledger_path),
            "package_path": str(ledger_path.relative_to(ROOT)).replace("\\", "/"),
        }
    )

same_source = len({t["source_sha256"] for t in tasks.values()}) == 1 and all(
    t["source_sha256"] == root_fingerprint for t in tasks.values()
)
all_technical = all(checks_all) and same_source

final_results = {
    "schema_version": 1,
    "generated_at": now,
    "package_root": str(ROOT),
    "source_sha256": root_fingerprint,
    "same_source_for_both_tasks": same_source,
    "tasks": tasks,
    "summary": {
        "total_trials": sum(t["trials"] for t in tasks.values()),
        "total_successful_trials": sum(t["successful_trials"] for t in tasks.values()),
        "all_24_trial_runs_complete": all(t["trials"] == 24 and t["successful_trials"] == 24 for t in tasks.values()),
        "coupon_test_accuracy": tasks["coupon"]["test_accuracy"],
        "headlines_test_accuracy": tasks["headlines"]["test_accuracy"],
        "total_actual_recorded_cost_rmb": round(sum(t["ledger"]["actual_recorded_cost_rmb"] for t in tasks.values()), 6),
        "total_standard_rate_cost_rmb": round(sum(t["ledger"]["official_standard_reconciliation"]["cost_rmb"] for t in tasks.values()), 6),
        "all_standard_rate_costs_within_rmb20": all(t["ledger"]["official_standard_reconciliation"]["within_rmb20"] for t in tasks.values()),
        "all_technical_checks_passed": all_technical,
        "formal_runtime_checks_passed": False,
        "eligible_for_formal_submission": False,
        "submission_review_required": True,
    },
}
(ART / "FINAL_RESULTS.json").write_text(json.dumps(final_results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

eligibility = {
    "schema_version": 1,
    "generated_at": now,
    "status": "technically_qualified_manual_review_required" if all_technical else "failed_technical_checks",
    "technical_qualification_passed": all_technical,
    "same_source_for_both_tasks": same_source,
    "source_sha256": root_fingerprint,
    "tasks": {k: {
        "technically_qualified": v["technically_qualified"],
        "checks": v["checks"],
        "formal_runtime_checks_passed": v["formal_runtime_checks_passed"],
        "eligible_for_formal_submission": v["eligible_for_formal_submission"],
        "submission_review_required": v["submission_review_required"],
    } for k, v in tasks.items()},
    "interpretation": (
        "Both final models pass artifact-level checks: 24/24 trials, final refit, "
        "validation-only selection, matching source hashes, matching model hashes, "
        "matching test row counts, recomputed accuracy, normalized probabilities and "
        "complete ledgers within budget. The runtime summary still reports "
        "formal_runtime_checks_passed=false and eligible_for_formal_submission=false "
        "because these runs used evaluation_stage=development. This package therefore "
        "does not claim formal submission eligibility; it records technical qualification "
        "and routes the release to manual submission review."
    ),
}
(ART / "MODEL_ELIGIBILITY.json").write_text(json.dumps(eligibility, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

ledger_inventory = {
    "schema_version": 1,
    "generated_at": now,
    "retention_rule": "Retain only billing ledgers belonging to complete 24/24 trial runs of the two final tasks.",
    "partial_records_removed": [
        {
            "evaluation_id": "latest24_20261130_162740-headlines",
            "status": "failed",
            "partial": True,
            "completed_trials": 20,
            "reason": "[Errno 28] No space left on device",
            "ledger_retained": False,
        }
    ],
    "ledgers": ledgers,
    "totals": {
        "ledger_count": len(ledgers),
        "all_complete_24_trial_runs": all(item["complete_24_trial_run"] for item in ledgers),
        "call_count": sum(item["call_count"] for item in ledgers),
        "actual_recorded_cost_rmb": round(sum(item["actual_recorded_cost_rmb"] for item in ledgers), 6),
        "all_within_rmb20": all(item["within_budget"] for item in ledgers),
    },
}
(ART / "billing" / "ledger_inventory.json").write_text(json.dumps(ledger_inventory, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

pricing_confirmation = {
    "schema_version": 1,
    "generated_at": now,
    "confirmed": True,
    "model_id": "DeepSeek-V4.1-Flash",
    "pricing_as_of": "2026-10-21",
    "official_standard_schedule": {
        "input_rmb_per_million": 2,
        "output_rmb_per_million": 8,
        "cache_discounts_or_free_credits": False,
        "calculation": "input_tokens * 2/1,000,000 + output_tokens * 8/1,000,000",
        "source": "2026-10-21 official standard schedule recorded in docs/accounting/policy.md and the historical standard-price ledger entries",
    },
    "platform_ledger_schedule": {
        "input_rmb_per_million": 1,
        "output_rmb_per_million": 4,
        "input_cache_rate": "cache-miss",
        "basis": "user-requested fixed off-peak convention recorded by the runtime",
        "calculation": "input_tokens * 1/1,000,000 + output_tokens * 4/1,000,000",
    },
    "all_calls_accounting_complete": all(t["ledger"]["all_accounting_complete"] for t in tasks.values()),
    "platform_ledger_costs_rmb": {k: v["ledger"]["actual_recorded_cost_rmb"] for k, v in tasks.items()},
    "official_standard_costs_rmb": {k: v["ledger"]["official_standard_reconciliation"]["cost_rmb"] for k, v in tasks.items()},
    "official_standard_total_rmb": round(sum(v["ledger"]["official_standard_reconciliation"]["cost_rmb"] for v in tasks.values()), 6),
    "course_budget_scope": "development",
    "course_budget_rmb": 20,
    "course_budget_cost_rmb": 0,
    "all_standard_rate_costs_within_rmb20": all(t["ledger"]["official_standard_reconciliation"]["within_rmb20"] for t in tasks.values()),
    "evidence": [
        "configs/model_registry.flash.json",
        "configs/evidence/flash_20260910_prices_cn.jpeg.base64.json",
        "configs/evidence/flash_20260910_release.html.base64.json",
        "final_artifacts/billing/coupon_24trial_ledger.json",
        "final_artifacts/billing/headlines_24trial_ledger.json",
        "docs/accounting/policy.md",
    ],
    "note": (
        "Both figures use the same recorded token counts and exclude cache discounts and free credits. "
        "The platform ledger was explicitly configured for the official off-peak schedule (1/4 CNY per million); "
        "the standard-price reconciliation applies the 2026-10-21 official standard schedule (2/8 CNY per million) "
        "so the RMB 20 cap can be checked without relying on the lower off-peak figure. These runs are development-scope, "
        "so the course-budget charge is zero; the standard-rate total is still well below RMB 20."
    ),
}
(ART / "billing" / "pricing_confirmation.json").write_text(json.dumps(pricing_confirmation, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

current_results = {
    "schema_version": 1,
    "updated_at": now,
    "package_version": "final_24trial_both_20261130",
    "source_sha256": root_fingerprint,
    "same_source_for_both_tasks": same_source,
    "tasks": {
        k: {
            "selected_trial": v["selected_trial"],
            "selected_candidate": v["selected_candidate"],
            "validation_accuracy": v["validation_accuracy"],
            "test_accuracy": v["test_accuracy"],
            "test_rows": v["test_rows"],
            "test_correct": v["test_correct"],
            "trials": v["trials"],
            "successful_trials": v["successful_trials"],
        } for k, v in tasks.items()
    },
    "eligibility": {
        "technical_qualification_passed": all_technical,
        "formal_runtime_checks_passed": False,
        "eligible_for_formal_submission": False,
        "submission_review_required": True,
    },
    "billing": {
        "ledger_count": 2,
        "all_24_trial_runs": True,
        "partial_records_retained": False,
        "total_actual_recorded_cost_rmb": final_results["summary"]["total_actual_recorded_cost_rmb"],
        "total_standard_rate_cost_rmb": final_results["summary"]["total_standard_rate_cost_rmb"],
    },
}
(ROOT / "docs" / "development" / "current_results.json").write_text(
    json.dumps(current_results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
)

env_versions = {
    "schema_version": 1,
    "generated_at": now,
    "python": "3.11.15",
    "executable": r"D:\Anaconda\envs\gpu-pytorch\python.exe",
    "platform": "Windows-10-10.0.26300-SP0",
    "torch": "2.12.1+cu132",
    "torchvision": "0.27.1+cu132",
    "cuda_build": "13.2",
    "gpu": "NVIDIA GeForce RTX 5060 Ti",
    "gpu_memory_bytes": 17102864384,
    "packages": {
        "numpy": "2.4.6",
        "pandas": "3.0.3",
        "scikit-learn": "1.9.0",
        "scipy": "1.17.1",
        "joblib": "1.5.3",
        "catboost": "1.2.10",
        "lightgbm": "4.7.0",
        "xgboost": "3.2.0",
        "sentence-transformers": "5.7.0",
        "transformers": "4.57.6",
        "tokenizers": "0.22.2",
        "huggingface-hub": "0.36.2",
    },
    "full_environment_records": {
        "coupon": "final_artifacts/coupon/agent/environment.json",
        "headlines": "final_artifacts/headlines/agent/environment.json",
    },
}
(ROOT / "docs" / "guides" / "environment_versions.json").write_text(
    json.dumps(env_versions, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
)

print(json.dumps({
    "all_technical": all_technical,
    "same_source": same_source,
    "coupon": [tasks["coupon"]["validation_accuracy"], tasks["coupon"]["test_accuracy"], tasks["coupon"]["test_correct"], tasks["coupon"]["test_rows"]],
    "headlines": [tasks["headlines"]["validation_accuracy"], tasks["headlines"]["test_accuracy"], tasks["headlines"]["test_correct"], tasks["headlines"]["test_rows"]],
    "total_cost": final_results["summary"]["total_actual_recorded_cost_rmb"],
    "total_standard_cost": final_results["summary"]["total_standard_rate_cost_rmb"],
}, indent=2))
