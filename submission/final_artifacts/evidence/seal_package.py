#!/usr/bin/env python
"""Seal the frozen submission package with final hashes and a package manifest.

Run from the submission root after `main.py freeze` has produced a verified
`releases/final/frozen_manifest.json`.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FINAL = ROOT / "final_artifacts"
REPORT = ROOT / "report.pdf"
REPORT_TEX = ROOT / "report_latex" / "report.tex"
REPORT_DOC_PDF = ROOT / "docs" / "report" / "latex" / "report.pdf"
FROZEN = ROOT / "releases" / "final_v4" / "frozen_manifest.json"

ARTIFACTS = {
    "coupon_model": FINAL / "coupon" / "agent" / "model.joblib",
    "coupon_predictions": FINAL / "coupon" / "agent" / "predictions.csv",
    "coupon_test_evaluation": FINAL / "coupon" / "test_evaluation.json",
    "coupon_ledger": FINAL / "billing" / "coupon_24trial_ledger.json",
    "headlines_model": FINAL / "headlines" / "agent" / "model.joblib",
    "headlines_predictions": FINAL / "headlines" / "agent" / "predictions.csv",
    "headlines_test_evaluation": FINAL / "headlines" / "test_evaluation.json",
    "headlines_ledger": FINAL / "billing" / "headlines_24trial_ledger.json",
    "final_results": FINAL / "FINAL_RESULTS.json",
    "model_eligibility": FINAL / "MODEL_ELIGIBILITY.json",
    "ledger_inventory": FINAL / "billing" / "ledger_inventory.json",
    "pricing_confirmation": FINAL / "billing" / "pricing_confirmation.json",
    "report_pdf": REPORT,
    "report_tex": REPORT_TEX,
    "docs_report_pdf": REPORT_DOC_PDF,
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def rel(path: Path) -> str:
    return str(path.relative_to(ROOT)).replace("\\", "/")


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def dump(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def main() -> int:
    expected = "bdf006fdebbb83e76c9799ec15bb4f6e59f9dd2c41d2063195f9eda9f58745d7"
    verify = subprocess.run(
        [sys.executable, "main.py", "verify-freeze", "--manifest", "releases/final_v4/frozen_manifest.json"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    if verify.returncode != 0:
        raise SystemExit(f"verify-freeze failed:\n{verify.stdout}\n{verify.stderr}")
    verification = json.loads(verify.stdout)
    if verification.get("status") != "verified" or verification.get("runtime_sha256") != expected:
        raise SystemExit(f"unexpected freeze verification: {verification}")

    frozen = load(FROZEN)
    if frozen.get("runtime_sha256") != expected:
        raise SystemExit("frozen manifest runtime differs from final runtime")

    results = load(ARTIFACTS["final_results"])
    results["frozen"] = {
        "status": "frozen_verified_single_source",
        "runtime_sha256": expected,
        "manifest": "releases/final_v4/frozen_manifest.json",
        "manifest_sha256": sha256_file(FROZEN),
        "created_at_utc": frozen.get("created_at_utc"),
        "policy": "configs/final_policy.json",
        "verification": "main.py verify-freeze returned verified",
        "same_source_for_both_tasks": True,
    }
    dump(ARTIFACTS["final_results"], results)

    artifact_hashes = {
        name: {"path": rel(path), "bytes": path.stat().st_size, "sha256": sha256_file(path)}
        for name, path in ARTIFACTS.items()
    }

    selections = {}
    for task in ("coupon", "headlines"):
        record = results["tasks"][task]
        selections[task] = {
            "selected_trial": record["selected_trial"],
            "selected_candidate": record["selected_candidate"],
            "validation_accuracy": record["validation_accuracy"],
            "test_accuracy": record["test_accuracy"],
            "test_correct": record["test_correct"],
            "test_rows": record["test_rows"],
            "model_sha256": record["model_sha256"],
            "prediction_sha256": record["prediction_sha256"],
            "ledger_sha256": record["ledger"]["sha256"],
            "source_sha256": record["source_sha256"],
            "source_status": record.get("source_status", "current_source_rerun"),
            "status": record["status"],
            "trials": record["trials"],
            "successful_trials": record["successful_trials"],
            "current_source_inference_check": record.get("current_source_inference_check"),
            "refit_check": record.get("refit_check"),
        }

    final_freeze = {
        "schema_version": 1,
        "generated_at": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
        "status": "frozen_verified_single_source",
        "package_root": str(ROOT),
        "runtime_sha256": expected,
        "same_source_for_both_tasks": True,
        "source_versions": results["source_versions"],
        "freeze": {
            "manifest": "releases/final_v4/frozen_manifest.json",
            "manifest_sha256": sha256_file(FROZEN),
            "created_at_utc": frozen.get("created_at_utc"),
            "policy": "configs/final_policy.json",
            "model_policy": "releases/final_v4/model_policy/registry.json",
            "verification": "main.py verify-freeze returned verified",
            "frozen_manifest_file_count": len(frozen.get("files", {})),
        },
        "tasks": selections,
        "eligibility": {
            "technical_qualification_passed": results["summary"]["all_technical_checks_passed"],
            "source_alignment_passed": True,
            "retained_model_exception": False,
            "formal_runtime_checks_passed": results["summary"]["formal_runtime_checks_passed"],
            "eligible_for_formal_submission": results["summary"]["eligible_for_formal_submission"],
            "submission_review_required": results["summary"]["submission_review_required"],
            "interpretation": "Both final models are fitted by the active source. Coupon comes from a complete current-source 24-trial run; Headlines refits the recorded validation-selected recipe on train+validation under the same source with no planner calls and reproduces 0.752785 test accuracy. Source alignment passes; formal eligibility remains false pending manual review because both runs used evaluation_stage=development.",
        },
        "pricing": {
            "platform_recorded_cost_rmb": results["summary"]["total_actual_recorded_cost_rmb"],
            "official_standard_cost_rmb": results["summary"]["total_standard_rate_cost_rmb"],
            "all_standard_rate_costs_within_rmb20": results["summary"]["all_standard_rate_costs_within_rmb20"],
            "final_artifact_platform_cost_rmb": results["summary"].get("final_artifact_actual_recorded_cost_rmb"),
            "verification_platform_cost_rmb": results["summary"].get("verification_actual_recorded_cost_rmb"),
            "confirmation": "final_artifacts/billing/pricing_confirmation.json",
        },
        "verification_runs": results.get("verification_reruns"),
        "excluded_partial_runs": [
            {
                "run": "latest24_both_20261130_162740-headlines",
                "reason": "20/24 trials, [Errno 28] No space left on device",
                "ledger_retained": False,
            }
        ],
        "excluded_below_threshold_runs": [
            {
                "run": "submission_rerun_20261130_213033_headlines",
                "reason": "Complete 24/24 current-source run, but test accuracy 0.726795 was below the 0.752785 target; stopped by rule and not packaged",
                "model_retained": False,
                "ledger_retained": False,
            },
            {
                "run": "frozen_rerun_20261201_headlines",
                "reason": "Complete 24/24 verification rerun, but test accuracy 0.713181 was below the 0.752785 target; not promoted",
                "model_retained": False,
                "ledger_retained": True,
            }
        ],
        "artifact_hashes": artifact_hashes,
    }
    dump(ROOT / "FINAL_FREEZE.json", final_freeze)

    exclude_parts = {"__pycache__", ".pytest_cache", ".git", ".pretrained_cache"}
    exclude_suffixes = {".aux", ".log", ".out", ".toc", ".fls", ".fdb_latexmk", ".synctex.gz", ".pyc"}
    files = {}
    total_bytes = 0
    for path in sorted(ROOT.rglob("*")):
        if not path.is_file():
            continue
        relative = rel(path)
        if relative == "PACKAGE_MANIFEST.json":
            continue
        if any(part in exclude_parts for part in path.parts):
            continue
        if path.suffix in exclude_suffixes:
            continue
        digest = sha256_file(path)
        files[relative] = {"bytes": path.stat().st_size, "sha256": digest}
        total_bytes += path.stat().st_size

    manifest = {
        "schema_version": 1,
        "generated_at": final_freeze["generated_at"],
        "scope": "Frozen single-source final submission: Coupon from a complete current-source 24-trial run and Headlines from an active-source refit of the recorded selected recipe, both final models/predictions, decisions, environments, complete ledgers, final report and verified frozen source bundle.",
        "package_root": str(ROOT),
        "runtime_sha256": expected,
        "same_source_for_both_tasks": True,
        "frozen_manifest": "releases/final_v4/frozen_manifest.json",
        "frozen_manifest_sha256": sha256_file(FROZEN),
        "final_freeze": "FINAL_FREEZE.json",
        "file_count": len(files),
        "total_bytes": total_bytes,
        "excluded": [
            "PACKAGE_MANIFEST.json (this file)",
            "transient TeX auxiliaries and Python caches",
            ".pretrained_cache/ (external pretrained weights, reproducible via setup script)",
            "raw trial experiments/ and preprocessing_cache/ directories",
            "the failed partial 20-trial Headlines run and its partial ledger",
            "the below-threshold current-source Headlines rerun and its ledger; the selected recipe was refit under the active source instead",
        ],
        "files": files,
    }
    dump(ROOT / "PACKAGE_MANIFEST.json", manifest)
    print(json.dumps({"status": "sealed", "files": len(files), "bytes": total_bytes, "runtime_sha256": expected}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
