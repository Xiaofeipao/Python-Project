"""Formal-requirements regressions.

All prices/model names below are synthetic unit-test fixtures, never eligible
production-model entries. HTTP is mocked; these tests must not use a real API.
"""

import hashlib
import json
import os
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path
from unittest.mock import patch

from superagent.config import TaskConfig
from superagent.planning.llm import AutonomousPlanner, planning_context
from superagent.governance.frozen_bundle import freeze_submission, unseen_deadline, verify_bundle
from superagent.governance.usage_ledger import BudgetExhausted, ModelCatalog, UsageLedger, UsageUncertain, official_cost


class FormalRequirements(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        evidence = self.root / "evidence" / "fixture.txt"
        evidence.parent.mkdir()
        evidence.write_text("SYNTHETIC TEST FIXTURE: NOT A REAL MODEL OR OFFICIAL PRICE", encoding="utf-8")
        checksum = hashlib.sha256(evidence.read_bytes()).hexdigest()
        self.model = {
            "model_id": "qwen-unit-test-20261020", "family": "Qwen", "release_date": "2026-10-20",
            "reviewed": True, "pinned": True, "standard_pricing": True, "context_window_tokens": 4096,
            "input_rmb_per_million": "1", "output_rmb_per_million": "2",
            "response_model_ids": ["qwen-unit-test-20261020"],
            "evidence": [{"kind": kind, "official_url": "https://help.aliyun.com/test-fixture-not-real",
                          "snapshot": "evidence/fixture.txt", "sha256": checksum}
                         for kind in ("release", "pricing", "context")],
        }
        self.registry = self.root / "registry.json"
        self.write_registry()

    def write_registry(self, **changes):
        model = {**self.model, **changes}
        self.registry.write_text(json.dumps({"schema_version": 1, "currency": "CNY",
                                            "pricing_as_of": "2026-10-21", "models": [model]}), encoding="utf-8")

    def test_model_family_release_cutoff_and_evidence(self):
        ModelCatalog(self.registry)
        for changes in ({"family": "Other"}, {"release_date": "2026-10-22"},
                        {"model_id": "qwen-latest"}, {"standard_pricing": False}):
            self.write_registry(**changes)
            with self.assertRaises(ValueError):
                ModelCatalog(self.registry)
        self.write_registry()
        (self.root / "evidence" / "fixture.txt").write_text("CHANGED", encoding="utf-8")
        with self.assertRaises(ValueError):
            ModelCatalog(self.registry)

    def test_minimal_model_config_needs_no_proof_files_or_review_flags(self):
        model = dict(self.model)
        for name in ("evidence", "reviewed", "pinned", "response_model_ids"):
            model.pop(name)
        raw = {"schema_version": 1, "currency": "CNY", "pricing_as_of": "2026-10-21", "models": [model]}
        self.registry.write_text(json.dumps(raw), encoding="utf-8")
        catalog = ModelCatalog(self.registry)
        self.assertEqual(catalog.model(model["model_id"])["response_model_ids"], [model["model_id"]])
        catalog.snapshot(self.root / "minimal_snapshot")
        ModelCatalog(self.root / "minimal_snapshot" / "registry.json")

    def test_unofficial_evidence_domain_is_rejected(self):
        evidence = [{**item, "official_url": "https://untrusted.example/pricing"} for item in self.model["evidence"]]
        self.write_registry(evidence=evidence)
        with self.assertRaises(ValueError):
            ModelCatalog(self.registry)

    def test_decimal_costs_ignore_cache_discounts_and_share_agents(self):
        ledger = UsageLedger(self.root / "usage", "same-course-task", "20")
        for agent in ("agent-A", "agent-B"):
            call = ledger.reserve(self.model, 128, agent, "run", "request.json")
            record = ledger.finish(call["call_id"], self.model, usage={
                "prompt_tokens": 100, "completion_tokens": 50, "total_tokens": 150,
                "prompt_tokens_details": {"cached_tokens": 100},
            })
            self.assertEqual(record["cost_rmb"], "0.0002")
        summary = UsageLedger(self.root / "usage", "same-course-task", "20").summary()
        self.assertEqual(summary["actual_recorded_cost_rmb"], "0.0004")
        self.assertEqual(summary["call_count"], 2)
        self.assertEqual(summary["input_tokens"], 200)

    def test_context_price_tiers(self):
        model = {**self.model, "pricing_tiers": [
            {"input_tokens_up_to": 64, "input_rmb_per_million": "1", "output_rmb_per_million": "2"},
            {"input_tokens_up_to": None, "input_rmb_per_million": "3", "output_rmb_per_million": "4"},
        ]}
        self.assertEqual(official_cost(model, 100, 50), Decimal("0.0005"))

    def test_failed_unknown_usage_releases_budget_but_pending_calls_block(self):
        small = UsageLedger(self.root / "small", "task", "0.001")
        with self.assertRaises(BudgetExhausted):
            small.reserve(self.model, 128, "agent", "run", "request.json")
        ledger = UsageLedger(self.root / "unknown", "task", "20")
        call = ledger.reserve(self.model, 128, "agent", "run", "request.json")
        ledger.finish(call["call_id"], self.model, error="TimeoutError")
        self.assertTrue(ledger.summary()["accounting_complete"])
        self.assertEqual(Decimal(ledger.summary()["unreconciled_reserved_rmb"]), 0)
        ledger.reserve(self.model, 128, "agent", "run2", "request2.json")
        with self.assertRaises(UsageUncertain):
            ledger.reserve(self.model, 128, "another-agent", "another-run", "request.json")

    def test_token_totals_must_include_reasoning(self):
        ledger = UsageLedger(self.root / "totals", "task", "20")
        call = ledger.reserve(self.model, 128, "agent", "run", "request.json")
        with self.assertRaises(UsageUncertain):
            ledger.finish(call["call_id"], self.model,
                          usage={"prompt_tokens": 100, "completion_tokens": 50, "total_tokens": 250})

    def test_course_budget_cannot_be_raised(self):
        for budget in ("20.01", "0", "NaN"):
            with self.assertRaises(ValueError):
                TaskConfig(train_csv="unused", target_column="label", llm_budget_rmb=budget, evaluation_stage="released", evaluation_id="fixture", frozen_manifest="fixture").validate()

    def test_frozen_policy_rejects_task_specific_search_overrides(self):
        policy = self.root / "policy.json"
        policy.write_text(json.dumps({"max_trials": 2}), encoding="utf-8")
        result = freeze_submission(policy, self.root / "bundle")
        verify_bundle(result["manifest"])
        task = self.root / "task.json"
        raw = {"evaluation_stage": "released", "evaluation_id": "course-task",
               "frozen_manifest": result["manifest"], "train_csv": "unused.csv", "target_column": "label"}
        task.write_text(json.dumps(raw), encoding="utf-8")
        config = TaskConfig.load(task)
        self.assertEqual(config.max_trials, 2)
        task.write_text(json.dumps({**raw, "max_trials": 3}), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "overrides frozen"):
            TaskConfig.load(task)
        source = self.root / "bundle" / "superagent" / "planning" / "search_space.py"
        source.write_bytes(source.read_bytes() + b"\n# changed after submission\n")
        with self.assertRaises(ValueError):
            verify_bundle(result["manifest"])

    def test_unseen_window_uses_release_time_not_process_start(self):
        now = datetime.now(timezone.utc)
        deadline = unseen_deadline((now - timedelta(hours=1)).isoformat())
        self.assertLess(abs((deadline - now).total_seconds() - 23 * 3600), 5)
        for timestamp in ((now - timedelta(hours=25)).isoformat(),
                          (now + timedelta(hours=1)).isoformat(), "2026-10-23T12:00:00"):
            with self.assertRaises(ValueError):
                unseen_deadline(timestamp)

    def profile(self):
        return {"data_type": "tabular", "rows": 20, "features": ["PRIVATE_DATASET_NAME"],
                "numeric_columns": ["PRIVATE_DATASET_NAME"], "class_counts": {"PRIVATE_LABEL": 10, "other": 10},
                "missing_fractions": {"PRIVATE_DATASET_NAME": 0.0}, "compute_profile": "standard"}

    def test_planning_context_excludes_identity_and_test_information(self):
        context = planning_context(self.profile(), [], "accuracy", [])
        serialized = json.dumps(context)
        self.assertNotIn("PRIVATE_DATASET_NAME", serialized)
        self.assertNotIn("PRIVATE_LABEL", serialized)
        self.assertNotIn("test_csv", serialized)

    def test_mocked_model_request_records_actual_tokens(self):
        output = self.root / "run"
        output.mkdir()
        config = TaskConfig(train_csv="unused", target_column="label", llm_mode="required",
                            llm_max_output_tokens=512,
                            llm_registry=str(self.registry), llm_model_id=self.model["model_id"],
                            llm_base_url="http://127.0.0.1:1/v1")
        history = [{"candidate": {"family": "dummy"}, "status": "success", "score": 0.5}, {"candidate": {"family": "logistic", "C": 3.}, "status": "success", "score": 0.6}]
        payload = {"model": self.model["model_id"],
                   "usage": {"prompt_tokens": 100, "completion_tokens": 10, "total_tokens": 110},
                   "choices": [{"message": {"content": '{"choice": 0, "reason": "validation-driven experiment", "diagnosis": "Prior baseline establishes class frequencies", "next_action": "Compare the next candidate using validation only"}'}}]}
        with patch.dict(os.environ, {"SUPERAGENT_USAGE_ROOT": str(self.root / "shared")}):
            planner = AutonomousPlanner(config, output, "unit-fixture-task")
            with patch("superagent.planning.llm.build_opener") as mocked:
                mocked.return_value.open.return_value.__enter__.return_value.read.return_value = json.dumps(payload).encode()
                import time

                candidate, _ = planner.choose(self.profile(), history, "accuracy", time.monotonic() + 30)
            request = json.loads(next((output / "model_calls").glob("*.request.json")).read_text(encoding="utf-8"))
            menu = json.loads(request["body"]["messages"][1]["content"])["menu"]
            self.assertEqual(candidate, menu[0]["candidate"])
            self.assertEqual(planner.export_usage()["actual_recorded_cost_rmb"], "0.00012")


    def test_one_short_repair_is_charged_then_stops(self):
        import time
        output = self.root / 'repair'
        output.mkdir()
        config = TaskConfig(train_csv='unused', target_column='label', llm_mode='required',
            llm_max_output_tokens=512, llm_registry=str(self.registry), llm_model_id=self.model['model_id'],
            llm_base_url='http://127.0.0.1:1/v1')
        history = [{'candidate': {'family': 'dummy'}, 'status': 'success', 'score': .5}, {'candidate': {'family': 'logistic', 'C': 3.}, 'status': 'success', 'score': .6}]
        payload = {'model': self.model['model_id'],
                   'usage': {'prompt_tokens': 100, 'completion_tokens': 10, 'total_tokens': 110},
                   'choices': [{'message': {'content': 'invalid JSON'}}]}
        with patch.dict(os.environ, {'SUPERAGENT_USAGE_ROOT': str(self.root/'repair_ledger')}):
            planner = AutonomousPlanner(config, output, 'repair-fixture')
            with patch('superagent.planning.llm.build_opener') as mocked:
                mocked.return_value.open.return_value.__enter__.return_value.read.return_value = json.dumps(payload).encode()
                for _ in range(5):
                    planner.choose(self.profile(), history, 'accuracy', time.monotonic()+30)
                self.assertEqual(mocked.return_value.open.call_count, 3)
            self.assertEqual(planner.export_usage()['actual_recorded_cost_rmb'], '0.00036')
            requests = [json.loads(p.read_text(encoding='utf-8')) for p in (output/'model_calls').glob('*.request.json')]
            contexts = [json.loads(r['body']['messages'][1]['content']) for r in requests]
            repairs = [c for c in contexts if 'instruction' in c]
            self.assertEqual(len(repairs), 1)
            self.assertNotIn('previous_experiments', repairs[0])

    def test_stage_namespaces_do_not_mix_development_and_final_costs(self):
        from dataclasses import replace
        dev = self.root / 'dev_scope'
        final = self.root / 'final_scope'
        dev.mkdir()
        final.mkdir()
        config = TaskConfig(train_csv='unused', target_column='label')
        with patch.dict(os.environ, {'SUPERAGENT_USAGE_ROOT': str(self.root/'scopes')}):
            a = AutonomousPlanner(config, dev, 'same-task')
            b = AutonomousPlanner(replace(config, evaluation_stage='released'), final, 'same-task')
            self.assertNotEqual(a.ledger.path, b.ledger.path)
            call = a.ledger.reserve(self.model, 128, 'planner', 'run', 'fixture')
            a.ledger.finish(call['call_id'], self.model, usage={'prompt_tokens':100,'completion_tokens':50})
            self.assertEqual(b.export_usage()['course_budget_cost_rmb'], '0')
            self.assertEqual(a.export_usage()['course_budget_cost_rmb'], '0')
            self.assertEqual(a.export_usage()['actual_recorded_cost_rmb'], '0.0002')

    def test_http_failure_with_tokens_is_charged_and_without_tokens_is_exempt(self):
        import io, time
        from urllib.error import HTTPError
        history = [{'candidate': {'family': 'dummy'}, 'status': 'success', 'score': .5},
                   {'candidate': {'family': 'logistic', 'C': 3.}, 'status': 'success', 'score': .6}]
        for returned_usage in (None, {'prompt_tokens':100,'completion_tokens':50}):
            output = self.root / ('http_unknown' if returned_usage is None else 'http_known')
            output.mkdir()
            config = TaskConfig(train_csv='unused',target_column='label',llm_mode='required',
                llm_max_output_tokens=512,llm_registry=str(self.registry),llm_model_id=self.model['model_id'],
                llm_base_url='http://127.0.0.1:1/v1')
            body = {'error':'synthetic failure'}
            if returned_usage is not None:
                body['usage'] = returned_usage
            with patch.dict(os.environ,{'SUPERAGENT_USAGE_ROOT':str(output/'shared')}):
                planner=AutonomousPlanner(config,output,'http-fixture')
                with patch('superagent.planning.llm.build_opener') as mocked:
                    mocked.return_value.open.side_effect=HTTPError('http://localhost',500,'fixture',
                        {'x-request-id':'synthetic-provider-id'},io.BytesIO(json.dumps(body).encode()))
                    planner.choose(self.profile(),history,'accuracy',time.monotonic()+30)
                    self.assertEqual(mocked.return_value.open.call_count,1)
                summary=planner.export_usage()
                self.assertTrue(summary['accounting_complete'])
                self.assertEqual(summary['actual_recorded_cost_rmb'],'0' if returned_usage is None else '0.0002')
                record=planner.ledger.audit_records()['calls'][0]
                self.assertEqual(record['http_status'],500)
                self.assertEqual(record['provider_request_id'],'synthetic-provider-id')

    def test_ambiguous_timeout_is_not_retried(self):
        import time
        output = self.root / 'timeout'
        output.mkdir()
        config = TaskConfig(train_csv='unused', target_column='label', llm_mode='required',
            llm_max_output_tokens=512, llm_registry=str(self.registry), llm_model_id=self.model['model_id'],
            llm_base_url='http://127.0.0.1:1/v1')
        history = [{'candidate': {'family': 'dummy'}, 'status': 'success', 'score': .5}, {'candidate': {'family': 'logistic', 'C': 3.}, 'status': 'success', 'score': .6}]
        with patch.dict(os.environ, {'SUPERAGENT_USAGE_ROOT': str(self.root/'timeout_ledger')}):
            planner = AutonomousPlanner(config, output, 'timeout-fixture')
            with patch('superagent.planning.llm.build_opener') as mocked:
                mocked.return_value.open.side_effect = TimeoutError('Unknown server usage')
                planner.choose(self.profile(), history, 'accuracy', time.monotonic()+30)
                self.assertEqual(mocked.return_value.open.call_count, 1)
            self.assertTrue(planner.export_usage()['accounting_complete'])
            self.assertFalse(planner.export_usage()['token_usage_complete'])


if __name__ == "__main__":
    unittest.main()
