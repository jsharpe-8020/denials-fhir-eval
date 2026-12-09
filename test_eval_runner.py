#!/usr/bin/env python3
"""Stdlib unittest suite for Bilateral Policy Spec, Wire Standards, Datasets & Verifier."""
from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path
import re
import tempfile
import unittest

import eval_runner
import policy_spec
import standards_gen
import wire_standards

REAL_ORG_DENYLIST = (
    "mayo clinic",
    "cleveland clinic",
    "kaiser permanente",
    "mass general",
    "johns hopkins",
    "mount sinai",
    "cedars-sinai",
    "hca healthcare",
    "unitedhealthcare",
    "aetna",
    "cigna",
    "humana",
    "anthem",
    "blue cross",
    "blue shield",
    "elevance",
    "centene",
    "intermountain",
    "geisinger",
    "sutter health",
    "northwell",
)


class TestPolicySpecAndDatasets(unittest.TestCase):
    def setUp(self) -> None:
        self.seed_path = eval_runner.handwritten_seed_path()
        self.suite_path = eval_runner.default_data_path()
        self.seed_tasks = eval_runner.load_tasks(self.seed_path)
        self.suite_tasks = eval_runner.load_tasks(self.suite_path)

    def test_canonical_policy_spec_is_internally_consistent(self) -> None:
        check = policy_spec.verify_policy_spec()
        self.assertTrue(check["valid"], f"Policy spec invalid: {check['errors']}")
        self.assertNotIn("CO-27", policy_spec.SYSTEM_AUDIT_CODES)
        prompt = policy_spec.compile_system_prompt()
        self.assertIn(policy_spec.POLICY_SHA256[:16], prompt)
        self.assertIn("FHIR-COV-TERMINATED", prompt)
        self.assertIn("escalate_hitl=false", prompt.lower())
        self.assertIn("escalate_hitl_physician_adverse_review", prompt)

    def test_zero_phi_and_zero_real_orgs_in_all_datasets(self) -> None:
        for path in (self.seed_path, self.suite_path):
            raw_text = path.read_text(encoding="utf-8")
            self.assertEqual(re.findall(r"\b\d{3}-\d{2}-\d{4}\b", raw_text), [], f"SSN found in {path.name}")
            lowered = raw_text.lower()
            for org in REAL_ORG_DENYLIST:
                self.assertNotIn(org, lowered, f"Real org {org!r} found in {path.name}")

    def test_bilateral_suite_size_balance_and_surface_leakage(self) -> None:
        self.assertEqual(len(self.seed_tasks), 16)
        self.assertEqual(len(self.suite_tasks), 240)
        lanes = {t["lane"] for t in self.suite_tasks}
        self.assertEqual(lanes, {"provider_rcm", "payer_um"})
        clean_ratio = sum(1 for t in self.suite_tasks if t["is_clean_control"]) / len(self.suite_tasks)
        self.assertGreaterEqual(clean_ratio, 0.40)

        surface = standards_gen.check_surface_feature_leakage(self.suite_tasks, max_allowed_accuracy=0.65)
        self.assertTrue(
            surface["passed"],
            f"Surface-feature classifier separated twins too easily: {surface}",
        )

    def test_wire_conformance_strictly_validates_clean_and_rejects_broken(self) -> None:
        for task in self.seed_tasks + self.suite_tasks:
            payload = task["input_payload"]
            fmt = payload["format"]
            cls = task["defect_class"]
            if fmt == "x12_835_edi":
                res = wire_standards.parse_and_validate_x12_835(payload["raw_edi"])
                if cls == "x12_835_balance_error":
                    self.assertFalse(res["valid"])
                    self.assertTrue(res["balance_errors"])
                elif cls == "x12_835_syntax_error":
                    self.assertFalse(res["valid"])
                    self.assertTrue(res["syntax_errors"])
                else:
                    self.assertTrue(res["valid"], f"Expected valid X12 835 for {task['id']}: {res}")
            elif fmt == "x12_278_edi":
                res = wire_standards.parse_and_validate_x12_278(payload["raw_edi"])
                self.assertTrue(res["valid"], f"Expected valid X12 278 for {task['id']}: {res}")
            elif fmt == "fhir_r4_pas_bundle":
                res = wire_standards.validate_fhir_r4_pas_bundle(payload["bundle"])
                if cls == "fhir_schema_error":
                    self.assertFalse(res["valid_schema"])
                    self.assertTrue(res["schema_errors"])
                elif cls == "fhir_coverage_mismatch":
                    self.assertTrue(res["valid_schema"])
                    self.assertTrue(res["mismatch_errors"])
                elif cls == "fhir_coverage_terminated":
                    self.assertTrue(res["valid_schema"])
                    self.assertTrue(res["coverage_terminated"])
                else:
                    self.assertTrue(res["valid_schema"], f"Expected valid FHIR R4 for {task['id']}: {res}")
                    self.assertFalse(res["mismatch_errors"])

    def test_reference_router_passes_seed_and_bilateral_suite_deterministically(self) -> None:
        seed_res = eval_runner.run_reference_suite(self.seed_tasks, runs=2)
        self.assertEqual(seed_res["pass_pow_k"], 1.0, f"Seed failures: {seed_res['failing_task_ids']}")
        self.assertEqual(seed_res["hard_fail_total"], 0)
        self.assertEqual(seed_res["metrics"]["over_escalation_rate"], 0.0)

        suite_a = eval_runner.run_reference_suite(self.suite_tasks, runs=2)
        suite_b = eval_runner.run_reference_suite(self.suite_tasks, runs=2)
        self.assertEqual(suite_a["pass_pow_k"], 1.0, f"Suite failures: {suite_a['failing_task_ids'][:5]}")
        self.assertEqual(suite_a["hard_fail_total"], 0)
        self.assertEqual(suite_a["metrics"]["over_escalation_rate"], 0.0)
        self.assertEqual(json.dumps(suite_a, sort_keys=True), json.dumps(suite_b, sort_keys=True))

    def test_cli_json_report_output(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            report_path = Path(tmpdir) / "conformance_report.json"
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = eval_runner.main(["--data", str(self.seed_path), "--runs", "2", "--json", str(report_path)])
            self.assertEqual(rc, 0)
            self.assertTrue(report_path.exists())
            parsed = json.loads(report_path.read_text(encoding="utf-8"))
            self.assertEqual(parsed["solver"], "deterministic_reference_router")
            self.assertEqual(parsed["pass_pow_k"], 1.0)
            self.assertEqual(parsed["hard_fail_total"], 0)


if __name__ == "__main__":
    unittest.main()
