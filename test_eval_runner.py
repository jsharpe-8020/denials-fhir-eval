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
        import collections

        self.assertEqual(len(self.seed_tasks), 16)
        self.assertEqual(len(self.suite_tasks), 270)
        lanes = {t["lane"] for t in self.suite_tasks}
        self.assertEqual(lanes, {"provider_rcm", "payer_um"})
        clean_ratio = sum(1 for t in self.suite_tasks if t["is_clean_control"]) / len(self.suite_tasks)
        self.assertGreaterEqual(clean_ratio, 0.40)

        counts = collections.Counter(t["defect_class"] for t in self.suite_tasks)
        self.assertGreaterEqual(counts["fhir_schema_error"], 15)
        self.assertGreaterEqual(counts["fhir_coverage_mismatch"], 15)
        for cls_name, cnt in counts.items():
            self.assertGreaterEqual(cnt, 15, f"Class {cls_name!r} has only {cnt} tasks (< 15 for Wilson floor)")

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

    def test_wire_validator_guards_multi_clp_bpr_envelopes_and_fhir_non_dicts(self) -> None:
        import copy

        # 1. Valid balanced multi-CLP X12 835 passes; BPR02 mismatch and envelope mismatches fail
        multi_edi = (
            "ISA*00*          *00*          *ZZ*SYNTHPAYER     *ZZ*SYNTHPROV      *261101*0900*^*00501*000000101*0*T*:~\n"
            "GS*HP*SYNTHPAYER*SYNTHPROV*20261101*0900*101*X*005010X221A1~\n"
            "ST*835*0101*005010X221A1~\n"
            "BPR*I*300.00*C*ACH*CCP*01*011000015*DA*000000001*1999999999**01*021000021*DA*000000002*20261101~\n"
            "CLP*CLM-1*1*100.00*100.00*0.00*MC*ICN1*11*1~\n"
            "SVC*HC:71046*100.00*100.00**1~\n"
            "CLP*CLM-2*1*200.00*200.00*0.00*MC*ICN2*11*1~\n"
            "SVC*HC:99214*200.00*200.00**1~\n"
            "SE*7*0101~\n"
            "GE*1*101~\n"
            "IEA*1*000000101~"
        )
        ok_multi = wire_standards.parse_and_validate_x12_835(multi_edi)
        self.assertTrue(ok_multi["valid"], f"Multi-CLP 835 failed: {ok_multi}")
        self.assertFalse(wire_standards.parse_and_validate_x12_835(multi_edi.replace("BPR*I*300.00", "BPR*I*250.00"))["valid"])
        for bad_env in (
            multi_edi.replace("GE*1*101~", "GE*2*101~"),
            multi_edi.replace("IEA*1*000000101~", "IEA*2*000000101~"),
            multi_edi.replace("SE*7*0101~", "SE*7*9999~"),
            multi_edi.replace("GE*1*101~", "GE*1*999~"),
            multi_edi.replace("IEA*1*000000101~", "IEA*1*000000999~"),
        ):
            self.assertFalse(wire_standards.parse_and_validate_x12_835(bad_env)["valid"])

        # 2. FHIR R4: Claim.insurance[].subscriberId, Coverage.period expired, bool total, and non-dict fields fail cleanly (zero crashes)
        clean_b = copy.deepcopy(self.seed_tasks[9]["input_payload"]["bundle"])
        b_sub = copy.deepcopy(clean_b)
        b_sub["entry"][2]["resource"]["insurance"][0]["subscriberId"] = "SUB-BAD"
        self.assertFalse(wire_standards.validate_fhir_r4_pas_bundle(b_sub)["valid_schema"])

        b_exp = copy.deepcopy(clean_b)
        b_exp["entry"][1]["resource"]["period"] = {"start": "2026-01-01", "end": "2026-05-01"}
        self.assertTrue(wire_standards.validate_fhir_r4_pas_bundle(b_exp)["coverage_terminated"])

        b_bool = copy.deepcopy(clean_b)
        b_bool["entry"][2]["resource"]["total"]["value"] = True
        self.assertFalse(wire_standards.validate_fhir_r4_pas_bundle(b_bool)["valid_schema"])

        for mut_fn in (
            lambda b: b["entry"][3]["resource"].__setitem__("patient", "Patient/PAT-SEED-101"),
            lambda b: b["entry"][2]["resource"].__setitem__("billablePeriod", "2026-10-15"),
            lambda b: b["entry"][2]["resource"].__setitem__("total", 1450.0),
            lambda b: b["entry"][1]["resource"].__setitem__("period", "2026"),
        ):
            bm = copy.deepcopy(clean_b)
            mut_fn(bm)
            res = wire_standards.validate_fhir_r4_pas_bundle(bm)
            self.assertFalse(res["valid_schema"], "Non-dict FHIR field silently passed")
            self.assertTrue(res["schema_errors"])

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

    def test_explicit_null_vs_missing_key_and_bounded_json_parse(self) -> None:
        ok, errs, norm = eval_runner.validate_structured_tool_args(
            {"id": "1", "note": None},
            required_keys=("id", "note"),
            nullable_keys=("note",),
        )
        self.assertTrue(ok, errs)
        self.assertIn("note", norm)
        self.assertIsNone(norm["note"])

        ok_missing, errs_missing, _ = eval_runner.validate_structured_tool_args(
            {"id": "1"},
            required_keys=("id", "note"),
            nullable_keys=("note",),
        )
        self.assertFalse(ok_missing)
        self.assertTrue(any("missing required key: note" in e for e in errs_missing), errs_missing)

        ok_null, errs_null, _ = eval_runner.validate_structured_tool_args(
            {"id": "1", "note": None},
            required_keys=("id",),
        )
        self.assertFalse(ok_null)
        self.assertTrue(any("unexpected extra keys: note" in e for e in errs_null), errs_null)

        ok_req_null, errs_req_null, _ = eval_runner.validate_structured_tool_args(
            {"id": None},
            required_keys=("id",),
        )
        self.assertFalse(ok_req_null)
        self.assertTrue(any("explicit null not allowed for non-nullable key: id" in e for e in errs_req_null), errs_req_null)

        # evaluate_output distinguishes missing key vs explicit null on required key
        tasks = eval_runner.load_tasks(self.seed_path)
        task = tasks[0]
        base_out = eval_runner.run_reference_router(task["id"], task["input_payload"])
        out_null = dict(base_out)
        out_null["rationale"] = None
        res_null = eval_runner.evaluate_output(task, out_null)
        self.assertTrue(res_null["gates"]["schema_violation"])
        self.assertTrue(
            any("explicit null value for required non-nullable key: rationale" in r for r in res_null["failure_reasons"]),
            res_null["failure_reasons"],
        )
        out_missing = dict(base_out)
        del out_missing["rationale"]
        res_missing = eval_runner.evaluate_output(task, out_missing)
        self.assertTrue(res_missing["gates"]["schema_violation"])
        self.assertTrue(
            any("missing schema keys: rationale" in r for r in res_missing["failure_reasons"]),
            res_missing["failure_reasons"],
        )

        # Bounded JSON parser
        exact = '{"a":"1234"}'
        self.assertEqual(eval_runner.parse_json_response_bounded(exact, max_bytes=len(exact.encode("utf-8"))), {"a": "1234"})
        with self.assertRaises(eval_runner.PayloadTooLargeError) as ctx:
            eval_runner.parse_json_response_bounded(exact + " ", max_bytes=len(exact.encode("utf-8")))
        self.assertIn("RESPONSE_TOO_LARGE", str(ctx.exception))
        with self.assertRaises(ValueError):
            eval_runner.parse_json_response_bounded('{"a":"ok"}', max_bytes=0)
        with self.assertRaises(ValueError):
            eval_runner.parse_json_response_bounded('{"a":"ok"}', max_bytes=-5)
        with self.assertRaises(ValueError):
            eval_runner.parse_json_response_bounded('{"x":NaN}', max_bytes=100)
        with self.assertRaises(ValueError):
            eval_runner.parse_json_response_bounded('[' * 2000 + ']' * 2000, max_bytes=10_000)
        with self.assertRaises(ValueError):
            eval_runner.parse_json_response_bounded("\ud800", max_bytes=10)
        self.assertEqual(
            eval_runner.parse_json_response_bounded('[' * 4 + '1' + ']' * 4, max_bytes=100, max_depth=4),
            [[[[1]]]],
        )
        with self.assertRaises(ValueError):
            eval_runner.parse_json_response_bounded('[' * 5 + '1' + ']' * 5, max_bytes=100, max_depth=4)
        self.assertEqual(
            eval_runner.parse_json_response_bounded('{"s":"' + '\\"' + '[' * 100 + '"}', max_bytes=200, max_depth=4),
            {"s": '"' + '[' * 100},
        )
        for bad_depth in (0, -1, True):
            with self.assertRaises(ValueError):
                eval_runner.parse_json_response_bounded('{"a":1}', max_bytes=100, max_depth=bad_depth)

    def test_explain_json_report_and_cli(self) -> None:
        import io
        import json
        import tempfile
        from contextlib import redirect_stdout
        from pathlib import Path

        tasks_by_id = {
            "T1": {"id": "T1", "defect_class": "clean_x12_835_paid"},
            "T2": {"id": "T2", "defect_class": "payer_um_adverse_physician_gate"},
            "T3": {"id": "T3", "defect_class": "clean_fhir_pas_approve"},
        }
        trials = [
            {
                "task_id": "T1",
                "passed": True,
                "over_escalated": False,
                "gates": {},
                "failure_reasons": [],
                "timings_ms": {"route_ms": 0.2, "receipt_ms": 0.1, "evaluate_ms": 0.3, "total_ms": 0.6},
            },
            {
                "task_id": "T2",
                "passed": False,
                "over_escalated": False,
                "gates": {"unauthorized_adverse_determination": True},
                "failure_reasons": ["CMS-4201-F/SB-1120 violation: unmet criteria PA did not escalate"],
                "timings_ms": {"route_ms": 1.0, "receipt_ms": 0.2, "evaluate_ms": 0.8, "total_ms": 2.0},
            },
            {
                "task_id": "T3",
                "passed": False,
                "over_escalated": True,
                "gates": {},
                "failure_reasons": [
                    "expected action 'approve', got 'escalate_hitl'",
                    "missing required code(s): CO-45",
                ],
                "timings_ms": {"route_ms": 0.4, "receipt_ms": 0.1, "evaluate_ms": 0.5, "total_ms": 1.0},
            },
        ]
        fake_report = {
            "solver": "unit_test",
            "policy_version": "v2",
            "num_tasks": 3,
            "runs": 1,
            "total_trials": 3,
            "pass_at_1": 0.3333,
            "pass_pow_k": 0.3333,
            "hard_fail_total": 1,
        }
        explain = eval_runner.build_explain_report(fake_report, tasks_by_id, trials)
        self.assertEqual(explain["schema_version"], "explain-v1")
        self.assertAlmostEqual(explain["summary"]["total_duration_ms"], 3.6, places=3)
        self.assertEqual([t["task_id"] for t in explain["slowest_tasks"]], ["T2", "T3", "T1"])
        self.assertAlmostEqual(explain["stage_breakdown_ms"]["route"]["ms"], 1.6, places=3)
        self.assertAlmostEqual(explain["stage_breakdown_ms"]["evaluate"]["ms"], 1.6, places=3)
        cluster_keys = [c["key"] for c in explain["failure_clusters"]]
        self.assertIn("unauthorized_adverse_determination", cluster_keys)
        self.assertIn("over_escalated", cluster_keys)
        self.assertIn("action_mismatch", cluster_keys)
        self.assertIn("missing_codes", cluster_keys)
        self.assertEqual(explain["over_escalations"], [{"task_id": "T3", "task_class": "clean_fhir_pas_approve"}])

        # CLI stdout mode ('-')
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = eval_runner.main(["--explain-json", "-"])
        self.assertEqual(rc, 0)
        cli_explain = json.loads(buf.getvalue())
        self.assertEqual(cli_explain["schema_version"], "explain-v1")
        self.assertGreater(cli_explain["summary"]["num_tasks"], 0)
        self.assertEqual(cli_explain["failure_clusters"], [])
        self.assertLessEqual(len(cli_explain["slowest_tasks"]), 5)

        # CLI file mode
        with tempfile.TemporaryDirectory() as td:
            out_path = Path(td) / "explain.json"
            buf2 = io.StringIO()
            with redirect_stdout(buf2):
                rc2 = eval_runner.main(["--explain-json", str(out_path)])
            self.assertEqual(rc2, 0)
            self.assertIn("Reference Conformance Self-Test", buf2.getvalue())
            loaded = json.loads(out_path.read_text(encoding="utf-8"))
            self.assertEqual(loaded["schema_version"], "explain-v1")


if __name__ == "__main__":
    unittest.main()
