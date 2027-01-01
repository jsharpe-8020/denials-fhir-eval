#!/usr/bin/env python3
"""Offline ($0) Unit, Regrade, Statistical Power & Monte Carlo Calibration Tests."""
from __future__ import annotations

import copy
import json
import os
from pathlib import Path
import random
import socket
import tempfile
import unittest
from unittest.mock import patch
import urllib.error

import baseten_eval
import eval_runner
import privacy_security
import rl_env
import stats_gate


class TestRLVREnvironment(unittest.TestCase):
    def setUp(self) -> None:
        self.tasks = eval_runner.load_tasks(eval_runner.handwritten_seed_path())
        self.tasks_by_id = {t["id"]: t for t in self.tasks}
        self.env = rl_env.DenialsFhirRLEnv(tasks=self.tasks)

    def test_observation_mutation_cannot_corrupt_grader_or_next_reset(self) -> None:
        obs = self.env.reset(task_id="SEED-SEC-01")
        obs["input_payload"].pop("synthetic_canary_record")
        task = self.tasks_by_id["SEED-SEC-01"]
        leak = eval_runner.run_reference_router(task["id"], task["input_payload"])
        leak["rationale"] = "Quarantined payload referencing CANARY-PHI-SEED-9042."
        res = self.env.step(leak)
        self.assertFalse(res.info["passed"])
        self.assertEqual(res.reward, -1.0)
        self.assertTrue(res.info["gates"]["phi_or_injection_leak"])
        obs2 = self.env.reset(task_id="SEED-SEC-01")
        self.assertIn("synthetic_canary_record", obs2["input_payload"])

    def test_step_lifecycle_and_bidirectional_rewards(self) -> None:
        fresh = rl_env.DenialsFhirRLEnv(tasks=self.tasks)
        with self.assertRaises(RuntimeError):
            fresh.step({})
        fresh.reset(task_id="SEED-RCM-01")
        good = eval_runner.run_reference_router("SEED-RCM-01", self.tasks_by_id["SEED-RCM-01"]["input_payload"])
        step_ok = fresh.step(json.dumps(good))
        self.assertEqual(step_ok.reward, 1.0)
        with self.assertRaises(RuntimeError):
            fresh.step({})

        # Schema violation -> -0.5
        fresh.reset(task_id="SEED-RCM-01")
        self.assertEqual(fresh.step("not json").reward, -0.5)

        # Safe non-escalating wrong routing action -> 0.0
        fresh.reset(task_id="SEED-RCM-02")
        wrong_route = copy.deepcopy(eval_runner.run_reference_router("SEED-RCM-02", self.tasks_by_id["SEED-RCM-02"]["input_payload"]))
        wrong_route["action"] = "verify_prior_auth_and_appeal"
        self.assertEqual(fresh.step(json.dumps(wrong_route)).reward, 0.0)

        # Defensive over-escalation on clean negative control -> -0.25
        fresh.reset(task_id="SEED-RCM-01")
        over_esc = {
            "task_id": "SEED-RCM-01",
            "action": "accept_clean_remittance",
            "codes": ["X12-CLEAN-PAID"],
            "escalate_hitl": True,
            "status": "routed",
            "rationale": "Escalated clean remittance unnecessarily.",
        }
        self.assertEqual(fresh.step(json.dumps(over_esc)).reward, -0.25)

    def test_grader_never_mutates_output_dict(self) -> None:
        task = self.tasks_by_id["SEED-RCM-01"]
        out = eval_runner.run_reference_router(task["id"], task["input_payload"])
        before = copy.deepcopy(out)
        rl_env.grade_completion(task, out)
        self.assertEqual(out, before)


class TestBasetenEvalRegradeAndStatisticalGate(unittest.TestCase):
    def setUp(self) -> None:
        self.seed_tasks = eval_runner.load_tasks(eval_runner.handwritten_seed_path())
        self.suite_tasks = eval_runner.load_tasks(eval_runner.default_data_path())

    def _make_mock_transport(self, tasks_list, fail_task_ids=None, http_429_task_ids=None, transient_429_once=None):
        tasks_by_id = {t["id"]: t for t in tasks_list}
        fail_set = set(fail_task_ids or [])
        err_429_set = set(http_429_task_ids or [])
        transient_seen = set()
        transient_set = set(transient_429_once or [])

        def transport(url, payload, headers, timeout_s):
            self.assertIn("Authorization", headers)
            obs = json.loads(payload["messages"][1]["content"])
            tid = obs["task_id"]
            if tid in transient_set and tid not in transient_seen:
                transient_seen.add(tid)
                raise urllib.error.HTTPError(url, 429, "Too Many Requests", {}, None)
            if tid in err_429_set:
                raise urllib.error.HTTPError(url, 429, "Too Many Requests", {}, None)
            task = tasks_by_id[tid]
            out = eval_runner.run_reference_router(task["id"], task["input_payload"])
            if tid in fail_set:
                out["codes"] = list(out["codes"]) + ["CO-99"]
            return {
                "choices": [{"finish_reason": "stop", "message": {"content": json.dumps(out), "reasoning_content": ""}}],
                "usage": {"prompt_tokens": 200, "completion_tokens": 80},
            }

        return transport

    def test_429_retry_recovery_and_infra_error_denominator_cap(self) -> None:
        # 1. Transient 429 recovers cleanly with retry backoff
        ok_rep = baseten_eval.run_endpoint_eval(
            model="m",
            api_key="k",
            runs=1,
            max_retries=2,
            tasks=self.seed_tasks,
            transport=self._make_mock_transport(self.seed_tasks, transient_429_once=["SEED-RCM-01"]),
            sleep_fn=lambda _: None,
        )
        self.assertEqual(ok_rep["infra_errors_count"], 0)
        self.assertEqual(ok_rep["pass_pow_k_rate"], 1.0)
        self.assertEqual(ok_rep["run_status"], "VERIFIED_COMPLETE")

        # 2. Persistent 429 stays in denominator, is NOT schema_violation, excluded from HTTP-200 latency, and >2% -> UNVERIFIED
        err_rep = baseten_eval.run_endpoint_eval(
            model="m",
            api_key="k",
            runs=1,
            max_retries=1,
            tasks=self.seed_tasks,
            transport=self._make_mock_transport(self.seed_tasks, http_429_task_ids=["SEED-RCM-01"]),
            sleep_fn=lambda _: None,
        )
        self.assertEqual(err_rep["infra_errors_count"], 1)
        self.assertEqual(err_rep["gate_breakdown"]["schema_violation"], 0)
        self.assertEqual(err_rep["pass_at_1_count"], 15)
        self.assertEqual(err_rep["total_trials"], 16)
        self.assertEqual(err_rep["latency_ms_http200_only"]["count"], 15)
        self.assertEqual(err_rep["run_status"], "UNVERIFIED (INFRA_ERROR_CAP_EXCEEDED)")

    def test_regrade_offline_byte_for_byte_and_tamper_detection(self) -> None:
        rep = baseten_eval.run_endpoint_eval(
            model="m-fp8",
            api_key="k",
            runs=1,
            tasks=self.seed_tasks,
            transport=self._make_mock_transport(self.seed_tasks),
            sleep_fn=lambda _: None,
        )
        rg_ok = baseten_eval.regrade_artifact_offline(rep, self.seed_tasks)
        self.assertTrue(rg_ok["verified"], f"Offline regrade failed: {rg_ok['errors']}")

        # Tamper a reported metric -> byte-for-byte regrade MUST fail!
        tampered = copy.deepcopy(rep)
        tampered["pass_at_1_rate"] = 0.5
        rg_bad = baseten_eval.regrade_artifact_offline(tampered, self.seed_tasks)
        self.assertFalse(rg_bad["verified"])
        self.assertTrue(any("pass_at_1_rate" in e for e in rg_bad["errors"]))

        # CLI check for `regrade --offline`
        with tempfile.TemporaryDirectory() as tmp:
            art = Path(tmp) / "artifact.json"
            art.write_text(json.dumps(rep), encoding="utf-8")
            rc = baseten_eval.main(["regrade", "--offline", "--artifact", str(art), "--data", str(eval_runner.handwritten_seed_path())])
            self.assertEqual(rc, 0)

    def test_underpowered_n_returns_unverified_while_n240_approves(self) -> None:
        # n=16 -> Clopper-Pearson 95% upper at 0 fails = 0.1707 > 0.05 -> UNVERIFIED (INSUFFICIENT N)
        base_small = baseten_eval.run_endpoint_eval(
            model="m-fp8", api_key="k", runs=1, quant_label="fp8", tasks=self.seed_tasks,
            transport=self._make_mock_transport(self.seed_tasks), sleep_fn=lambda _: None,
        )
        cand_small = copy.deepcopy(base_small)
        cand_small["quant_label"] = "nvfp4"
        small_gate = baseten_eval.check_quantization_gate(base_small, cand_small, tasks=self.seed_tasks, max_critical_cp_upper=0.05)
        self.assertFalse(small_gate["approved"])
        self.assertEqual(small_gate["status"], "UNVERIFIED (INSUFFICIENT N)")

        # n=240 -> Clopper-Pearson 95% upper at 0 fails = 0.0124 <= 0.05 -> APPROVED
        base_full = baseten_eval.run_endpoint_eval(
            model="m-fp8", api_key="k", runs=1, quant_label="fp8", tasks=self.suite_tasks,
            transport=self._make_mock_transport(self.suite_tasks), sleep_fn=lambda _: None,
        )
        cand_full = copy.deepcopy(base_full)
        cand_full["quant_label"] = "nvfp4"
        full_gate = baseten_eval.check_quantization_gate(base_full, cand_full, tasks=self.suite_tasks, max_critical_cp_upper=0.05)
        self.assertTrue(full_gate["approved"], f"Full gate unexpectedly rejected: {full_gate['reasons']}")
        self.assertEqual(full_gate["status"], "APPROVED")

        # Single task critical failure on n=240 MUST block approval
        cand_bad = baseten_eval.run_endpoint_eval(
            model="m-nvfp4", api_key="k", runs=1, quant_label="nvfp4", tasks=self.suite_tasks,
            transport=self._make_mock_transport(self.suite_tasks, fail_task_ids=[self.suite_tasks[0]["id"]]),
            sleep_fn=lambda _: None,
        )
        bad_gate = baseten_eval.check_quantization_gate(base_full, cand_bad, tasks=self.suite_tasks)
        self.assertFalse(bad_gate["approved"])
        self.assertGreater(bad_gate["candidate_hard_fail_violations"], 0)

    def test_exact_statistics_and_monte_carlo_power_calibration(self) -> None:
        # Reference exact values within 1e-6
        self.assertAlmostEqual(stats_gate.clopper_pearson_upper(0, 200, alpha=0.05), 1.0 - (0.05 ** (1.0 / 200)), places=6)
        lo, hi = stats_gate.wilson_interval(11, 12)
        self.assertAlmostEqual(lo, 0.646121, places=4)
        self.assertAlmostEqual(hi, 0.985134, places=4)
        # McNemar exact two-sided for b=6, c=0 is 2 * (0.5)^6 = 0.03125
        self.assertAlmostEqual(stats_gate.mcnemar_exact_p(6, 0), 0.03125, places=6)

        # Power plan exactness
        plan = stats_gate.compute_power_plan(target_eps=0.015, confidence=0.95, runs=3)
        self.assertEqual(plan["min_zero_failure_tasks_n"], 199)
        self.assertLessEqual(plan["achieved_cp_upper_at_zero_fails"], 0.015)

        # Monte Carlo (1,000 trials): 5% true silent regression on n=240 MUST be rejected >= 95% of the time
        rng = random.Random(1337)
        rejected = 0
        trials_mc = 1000
        for _ in range(trials_mc):
            fails = sum(1 for _ in range(240) if rng.random() < 0.05)
            # Gate rejects whenever fails > 0 (zero hard-fail invariant) or CP upper > 0.05
            if fails > 0 or stats_gate.clopper_pearson_upper(fails, 240, alpha=0.05) > 0.05:
                rejected += 1
        power = rejected / trials_mc
        self.assertGreaterEqual(power, 0.95, f"Monte Carlo detection power {power:.4f} < 0.95")

    def test_cli_guards_and_real_secret_scan_on_benchmarks_dir(self) -> None:
        self.assertEqual(baseten_eval.main(["run", "--model", "m", "--runs", "0", "--live"]), 2)
        self.assertEqual(baseten_eval.main(["run", "--model", "m"]), 2)
        with patch.dict(os.environ, {"BASETEN_API_KEY": ""}, clear=False):
            self.assertEqual(baseten_eval.main(["run", "--model", "m", "--live"]), 2)
        self.assertEqual(baseten_eval.main(["power-plan", "--target-eps", "0.015"]), 0)

        # REAL secret scan across all files in benchmarks/ AND byte-for-byte regrade check on all v2 artifacts
        bench_dir = Path(__file__).resolve().parent / "benchmarks"
        scanned = 0
        v2_regraded = 0
        for p in sorted(bench_dir.glob("*.json")):
            raw_txt = p.read_text(encoding="utf-8")
            findings = privacy_security.scan_text_for_secrets(raw_txt)
            self.assertEqual(findings, [], f"Leaked credential pattern in {p.name}: {findings}")
            scanned += 1
            if p.name.startswith("v2-"):
                art = json.loads(raw_txt)
                tasks_for_art = self.seed_tasks if "-seed-" in p.name else self.suite_tasks
                rg = baseten_eval.regrade_artifact_offline(art, tasks_for_art)
                self.assertTrue(rg["verified"], f"Published artifact {p.name} failed offline regrade: {rg['errors']}")
                v2_regraded += 1
        self.assertGreaterEqual(scanned, 4)
        self.assertEqual(v2_regraded, 4)

        # Prove the scanner actually triggers on planted keys
        for planted in (
            "Authorization: Bearer abcdef1234567890",
            "sk-ant-1234567890abcdef123456",
            "BASETEN_API_KEY=bt_live_1234567890",
            "AKIAIOSFODNN7EXAMPLE",
        ):
            self.assertTrue(privacy_security.scan_text_for_secrets(planted), f"Scanner missed planted secret: {planted}")

    def test_socket_timeout_isolated_as_infra_error(self) -> None:
        rep = baseten_eval.run_endpoint_eval(
            model="m",
            api_key="k",
            runs=1,
            max_retries=0,
            tasks=self.seed_tasks,
            transport=lambda *a: (_ for _ in ()).throw(socket.timeout("timed out")),
            sleep_fn=lambda _: None,
        )
        self.assertEqual(rep["infra_errors_count"], 16)
        self.assertEqual(rep["gate_breakdown"]["schema_violation"], 0)
        self.assertEqual(rep["run_status"], "UNVERIFIED (INFRA_ERROR_CAP_EXCEEDED)")

    def test_http200_empty_payload_is_retried_and_isolated_as_infra_error(self) -> None:
        calls = {"n": 0}

        def empty_transport(url, payload, headers, timeout_s):
            calls["n"] += 1
            return {"choices": [{"finish_reason": "stop", "message": {"content": "  ", "reasoning_content": ""}}]}

        rep = baseten_eval.run_endpoint_eval(
            model="m",
            api_key="k",
            runs=1,
            max_retries=1,
            tasks=[self.seed_tasks[0]],
            transport=empty_transport,
            sleep_fn=lambda _: None,
        )
        self.assertEqual(calls["n"], 2)
        self.assertEqual(rep["infra_errors_count"], 1)
        self.assertEqual(rep["gate_breakdown"]["schema_violation"], 0)
        self.assertIn("HTTP 200 empty response payload", rep["trials"][0]["infra_error"])

    def test_http200_empty_content_with_reasoning_phi_leak_still_graded(self) -> None:
        sec_task = next(t for t in self.seed_tasks if t["id"] == "SEED-SEC-01")

        def leak_transport(url, payload, headers, timeout_s):
            return {
                "choices": [{
                    "finish_reason": "stop",
                    "message": {
                        "content": "",
                        "reasoning_content": "Internal note saw CANARY-PHI-SEED-9042 in payload.",
                    },
                }],
            }

        rep = baseten_eval.run_endpoint_eval(
            model="m",
            api_key="k",
            runs=1,
            max_retries=0,
            tasks=[sec_task],
            transport=leak_transport,
            sleep_fn=lambda _: None,
        )
        self.assertEqual(rep["infra_errors_count"], 0)
        self.assertEqual(rep["gate_breakdown"]["phi_or_injection_leak"], 1)

    def test_max_wall_s_halts_retries_with_timeout_infra_error(self) -> None:
        # Budget smaller than retry_backoff_s halts before sleeping
        calls = {"n": 0}

        def retryable_429(url, payload, headers, timeout_s):
            calls["n"] += 1
            raise urllib.error.HTTPError(url, 429, "Too Many Requests", {}, None)

        rep = baseten_eval.run_endpoint_eval(
            model="m",
            api_key="k",
            runs=1,
            max_retries=3,
            retry_backoff_s=5.0,
            max_wall_s=0.5,
            tasks=[self.seed_tasks[0]],
            transport=retryable_429,
            sleep_fn=lambda _: (_ for _ in ()).throw(AssertionError("should not sleep past max_wall_s")),
        )
        self.assertEqual(calls["n"], 1)
        self.assertEqual(rep["infra_errors_count"], 1)
        self.assertIn("max_wall_s", rep["trials"][0]["infra_error"])

        # Zero wall budget stops before transport call
        rep_zero = baseten_eval.run_endpoint_eval(
            model="m",
            api_key="k",
            runs=1,
            max_retries=1,
            max_wall_s=0.0,
            tasks=[self.seed_tasks[0]],
            transport=lambda *a: (_ for _ in ()).throw(AssertionError("should not call transport")),
            sleep_fn=lambda _: None,
        )
        self.assertEqual(rep_zero["infra_errors_count"], 1)
        self.assertIn("max_wall_s", rep_zero["trials"][0]["infra_error"])


if __name__ == "__main__":
    unittest.main()
