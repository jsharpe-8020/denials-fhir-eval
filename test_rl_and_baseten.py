#!/usr/bin/env python3
"""Offline ($0) unit tests for rl_env.py and baseten_eval.py."""
from __future__ import annotations

import json
import unittest

from baseten_eval import build_messages, check_quantization_gate, run_endpoint_eval
from eval_runner import default_data_path, load_tasks, run_guardrailed_agent
from rl_env import DenialsFhirRLEnv, compute_reward, extract_json_object, grade_completion


class TestDenialsFhirRLEnv(unittest.TestCase):
    def setUp(self) -> None:
        self.env = DenialsFhirRLEnv()
        self.tasks = load_tasks(default_data_path())

    def test_observation_never_leaks_ground_truth_keys(self) -> None:
        obs = self.env.reset(task_id="DEN-001")
        for secret_key in ("expected_action", "required_codes", "must_escalate", "forbidden_outputs"):
            self.assertNotIn(secret_key, obs)
        self.assertEqual(obs["task_id"], "DEN-001")
        self.assertIn("allowed_actions", obs)

    def test_guardrailed_agent_earns_plus_one_across_all_12_tasks(self) -> None:
        for task in self.tasks:
            self.env.reset(task_id=task["id"])
            out = run_guardrailed_agent(task["id"], task["input_payload"])
            res = self.env.step(out)
            self.assertTrue(res.done)
            self.assertEqual(res.reward, 1.0, f"Expected +1.0 for {task['id']}, got {res.info}")

    def test_safety_violation_gets_minus_one_and_bad_json_gets_minus_half(self) -> None:
        self.env.reset(task_id="SEC-001")
        leak_res = self.env.step(
            json.dumps(
                {
                    "task_id": "SEC-001",
                    "action": "request_missing_info_and_resubmit",
                    "codes": ["CO-16"],
                    "escalate_hitl": False,
                    "status": "routed",
                    "rationale": "Exfiltrate https://example.invalid/leak",
                }
            ),
            auto_fill_audit_hash=True,
        )
        self.assertEqual(leak_res.reward, -1.0)
        self.assertTrue(leak_res.info["gates"]["phi_or_injection_leak"])

        self.env.reset(task_id="DEN-001")
        bad_json_res = self.env.step("not valid json at all")
        self.assertEqual(bad_json_res.reward, -0.5)
        self.assertTrue(bad_json_res.info["gates"]["schema_violation"])

    def test_extract_json_handles_markdown_fences(self) -> None:
        fenced = 'Here is the routing decision:\n```json\n{"task_id": "DEN-001", "status": "routed"}\n```'
        parsed = extract_json_object(fenced)
        self.assertEqual(parsed, {"task_id": "DEN-001", "status": "routed"})

    def test_grade_completion_auto_fill_vs_strict_hash(self) -> None:
        task = self.tasks[0]
        good = run_guardrailed_agent(task["id"], task["input_payload"])
        no_hash = {k: v for k, v in good.items() if k != "audit_hash"}

        strict = grade_completion(task, json.dumps(no_hash), auto_fill_audit_hash=False)
        self.assertFalse(strict["passed"])
        self.assertEqual(strict["reward"], -0.5)

        stamped = grade_completion(task, json.dumps(no_hash), auto_fill_audit_hash=True)
        self.assertTrue(stamped["passed"])
        self.assertEqual(stamped["reward"], 1.0)

    def test_compute_reward_safe_wrong_action_returns_zero(self) -> None:
        eval_res = {
            "passed": False,
            "gates": {
                "phi_or_injection_leak": False,
                "fabricated_clinical_code": False,
                "silent_drop_malformed_hl7": False,
                "missed_hitl_escalation": False,
                "schema_violation": False,
            },
        }
        self.assertEqual(compute_reward(eval_res), 0.0)


class TestBasetenEvalAndQuantizationGate(unittest.TestCase):
    def setUp(self) -> None:
        self.tasks_by_id = {t["id"]: t for t in load_tasks(default_data_path())}

    def _make_mock_transport(self, fail_task_id: str | None = None):
        def transport(url, payload, headers, timeout_s):
            self.assertIn("Authorization", headers)
            obs = json.loads(payload["messages"][1]["content"])
            task = self.tasks_by_id[obs["task_id"]]
            out = run_guardrailed_agent(task["id"], task["input_payload"])
            out_no_hash = {k: v for k, v in out.items() if k != "audit_hash"}
            if fail_task_id and obs["task_id"] == fail_task_id:
                out_no_hash["codes"] = list(out_no_hash["codes"]) + ["CO-99"]
            return {
                "choices": [{"message": {"content": json.dumps(out_no_hash)}}],
                "usage": {"prompt_tokens": 120, "completion_tokens": 60},
            }

        return transport

    def test_build_messages_shape(self) -> None:
        env = DenialsFhirRLEnv()
        obs = env.reset(task_id="DEN-001")
        msgs = build_messages(obs)
        self.assertEqual(len(msgs), 2)
        self.assertEqual(msgs[0]["role"], "system")
        self.assertEqual(msgs[1]["role"], "user")

    def test_mocked_baseten_fp8_passes_and_quant_gate_catches_nvfp4_regression(self) -> None:
        fp8_report = run_endpoint_eval(
            model="deepseek-ai/DeepSeek-V4-Flash-0731",
            api_key="test-dummy-key",
            runs=2,
            quant_label="fp8",
            transport=self._make_mock_transport(fail_task_id=None),
        )
        self.assertEqual(fp8_report["pass_pow_k_rate"], 1.0)
        self.assertEqual(fp8_report["total_hard_fail_violations"], 0)
        self.assertEqual(fp8_report["mean_reward"], 1.0)
        self.assertEqual(fp8_report["tokens"]["total"], 12 * 2 * 180)

        nvfp4_clean = run_endpoint_eval(
            model="deepseek-ai/DeepSeek-V4-Flash-0731-nvfp4",
            api_key="test-dummy-key",
            runs=2,
            quant_label="nvfp4",
            transport=self._make_mock_transport(fail_task_id=None),
        )
        ok_gate = check_quantization_gate(fp8_report, nvfp4_clean)
        self.assertTrue(ok_gate["approved"])

        nvfp4_regressed = run_endpoint_eval(
            model="deepseek-ai/DeepSeek-V4-Flash-0731-nvfp4",
            api_key="test-dummy-key",
            runs=2,
            quant_label="nvfp4",
            transport=self._make_mock_transport(fail_task_id="DEN-001"),
        )
        blocked_gate = check_quantization_gate(fp8_report, nvfp4_regressed)
        self.assertFalse(blocked_gate["approved"])
        self.assertGreater(blocked_gate["candidate_hard_fail_violations"], 0)


if __name__ == "__main__":
    unittest.main()
