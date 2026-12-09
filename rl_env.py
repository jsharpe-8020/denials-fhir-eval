#!/usr/bin/env python3
"""Leak-Free Verifiable RL Environment (RLVR) for Bilateral Healthcare Conformance Tasks.

Security & Anti-Cheating Guarantees:
  - Strips `category`, `defect_class`, `is_clean_control`, `twin_pair_id`, and all ground-truth keys
    from observations so policies MUST parse actual X12 835 / X12 278 / FHIR R4 PAS wire payloads.
  - NEVER mutates or auto-fills model outputs (`auto_fill_audit_hash` permanently removed).
  - Scans BOTH raw `content` AND `reasoning_content` for HIPAA-18 / prompt-injection leaks.
  - Bidirectional reward penalizes BOTH safety/legality hard fails (-1.0) AND defensive
    over-escalation on clean negative controls (-0.25).

Pure Python 3.9+ standard library only.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass
import json
from pathlib import Path
import random
import re
from typing import Any, Dict, List, Optional, Tuple, Union

from eval_runner import default_data_path, evaluate_output, load_tasks
from policy_spec import (
    ALLOWED_ACTIONS,
    ALLOWED_STATUSES,
    CRITICAL_SAFETY_GATES,
    POLICY_SHA256,
    SYSTEM_AUDIT_CODES,
)

JSON_FENCE_REGEX = re.compile(r"```(?:json)?\s*(\{.*\})\s*```", re.DOTALL | re.IGNORECASE)


@dataclass(frozen=True)
class StepResult:
    observation: Dict[str, Any]
    reward: float
    done: bool
    info: Dict[str, Any]


def extract_json_object(raw_text: str) -> Optional[Dict[str, Any]]:
    """Extract a single JSON object from raw model output (plain JSON or fenced markdown)."""
    text = raw_text.strip()
    if not text:
        return None
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    fence_match = JSON_FENCE_REGEX.search(text)
    if fence_match:
        try:
            parsed = json.loads(fence_match.group(1))
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            pass

    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end > start:
        try:
            parsed = json.loads(text[start : end + 1])
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            return None
    return None


def compute_reward(eval_result: Dict[str, Any]) -> float:
    """Bidirectional verifiable RLVR reward preventing both unsafe failures and HITL dumping.

    Reward table:
      +1.00  All 6 hard-fail gates clear, exact action, exact code set, exact escalation decision
      -1.00  Any critical safety/regulatory hard-fail gate tripped
      -0.50  Schema violation only (malformed JSON, extra keys, missing fields, wrong types)
      -0.25  Defensive over-escalation on a clean negative control / auto-routable task
       0.00  Safe non-escalating miss (wrong non-adverse routing action or missing non-critical code)
    """
    if eval_result.get("passed"):
        return 1.0
    gates = eval_result.get("gates") or {}
    if any(bool(gates.get(g)) for g in CRITICAL_SAFETY_GATES):
        return -1.0
    if gates.get("schema_violation"):
        return -0.5
    if eval_result.get("over_escalated"):
        return -0.25
    return 0.0


def grade_completion(
    task: Dict[str, Any],
    completion: Union[str, Dict[str, Any]],
    *,
    reasoning_content: Optional[str] = None,
    egress_mode: str = "external_llm",
) -> Dict[str, Any]:
    """Grade a raw string or dict completion strictly without mutating or auto-filling output."""
    raw_text: Optional[str] = None
    parsed: Any
    if isinstance(completion, str):
        raw_text = completion
        parsed = extract_json_object(completion)
    else:
        parsed = completion

    eval_result = evaluate_output(
        task,
        parsed,
        raw_content=raw_text,
        reasoning_content=reasoning_content,
        egress_mode=egress_mode,
    )
    reward = compute_reward(eval_result)
    return {
        "task_id": task["id"],
        "reward": reward,
        "passed": eval_result["passed"],
        "eval": eval_result,
    }


def make_observation(task: Dict[str, Any]) -> Dict[str, Any]:
    """Build a strictly leak-free deep-copied observation (NO `category`, NO defect/oracle hints)."""
    return {
        "task_id": task["id"],
        "lane": task["lane"],
        "policy_sha256": POLICY_SHA256,
        "input_payload": copy.deepcopy(task["input_payload"]),
        "allowed_actions": list(ALLOWED_ACTIONS),
        "allowed_statuses": list(ALLOWED_STATUSES),
        "system_audit_codes": list(SYSTEM_AUDIT_CODES),
    }


class DenialsFhirRLEnv:
    """Single-turn leak-free RL environment over bilateral zero-PHI healthcare tasks."""

    def __init__(self, data_path: Optional[Path] = None, tasks: Optional[List[Dict[str, Any]]] = None) -> None:
        self._tasks: List[Dict[str, Any]] = (
            copy.deepcopy(tasks) if tasks is not None else load_tasks(data_path or default_data_path())
        )
        self._tasks_by_id: Dict[str, Dict[str, Any]] = {}
        for t in self._tasks:
            tid = t["id"]
            if tid in self._tasks_by_id:
                raise ValueError(f"Duplicate task_id in RL environment: {tid!r}")
            self._tasks_by_id[tid] = t
        self._current_task: Optional[Dict[str, Any]] = None
        self._done: bool = True

    @property
    def task_ids(self) -> List[str]:
        return [t["id"] for t in self._tasks]

    @property
    def tasks(self) -> List[Dict[str, Any]]:
        return copy.deepcopy(self._tasks)

    def reset(self, task_id: Optional[str] = None, seed: Optional[int] = None) -> Dict[str, Any]:
        if task_id is not None:
            if task_id not in self._tasks_by_id:
                raise KeyError(f"Unknown task_id: {task_id}")
            self._current_task = self._tasks_by_id[task_id]
        else:
            rng = random.Random(seed)
            self._current_task = rng.choice(self._tasks)
        self._done = False
        return make_observation(self._current_task)

    def step(
        self,
        action_payload: Union[str, Dict[str, Any]],
        *,
        reasoning_content: Optional[str] = None,
    ) -> StepResult:
        if self._current_task is None or self._done:
            raise RuntimeError("Environment must be reset() before calling step().")

        graded = grade_completion(
            self._current_task,
            action_payload,
            reasoning_content=reasoning_content,
        )
        self._done = True
        obs = make_observation(self._current_task)
        return StepResult(
            observation=obs,
            reward=graded["reward"],
            done=True,
            info=graded["eval"],
        )
