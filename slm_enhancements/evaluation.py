"""Evaluation harness for enhanced mAIstro configurations."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List


TEST_CASE_DIR = Path("evaluation/test_cases")


@dataclass
class EvaluationConfig:
    name: str
    enable_constrained_decoding: bool = False
    enable_artifact_store: bool = False
    enable_context_manager: bool = False
    enable_rag: bool = False
    enable_self_refine: bool = False
    enable_presets: bool = False
    use_awq: bool = False


def load_evaluation_tasks() -> Dict[str, List[Dict[str, Any]]]:
    tasks: Dict[str, List[Dict[str, Any]]] = {}
    if not TEST_CASE_DIR.exists():
        return tasks
    for domain_dir in sorted(TEST_CASE_DIR.iterdir()):
        if not domain_dir.is_dir() or not domain_dir.name.endswith("_tests"):
            continue
        task_name = domain_dir.name.replace("_tests", "")
        tasks[task_name] = []
        for file_path in sorted(domain_dir.glob("*.json")):
            tasks[task_name].append(json.loads(file_path.read_text(encoding="utf-8")))
    return tasks


def validate_success(result: Any, task_type: str, prompt_case: Dict[str, Any]) -> bool:
    if isinstance(result, str):
        return "error" not in result.lower()
    if isinstance(result, dict):
        return bool(result.get("success", True))
    return result is not None


def run_evaluation(agent, config_name: str) -> Dict[str, Any]:
    tasks = load_evaluation_tasks()
    results: Dict[str, Any] = {}
    for task_type, prompt_cases in tasks.items():
        task_results = {"pass": 0, "fail": 0}
        for case in prompt_cases:
            try:
                result = agent.run(case["prompt"])
                if validate_success(result, task_type, case):
                    task_results["pass"] += 1
                else:
                    task_results["fail"] += 1
            except Exception:
                task_results["fail"] += 1
        total = task_results["pass"] + task_results["fail"]
        task_results["rate"] = task_results["pass"] / total if total else 0.0
        results[task_type] = task_results

    all_pass = sum(item["pass"] for item in results.values())
    all_total = sum(item["pass"] + item["fail"] for item in results.values())
    return {
        "config": config_name,
        "overall_success_rate": all_pass / all_total if all_total else 0.0,
        "by_task": results,
    }
