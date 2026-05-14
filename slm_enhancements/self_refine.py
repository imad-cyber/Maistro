"""Self-critique helpers for plans and tool calls."""

from __future__ import annotations

import json
from typing import Any, Dict


PLAN_CRITIQUE_PROMPT = """Review the following plan for tool-name, parameter, and dependency errors.

PLAN:
{plan}

TOOL SPECS:
{tool_specs}

Reply with either:
- VALID
- REVISED PLAN: <corrected plan>
"""


TOOL_CALL_CRITIQUE_PROMPT = """Review this tool call before execution.

TOOL CALL:
{tool_call}

TOOL SPECIFICATION:
{tool_spec}

Expected tool name: {expected_tool_name}
Required parameters: {required_params}

Reply with either:
- APPROVED
- CORRECTED: <corrected JSON>
"""


class SelfRefineModule:
    def __init__(self, llm_client: Any, max_iterations: int = 2) -> None:
        self.client = llm_client
        self.max_iterations = max_iterations

    def _generate(self, prompt: str) -> str:
        if hasattr(self.client, "infer"):
            return self.client.infer(prompt)
        if hasattr(self.client, "generate"):
            return self.client.generate(prompt)
        if callable(self.client):
            response = self.client(prompt)
            return getattr(response, "content", str(response))
        raise TypeError("Unsupported llm_client interface for self-refine.")

    def critique_plan(self, plan: str, tool_specs: str) -> str:
        current_plan = plan
        for _ in range(self.max_iterations):
            response = self._generate(PLAN_CRITIQUE_PROMPT.format(plan=current_plan, tool_specs=tool_specs))
            if response.strip().startswith("VALID"):
                return current_plan
            if "REVISED PLAN:" in response:
                current_plan = response.split("REVISED PLAN:", 1)[1].strip()
        return current_plan

    def validate_tool_call(self, tool_call: Dict[str, Any], tool_name: str, tool_spec: Dict[str, Any]) -> Dict[str, Any]:
        required_params = tool_spec.get("parameters", {}).get("required", [])
        response = self._generate(
            TOOL_CALL_CRITIQUE_PROMPT.format(
                tool_call=json.dumps(tool_call, indent=2),
                tool_spec=json.dumps(tool_spec, indent=2),
                expected_tool_name=tool_name,
                required_params=", ".join(required_params),
            )
        )
        if response.strip().startswith("APPROVED"):
            return tool_call
        if "CORRECTED:" in response:
            corrected = response.split("CORRECTED:", 1)[1].strip()
            try:
                return json.loads(corrected)
            except json.JSONDecodeError:
                return tool_call
        return tool_call
