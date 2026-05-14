"""Wrappers and monkey patches that layer SLM enhancements onto current agents."""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional

from .constrained_decoding import ConstrainedDecoder, parse_json_from_text
from .context_manager import ContextWindowManager
from .prompt_engineering import MASTER_AGENT_SLM_SYSTEM_PROMPT, build_task_agent_prompt
from .schema_extractor import build_single_tool_call_schema, extract_tool_schema, iter_agent_tools
from .self_refine import SelfRefineModule
from .tool_rag import ToolDocumentationRAG


def _coerce_model_output(response: Any) -> str:
    return getattr(response, "content", str(response))


def _call_model(model: Any, messages: List[Dict[str, str]]) -> str:
    if hasattr(model, "infer"):
        system_parts = [m["content"] for m in messages if m["role"] == "system"]
        user_parts = [m["content"] for m in messages if m["role"] == "user"]
        return model.infer(prompt="\n\n".join(user_parts), system_prompt="\n\n".join(system_parts))
    response = model([{"role": m["role"], "content": [{"type": "text", "text": m["content"]}]} for m in messages])
    return _coerce_model_output(response)


class EnhancedToolAgentWrapper:
    def __init__(
        self,
        agent: Any,
        constrained_decoder: Optional[ConstrainedDecoder] = None,
        context_manager: Optional[ContextWindowManager] = None,
        rag: Optional[ToolDocumentationRAG] = None,
        refiner: Optional[SelfRefineModule] = None,
        dry_run: bool = False,
    ) -> None:
        self.agent = agent
        self.tools = iter_agent_tools(agent)
        self.primary_tool = getattr(agent, "primary_tool", self.tools[0] if self.tools else None)
        self.name = getattr(agent, "name", self.__class__.__name__)
        self.description = getattr(agent, "description", "")
        self.model = getattr(agent, "model", None)
        self.constrained_decoder = constrained_decoder
        self.context_manager = context_manager
        self.rag = rag
        self.refiner = refiner
        self.dry_run = dry_run
        self.history: List[Dict[str, str]] = []

    def run(self, prompt: str) -> str:
        if self.primary_tool is None:
            return "Error: no primary tool configured."
        if self.context_manager:
            self.context_manager.set_instruction(prompt)
        tool_schema = extract_tool_schema(self.primary_tool)
        retrieved_docs = self.rag.build_augmented_context(self.name, prompt) if self.rag else ""
        system_prompt = build_task_agent_prompt(self.name, self.primary_tool, retrieved_docs=retrieved_docs)
        messages = (
            self.context_manager.prepare_prompt(system_prompt, prompt, history=self.history)
            if self.context_manager
            else [{"role": "system", "content": system_prompt}, {"role": "user", "content": prompt}]
        )
        raw_output = _call_model(self.model, messages)
        parsed = parse_json_from_text(raw_output)
        if parsed is None and self.constrained_decoder is not None:
            parsed = self.constrained_decoder.generate(prompt, build_single_tool_call_schema(self.primary_tool)).parsed
        if parsed is None:
            return f"Execution Failed. Could not parse tool call.\nModel output:\n{raw_output}"
        if self.refiner is not None:
            parsed = self.refiner.validate_tool_call(parsed, tool_schema["tool_name"], tool_schema)

        if self.dry_run:
            return json.dumps(
                {
                    "dry_run": True,
                    "agent": self.name,
                    "tool_name": tool_schema["tool_name"],
                    "tool_call": parsed,
                },
                indent=2,
                default=str,
            )

        parameters = parsed.get("parameters", parsed)
        result = self.primary_tool(**parameters)
        self.history.extend(
            [
                {"role": "user", "content": prompt},
                {"role": "assistant", "content": json.dumps(parsed, indent=2, default=str)},
                {"role": "tool", "content": str(result)},
            ]
        )
        return str(result)


class EnhancedRouterWrapper:
    def __init__(
        self,
        router_agent: Any,
        managed_agents: Dict[str, Any],
        constrained_decoder: Optional[ConstrainedDecoder] = None,
        context_manager: Optional[ContextWindowManager] = None,
    ) -> None:
        self.router_agent = router_agent
        self.managed_agents = managed_agents
        self.model = getattr(router_agent, "model", None)
        self.name = getattr(router_agent, "name", "mAIstro")
        self.constrained_decoder = constrained_decoder
        self.context_manager = context_manager
        self.history: List[Dict[str, str]] = []

    def run(self, prompt: str) -> str:
        descriptions = "\n".join(f"- '{name}': {getattr(agent, 'description', '')}" for name, agent in self.managed_agents.items())
        system_prompt = MASTER_AGENT_SLM_SYSTEM_PROMPT.format(agent_descriptions=descriptions)
        messages = (
            self.context_manager.prepare_prompt(system_prompt, prompt, history=self.history)
            if self.context_manager
            else [{"role": "system", "content": system_prompt}, {"role": "user", "content": prompt}]
        )
        raw_output = _call_model(self.model, messages)
        parsed = parse_json_from_text(raw_output)
        if parsed is None and self.constrained_decoder is not None:
            schema = {
                "type": "object",
                "properties": {
                    "reasoning": {"type": "string"},
                    "selected_agent": {"type": "string", "enum": list(self.managed_agents.keys())},
                },
                "required": ["selected_agent"],
                "additionalProperties": False,
            }
            parsed = self.constrained_decoder.generate(prompt, schema).parsed
        if parsed is None:
            return f"Router Error: could not parse routing decision.\nModel output:\n{raw_output}"
        selected_agent = parsed.get("selected_agent")
        if selected_agent not in self.managed_agents:
            return f"Router Error: selected agent '{selected_agent}' not found."
        self.history.extend(
            [
                {"role": "user", "content": prompt},
                {"role": "assistant", "content": json.dumps(parsed, indent=2)},
            ]
        )
        return self.managed_agents[selected_agent].run(prompt)


def patch_agent_with_constrained_decoding(agent: Any, constrained_decoder: ConstrainedDecoder):
    return EnhancedToolAgentWrapper(agent, constrained_decoder=constrained_decoder)


def patch_agent_with_enhancements(
    agent: Any,
    constrained_decoder: Optional[ConstrainedDecoder] = None,
    context_manager: Optional[ContextWindowManager] = None,
    rag: Optional[ToolDocumentationRAG] = None,
    refiner: Optional[SelfRefineModule] = None,
    dry_run: bool = False,
):
    return EnhancedToolAgentWrapper(
        agent,
        constrained_decoder=constrained_decoder,
        context_manager=context_manager,
        rag=rag,
        refiner=refiner,
        dry_run=dry_run,
    )
