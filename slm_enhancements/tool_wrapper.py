"""Thin wrappers that redirect verbose tool outputs into ArtifactStore."""

from __future__ import annotations

from functools import wraps
from typing import Any, List

from .artifact_store import ArtifactStore


def artifact_store_wrapper(tool_forward_fn, store: ArtifactStore, tool_name: str):
    @wraps(tool_forward_fn)
    def wrapped_forward(*args, **kwargs):
        result = tool_forward_fn(*args, **kwargs)
        summary_dict = store.save(tool_name=tool_name, data=result)
        return (
            f"TOOL SUCCESS: {tool_name}\n"
            f"Summary: {summary_dict['summary']}\n"
            f"Artifact path: {summary_dict['result_path']}\n"
            f"Artifact ID: {summary_dict['artifact_id']}\n"
            "Use the artifact path for downstream steps."
        )

    return wrapped_forward


def _iter_tools(agent_or_tools: Any) -> List[Any]:
    if isinstance(agent_or_tools, list):
        return agent_or_tools
    tools = getattr(agent_or_tools, "tools", None)
    if isinstance(tools, dict):
        return list(tools.values())
    if isinstance(tools, list):
        return list(tools)
    return []


def apply_artifact_wrapping(agent_or_tools: Any, store: ArtifactStore):
    for tool in _iter_tools(agent_or_tools):
        if getattr(tool, "_artifact_wrapped", False):
            continue
        original_forward = tool.forward
        tool._slm_original_forward = original_forward
        tool.forward = artifact_store_wrapper(original_forward, store, getattr(tool, "name", tool.__class__.__name__))
        tool._artifact_wrapped = True
    return agent_or_tools
