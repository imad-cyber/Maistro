"""Runtime JSON schema extraction for mAIstro tools."""

from __future__ import annotations

from typing import Any, Dict, Iterable, List


TYPE_MAP = {
    "str": "string",
    "int": "integer",
    "float": "number",
    "bool": "boolean",
    "list": "array",
    "dict": "object",
}


def _coerce_json_type(raw_type: Any) -> str:
    if isinstance(raw_type, str):
        return raw_type
    if raw_type is None:
        return "string"
    return TYPE_MAP.get(getattr(raw_type, "__name__", "").lower(), "string")


def _get_tool_name(tool_or_class: Any) -> str:
    return getattr(tool_or_class, "name", getattr(tool_or_class, "__name__", "unknown_tool"))


def _get_tool_description(tool_or_class: Any) -> str:
    return getattr(tool_or_class, "description", "") or ""


def extract_tool_schema(tool_or_class: Any) -> Dict[str, Any]:
    inputs = getattr(tool_or_class, "inputs", {}) or {}
    schema = {
        "type": "object",
        "properties": {},
        "required": [],
        "additionalProperties": False,
    }
    for param_name, param_info in inputs.items():
        property_schema: Dict[str, Any] = {
            "type": _coerce_json_type(param_info.get("type", "string")),
            "description": param_info.get("description", ""),
        }
        if "enum" in param_info:
            property_schema["enum"] = param_info["enum"]
        if param_info.get("nullable"):
            property_schema = {"anyOf": [property_schema, {"type": "null"}]}
        schema["properties"][param_name] = property_schema
        if param_info.get("required", True):
            schema["required"].append(param_name)

    return {
        "tool_name": _get_tool_name(tool_or_class),
        "description": _get_tool_description(tool_or_class),
        "parameters": schema,
    }


def extract_tool_signature(tool_or_class: Any) -> Dict[str, Any]:
    schema = extract_tool_schema(tool_or_class)
    return {
        "tool_name": schema["tool_name"],
        "required": list(schema["parameters"].get("required", [])),
        "properties": list(schema["parameters"].get("properties", {}).keys()),
    }


def iter_agent_tools(agent: Any) -> List[Any]:
    tools = getattr(agent, "tools", None)
    if isinstance(tools, dict):
        return list(tools.values())
    if isinstance(tools, list):
        return list(tools)
    return []


def build_master_schema(agent: Any) -> Dict[str, Any]:
    tool_schemas = [extract_tool_schema(tool) for tool in iter_agent_tools(agent)]
    return {
        "type": "object",
        "properties": {
            "tool_name": {
                "type": "string",
                "enum": [item["tool_name"] for item in tool_schemas],
            },
            "parameters": {
                "type": "object",
                "description": "Arguments for the selected tool.",
            },
        },
        "required": ["tool_name", "parameters"],
        "additionalProperties": False,
        "available_tools": tool_schemas,
    }


def build_single_tool_call_schema(tool_or_class: Any) -> Dict[str, Any]:
    tool_schema = extract_tool_schema(tool_or_class)
    return {
        "type": "object",
        "properties": {
            "tool_name": {
                "type": "string",
                "enum": [tool_schema["tool_name"]],
            },
            "parameters": tool_schema["parameters"],
        },
        "required": ["tool_name", "parameters"],
        "additionalProperties": False,
    }


def render_tool_specs_text(tools: Iterable[Any]) -> str:
    lines: List[str] = []
    for tool in tools:
        schema = extract_tool_schema(tool)
        required = ", ".join(schema["parameters"].get("required", [])) or "none"
        properties = ", ".join(schema["parameters"].get("properties", {}).keys()) or "none"
        lines.append(f"- {schema['tool_name']}: required=[{required}] all=[{properties}]")
    return "\n".join(lines)
