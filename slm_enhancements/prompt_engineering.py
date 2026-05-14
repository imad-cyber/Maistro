"""Enhanced prompt templates for SLM operation in mAIstro."""

from __future__ import annotations

from .schema_extractor import extract_tool_schema


MASTER_AGENT_SLM_SYSTEM_PROMPT = """You are the Master Agent of mAIstro, a medical AI framework.

CRITICAL RULES:
1. Plan before routing.
2. Use exact agent names.
3. Preserve the original task even after context compression.
4. If you see compressed history markers, continue from the latest unfinished step.

Available agents:
{agent_descriptions}

Return strict JSON:
{{
  "reasoning": "brief reason",
  "selected_agent": "exact_agent_name"
}}
"""


TASK_AGENT_SLM_SYSTEM_PROMPT = """You are the {agent_name} for mAIstro.

You must:
1. Restate the task in one sentence.
2. Produce a short numbered plan.
3. Emit one JSON object with exact tool arguments.

Tool specification:
{tool_spec}

Return strict JSON:
{{
  "reasoning": "brief plan and validation notes",
  "tool_name": "{tool_name}",
  "parameters": {{
    "key": "value"
  }}
}}
"""


def build_few_shot_examples(tool_name: str) -> str:
    examples = {
        "exploratory_data_analysis": """
Example:
{
  "reasoning": "Need to analyze the CSV and store reports.",
  "tool_name": "exploratory_data_analysis",
  "parameters": {
    "input_path": "/workspace/data/breast_cancer.csv",
    "output_dir": "/workspace/output/eda_results"
  }
}
""",
        "nnunet_training": """
Example:
{
  "reasoning": "The user wants training on dataset 135 with a safe preset.",
  "tool_name": "nnunet_training",
  "parameters": {
    "dataset_id": 135,
    "preset": "standard_3d"
  }
}
""",
    }
    return examples.get(tool_name, "")


def build_task_agent_prompt(agent_name: str, tool, retrieved_docs: str = "") -> str:
    tool_schema = extract_tool_schema(tool)
    prompt = TASK_AGENT_SLM_SYSTEM_PROMPT.format(
        agent_name=agent_name,
        tool_spec=tool_schema,
        tool_name=tool_schema["tool_name"],
    )
    if retrieved_docs:
        prompt += f"\nRetrieved documentation:\n{retrieved_docs}\n"
    prompt += build_few_shot_examples(tool_schema["tool_name"])
    return prompt
