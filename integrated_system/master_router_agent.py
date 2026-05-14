"""Master Router Agent to replace CodeAgent manager for SLMs."""

import json
from typing import List, Dict, Any

class MasterRouterAgent:
    """
    A router agent that uses JSON extraction to pick the correct sub-agent,
    bypassing the need to write Python code for routing.
    """
    def __init__(self, managed_agents: List[Any], model: Any, name: str = "mAIstro", **kwargs):
        self.managed_agents = {agent.name: agent for agent in managed_agents}
        self.model = model
        self.name = name
        
    def run(self, prompt: str) -> str:
        """Process the task using JSON-based routing."""
        
        agent_descriptions = "\n".join([f"- '{name}': {agent.description}" for name, agent in self.managed_agents.items()])
        
        system_prompt = f"""You are the mAIstro Master Router.
Your job is to determine which specialized sub-agent should handle the user's request.

Available agents:
{agent_descriptions}

You MUST output your response strictly in the following JSON format:
```json
{{
  "reasoning": "Quick explanation of why this agent was chosen",
  "selected_agent": "<exact_agent_name>"
}}
```"""

        messages = [
            {"role": "system", "content": [{"type": "text", "text": system_prompt}]},
            {"role": "user", "content": [{"type": "text", "text": prompt}]}
        ]
        
        try:
            response = self.model(messages)
            llm_output = response.content if hasattr(response, 'content') else str(response)
            
            json_data = self._extract_json_from_text(llm_output)
            
            if json_data and isinstance(json_data, dict) and "selected_agent" in json_data:
                agent_name = json_data["selected_agent"]
                if agent_name in self.managed_agents:
                    # Route task to the selected agent
                    return self.managed_agents[agent_name].run(prompt)
                else:
                    return f"Router Error: Selected agent '{agent_name}' not found."
            else:
                return f"Router Error: Failed to extract valid JSON routing decision. Model output: {llm_output}"
                
        except Exception as e:
            return f"Router Exception: {str(e)}"
            
    def _extract_json_from_text(self, text: str) -> Any:
        try:
            import re
            json_match = re.search(r'```(?:json)?\s*(.*?)\s*```', text, re.DOTALL)
            if json_match:
                return json.loads(json_match.group(1))
                    
            start_idx = text.find('{')
            end_idx = text.rfind('}')
            if start_idx != -1 and end_idx != -1 and end_idx > start_idx:
                return json.loads(text[start_idx:end_idx+1])
        except Exception:
            pass
        return None
