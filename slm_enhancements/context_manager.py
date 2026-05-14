"""Context compression utilities for long-running SLM loops."""

from __future__ import annotations

from typing import Dict, List, Optional

from .artifact_store import ArtifactStore


class ContextWindowManager:
    def __init__(
        self,
        model_max_tokens: int = 32768,
        safety_margin: float = 0.75,
        artifact_store: Optional[ArtifactStore] = None,
    ) -> None:
        self.max_tokens = model_max_tokens
        self.trigger_threshold = int(model_max_tokens * safety_margin)
        self.store = artifact_store
        self.original_instruction = ""

    def set_instruction(self, instruction: str) -> None:
        self.original_instruction = instruction

    def estimate_tokens(self, text: str) -> int:
        return max(1, len(text) // 4)

    def compress_history(self, messages: List[Dict[str, str]]) -> List[Dict[str, str]]:
        total_tokens = sum(self.estimate_tokens(message.get("content", "")) for message in messages)
        if total_tokens < self.trigger_threshold:
            return messages
        messages = self._replace_artifacts_with_pointers(messages)
        total_tokens = sum(self.estimate_tokens(message.get("content", "")) for message in messages)
        if total_tokens < self.trigger_threshold:
            return messages
        return self._compress_middle_turns(messages)

    def prepare_prompt(self, system_prompt: str, user_prompt: str, history: Optional[List[Dict[str, str]]] = None) -> List[Dict[str, str]]:
        history = history or []
        messages = [{"role": "system", "content": system_prompt}] + history + [{"role": "user", "content": user_prompt}]
        return self.compress_history(messages)

    def _replace_artifacts_with_pointers(self, messages: List[Dict[str, str]]) -> List[Dict[str, str]]:
        compressed: List[Dict[str, str]] = []
        for message in messages:
            clone = dict(message)
            content = clone.get("content", "")
            if clone.get("role") == "tool" and self.estimate_tokens(content) > 500:
                clone["content"] = (
                    "[ARTIFACT] Detailed tool output was stored externally. "
                    "Use the referenced artifact path or artifact id instead of reprinting raw content."
                )
            compressed.append(clone)
        return compressed

    def _compress_middle_turns(self, messages: List[Dict[str, str]]) -> List[Dict[str, str]]:
        if len(messages) <= 6:
            return messages
        head = messages[:2]
        tail = messages[-3:]
        middle = messages[2:-3]
        summary_msg = {
            "role": "system",
            "content": (
                f"[COMPRESSED HISTORY] {len(middle)} earlier turns were condensed. "
                "Continue from the latest unfinished step."
            ),
        }
        anchor_msg = {
            "role": "system",
            "content": f"[RE-ANCHOR] Original instruction: {self.original_instruction or 'Continue the current task.'}",
        }
        return head + [summary_msg, anchor_msg] + tail
