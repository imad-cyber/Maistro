"""Grammar- and schema-aware generation helpers for SLM tool calls."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Callable, Dict, Optional


def parse_json_from_text(text: str) -> Optional[Dict[str, Any]]:
    if not text:
        return None
    stripped = text.strip()
    if stripped.startswith("{") and stripped.endswith("}"):
        try:
            return json.loads(stripped)
        except json.JSONDecodeError:
            pass

    for marker in ("```json", "```"):
        if marker in text:
            start = text.find(marker)
            end = text.rfind("```")
            if start != -1 and end != -1 and end > start:
                candidate = text[start:].split("\n", 1)[-1]
                candidate = candidate[: candidate.rfind("```")].strip()
                try:
                    return json.loads(candidate)
                except json.JSONDecodeError:
                    pass

    first = text.find("{")
    last = text.rfind("}")
    if first != -1 and last != -1 and last > first:
        try:
            return json.loads(text[first : last + 1])
        except json.JSONDecodeError:
            return None
    return None


@dataclass
class DecoderResult:
    raw_text: str
    parsed: Optional[Dict[str, Any]]
    backend_used: str
    constrained: bool


class ConstrainedDecoder:
    def __init__(self, backend: str = "none", **kwargs: Any):
        self.backend = backend
        self.kwargs = kwargs
        self.outlines_model = None
        self.client = None
        if backend == "outlines":
            self._init_outlines(**kwargs)
        elif backend == "schema":
            self._init_schema(**kwargs)

    def _init_outlines(self, model: Any = None, tokenizer: Any = None, **_: Any) -> None:
        if model is None or tokenizer is None:
            return
        try:
            import outlines
            import outlines.models as models

            self.outlines_model = models.Transformers(model, tokenizer)
            self.kwargs["outlines"] = outlines
        except ImportError:
            self.outlines_model = None

    def _init_schema(self, client: Any = None, **_: Any) -> None:
        self.client = client

    def generate_tool_call(self, prompt: str, tool_schema: Dict[str, Any]) -> str:
        if self.backend == "outlines":
            text = self._generate_with_outlines(prompt, tool_schema)
            if text:
                return text
        elif self.backend == "schema":
            text = self._generate_with_schema(prompt, tool_schema)
            if text:
                return text
        return self._generate_fallback(prompt, tool_schema)

    def generate(self, prompt: str, tool_schema: Dict[str, Any]) -> DecoderResult:
        raw_text = self.generate_tool_call(prompt, tool_schema)
        return DecoderResult(
            raw_text=raw_text,
            parsed=parse_json_from_text(raw_text),
            backend_used=self.backend,
            constrained=self.backend in {"outlines", "schema"},
        )

    def _generate_with_outlines(self, prompt: str, tool_schema: Dict[str, Any]) -> Optional[str]:
        outlines = self.kwargs.get("outlines")
        if self.outlines_model is None or outlines is None:
            return None
        try:
            generator = outlines.generate.json(
                self.outlines_model,
                tool_schema,
                sampler=outlines.samplers.greedy(),
            )
            result = generator(prompt)
            return result if isinstance(result, str) else json.dumps(result)
        except Exception:
            return None

    def _generate_with_schema(self, prompt: str, tool_schema: Dict[str, Any]) -> Optional[str]:
        model_name = self.kwargs.get("model_name", "default")
        response_format = {
            "type": "json_schema",
            "json_schema": {
                "name": "tool_call",
                "schema": tool_schema,
                "strict": True,
            },
        }
        try:
            if self.client is not None and hasattr(self.client, "chat"):
                response = self.client.chat.completions.create(
                    model=model_name,
                    messages=[{"role": "user", "content": prompt}],
                    response_format=response_format,
                )
                return response.choices[0].message.content
            completion_fn = self.kwargs.get("completion_fn")
            if completion_fn is not None:
                return completion_fn(prompt=prompt, response_format=response_format)
        except Exception:
            return None
        return None

    def _generate_fallback(self, prompt: str, tool_schema: Dict[str, Any]) -> str:
        generator_fn: Optional[Callable[..., Any]] = self.kwargs.get("generator_fn")
        constrained_prompt = (
            "Return only valid JSON that matches this schema:\n"
            f"{json.dumps(tool_schema, indent=2)}\n\nUser request:\n{prompt}"
        )
        if generator_fn is not None:
            result = generator_fn(constrained_prompt, tool_schema=tool_schema)
            return result if isinstance(result, str) else json.dumps(result)

        model = self.kwargs.get("model")
        tokenizer = self.kwargs.get("tokenizer")
        if model is not None and tokenizer is not None and hasattr(model, "generate"):
            try:
                import torch

                inputs = tokenizer(constrained_prompt, return_tensors="pt")
                with torch.no_grad():
                    output = model.generate(**inputs, max_new_tokens=512)
                return tokenizer.decode(output[0], skip_special_tokens=True)
            except Exception:
                pass

        raise NotImplementedError("No supported constrained decoding backend or fallback generator was configured.")
