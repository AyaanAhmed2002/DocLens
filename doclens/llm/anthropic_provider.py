"""
Anthropic (Claude) provider implementation.

Supports Claude 3.5 Sonnet (default) for both text and vision.
Anthropic doesn't have a native JSON mode, so we prompt for JSON
and strip markdown code fences if the model wraps its response.
"""

import base64
import json

from anthropic import Anthropic
from pydantic import BaseModel

from doclens.llm.base import BaseLLM, LLMResponse


def _strip_code_fences(text: str) -> str:
    """Remove markdown code fences that models sometimes wrap JSON in."""
    text = text.strip()
    if text.startswith("```"):
        lines = text.split("\n")
        # Drop first line (```json) and last line (```)
        if lines[-1].strip() == "```":
            lines = lines[1:-1]
        else:
            lines = lines[1:]
        text = "\n".join(lines)
    return text.strip()


class AnthropicProvider(BaseLLM):
    """Anthropic Messages API provider."""

    DEFAULT_MODEL = "claude-sonnet-4-20250514"
    DEFAULT_VISION_MODEL = "claude-sonnet-4-20250514"

    def __init__(
        self,
        model: str | None = None,
        vision_model: str | None = None,
        api_key: str | None = None,
    ):
        super().__init__(model=model, vision_model=vision_model)
        self.client = Anthropic(api_key=api_key)

    # ── Text completion ─────────────────────────

    def complete(
        self,
        prompt: str,
        system: str = "",
        temperature: float = 0.0,
        max_tokens: int = 4096,
    ) -> LLMResponse:
        response = self.client.messages.create(
            model=self.model,
            system=system or "You are a helpful assistant.",
            messages=[{"role": "user", "content": prompt}],
            temperature=temperature,
            max_tokens=max_tokens,
        )

        return LLMResponse(
            content=response.content[0].text,
            usage={
                "prompt_tokens": response.usage.input_tokens,
                "completion_tokens": response.usage.output_tokens,
            },
            model=response.model,
            raw=response,
        )

    # ── Structured extraction ───────────────────

    def complete_with_schema(
        self,
        prompt: str,
        schema: type[BaseModel],
        system: str = "",
        temperature: float = 0.0,
        max_tokens: int = 4096,
    ) -> BaseModel:
        schema_json = json.dumps(schema.model_json_schema(), indent=2)
        full_prompt = (
            f"{prompt}\n\n"
            f"Respond with ONLY valid JSON matching this schema:\n{schema_json}"
        )

        response = self.complete(
            full_prompt,
            system=system,
            temperature=temperature,
            max_tokens=max_tokens,
        )

        content = _strip_code_fences(response.content)
        return schema.model_validate_json(content)

    # ── Vision ──────────────────────────────────

    def vision(
        self,
        prompt: str,
        images: list[bytes],
        system: str = "",
        temperature: float = 0.0,
        max_tokens: int = 4096,
    ) -> LLMResponse:
        # Anthropic puts images BEFORE text in the content array
        content: list[dict] = []
        for img_bytes in images:
            b64 = base64.b64encode(img_bytes).decode("utf-8")
            content.append(
                {
                    "type": "image",
                    "source": {
                        "type": "base64",
                        "media_type": "image/png",
                        "data": b64,
                    },
                }
            )
        content.append({"type": "text", "text": prompt})

        response = self.client.messages.create(
            model=self.vision_model,
            system=system or "You are a helpful assistant.",
            messages=[{"role": "user", "content": content}],
            temperature=temperature,
            max_tokens=max_tokens,
        )

        return LLMResponse(
            content=response.content[0].text,
            usage={
                "prompt_tokens": response.usage.input_tokens,
                "completion_tokens": response.usage.output_tokens,
            },
            model=response.model,
            raw=response,
        )
