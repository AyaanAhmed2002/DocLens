"""
OpenAI provider implementation.

Supports GPT-4o-mini (default, cheap) and GPT-4o for vision.
Uses JSON mode for structured extraction.
"""

import base64
import json

from openai import OpenAI
from pydantic import BaseModel

from doclens.llm.base import BaseLLM, LLMResponse


class OpenAIProvider(BaseLLM):
    """OpenAI ChatCompletion provider."""

    DEFAULT_MODEL = "gpt-4o-mini"
    DEFAULT_VISION_MODEL = "gpt-4o-mini"

    def __init__(
        self,
        model: str | None = None,
        vision_model: str | None = None,
        api_key: str | None = None,
    ):
        super().__init__(model=model, vision_model=vision_model)
        self.client = OpenAI(api_key=api_key)

    # ── Text completion ─────────────────────────

    def complete(
        self,
        prompt: str,
        system: str = "",
        temperature: float = 0.0,
        max_tokens: int = 4096,
    ) -> LLMResponse:
        messages: list[dict] = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})

        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
        )

        return LLMResponse(
            content=response.choices[0].message.content or "",
            usage={
                "prompt_tokens": response.usage.prompt_tokens,
                "completion_tokens": response.usage.completion_tokens,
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
        full_system = (
            f"{system}\n\n" if system else ""
        ) + f"Respond with valid JSON matching this schema:\n{schema_json}"

        messages: list[dict] = [
            {"role": "system", "content": full_system},
            {"role": "user", "content": prompt},
        ]

        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
            response_format={"type": "json_object"},
        )

        content = response.choices[0].message.content or "{}"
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
        messages: list[dict] = []
        if system:
            messages.append({"role": "system", "content": system})

        # Build multi-part content: text + images
        content: list[dict] = [{"type": "text", "text": prompt}]
        for img_bytes in images:
            b64 = base64.b64encode(img_bytes).decode("utf-8")
            content.append(
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/png;base64,{b64}"},
                }
            )
        messages.append({"role": "user", "content": content})

        response = self.client.chat.completions.create(
            model=self.vision_model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
        )

        return LLMResponse(
            content=response.choices[0].message.content or "",
            usage={
                "prompt_tokens": response.usage.prompt_tokens,
                "completion_tokens": response.usage.completion_tokens,
            },
            model=response.model,
            raw=response,
        )
