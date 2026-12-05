"""
Google Gemini provider implementation.

Supports Gemini 2.0 Flash (default, free tier available) for text and vision.
Gemini accepts PIL Images directly in its generate_content() call.
"""

import io
import json

import google.generativeai as genai
from PIL import Image
from pydantic import BaseModel

from doclens.llm.base import BaseLLM, LLMResponse


def _strip_code_fences(text: str) -> str:
    """Remove markdown code fences that models sometimes wrap JSON in."""
    text = text.strip()
    if text.startswith("```"):
        lines = text.split("\n")
        if lines[-1].strip() == "```":
            lines = lines[1:-1]
        else:
            lines = lines[1:]
        text = "\n".join(lines)
    return text.strip()


class GeminiProvider(BaseLLM):
    """Google Generative AI (Gemini) provider."""

    DEFAULT_MODEL = "gemini-3.8-flash"
    DEFAULT_VISION_MODEL = "gemini-3.8-flash"

    def __init__(
        self,
        model: str | None = None,
        vision_model: str | None = None,
        api_key: str | None = None,
    ):
        super().__init__(model=model, vision_model=vision_model)
        if api_key:
            genai.configure(api_key=api_key)

    def _make_model(self, model_name: str) -> genai.GenerativeModel:
        return genai.GenerativeModel(model_name)

    @staticmethod
    def _extract_usage(response: object) -> dict[str, int]:
        """Safely extract token counts from a Gemini response."""
        usage: dict[str, int] = {"prompt_tokens": 0, "completion_tokens": 0}
        meta = getattr(response, "usage_metadata", None)
        if meta:
            usage["prompt_tokens"] = getattr(meta, "prompt_token_count", 0) or 0
            usage["completion_tokens"] = getattr(meta, "candidates_token_count", 0) or 0
        return usage

    # ── Text completion ─────────────────────────

    def complete(
        self,
        prompt: str,
        system: str = "",
        temperature: float = 0.0,
        max_tokens: int = 4096,
    ) -> LLMResponse:
        model = self._make_model(self.model)
        full_prompt = f"{system}\n\n{prompt}" if system else prompt

        response = model.generate_content(
            full_prompt,
            generation_config=genai.GenerationConfig(
                temperature=temperature,
                max_output_tokens=max_tokens,
            ),
        )

        return LLMResponse(
            content=response.text,
            usage=self._extract_usage(response),
            model=self.model,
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
        model = self._make_model(self.vision_model)

        # Gemini accepts PIL Image objects directly
        parts: list = []
        if system:
            parts.append(f"{system}\n\n")
        for img_bytes in images:
            parts.append(Image.open(io.BytesIO(img_bytes)))
        parts.append(prompt)

        response = model.generate_content(
            parts,
            generation_config=genai.GenerationConfig(
                temperature=temperature,
                max_output_tokens=max_tokens,
            ),
        )

        return LLMResponse(
            content=response.text,
            usage=self._extract_usage(response),
            model=self.vision_model,
            raw=response,
        )
