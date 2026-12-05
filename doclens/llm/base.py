"""
Abstract base class for LLM providers.

Every LLM interaction in DocLens goes through this interface.
This lets us swap providers (OpenAI ↔ Anthropic ↔ Gemini) by changing
a single environment variable — no business logic changes needed.

Interview notes:
- This is the "Strategy" design pattern: each provider is a concrete strategy.
- complete_with_schema() uses structured output / JSON mode where possible,
  giving us type-safe extraction via Pydantic.
- vision() is separated from complete() because not all models are vision-capable
  and the API shapes differ (images must be base64-encoded in different ways).
"""

from abc import ABC, abstractmethod
from typing import Any

from pydantic import BaseModel


class LLMResponse(BaseModel):
    """Standardized response from any LLM provider."""

    content: str
    usage: dict[str, int]  # {"prompt_tokens": N, "completion_tokens": N}
    model: str
    raw: Any = None  # Provider-specific response object (useful for debugging)

    model_config = {"arbitrary_types_allowed": True}


class BaseLLM(ABC):
    """
    Interface that every LLM provider must implement.

    Three capabilities:
    1. complete()             — text in → text out
    2. complete_with_schema() — text in → validated Pydantic model out
    3. vision()               — text + images in → text out
    """

    def __init__(self, model: str | None = None, vision_model: str | None = None):
        self.model = model or self.DEFAULT_MODEL
        self.vision_model = vision_model or self.DEFAULT_VISION_MODEL

    # Subclasses must set these as class attributes
    DEFAULT_MODEL: str = ""
    DEFAULT_VISION_MODEL: str = ""

    @abstractmethod
    def complete(
        self,
        prompt: str,
        system: str = "",
        temperature: float = 0.0,
        max_tokens: int = 4096,
    ) -> LLMResponse:
        """Generate a text completion."""
        ...

    @abstractmethod
    def complete_with_schema(
        self,
        prompt: str,
        schema: type[BaseModel],
        system: str = "",
        temperature: float = 0.0,
        max_tokens: int = 4096,
    ) -> BaseModel:
        """
        Generate a completion and parse it into a Pydantic model.

        The provider should use structured-output / JSON mode where available,
        and fall back to parsing the raw text response otherwise.
        """
        ...

    @abstractmethod
    def vision(
        self,
        prompt: str,
        images: list[bytes],
        system: str = "",
        temperature: float = 0.0,
        max_tokens: int = 4096,
    ) -> LLMResponse:
        """Analyse one or more images with a text prompt."""
        ...
