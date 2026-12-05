"""
LLM provider factory.

Reads LLM_PROVIDER from the environment (or Settings) and returns
the matching concrete BaseLLM implementation.

Interview notes:
- This is the "Factory" pattern: the caller asks for a BaseLLM and doesn't
  know or care which concrete class it gets.
- Imports are lazy (inside the if-branches) so we don't pull in all three
  SDKs when only one is needed.
"""

from doclens.llm.base import BaseLLM
from doclens.config import get_settings


def create_llm() -> BaseLLM:
    """
    Create an LLM provider based on the LLM_PROVIDER setting.

    Returns:
        A concrete BaseLLM instance ready for use.

    Raises:
        ValueError: If LLM_PROVIDER is not one of "openai", "anthropic", "gemini".
    """
    settings = get_settings()
    provider = settings.llm_provider.lower()
    model = settings.llm_model or None
    vision_model = settings.llm_vision_model or None

    if provider == "openai":
        from doclens.llm.openai_provider import OpenAIProvider

        return OpenAIProvider(
            model=model,
            vision_model=vision_model,
            api_key=settings.openai_api_key,
        )

    if provider == "anthropic":
        from doclens.llm.anthropic_provider import AnthropicProvider

        return AnthropicProvider(
            model=model,
            vision_model=vision_model,
            api_key=settings.anthropic_api_key,
        )

    if provider == "gemini":
        from doclens.llm.gemini_provider import GeminiProvider

        return GeminiProvider(
            model=model,
            vision_model=vision_model,
            api_key=settings.google_api_key,
        )

    raise ValueError(
        f"Unknown LLM provider: '{provider}'. "
        f"Set LLM_PROVIDER to 'openai', 'anthropic', or 'gemini'."
    )
