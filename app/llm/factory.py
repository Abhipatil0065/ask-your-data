"""LLM factory: build the configured provider-backed LLM from environment.

Reads ``LLM_PROVIDER`` (``openai``, ``anthropic``, or ``nvidia``) and the
corresponding API key / model from ``.env``. Raises a clear ``ValueError`` if
the provider is unsupported or the required API key is missing, so the app
fails fast at startup rather than mid-request.
"""

from __future__ import annotations

import os
from typing import Optional

from dotenv import load_dotenv

from app.llm.anthropic_llm import AnthropicLLM
from app.llm.base import LLMModel
from app.llm.nvidia_llm import NVIDIALLM
from app.llm.openai_llm import OpenAILLM

SUPPORTED_PROVIDERS = ("openai", "anthropic", "nvidia")


def create_llm(provider: Optional[str] = None) -> LLMModel:
    """Create an LLM instance for the configured provider.

    Parameters
    ----------
    provider:
        Override for the ``LLM_PROVIDER`` env var. Useful in tests.
    """
    load_dotenv()
    provider = (provider or os.environ.get("LLM_PROVIDER", "openai")).lower().strip()
    if provider not in SUPPORTED_PROVIDERS:
        raise ValueError(
            f"Unsupported LLM_PROVIDER '{provider}'. "
            f"Supported: {', '.join(SUPPORTED_PROVIDERS)}"
        )

    if provider == "openai":
        api_key = os.environ.get("OPENAI_API_KEY")
        if not api_key:
            raise ValueError("OPENAI_API_KEY is required when LLM_PROVIDER=openai")
        model = os.environ.get("OPENAI_MODEL", "gpt-4o-mini")
        return OpenAILLM(api_key=api_key, model=model)

    if provider == "anthropic":
        api_key = os.environ.get("ANTHROPIC_API_KEY")
        if not api_key:
            raise ValueError("ANTHROPIC_API_KEY is required when LLM_PROVIDER=anthropic")
        model = os.environ.get("ANTHROPIC_MODEL", "claude-3-5-sonnet-20241022")
        return AnthropicLLM(api_key=api_key, model=model)

    # provider == "nvidia"
    api_key = os.environ.get("NVIDIA_API_KEY")
    if not api_key:
        raise ValueError("NVIDIA_API_KEY is required when LLM_PROVIDER=nvidia")
    model = os.environ.get("NVIDIA_MODEL", "meta/llama-3.1-8b-instruct")
    base_url = os.environ.get("NVIDIA_BASE_URL", "https://integrate.api.nvidia.com/v1")
    return NVIDIALLM(api_key=api_key, model=model, base_url=base_url)
