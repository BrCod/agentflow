"""LLM provider interface and adapters."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any


@dataclass
class Message:
    role: str
    content: str


@dataclass
class CompletionResult:
    text: str
    model: str = ""
    usage: dict[str, int] = field(default_factory=dict)


class LLMProvider(ABC):
    """Abstract base for LLM providers."""

    @abstractmethod
    async def complete(
        self,
        messages: list[Message],
        model: str,
        temperature: float = 0.7,
        max_tokens: int = 2000,
        timeout_seconds: int = 60,
    ) -> CompletionResult:
        ...

    @abstractmethod
    async def health_check(self) -> bool:
        ...


# ── OpenAI adapter ────────────────────────────────────────────

class OpenAIProvider(LLMProvider):
    def __init__(self, api_key: str | None = None, base_url: str | None = None) -> None:
        self.api_key = api_key or self._get_env("OPENAI_API_KEY")
        self.base_url = base_url
        self._client = None

    def _get_client(self):
        if self._client is None:
            from openai import AsyncOpenAI
            kwargs: dict[str, Any] = {"api_key": self.api_key}
            if self.base_url:
                kwargs["base_url"] = self.base_url
            self._client = AsyncOpenAI(**kwargs)
        return self._client

    async def complete(self, messages, model, temperature=0.7, max_tokens=2000, timeout_seconds=60):
        client = self._get_client()
        response = await client.chat.completions.create(
            model=model,
            messages=[{"role": m.role, "content": m.content} for m in messages],
            temperature=temperature,
            max_tokens=max_tokens,
            timeout=timeout_seconds,
        )
        choice = response.choices[0]
        return CompletionResult(
            text=choice.message.content or "",
            model=response.model,
            usage={"prompt_tokens": response.usage.prompt_tokens, "completion_tokens": response.usage.completion_tokens} if response.usage else {},
        )

    async def health_check(self) -> bool:
        try:
            client = self._get_client()
            await client.models.list(timeout=5)
            return True
        except Exception:
            return False


# ── Ollama adapter ────────────────────────────────────────────

class OllamaProvider(LLMProvider):
    def __init__(self, base_url: str = "http://localhost:11434") -> None:
        self.base_url = base_url.rstrip("/")

    async def complete(self, messages, model, temperature=0.7, max_tokens=2000, timeout_seconds=60):
        import httpx
        url = f"{self.base_url}/api/chat"
        payload = {
            "model": model,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
            "stream": False,
            "options": {"temperature": temperature, "num_predict": max_tokens},
        }
        async with httpx.AsyncClient(timeout=timeout_seconds) as client:
            resp = await client.post(url, json=payload)
            resp.raise_for_status()
            data = resp.json()
        return CompletionResult(
            text=data.get("message", {}).get("content", ""),
            model=model,
        )

    async def health_check(self) -> bool:
        try:
            import httpx
            async with httpx.AsyncClient(timeout=5) as client:
                resp = await client.get(f"{self.base_url}/api/tags")
                return resp.status_code == 200
        except Exception:
            return False


# ── OpenRouter adapter ────────────────────────────────────────

class OpenRouterProvider(LLMProvider):
    def __init__(self, api_key: str | None = None) -> None:
        self.api_key = api_key or self._get_env("OPENROUTER_API_KEY")

    def _get_client(self):
        if self._client is None:
            from openai import AsyncOpenAI
            self._client = AsyncOpenAI(
                api_key=self.api_key,
                base_url="https://openrouter.ai/api/v1",
            )
        return self._client

    async def complete(self, messages, model, temperature=0.7, max_tokens=2000, timeout_seconds=60):
        client = self._get_client()
        response = await client.chat.completions.create(
            model=model,
            messages=[{"role": m.role, "content": m.content} for m in messages],
            temperature=temperature,
            max_tokens=max_tokens,
            timeout=timeout_seconds,
        )
        choice = response.choices[0]
        return CompletionResult(
            text=choice.message.content or "",
            model=response.model,
            usage={"prompt_tokens": response.usage.prompt_tokens, "completion_tokens": response.usage.completion_tokens} if response.usage else {},
        )

    async def health_check(self) -> bool:
        try:
            client = self._get_client()
            await client.models.list(timeout=5)
            return True
        except Exception:
            return False


# ── Provider factory ──────────────────────────────────────────

def create_provider(provider_type: str, **kwargs) -> LLMProvider:
    """Create an LLM provider by name."""
    providers = {
        "openai": OpenAIProvider,
        "ollama": OllamaProvider,
        "openrouter": OpenRouterProvider,
    }
    cls = providers.get(provider_type.lower())
    if cls is None:
        raise ValueError(f"Unknown provider type: {provider_type}. Available: {list(providers.keys())}")
    return cls(**kwargs)
