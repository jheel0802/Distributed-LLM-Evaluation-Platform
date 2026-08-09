from dataclasses import dataclass
from time import perf_counter
from typing import Any, Protocol

import httpx

from app.config import get_settings


@dataclass
class Completion:
    text: str
    latency_ms: float
    prompt_tokens: int = 0
    completion_tokens: int = 0
    raw: dict[str, Any] | None = None


class Provider(Protocol):
    def complete(self, model: str, prompt: str, config: dict[str, Any]) -> Completion: ...


class MockProvider:
    """Deterministic provider for local development and CI."""

    def complete(self, model: str, prompt: str, config: dict[str, Any]) -> Completion:
        start = perf_counter()
        answer = str(config.get("fixed_response", prompt.splitlines()[-1]))
        return Completion(
            text=answer,
            latency_ms=(perf_counter() - start) * 1000,
            prompt_tokens=len(prompt.split()),
            completion_tokens=len(answer.split()),
        )


class OpenAICompatibleProvider:
    def __init__(self, base_url: str = "https://api.openai.com/v1", api_key: str | None = None):
        settings = get_settings()
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key or settings.openai_api_key
        self.timeout = settings.request_timeout_seconds

    def complete(self, model: str, prompt: str, config: dict[str, Any]) -> Completion:
        if not self.api_key:
            raise RuntimeError("OPENAI_API_KEY is not configured")
        payload = {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            **config,
        }
        start = perf_counter()
        response = httpx.post(
            f"{self.base_url}/chat/completions",
            headers={"Authorization": f"Bearer {self.api_key}"},
            json=payload,
            timeout=self.timeout,
        )
        response.raise_for_status()
        data = response.json()
        usage = data.get("usage", {})
        return Completion(
            text=data["choices"][0]["message"]["content"],
            latency_ms=(perf_counter() - start) * 1000,
            prompt_tokens=usage.get("prompt_tokens", 0),
            completion_tokens=usage.get("completion_tokens", 0),
            raw=data,
        )


class OllamaProvider:
    def __init__(self):
        settings = get_settings()
        self.base_url = settings.ollama_base_url.rstrip("/")
        self.timeout = settings.request_timeout_seconds

    def complete(self, model: str, prompt: str, config: dict[str, Any]) -> Completion:
        start = perf_counter()
        response = httpx.post(
            f"{self.base_url}/api/chat",
            json={
                "model": model,
                "messages": [{"role": "user", "content": prompt}],
                "stream": False,
                "options": config,
            },
            timeout=self.timeout,
        )
        response.raise_for_status()
        data = response.json()
        return Completion(
            text=data["message"]["content"],
            latency_ms=(perf_counter() - start) * 1000,
            prompt_tokens=data.get("prompt_eval_count", 0),
            completion_tokens=data.get("eval_count", 0),
            raw=data,
        )


def list_ollama_models() -> list[dict[str, Any]]:
    settings = get_settings()
    response = httpx.get(
        f"{settings.ollama_base_url.rstrip('/')}/api/tags",
        timeout=min(settings.request_timeout_seconds, 10),
    )
    response.raise_for_status()
    return [
        {
            "name": item["name"],
            "size": item.get("size", 0),
            "parameter_size": item.get("details", {}).get("parameter_size"),
            "family": item.get("details", {}).get("family"),
        }
        for item in response.json().get("models", [])
    ]


class HTTPPipelineProvider:
    """Adapter for RAG pipelines and agents exposing a JSON HTTP endpoint."""

    def __init__(self, kind: str):
        self.kind = kind
        self.timeout = get_settings().request_timeout_seconds

    def complete(self, model: str, prompt: str, config: dict[str, Any]) -> Completion:
        endpoint = config.get("endpoint")
        if not endpoint:
            raise RuntimeError(f"{self.kind} provider requires generation_config.endpoint")
        start = perf_counter()
        response = httpx.post(
            endpoint,
            json={"input": prompt, "model": model, "config": config.get("pipeline_config", {})},
            headers=config.get("headers", {}),
            timeout=self.timeout,
        )
        response.raise_for_status()
        data = response.json()
        text = data.get("response", data.get("answer", data.get("output", "")))
        usage = data.get("usage", {})
        return Completion(
            text=str(text),
            latency_ms=(perf_counter() - start) * 1000,
            prompt_tokens=int(usage.get("prompt_tokens", 0)),
            completion_tokens=int(usage.get("completion_tokens", 0)),
            raw=data,
        )


def get_provider(name: str) -> Provider:
    if name == "mock":
        return MockProvider()
    if name == "openai":
        return OpenAICompatibleProvider()
    if name == "ollama":
        return OllamaProvider()
    if name in {"rag-http", "agent-http"}:
        return HTTPPipelineProvider(name)
    if name.startswith("openai-compatible:"):
        return OpenAICompatibleProvider(base_url=name.split(":", 1)[1])
    raise ValueError(f"Unknown provider: {name}")
