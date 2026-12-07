import logging
import time
from typing import Any

import httpx

from python_service.config import Settings

logger = logging.getLogger(__name__)

_PLACEHOLDER_API_KEYS = frozenset({
    "",
    "sk-or-v1-xxxx",
    "sk-xxxx",
    "your-api-key",
    "changeme",
    "placeholder",
})


class LLMProviderError(RuntimeError):
    """Raised when the configured OpenAI-compatible provider cannot generate."""


class OpenAICompatibleClient:
    """Small async adapter for OpenAI Chat Completions-compatible providers."""

    def __init__(
        self,
        settings: Settings,
        client: httpx.AsyncClient | None = None,
        health_cache_ttl_seconds: float = 60.0,
        *,
        base_url: str | None = None,
        api_key: str | None = None,
        model: str | None = None,
        timeout_seconds: float | None = None,
        max_tokens: int | None = None,
    ) -> None:
        resolved_base_url = (
            base_url.strip()
            if base_url and base_url.strip()
            else settings.llm_base_url
        ).rstrip("/")
        primary_base_url = settings.llm_base_url.rstrip("/")
        same_base_url = resolved_base_url == primary_base_url

        if api_key is not None and api_key.strip():
            resolved_api_key = api_key.strip()
        elif same_base_url:
            resolved_api_key = settings.llm_api_key.get_secret_value()
        else:
            # Never forward the primary LLM_API_KEY to a different base_url.
            resolved_api_key = ""

        resolved_model = (model if model and model.strip() else settings.llm_model)
        resolved_timeout = (
            timeout_seconds if timeout_seconds is not None else settings.llm_timeout_seconds
        )
        resolved_max_tokens = (
            max_tokens if max_tokens is not None else settings.llm_max_tokens
        )

        self.base_url = resolved_base_url
        self.api_key = resolved_api_key
        self.model = resolved_model
        self.max_tokens = resolved_max_tokens
        self._owns_client = client is None
        self.client = client or httpx.AsyncClient(
            timeout=httpx.Timeout(resolved_timeout),
        )
        self._health_cache_ttl_seconds = health_cache_ttl_seconds
        self._cached_remote_health: tuple[float, bool] | None = None

    def is_configured(self) -> bool:
        key = (self.api_key or "").strip()
        if not key or key.lower() in _PLACEHOLDER_API_KEYS:
            return False
        return bool(self.base_url and self.base_url.strip() and self.model and self.model.strip())

    async def check_health(self, verify_remote: bool = False, timeout: float = 1.5) -> bool:
        if not self.is_configured():
            return False
        if not verify_remote:
            return True

        now = time.monotonic()
        if (
            self._cached_remote_health is not None
            and (now - self._cached_remote_health[0]) < self._health_cache_ttl_seconds
        ):
            return self._cached_remote_health[1]

        headers = {"Authorization": f"Bearer {self.api_key}"}
        try:
            response = await self.client.get(
                f"{self.base_url}/models",
                headers=headers,
                timeout=timeout,
            )
            ok = response.status_code == 200
        except httpx.HTTPError:
            ok = False

        self._cached_remote_health = (now, ok)
        return ok

    async def generate_json(self, messages: list[dict[str, str]], **kwargs: Any) -> str:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": 0,
            "max_tokens": self.max_tokens,
            "response_format": {"type": "json_object"},
        }

        valid_kwargs = {k: v for k, v in kwargs.items() if v is not None}
        payload.update(valid_kwargs)

        try:
            response = await self.client.post(
                f"{self.base_url}/chat/completions",
                headers=headers,
                json=payload,
            )
            response.raise_for_status()
            data = response.json()
            content = data["choices"][0]["message"]["content"]
            if not isinstance(content, str) or not content.strip():
                raise ValueError("LLM returned an empty response")
            return content
        except (httpx.HTTPError, KeyError, IndexError, TypeError, ValueError) as exc:
            logger.warning("LLM provider request failed: %s", exc)
            raise LLMProviderError("LLM provider request failed") from exc

    async def aclose(self) -> None:
        if self._owns_client:
            await self.client.aclose()
