"""OpenRouter LLM client for the SAR agentic pipeline.

This module wraps the OpenAI-compatible REST endpoint exposed by OpenRouter
(https://openrouter.ai/api/v1) so that the reasoning and synthesis agents
can issue chat-completion calls without depending on the openai SDK or
LangChain's LLM abstractions.

Public API:
    OpenRouterClient class with `chat(messages, ...)`.
    Custom exceptions: OpenRouterTimeoutError, OpenRouterRateLimitError,
    OpenRouterAPIError.

Side effects:
    None at import time. The client instance reads OPENROUTER_API_KEY from
    the environment when the first chat call is made; if the variable is
    unset a custom exception is raised with an actionable message.
"""

from __future__ import annotations

import os
import time
from typing import Any

import requests

# Default primary model: OpenAI gpt-oss-120b on the OpenRouter free tier.
# It was selected after live-testing free-tier candidates: it returns valid
# JSON for the system prompts in this project, has a 131K-token context
# window, and currently has working free-tier endpoints (the originally
# specified Llama-3.3-70B and Qwen-2.5-72B free aliases were rate-limited
# or removed at the time of writing).
DEFAULT_PRIMARY_MODEL: str = "openai/gpt-oss-120b:free"

# Default fallback model: OpenAI gpt-oss-20b free tier — faster and lighter,
# used only when the primary is degraded so the agentic pipeline keeps
# running. Both are on the same provider; if cross-provider redundancy is
# required, change one of these to a non-OpenAI free model in production.
DEFAULT_FALLBACK_MODEL: str = "openai/gpt-oss-20b:free"

# OpenAI-compatible chat completions endpoint.
OPENROUTER_ENDPOINT: str = "https://openrouter.ai/api/v1/chat/completions"

# Default timeout for a single HTTP call in seconds. The dissertation NFR
# requires end-to-end latency under 30 s; allocating 30 s per LLM call would
# exhaust the budget, so individual calls cap at 60 s with retries on top.
DEFAULT_TIMEOUT_S: int = 60

# Default retry count for the primary model before falling back.
DEFAULT_MAX_RETRIES: int = 2


class OpenRouterAPIError(Exception):
    """Generic OpenRouter API failure that the caller should surface to the user."""


class OpenRouterTimeoutError(OpenRouterAPIError):
    """Raised when a chat completion call exceeds the timeout budget."""


class OpenRouterRateLimitError(OpenRouterAPIError):
    """Raised when OpenRouter responds with HTTP 429 or an equivalent rate-limit signal."""


class OpenRouterAuthError(OpenRouterAPIError):
    """Raised when the API key is missing, malformed, or rejected."""


class OpenRouterClient:
    """Thin REST wrapper around the OpenRouter chat-completions endpoint.

    The client does not maintain any cross-call state aside from
    configuration. It is safe to share a single instance across agents.
    """

    def __init__(
        self,
        model: str = DEFAULT_PRIMARY_MODEL,
        fallback_model: str = DEFAULT_FALLBACK_MODEL,
        timeout_s: int = DEFAULT_TIMEOUT_S,
        max_retries: int = DEFAULT_MAX_RETRIES,
        endpoint: str = OPENROUTER_ENDPOINT,
        site_url: str = "https://github.com/anthropic-claude/sar-agentic-rag",
        site_name: str = "SAR Agentic RAG Vision Framework",
    ) -> None:
        """Initialise the client without contacting OpenRouter.

        Args:
            model: Primary OpenRouter model identifier.
            fallback_model: Secondary model attempted on primary failure.
            timeout_s: Per-request timeout in seconds.
            max_retries: Number of additional attempts on the primary model
                before switching to the fallback model.
            endpoint: OpenRouter chat-completions URL.
            site_url: Public reference URL passed in OpenRouter HTTP-Referer
                header for attribution; used by OpenRouter to identify
                applications. The default is a placeholder for the
                dissertation repository.
            site_name: Human-readable application name passed in
                X-Title header.
        """
        self.model = model
        self.fallback_model = fallback_model
        self.timeout_s = timeout_s
        self.max_retries = max_retries
        self.endpoint = endpoint
        self.site_url = site_url
        self.site_name = site_name

    def _headers(self) -> dict[str, str]:
        """Construct the request headers including the API key.

        Returns:
            Header dict ready for requests.post().

        Raises:
            OpenRouterAuthError: if OPENROUTER_API_KEY is missing.
        """
        # Reads the key on every call so a key set after import time still
        # works without re-importing the module.
        api_key = os.environ.get("OPENROUTER_API_KEY", "").strip()
        if not api_key:
            raise OpenRouterAuthError(
                "OPENROUTER_API_KEY environment variable is empty or missing. "
                "Set it via .env or the shell before invoking the agentic pipeline."
            )
        return {
            "Authorization": f"Bearer {api_key}",
            "HTTP-Referer": self.site_url,
            "X-Title": self.site_name,
            "Content-Type": "application/json",
        }

    def _post_once(
        self,
        model: str,
        messages: list[dict],
        temperature: float,
        max_tokens: int,
        response_format: dict | None,
    ) -> dict[str, Any]:
        """Issue a single OpenRouter request and parse the response.

        Args:
            model: Model identifier to use for this attempt.
            messages: OpenAI-style chat messages list.
            temperature: Sampling temperature; lower for structured JSON.
            max_tokens: Maximum tokens to generate in the response.
            response_format: Optional response_format dict, e.g.
                `{"type": "json_object"}` to enforce JSON output where
                supported.

        Returns:
            Parsed dictionary with content, model_used, tokens_in, tokens_out,
            latency_ms.

        Raises:
            OpenRouterTimeoutError: if the request exceeds `timeout_s`.
            OpenRouterRateLimitError: if HTTP 429 is returned.
            OpenRouterAPIError: for any other non-2xx response or transport
                failure.
        """
        body: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if response_format is not None:
            body["response_format"] = response_format

        start = time.perf_counter()
        try:
            resp = requests.post(
                self.endpoint,
                json=body,
                headers=self._headers(),
                timeout=self.timeout_s,
            )
        except requests.exceptions.Timeout as exc:
            raise OpenRouterTimeoutError(
                f"OpenRouter call to {model} timed out after {self.timeout_s}s"
            ) from exc
        except requests.exceptions.RequestException as exc:
            raise OpenRouterAPIError(
                f"Transport error calling OpenRouter ({model}): {exc}"
            ) from exc

        latency_ms = (time.perf_counter() - start) * 1000

        # 429 is the standard rate-limit indicator. OpenRouter sometimes also
        # returns 402 for quota exhaustion; we treat both as rate-limit-like.
        if resp.status_code in (429, 402):
            raise OpenRouterRateLimitError(
                f"OpenRouter returned status {resp.status_code} for model "
                f"{model}: {resp.text[:200]}"
            )
        if resp.status_code in (401, 403):
            raise OpenRouterAuthError(
                f"OpenRouter rejected the API key (status {resp.status_code}). "
                "Verify OPENROUTER_API_KEY value."
            )
        if resp.status_code >= 400:
            raise OpenRouterAPIError(
                f"OpenRouter HTTP {resp.status_code}: {resp.text[:300]}"
            )

        try:
            payload = resp.json()
        except ValueError as exc:
            raise OpenRouterAPIError(
                f"OpenRouter returned non-JSON body: {resp.text[:200]}"
            ) from exc

        # Defensive parsing: OpenRouter occasionally omits usage on free tier.
        choices = payload.get("choices") or []
        if not choices:
            raise OpenRouterAPIError(
                f"OpenRouter returned no choices: {payload}"
            )
        content = choices[0].get("message", {}).get("content", "")
        usage = payload.get("usage") or {}
        return {
            "content": content,
            "model_used": payload.get("model", model),
            "tokens_in": int(usage.get("prompt_tokens", 0)),
            "tokens_out": int(usage.get("completion_tokens", 0)),
            "latency_ms": round(latency_ms, 2),
        }

    def chat(
        self,
        messages: list[dict],
        temperature: float = 0.3,
        max_tokens: int = 1024,
        response_format: dict | None = None,
    ) -> dict[str, Any]:
        """Run a chat completion with retry-on-failure to the fallback model.

        The retry policy is:
            - Try the primary model up to `max_retries` total attempts.
            - On persistent failure, try the fallback model exactly once.

        Args:
            messages: OpenAI-style messages list.
            temperature: Sampling temperature; default 0.3 keeps output
                deterministic enough for JSON parsing.
            max_tokens: Maximum tokens generated.
            response_format: Optional `{"type": "json_object"}` to enforce JSON.

        Returns:
            Dict with content, model_used, tokens_in, tokens_out, latency_ms.

        Raises:
            OpenRouterAPIError: if both primary retries and the fallback fail.
        """
        last_err: Exception | None = None
        for attempt in range(self.max_retries):
            try:
                return self._post_once(
                    self.model,
                    messages,
                    temperature,
                    max_tokens,
                    response_format,
                )
            except (OpenRouterTimeoutError, OpenRouterRateLimitError, OpenRouterAPIError) as exc:
                # Auth errors are not retried; the user must fix the key.
                if isinstance(exc, OpenRouterAuthError):
                    raise
                last_err = exc
                # Brief sleep before retry to give OpenRouter a chance to
                # recover from transient backend issues.
                time.sleep(min(1.0 + attempt, 3.0))

        # All primary attempts failed; try the fallback model exactly once.
        try:
            return self._post_once(
                self.fallback_model,
                messages,
                temperature,
                max_tokens,
                response_format,
            )
        except OpenRouterAPIError as exc:
            # Surface the most recent error for diagnosis.
            raise OpenRouterAPIError(
                f"Both primary ({self.model}) and fallback ({self.fallback_model}) "
                f"models failed. Last primary error: {last_err}. Fallback error: {exc}"
            ) from exc
