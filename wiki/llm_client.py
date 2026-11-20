"""Shared OpenAI-compatible LLM client and provider-error mapping.

Used by both grounded answering (:mod:`wiki.qa`) and article synthesis
(:mod:`wiki.article_synthesis`), so timeout / retry / error semantics are
defined once. Configuration comes from the environment:
``LLM_API_KEY``, ``LLM_BASE_URL``, ``LLM_MODEL``, ``LLM_TEMPERATURE``.
"""

import os
from dataclasses import dataclass
from functools import lru_cache

from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    AuthenticationError,
    OpenAI,
    RateLimitError,
)

REQUEST_TIMEOUT_SECONDS = 45.0


@dataclass
class LLMResult:
    """A successful call: the final text plus the raw response object."""

    text: str
    response: object


class LLMServiceError(Exception):
    """A safe error message and HTTP status for an LLM request failure."""

    def __init__(self, status_code: int, public_message: str) -> None:
        super().__init__(public_message)
        self.status_code = status_code
        self.public_message = public_message


def provider_error(status_code: int | None) -> LLMServiceError:
    """Map an HTTP/provider status to a user-safe service error."""
    if status_code in (401, 403):
        return LLMServiceError(503, "LLM authentication failed. Check the endpoint credentials and access.")
    if status_code == 404:
        return LLMServiceError(503, "The configured model was not found or is unavailable. Check LLM_MODEL and LLM_BASE_URL.")
    if status_code == 429:
        return LLMServiceError(429, "LLM rate limit or quota exceeded. Please try again later.")
    if status_code in (408, 504):
        return LLMServiceError(504, "LLM request timed out. Please try again.")
    if status_code is not None and 500 <= status_code < 600:
        return LLMServiceError(503, "The LLM endpoint is temporarily unavailable. Please try again later.")
    return LLMServiceError(502, "The LLM endpoint rejected the request. Check the model configuration and try again.")


@lru_cache(maxsize=1)
def get_openai_client(api_key: str, base_url: str | None = None) -> OpenAI:
    """Reuse one SDK client per configured endpoint and key."""
    return OpenAI(api_key=api_key, base_url=base_url or None, timeout=REQUEST_TIMEOUT_SECONDS, max_retries=1)


def llm_config() -> tuple[str, str, str]:
    """Return (api_key, base_url, model) from the environment, stripped."""
    return (
        os.getenv("LLM_API_KEY", "").strip(),
        os.getenv("LLM_BASE_URL", "").strip(),
        os.getenv("LLM_MODEL", "").strip(),
    )


def call_llm(
    *,
    instructions: str,
    prompt: str,
    temperature: float,
    max_output_tokens: int,
) -> LLMResult:
    """One ``responses.create`` call with provider errors mapped to LLMServiceError.

    Raises LLMServiceError for configuration and provider problems, and
    LLMServiceError(502, ...-truncated-) when the model used its whole output
    budget on reasoning and produced no final text.
    """
    api_key, base_url, model = llm_config()
    if not api_key:
        raise LLMServiceError(503, "Set LLM_API_KEY in the backend environment to enable AI answers.")
    if not model:
        raise LLMServiceError(503, "Set LLM_MODEL to an available model ID in the backend environment.")

    try:
        response = get_openai_client(api_key, base_url).responses.create(
            model=model,
            instructions=instructions,
            input=prompt,
            temperature=temperature,
            max_output_tokens=max_output_tokens,
        )
    except AuthenticationError:
        raise provider_error(401) from None
    except RateLimitError:
        raise provider_error(429) from None
    except (APITimeoutError, TimeoutError):
        raise LLMServiceError(504, "LLM request timed out. Please try again.") from None
    except APIConnectionError:
        raise LLMServiceError(503, "Could not connect to the LLM endpoint. Please try again later.") from None
    except APIStatusError as exc:
        raise provider_error(exc.status_code) from None
    except Exception:
        raise LLMServiceError(502, "The LLM endpoint could not complete the request. Check the model configuration and try again.") from None

    text = (getattr(response, "output_text", None) or "").strip()
    if not text:
        incomplete = getattr(response, "incomplete_details", None)
        reason = getattr(incomplete, "reason", None) if incomplete is not None else None
        if reason == "max_output_tokens" or str(getattr(response, "status", "")) == "incomplete":
            raise LLMServiceError(
                502,
                "The model used its entire output budget on reasoning before writing a result. "
                "Increase LLM_MAX_OUTPUT_TOKENS and try again.",
            ) from None
        raise LLMServiceError(502, "The LLM endpoint returned no answer. Please try again.") from None
    return LLMResult(text=text, response=response)
