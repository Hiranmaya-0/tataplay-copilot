"""OpenRouter-compatible client with an offline default and bounded 429 retries."""
import logging
import os
import time

import mock_llm

MODEL = "openai/gpt-4o-mini"
BASE_DELAY = 0.05
MAX_RETRIES = 3
LOGGER = logging.getLogger(__name__)
_recovered_rate_limits = 0


class LLMError(RuntimeError):
    """The endpoint returned an unsuccessful HTTP response."""


def recovered_rate_limits():
    """Return the cumulative number of 429 responses recovered in this process."""
    return _recovered_rate_limits


def call_llm(messages, temperature=0.0, max_tokens=300):
    """Return generated text on HTTP 200 and retry only HTTP 429 up to three times."""
    global _recovered_rate_limits
    mode = os.environ.get("LLM_MODE", "mock")
    if mode == "live":
        import requests

        url = os.environ.get("LLM_URL", mock_llm.URL)
        key = os.environ.get("LLM_API_KEY")
        if not key:
            raise LLMError("LLM_API_KEY is required when LLM_MODE=live.")
        post = requests.post
    elif mode == "mock":
        url, key, post = mock_llm.URL, "offline-mock", mock_llm.post
    else:
        raise LLMError(f"Unknown LLM_MODE {mode!r}. Use mock or live.")

    headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
    payload = {"model": MODEL, "messages": messages, "temperature": temperature, "max_tokens": max_tokens}
    options = {"timeout": 30} if mode == "live" else {}
    for retry in range(MAX_RETRIES + 1):
        response = post(url, headers=headers, json=payload, **options)
        if response.status_code == 200:
            completion = response.json()["choices"][0]
            if completion["finish_reason"] == "length":
                LOGGER.warning("The model stopped at max_tokens=%s (finish_reason=length).", max_tokens)
            _recovered_rate_limits += retry
            return completion["message"]["content"]
        if response.status_code != 429 or retry == MAX_RETRIES:
            raise LLMError(f"Chat completion failed (HTTP {response.status_code}): {response.text}")
        time.sleep(BASE_DELAY * 2 ** retry)
