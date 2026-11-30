"""Reproduce the required HTTP, context and backoff demonstrations."""
import json

import mock_llm
from llm_client import MODEL, call_llm, recovered_rate_limits


def main():
    """Run each independent demonstration from a fresh mock call counter."""
    headers = {"Authorization": "Bearer demo", "Content-Type": "application/json"}
    greeting = [{"role": "user", "content": "Hello."}]
    payload = {"model": MODEL, "messages": greeting}

    mock_llm.reset()
    unauthorized = mock_llm.post(mock_llm.URL, json=payload).status_code
    mock_llm.reset()
    wrong_url = mock_llm.post(mock_llm.URL + "/missing", headers=headers, json=payload).status_code
    mock_llm.reset()
    truncated = mock_llm.post(mock_llm.URL, headers=headers, json=payload | {"max_tokens": 3})
    mock_llm.reset()
    question = {"role": "user", "content": "What is my name?"}
    no_history = call_llm([question])
    mock_llm.reset()
    with_history = call_llm([
        {"role": "user", "content": "My name is Asha."},
        {"role": "assistant", "content": "Nice to meet you, Asha."},
        question,
    ])
    mock_llm.reset()
    before = recovered_rate_limits()
    for _ in range(30):
        call_llm(greeting)
    print(json.dumps({
        "no_authorization_status": unauthorized, "wrong_url_status": wrong_url,
        "truncated_finish_reason": truncated.json()["choices"][0]["finish_reason"],
        "no_history": no_history, "with_history": with_history,
        "loop_requests": 30, "loop_posts": mock_llm._state["calls"],
        "loop_recovered": recovered_rate_limits() - before,
    }, indent=2))


if __name__ == "__main__":
    main()
