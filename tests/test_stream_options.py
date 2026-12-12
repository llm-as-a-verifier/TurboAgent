import json
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from turbo_agent.proxy.proxy import ProxyServer
from turbo_agent.utils.config import Config


@pytest.mark.parametrize(
    ("model", "buffered", "options", "expected_usage"),
    [
        ("deepseek/deepseek-chat", True, None, False),
        ("deepseek/deepseek-chat", True, {"include_usage": True}, True),
        ("deepseek/deepseek-chat", True, {"include_usage": False}, False),
        ("deepseek/deepseek-chat", False, None, False),
        ("deepseek/deepseek-chat", False, {}, False),
        ("deepseek/deepseek-chat", False, {"include_usage": False}, False),
        ("deepseek/deepseek-chat", False, {"include_usage": True}, True),
        ("openai/gpt-4o-mini", False, None, False),
    ],
)
def test_proxy_stream_options(
    tmp_path, monkeypatch, model, buffered, options, expected_usage
):
    monkeypatch.chdir(tmp_path)
    config_path = tmp_path / "proxy.yaml"
    config = f"backend:\n  models:\n    - name: {model}\n"
    if buffered:
        config += "      num_candidates: 2\n"
        config += "verifier:\n  model:\n    name: deepseek/deepseek-chat\n"
    config_path.write_text(config)
    server = ProxyServer(Config(str(config_path)))
    usage = {"prompt_tokens": 2, "completion_tokens": 1, "total_tokens": 3}

    async def complete(**params):
        streaming = params.get("stream", False)
        stream_options = params.get("stream_options")
        if streaming and model.startswith("deepseek/") and stream_options is None:
            raise ValueError("DeepSeek requires stream_options for a streaming call")
        if not streaming and "stream_options" in params:
            raise ValueError("stream_options should be set along with stream = true")
        if not streaming:
            return SimpleNamespace(
                model_dump=lambda: {
                    "choices": [
                        {"message": {"content": "Hi"}, "finish_reason": "stop"}
                    ],
                    "usage": usage,
                }
            )

        async def chunks():
            yield {"choices": [{"delta": {"content": "Hi"}, "finish_reason": "stop"}]}
            if stream_options and stream_options.get("include_usage"):
                yield {"choices": [], "usage": usage}

        return chunks()

    async def select_best(*_args):
        return SimpleNamespace(best_index=0, scores=[1.0, 0.0], comparisons=[])

    monkeypatch.setattr("turbo_agent.proxy.backend.Verifier.select_best", select_best)
    monkeypatch.setattr("litellm.acompletion", complete)
    body = {"messages": [{"role": "user", "content": "Hello"}], "stream": True}
    if options is not None:
        body["stream_options"] = options
    with TestClient(server.app) as client:
        response = client.post("/v1/chat/completions", json=body)

    assert response.status_code == 200
    events = [
        line.removeprefix("data: ") for line in response.text.splitlines() if line
    ]
    assert events.pop() == "[DONE]"
    chunks = [json.loads(event) for event in events]
    assert "error" not in chunks[0], chunks[0]
    assert chunks[0]["choices"][0]["delta"]["content"] == "Hi"
    if expected_usage:
        if buffered:
            assert "usage" in chunks[0] and chunks[0]["usage"] is None
        assert len(chunks) == 2
        assert chunks[1]["choices"] == []
        assert chunks[1]["usage"] == usage
    else:
        assert len(chunks) == 1
