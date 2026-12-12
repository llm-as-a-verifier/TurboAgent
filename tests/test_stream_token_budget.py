from fastapi.testclient import TestClient

from turbo_agent.proxy.proxy import ProxyServer
from turbo_agent.utils.config import Config


def test_live_stream_respects_completion_budget(tmp_path, monkeypatch):
    config_path = tmp_path / "proxy.yaml"
    config_path.write_text("backend:\n  models:\n    - name: openai/gpt-4o-mini\n")

    async def complete(**params):
        async def chunks():
            for token in (" first", " second")[: params.get("max_completion_tokens")]:
                yield {"choices": [{"delta": {"content": token}}]}

        return chunks()

    monkeypatch.setattr("litellm.acompletion", complete)
    with TestClient(ProxyServer(Config(str(config_path))).app) as client:
        response = client.post(
            "/v1/chat/completions",
            json={
                "messages": [{"role": "user", "content": "Hello"}],
                "stream": True,
                "max_completion_tokens": 1,
            },
        )

    assert response.status_code == 200
    assert " first" in response.text
    assert " second" not in response.text
    assert response.text.endswith("data: [DONE]\n\n")
