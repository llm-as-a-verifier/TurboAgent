import os
import subprocess
import sys
from pathlib import Path

import pytest


@pytest.mark.parametrize(
    ("key_line", "expected_exit"), [("      api_key: $OPENAI_API_KEY\n", 1), ("", 0)]
)
def test_cli_check_requires_only_configured_keys(tmp_path, key_line, expected_exit):
    (tmp_path / "turbo-agent.yaml").write_text(
        "backend:\n  models:\n    - name: openai/gpt-4o-mini\n" + key_line
    )
    env = {
        key: value
        for key, value in os.environ.items()
        if key
        not in {
            "OPENAI_API_KEY",
            "GEMINI_API_KEY",
            "VERTEX_API_KEY",
            "DEEPSEEK_API_KEY",
            "ANTHROPIC_API_KEY",
        }
    }
    env["PYTHONPATH"] = str(Path(__file__).resolve().parents[1])
    env["LITELLM_LOCAL_MODEL_COST_MAP"] = "True"
    result = subprocess.run(
        [sys.executable, "-m", "turbo_agent", "check"],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    assert "OpenAI" in result.stdout and "not set" in result.stdout
    assert result.returncode == expected_exit, result.stdout + result.stderr
