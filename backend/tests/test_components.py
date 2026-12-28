"""Comprehensive component tests for the FastAPI backend and compression adapter."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient

_LOGIC_DIR = str(Path(__file__).resolve().parent.parent.parent / "logic")
if _LOGIC_DIR not in sys.path:
    sys.path.insert(0, _LOGIC_DIR)

from backend.auth.config import reset_auth_settings_cache
from backend.auth.database import init_auth_db
from backend.env_loader import is_placeholder_value, load_env_file
from backend.main import app
from backend.services.ai_service import detect_provider_from_key, resolve_provider_and_key
from prompt_compressor.compressor import PromptCompressor
from prompt_compressor.engine import PromptCompressionEngine
from prompt_compressor.model_loader import CudaOOMError, ModelLoadError

_SAMPLE_INPUT = (
    Path(__file__).resolve().parent.parent.parent / "logic" / "examples" / "sample_input.txt"
).read_text(encoding="utf-8")


class _FakeLLMLingua2:
    max_force_token = 100

    def compress_prompt(
        self,
        prompt: str,
        rate: float = 0.5,
        force_tokens: list[str] | None = None,
    ) -> dict[str, Any]:
        words = prompt.split()
        keep = max(1, round(len(words) * rate))
        forced = set(force_tokens or [])
        kept = [
            w
            for i, w in enumerate(words)
            if any(ft in w for ft in forced if len(ft) > 1) or i < keep
        ]
        return {"compressed_prompt": " ".join(kept)}


def _build_mock_adapter() -> PromptCompressor:
    adapter = PromptCompressor.__new__(PromptCompressor)
    adapter._engine = PromptCompressionEngine(compressor=_FakeLLMLingua2(), device="cpu")
    adapter.model_name = "mock-llmlingua2"
    return adapter


@pytest.fixture()
def client(tmp_path: Path):
    db_path = tmp_path / "component_auth.db"
    adapter = _build_mock_adapter()
    env_override = {
        "JWT_SECRET_KEY": "component-test-secret-key-at-least-32-chars-0123456789",
        "DATABASE_URL": f"sqlite:///{db_path.as_posix()}",
        "AUTH_DB_PATH": str(db_path),
        "BCRYPT_ROUNDS": "10",
        "OPENAI_API_KEY": "",
        "GEMINI_API_KEY": "",
        "ANTHROPIC_API_KEY": "",
        "CLAUDE_API_KEY": "",
        "XAI_API_KEY": "",
        "GROK_API_KEY": "",
        "GROQ_API_KEY": "",
    }
    with patch.dict(os.environ, env_override, clear=False), \
         patch("backend.main.get_compressor", return_value=adapter), \
         patch("backend.router.comprasor_router.get_compressor", return_value=adapter), \
         patch("backend.router.ai_router.get_compressor", return_value=adapter):
        reset_auth_settings_cache()
        init_auth_db(db_path)
        with TestClient(app) as tc:
            yield tc
        reset_auth_settings_cache()


def test_env_loader_and_placeholder_detection(tmp_path: Path) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text(
        '# comment\nTEST_COMP_KEY="hello"\nEXISTING_KEY=from_file\n',
        encoding="utf-8",
    )
    with patch.dict(os.environ, {"EXISTING_KEY": "from_os"}, clear=False):
        os.environ.pop("TEST_COMP_KEY", None)
        loaded = load_env_file(env_file)
        assert loaded == 1
        assert os.environ["TEST_COMP_KEY"] == "hello"
        assert os.environ["EXISTING_KEY"] == "from_os"
        os.environ.pop("TEST_COMP_KEY", None)

    assert is_placeholder_value("") is True
    assert is_placeholder_value("your_openai_api_key_here") is True
    assert is_placeholder_value("replace_with_a_long_random_secret") is True
    assert is_placeholder_value("sk-proj-real123456") is False


def test_placeholder_env_keys_are_ignored_in_compress_only_mode() -> None:
    with patch.dict(
        os.environ,
        {"OPENAI_API_KEY": "your_openai_api_key_here"},
        clear=False,
    ):
        provider, key = resolve_provider_and_key("openai", None, allow_missing=True)
        assert provider is None
        assert key is None


def test_root_health_and_providers(client: TestClient) -> None:
    root = client.get("/")
    assert root.status_code == 200
    assert "/ai/chat" in root.json()["ai_chat"]

    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"

    providers = client.get("/ai/providers")
    assert providers.status_code == 200
    assert [p["provider"] for p in providers.json()] == [
        "openai",
        "gemini",
        "claude",
        "grok",
        "groq",
    ]


def test_compress_endpoint_with_sample_input_and_aliases(client: TestClient) -> None:
    r1 = client.post("/compress", json={"text": _SAMPLE_INPUT, "compression_ratio": 0.5})
    assert r1.status_code == 200
    body = r1.json()
    assert body["compressed_tokens"] < body["original_tokens"]
    assert "https://docs.example.com/runbooks/latency-spikes" in body["compressed_text"]
    assert "def fetch_user_profile" in body["compressed_text"]
    assert "`Idempotency-Key`" in body["compressed_text"]

    # `prompt` alias works on /compress
    r2 = client.post("/compress", json={"prompt": _SAMPLE_INPUT, "compression_ratio": 0.5})
    assert r2.status_code == 200

    # Schema rejects ratios outside [0.1, 0.9] and empty strings cleanly with 422
    assert client.post("/compress", json={"text": _SAMPLE_INPUT, "compression_ratio": 1.0}).status_code == 422
    assert client.post("/compress", json={"text": _SAMPLE_INPUT, "compression_ratio": 0.05}).status_code == 422
    assert client.post("/compress", json={"text": "", "compression_ratio": 0.5}).status_code == 422


def test_json_middleware_repairs_control_chars_and_unescaped_quotes(
    client: TestClient,
) -> None:
    # 1. Raw newlines & tabs inside JSON string succeed
    raw_nl = (
        '{"text": "Line one\n\nLine two\twith tab\n'
        'This prompt is long enough to run through LLMLingua compression cleanly.", '
        '"compression_ratio": 0.5}'
    ).encode("utf-8")
    r_ok = client.post("/compress", content=raw_nl, headers={"Content-Type": "application/json"})
    assert r_ok.status_code == 200
    assert "Line one\n\nLine two\twith tab" in r_ok.json()["original_text"]

    # 2. Raw sample_input.txt pasted directly (raw newlines + unescaped f"profile:{user_id}" quotes)
    raw_sample = ('{\n  "text": "' + _SAMPLE_INPUT + '",\n  "compression_ratio": 0.5\n}').encode("utf-8")
    r_sample = client.post("/compress", content=raw_sample, headers={"Content-Type": "application/json"})
    assert r_sample.status_code == 200, r_sample.text
    assert 'f"profile:{user_id}"' in r_sample.json()["original_text"]
    assert 'f"profile:{user_id}"' in r_sample.json()["compressed_text"]

    # 3. Also works when prompt is the LAST field in /ai/chat
    raw_chat = ('{\n  "compression_ratio": 0.5,\n  "prompt": "' + _SAMPLE_INPUT + '"\n}').encode("utf-8")
    r_chat = client.post("/ai/chat", content=raw_chat, headers={"Content-Type": "application/json"})
    assert r_chat.status_code == 200, r_chat.text
    assert r_chat.json()["ai_called"] is False
    assert 'f"profile:{user_id}"' in r_chat.json()["original_text"]

    # 4. Truly malformed JSON still returns a clear 422 error
    r_bad = client.post("/compress", content=b'{"text": "unclosed', headers={"Content-Type": "application/json"})
    assert r_bad.status_code == 422
    assert "line" in r_bad.json()["detail"][0]["msg"].lower()


def test_ai_chat_no_key_and_all_five_providers(client: TestClient) -> None:
    # Compress-only when no API key is passed (and blank optional strings normalized)
    no_key = client.post(
        "/ai/chat",
        json={
            "prompt": _SAMPLE_INPUT,
            "compression_ratio": 0.5,
            "provider": "",
            "api_key": "",
            "model": "",
        },
    )
    assert no_key.status_code == 200
    nk = no_key.json()
    assert nk["ai_called"] is False
    assert nk["response_text"] is None
    assert nk["tokens_saved"] > 0

    captured: list[tuple[str, dict[str, str], dict[str, Any]]] = []

    def fake_urlopen(req, timeout=60.0):
        headers = {k.lower(): v for k, v in req.headers.items()}
        body = json.loads(req.data.decode("utf-8"))
        captured.append((req.full_url, headers, body))
        if "anthropic.com" in req.full_url:
            resp = {"content": [{"type": "text", "text": "claude ok"}], "usage": {}}
        elif "generativelanguage.googleapis.com" in req.full_url:
            resp = {"candidates": [{"content": {"parts": [{"text": "gemini ok"}]}}]}
        else:
            resp = {"choices": [{"message": {"content": "openai compat ok"}}]}
        m = MagicMock()
        m.read.return_value = json.dumps(resp).encode("utf-8")
        m.__enter__.return_value = m
        return m

    provider_cases = [
        ("sk-proj-test", "openai", "api.openai.com/v1/chat/completions", "openai compat ok"),
        ("AIzaSyTest", "gemini", "generativelanguage.googleapis.com", "gemini ok"),
        ("sk-ant-test", "claude", "api.anthropic.com/v1/messages", "claude ok"),
        ("xai-test", "grok", "api.x.ai/v1/chat/completions", "openai compat ok"),
        ("gsk_test", "groq", "api.groq.com/openai/v1/chat/completions", "openai compat ok"),
    ]
    with patch("backend.services.ai_service.urllib.request.urlopen", side_effect=fake_urlopen):
        for api_key, expected_provider, expected_host, expected_reply in provider_cases:
            captured.clear()
            assert detect_provider_from_key(api_key) == expected_provider
            r = client.post(
                "/ai/chat",
                json={"text": _SAMPLE_INPUT, "compression_ratio": 0.5, "api_key": api_key},
            )
            assert r.status_code == 200
            data = r.json()
            assert data["ai_called"] is True
            assert data["provider"] == expected_provider
            assert data["response_text"] == expected_reply
            url, headers, _ = captured[0]
            assert expected_host in url
            assert headers.get("user-agent") == "PromptCompandor/0.3"


def test_model_load_and_cuda_oom_return_503(client: TestClient) -> None:
    failing = MagicMock()
    failing.compress.side_effect = ModelLoadError("Model download incomplete.")
    with patch("backend.router.comprasor_router.get_compressor", return_value=failing), \
         patch("backend.router.ai_router.get_compressor", return_value=failing):
        r1 = client.post("/compress", json={"text": "hello world", "compression_ratio": 0.5})
        assert r1.status_code == 503
        assert "Model download incomplete" in r1.json()["detail"]

        r2 = client.post("/ai/chat", json={"prompt": "hello world", "compression_ratio": 0.5})
        assert r2.status_code == 503

    oom = MagicMock()
    oom.compress.side_effect = CudaOOMError("CUDA out of memory.")
    with patch("backend.router.comprasor_router.get_compressor", return_value=oom):
        r3 = client.post("/compress", json={"text": "hello world", "compression_ratio": 0.5})
        assert r3.status_code == 503
        assert "CUDA out of memory" in r3.json()["detail"]
