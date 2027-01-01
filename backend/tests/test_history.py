"""Tests for persisted prompt compression history and AI chat history."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from backend.auth.config import reset_auth_settings_cache
from backend.db import init_db
from backend.main import app


@pytest.fixture()
def client(tmp_path: Path):
    db_path = tmp_path / "history_test.db"
    mock_comp = MagicMock()
    mock_comp.model_name = "mock-llmlingua2"
    mock_comp.device = "cpu"
    mock_comp.compress.side_effect = lambda **kw: {
        "original_text": kw["text"],
        "compressed_text": "short: " + " ".join(kw["text"].split()[:4]),
        "original_tokens": 20,
        "compressed_tokens": 8,
        "compression_ratio": 0.4,
        "target_compression_ratio": kw.get("compression_ratio", 0.5),
        "reduction_percentage": 60.0,
        "processing_time_seconds": 0.02,
    }
    env_override = {
        "JWT_SECRET_KEY": "history-test-secret-key-at-least-32-chars-0123456789",
        "DATABASE_URL": f"sqlite:///{db_path.as_posix()}",
        "AUTH_DB_PATH": str(db_path),
        "BCRYPT_ROUNDS": "10",
        "OPENAI_API_KEY": "",
        "GEMINI_API_KEY": "",
        "ANTHROPIC_API_KEY": "",
        "XAI_API_KEY": "",
        "GROQ_API_KEY": "",
    }
    with patch.dict(os.environ, env_override, clear=False), \
         patch("backend.main.get_compressor", return_value=mock_comp), \
         patch("backend.router.comprasor_router.get_compressor", return_value=mock_comp), \
         patch("backend.router.ai_router.get_compressor", return_value=mock_comp):
        reset_auth_settings_cache()
        init_db()
        with TestClient(app) as tc:
            yield tc
        reset_auth_settings_cache()


def test_compress_persists_and_supports_list_get_delete(client: TestClient) -> None:
    r = client.post(
        "/compress",
        json={"text": "One two three four five six seven eight.", "compression_ratio": 0.5},
    )
    assert r.status_code == 200
    comp_id = r.json()["compression_id"]
    assert isinstance(comp_id, int)

    listed = client.get("/history/compressions")
    assert listed.status_code == 200
    items = listed.json()
    assert len(items) == 1
    assert items[0]["id"] == comp_id
    assert items[0]["tokens_saved"] == 12
    assert items[0]["source_endpoint"] == "/compress"

    single = client.get(f"/history/compressions/{comp_id}")
    assert single.status_code == 200
    assert single.json()["compressed_text"] == r.json()["compressed_text"]

    deleted = client.delete(f"/history/compressions/{comp_id}")
    assert deleted.status_code == 200
    assert deleted.json() == {"deleted": True, "id": comp_id}
    assert client.get(f"/history/compressions/{comp_id}").status_code == 404


def test_ai_chat_saves_compress_only_and_multi_turn_history(client: TestClient) -> None:
    # Turn 1: compress-only (no API key) still persists both compression & chat turn.
    r1 = client.post(
        "/ai/chat",
        json={"prompt": "First compress only prompt text here.", "compression_ratio": 0.5},
    )
    assert r1.status_code == 200
    d1 = r1.json()
    assert d1["ai_called"] is False
    assert isinstance(d1["compression_id"], int)
    assert isinstance(d1["conversation_id"], int)

    convo_id = d1["conversation_id"]
    captured_bodies: list[dict[str, Any]] = []

    def fake_urlopen(req, timeout=60.0):
        captured_bodies.append(json.loads(req.data.decode("utf-8")))
        resp = {
            "choices": [{"message": {"content": "Mock AI reply"}}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 3},
        }
        m = MagicMock()
        m.read.return_value = json.dumps(resp).encode("utf-8")
        m.__enter__.return_value = m
        return m

    with patch("backend.services.ai_service.urllib.request.urlopen", side_effect=fake_urlopen):
        # Turn 2: continue the same conversation WITH an API key -> auto-loads Turn 1 history.
        r2 = client.post(
            "/ai/chat",
            json={
                "prompt": "Follow up question continuing same thread.",
                "conversation_id": convo_id,
                "compression_ratio": 0.5,
                "api_key": "sk-proj-test123",
            },
        )
    assert r2.status_code == 200
    d2 = r2.json()
    assert d2["ai_called"] is True
    assert d2["conversation_id"] == convo_id
    assert d2["response_text"] == "Mock AI reply"
    # Verify prior compressed turn was loaded from DB and sent to the AI.
    sent_messages = captured_bodies[0]["messages"]
    assert any("short: First compress only prompt" in m["content"] for m in sent_messages)

    # List & inspect full conversation
    chats = client.get("/history/chats")
    assert chats.status_code == 200
    assert len(chats.json()) == 1
    assert chats.json()[0]["message_count"] == 3  # turn1 user, turn2 user, turn2 assistant

    detail = client.get(f"/history/chats/{convo_id}")
    assert detail.status_code == 200
    msgs = detail.json()["messages"]
    assert [m["role"] for m in msgs] == ["user", "user", "assistant"]
    assert msgs[0]["ai_called"] is False
    assert msgs[1]["ai_called"] is True
    assert msgs[2]["original_content"] == "Mock AI reply"

    # Delete cascades messages
    assert client.delete(f"/history/chats/{convo_id}").status_code == 200
    assert client.get(f"/history/chats/{convo_id}").status_code == 404


def test_history_is_isolated_per_authenticated_user(client: TestClient) -> None:
    alice = client.post(
        "/auth/register",
        json={"email": "alice@example.com", "username": "alice", "password": "StrongPassword!1"},
    ).json()
    bob = client.post(
        "/auth/register",
        json={"email": "bob@example.com", "username": "bob", "password": "StrongPassword!2"},
    ).json()
    alice_headers = {"Authorization": f"Bearer {alice['access_token']}"}
    bob_headers = {"Authorization": f"Bearer {bob['access_token']}"}

    # Alice saves a compression and a chat
    c_alice = client.post(
        "/compress",
        headers=alice_headers,
        json={"text": "Alice private prompt text here.", "compression_ratio": 0.5},
    ).json()
    chat_alice = client.post(
        "/ai/chat",
        headers=alice_headers,
        json={"prompt": "Alice secret chat message.", "compression_ratio": 0.5},
    ).json()

    # Alice sees both her /compress and /ai/chat compression records (newest first);
    # Bob and anonymous cannot see or delete Alice's records.
    alice_comp_ids = {
        item["id"] for item in client.get("/history/compressions", headers=alice_headers).json()
    }
    assert alice_comp_ids == {c_alice["compression_id"], chat_alice["compression_id"]}
    assert client.get("/history/compressions", headers=bob_headers).json() == []
    assert client.get("/history/compressions").json() == []
    assert client.get(f"/history/chats/{chat_alice['conversation_id']}", headers=bob_headers).status_code == 404
    assert client.delete(f"/history/chats/{chat_alice['conversation_id']}", headers=bob_headers).status_code == 404
    # Trying to append to Alice's conversation as Bob returns 404
    assert (
        client.post(
            "/ai/chat",
            headers=bob_headers,
            json={
                "prompt": "Hijack attempt",
                "conversation_id": chat_alice["conversation_id"],
                "compression_ratio": 0.5,
            },
        ).status_code
        == 404
    )
