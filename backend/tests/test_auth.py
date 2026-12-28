"""End-to-end tests for backend/auth (SQLite + JWT security controls)."""

from __future__ import annotations

import os
from pathlib import Path
from unittest.mock import patch

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend.auth.config import reset_auth_settings_cache
from backend.auth.database import get_db_connection, init_auth_db
from backend.auth.router import router as auth_router

_TEST_SECRET = "test-secret-key-at-least-32-chars-long-0123456789abcdef"


@pytest.fixture()
def client(tmp_path: Path):
    db_path = tmp_path / "test_auth.db"
    env_vars = {
        "JWT_SECRET_KEY": _TEST_SECRET,
        "DATABASE_URL": f"sqlite:///{db_path.as_posix()}",
        "AUTH_DB_PATH": str(db_path),
        "BCRYPT_ROUNDS": "10",
        "MAX_FAILED_LOGIN_ATTEMPTS": "5",
        "ACCOUNT_LOCKOUT_MINUTES": "15",
        "IP_RATE_LIMIT_MAX_ATTEMPTS": "20",
        "IP_RATE_LIMIT_WINDOW_MINUTES": "15",
    }
    with patch.dict(os.environ, env_vars, clear=False):
        reset_auth_settings_cache()
        init_auth_db(db_path)
        app = FastAPI()
        app.include_router(auth_router)
        with TestClient(app) as tc:
            yield tc
        reset_auth_settings_cache()


def _register(client: TestClient, email: str = "alice@example.com", username: str = "alice", password: str = "StrongPass!1"):
    return client.post(
        "/auth/register",
        json={"email": email, "username": username, "password": password},
    )


def test_register_me_and_no_secret_leak(client: TestClient) -> None:
    res = _register(client)
    assert res.status_code == 201
    data = res.json()
    assert data["token_type"] == "bearer"
    assert "access_token" in data and "refresh_token" in data
    assert "password_hash" not in data["user"]
    assert data["user"]["email"] == "alice@example.com"

    # Refresh token stored in DB must be hashed (never plaintext)
    with get_db_connection() as conn:
        row = conn.execute("SELECT token_hash FROM refresh_tokens").fetchone()
    assert row is not None
    assert row["token_hash"] != data["refresh_token"]

    me = client.get("/auth/me", headers={"Authorization": f"Bearer {data['access_token']}"})
    assert me.status_code == 200
    assert me.json()["username"] == "alice"


def test_duplicate_user_and_weak_password_rejected(client: TestClient) -> None:
    assert _register(client).status_code == 201
    # Case-insensitive duplicate email
    dup_email = _register(client, email="ALICE@example.com", username="alice2")
    assert dup_email.status_code == 409
    # Duplicate username
    dup_user = _register(client, email="bob@example.com", username="ALICE")
    assert dup_user.status_code == 409
    # Weak password
    weak = _register(client, email="carol@example.com", username="carol", password="password123")
    assert weak.status_code == 400


def test_wrong_token_type_and_tampered_token_rejected(client: TestClient) -> None:
    tokens = _register(client).json()
    # Using refresh token as Bearer access token must fail
    res = client.get("/auth/me", headers={"Authorization": f"Bearer {tokens['refresh_token']}"})
    assert res.status_code == 401
    # Tampered access token must fail
    tampered = tokens["access_token"][:-4] + "XXXX"
    res2 = client.get("/auth/me", headers={"Authorization": f"Bearer {tampered}"})
    assert res2.status_code == 401
    # Missing Authorization header must fail
    assert client.get("/auth/me").status_code == 401


def test_login_enumeration_defense_and_lockout(client: TestClient) -> None:
    _register(client)

    unknown = client.post("/auth/login", json={"email": "nobody@example.com", "password": "WrongPassword!1"})
    wrong = client.post("/auth/login", json={"email": "alice@example.com", "password": "WrongPassword!1"})
    assert unknown.status_code == 401
    assert wrong.status_code == 401
    assert unknown.json()["detail"] == wrong.json()["detail"]

    # 4 more failures trigger account lockout (threshold = 5)
    for _ in range(4):
        r = client.post("/auth/login", json={"email": "alice@example.com", "password": "WrongPassword!1"})
        assert r.status_code == 401

    locked = client.post("/auth/login", json={"email": "alice@example.com", "password": "StrongPass!1"})
    assert locked.status_code == 429


def test_refresh_rotation_and_replay_detection(client: TestClient) -> None:
    tokens = _register(client).json()
    old_refresh = tokens["refresh_token"]

    rotated = client.post("/auth/refresh", json={"refresh_token": old_refresh})
    assert rotated.status_code == 200
    new_tokens = rotated.json()
    assert new_tokens["refresh_token"] != old_refresh

    # New access token works
    assert client.get("/auth/me", headers={"Authorization": f"Bearer {new_tokens['access_token']}"}).status_code == 200

    # Replaying old revoked refresh token triggers global revocation
    replay = client.post("/auth/refresh", json={"refresh_token": old_refresh})
    assert replay.status_code == 401
    assert "reuse" in replay.json()["detail"].lower()

    # Even the newly issued access & refresh tokens are now dead
    assert client.get("/auth/me", headers={"Authorization": f"Bearer {new_tokens['access_token']}"}).status_code == 401
    assert client.post("/auth/refresh", json={"refresh_token": new_tokens["refresh_token"]}).status_code == 401


def test_logout_and_logout_all(client: TestClient) -> None:
    t1 = _register(client).json()
    t2 = client.post("/auth/login", json={"email": "alice@example.com", "password": "StrongPass!1"}).json()

    out = client.post(
        "/auth/logout",
        headers={"Authorization": f"Bearer {t1['access_token']}"},
        json={"refresh_token": t1["refresh_token"]},
    )
    assert out.status_code == 200
    # t1 access token blacklisted; t2 still active
    assert client.get("/auth/me", headers={"Authorization": f"Bearer {t1['access_token']}"}).status_code == 401
    assert client.get("/auth/me", headers={"Authorization": f"Bearer {t2['access_token']}"}).status_code == 200

    out_all = client.post("/auth/logout-all", headers={"Authorization": f"Bearer {t2['access_token']}"})
    assert out_all.status_code == 200
    assert client.get("/auth/me", headers={"Authorization": f"Bearer {t2['access_token']}"}).status_code == 401
    assert client.post("/auth/refresh", json={"refresh_token": t2["refresh_token"]}).status_code == 401


def test_change_password_invalidates_old_sessions(client: TestClient) -> None:
    tokens = _register(client).json()
    headers = {"Authorization": f"Bearer {tokens['access_token']}"}

    bad = client.post(
        "/auth/change-password",
        headers=headers,
        json={"current_password": "WrongPassword!1", "new_password": "NewStrongPass!2"},
    )
    assert bad.status_code == 400

    ok = client.post(
        "/auth/change-password",
        headers=headers,
        json={"current_password": "StrongPass!1", "new_password": "NewStrongPass!2"},
    )
    assert ok.status_code == 200

    # Old access token and old password no longer work
    assert client.get("/auth/me", headers=headers).status_code == 401
    assert client.post("/auth/login", json={"email": "alice@example.com", "password": "StrongPass!1"}).status_code == 401
    # New password works
    new_login = client.post("/auth/login", json={"email": "alice@example.com", "password": "NewStrongPass!2"})
    assert new_login.status_code == 200


def test_sql_injection_blocked(client: TestClient) -> None:
    _register(client)
    res = client.post(
        "/auth/login",
        json={"email": "alice@example.com' OR '1'='1", "password": "StrongPass!1"},
    )
    assert res.status_code in {401, 422}
