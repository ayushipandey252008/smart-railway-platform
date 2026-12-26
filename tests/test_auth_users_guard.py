from __future__ import annotations

from tests.conftest import auth_header


def test_me_requires_auth(client):
    response = client.get("/api/auth/me")
    assert response.status_code == 401


def test_me_with_valid_token(client):
    headers = auth_header(client)
    response = client.get("/api/auth/me", headers=headers)
    assert response.status_code == 200
    assert response.json()["name"] == "Rajesh Kumar"
    assert response.json()["role"] == "Admin"


def test_invalid_token_rejected(client):
    response = client.get("/api/users", headers={"Authorization": "Bearer not-a-jwt"})
    assert response.status_code == 401
