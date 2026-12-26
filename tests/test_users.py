from __future__ import annotations

from urllib.parse import quote

from tests.conftest import auth_header


def test_list_users_requires_auth(client):
    response = client.get("/api/users")
    assert response.status_code == 401


def test_list_users_as_officer(client):
    headers = auth_header(client, "Anita Sharma")
    response = client.get("/api/users", headers=headers)
    assert response.status_code == 200
    names = [row["name"] for row in response.json()]
    assert names == ["Anita Sharma", "Rajesh Kumar", "Vikram Singh"]
    assert "password_hash" not in response.json()[0]


def test_get_user_by_id(client):
    headers = auth_header(client)
    encoded = quote("Rajesh Kumar")
    response = client.get(f"/api/users/{encoded}", headers=headers)
    assert response.status_code == 200
    body = response.json()
    assert body["name"] == "Rajesh Kumar"
    assert body["role"] == "Admin"
    assert "password" not in body
    assert "password_hash" not in body


def test_get_user_not_found(client):
    headers = auth_header(client)
    response = client.get("/api/users/Nobody", headers=headers)
    assert response.status_code == 404
    assert response.json()["detail"] == "User not found"


def test_create_user_forbidden_for_non_admin(client):
    headers = auth_header(client, "Anita Sharma")
    response = client.post(
        "/api/users",
        headers=headers,
        json={
            "name": "New Officer",
            "role": "RPF Officer",
            "station": "Jaipur Jn",
            "status": "Active",
            "password": "password123",
        },
    )
    assert response.status_code == 403


def test_create_user_as_admin(client):
    headers = auth_header(client)
    response = client.post(
        "/api/users",
        headers=headers,
        json={
            "name": "New Officer",
            "role": "RPF Officer",
            "station": "Jaipur Jn",
            "status": "Active",
            "password": "password123",
        },
    )
    assert response.status_code == 201
    body = response.json()
    assert body["name"] == "New Officer"
    assert body["role"] == "RPF Officer"
    login = client.post(
        "/api/auth/login",
        json={"username": "New Officer", "password": "password123"},
    )
    assert login.status_code == 200


def test_create_user_duplicate_conflict(client):
    headers = auth_header(client)
    response = client.post(
        "/api/users",
        headers=headers,
        json={
            "name": "Rajesh Kumar",
            "role": "Admin",
            "station": "New Delhi",
            "password": "password123",
        },
    )
    assert response.status_code == 409


def test_create_user_validation_error(client):
    headers = auth_header(client)
    response = client.post(
        "/api/users",
        headers=headers,
        json={
            "name": "Short Pw",
            "role": "Admin",
            "station": "New Delhi",
            "password": "123",
        },
    )
    assert response.status_code == 422


def test_patch_user(client):
    headers = auth_header(client)
    encoded = quote("Anita Sharma")
    response = client.patch(
        f"/api/users/{encoded}",
        headers=headers,
        json={"station": "Howrah Jn", "status": "Inactive"},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["station"] == "Howrah Jn"
    assert body["status"] == "Inactive"


def test_patch_user_password(client):
    headers = auth_header(client)
    encoded = quote("Anita Sharma")
    response = client.patch(
        f"/api/users/{encoded}",
        headers=headers,
        json={"password": "newpass123"},
    )
    assert response.status_code == 200
    login = client.post(
        "/api/auth/login",
        json={"username": "Anita Sharma", "password": "newpass123"},
    )
    assert login.status_code == 200


def test_patch_user_not_found(client):
    headers = auth_header(client)
    response = client.patch("/api/users/Nobody", headers=headers, json={"station": "X"})
    assert response.status_code == 404


def test_patch_last_admin_blocked(client):
    headers = auth_header(client)
    encoded = quote("Rajesh Kumar")
    response = client.patch(
        f"/api/users/{encoded}",
        headers=headers,
        json={"role": "RPF Officer"},
    )
    assert response.status_code == 409


def test_delete_user(client):
    headers = auth_header(client)
    encoded = quote("Anita Sharma")
    response = client.delete(f"/api/users/{encoded}", headers=headers)
    assert response.status_code == 204
    missing = client.get(f"/api/users/{encoded}", headers=headers)
    assert missing.status_code == 404


def test_delete_self_blocked(client):
    headers = auth_header(client)
    encoded = quote("Rajesh Kumar")
    response = client.delete(f"/api/users/{encoded}", headers=headers)
    assert response.status_code == 409


def test_delete_requires_admin(client):
    headers = auth_header(client, "Anita Sharma")
    encoded = quote("Vikram Singh")
    response = client.delete(f"/api/users/{encoded}", headers=headers)
    assert response.status_code == 403


def test_create_user_unknown_station(client):
    headers = auth_header(client)
    response = client.post(
        "/api/users",
        headers=headers,
        json={
            "name": "Ghost User",
            "role": "RPF Officer",
            "station": "Not A Station",
            "password": "password123",
        },
    )
    assert response.status_code == 400


def test_inactive_user_cannot_use_token_after_deactivation_on_login(client):
    response = client.post(
        "/api/auth/login",
        json={"username": "Vikram Singh", "password": "railway123"},
    )
    assert response.status_code == 401
