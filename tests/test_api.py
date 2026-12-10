from fastapi.testclient import TestClient

from api.main import app


def transaction_payload():
    payload = {"Time": 1000.0, "Amount": 25.0}
    payload.update({f"V{i}": 0.0 for i in range(1, 29)})
    return payload


def test_health():
    with TestClient(app) as client:
        response = client.get("/health")
        assert response.status_code == 200
        assert "status" in response.json()
