from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)


def test_health_check():
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "healthy"


def test_invoice_prediction():
    response = client.get("/invoice/2500001")

    assert response.status_code == 200
    assert "predicted_days_to_pay" in response.json()


def test_customer_risk():
    response = client.get("/customers/risk?skip=0&limit=10")

    assert response.status_code == 200
    assert len(response.json()) == 10


def test_cashflow():
    response = client.get("/cashflow")

    assert response.status_code == 200


def test_invoice_explanation():
    response = client.get("/explain/2500001")

    assert response.status_code == 200
    assert "explanation" in response.json()
    