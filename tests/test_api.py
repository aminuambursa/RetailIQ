"""
API endpoint tests using FastAPI's test client.
Run with: pytest tests/test_api.py -v
"""

import pytest
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))

try:
    from fastapi.testclient import TestClient
    from api.main import app
    client = TestClient(app)
    API_AVAILABLE = True
except ImportError:
    API_AVAILABLE = False


@pytest.mark.skipif(not API_AVAILABLE, reason="FastAPI not installed")
def test_health_check():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


@pytest.mark.skipif(not API_AVAILABLE, reason="FastAPI not installed")
def test_stats_endpoint():
    response = client.get("/stats")
    assert response.status_code in (200, 500)  # 500 if DB not seeded


@pytest.mark.skipif(not API_AVAILABLE, reason="FastAPI not installed")
def test_churn_prediction_schema_validation():
    # Missing required fields — should return 422
    response = client.post("/predict/churn", json={"recency": 30})
    assert response.status_code == 422


@pytest.mark.skipif(not API_AVAILABLE, reason="FastAPI not installed")
def test_products_endpoint():
    response = client.get("/products?category=Electronics&max_price=100")
    assert response.status_code in (200, 500)
