import pytest
import os

# Forzamos la clave de API para el entorno de pruebas ANTES de importar la app
os.environ["APP_API_KEY"] = "test_token_123"
# Forzamos modo simulación para evitar llamadas accidentales a Google Ads
os.environ["SIMULATION_MODE"] = "True"

from fastapi.testclient import TestClient
from mcc_ai_app import app

@pytest.fixture
def api_client():
    """Fixture que proporciona un cliente de pruebas de FastAPI."""
    return TestClient(app)

@pytest.fixture
def auth_headers():
    """Fixture que proporciona las cabeceras de autorización válidas."""
    return {"Authorization": "Bearer test_token_123"}