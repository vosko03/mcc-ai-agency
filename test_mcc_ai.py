import pytest
import json
import os
from mcc_ai_app import validate_ad_copies

# Fixtures inyectadas desde conftest.py (api_client, auth_headers)

def test_validate_ad_copies_rejects_long_title():
    """Verifica que el Auditor de QA detecte títulos que exceden el límite de 30 chars."""
    copies = json.dumps({
        "titles": ["Este título es ridículamente largo para Google Ads"],
        "descriptions": ["OK"]
    })
    # Usamos invoke porque validate_ad_copies es una Tool de LangChain
    result = validate_ad_copies.invoke({"copies_json": copies})
    assert "⚠️ FALLO DE VALIDACIÓN" in result
    assert "TÍTULO > 30" in result

def test_validate_ad_copies_accepts_valid_copy():
    """Verifica que el Auditor de QA acepte copys correctos."""
    copies = json.dumps({
        "titles": ["Título Corto", "Ahorra hoy"],
        "descriptions": ["Descripción que cumple perfectamente los límites de noventa caracteres."]
    })
    result = validate_ad_copies.invoke({"copies_json": copies})
    assert "✅ VERIFICACIÓN EXITOSA" in result

def test_health_endpoint(api_client):
    response = api_client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"

def test_execute_endpoint_requires_admin(api_client):
    """Verifica que un usuario sin token de admin no pueda ejecutar cambios."""
    response = api_client.post("/api/execute/123", json={"log_id": "test"})
    assert response.status_code == 403