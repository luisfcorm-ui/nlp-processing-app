def test_health_endpoints_report_process_and_model_state(client):
    assert client.get("/health/live").json() == {
        "status": "ok",
        "version": "2.0.0",
        "model_state": None,
    }
    assert client.get("/health/ready").json()["model_state"] == "warm"


def test_models_endpoint_is_traceable(client):
    response = client.get("/api/v1/models")

    assert response.status_code == 200
    assert response.json()["engine"] == "fake-test-engine"
    assert "classification" in response.json()["loaded"]


def test_analyze_returns_versioned_contract(client):
    response = client.post(
        "/api/v1/analyze",
        json={
            "text": "OpenAI presentó un modelo excelente en México.",
            "labels": ["noticia", "queja"],
            "summary_sentences": 1,
        },
    )

    assert response.status_code == 200
    body = response.json()
    assert body["sentiment"]["label"] == "positivo"
    assert body["classification"]["label"] == "noticia"
    assert body["entities"][0]["text"] == "OpenAI"
    assert body["metadata"]["language"] == "es"


def test_compatibility_endpoint_uses_new_contract(client):
    response = client.post(
        "/api/analyze",
        json={"text": "Texto válido para probar.", "labels": ["uno", "dos"]},
    )

    assert response.status_code == 200
    assert "analysis_id" in response.json()


def test_validation_rejects_blank_text_and_duplicate_labels(client):
    response = client.post(
        "/api/v1/analyze",
        json={"text": "   ", "labels": ["queja", "Queja"]},
    )

    assert response.status_code == 422


def test_batch_limit_is_enforced(client):
    item = {"text": "Texto válido para lote.", "labels": ["uno", "dos"]}
    response = client.post("/api/v1/analyze/batch", json={"items": [item, item, item]})

    assert response.status_code == 422
    assert "límite de 2" in response.json()["detail"]


def test_runtime_text_limit_is_enforced(client):
    response = client.post(
        "/api/v1/analyze",
        json={"text": "x" * 1_001, "labels": ["uno", "dos"]},
    )

    assert response.status_code == 422
    assert "límite de 1000" in response.json()["detail"]


def test_unknown_fields_are_rejected(client):
    response = client.post(
        "/api/v1/analyze",
        json={"text": "Texto válido.", "labels": ["uno", "dos"], "admin": True},
    )

    assert response.status_code == 422
