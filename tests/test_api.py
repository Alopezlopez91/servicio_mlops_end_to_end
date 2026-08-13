from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)

SAMPLE_PATIENT = {
    "age": 60.0,
    "anaemia": 0,
    "creatinine_phosphokinase": 582.0,
    "diabetes": 0,
    "ejection_fraction": 38.0,
    "high_blood_pressure": 0,
    "platelets": 265000.0,
    "serum_creatinine": 1.1,
    "serum_sodium": 136.0,
    "sex": 1,
    "smoking": 0,
    "time": 130.0
}


def test_health_endpoint():
    """Prueba 3: Contrato de API en /health."""
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"
    assert response.json()["model_loaded"] is True


def test_schema_endpoint():
    """Prueba 4: Endpoint /model/schema entrega la estructura esperada."""
    response = client.get("/model/schema")
    assert response.status_code == 200
    assert "properties" in response.json()


def test_predict_endpoint_valid():
    """Prueba 5: Inferencia individual exitosa (Camino feliz)."""
    response = client.post("/predict", json=SAMPLE_PATIENT)
    assert response.status_code == 200
    data = response.json()
    assert "death_event" in data
    assert "probability" in data
    assert data["death_event"] in [0, 1]
    assert 0.0 <= data["probability"] <= 1.0


def test_predict_endpoint_out_of_range():
    """Prueba 6: Validación de rangos (ejection_fraction > 100). Error 422 previsible."""
    invalid_patient = SAMPLE_PATIENT.copy()
    invalid_patient["ejection_fraction"] = 150.0
    response = client.post("/predict", json=invalid_patient)
    assert response.status_code == 422


def test_predict_endpoint_missing_field():
    """Prueba 7: Validación de campos faltantes. Error 422 previsible."""
    incomplete_patient = SAMPLE_PATIENT.copy()
    del incomplete_patient["age"]
    response = client.post("/predict", json=incomplete_patient)
    assert response.status_code == 422


def test_predict_batch_endpoint_valid():
    """Prueba 8: Inferencia en lote exitosa."""
    payload = {"patients": [SAMPLE_PATIENT, SAMPLE_PATIENT]}
    response = client.post("/predict/batch", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert "predictions" in data
    assert len(data["predictions"]) == 2


def test_predict_batch_empty():
    """Prueba 9: Caso borde con lote vacío."""
    payload = {"patients": []}
    response = client.post("/predict/batch", json=payload)
    assert response.status_code == 200
    assert len(response.json()["predictions"]) == 0


def test_predict_invalid_data_types():
    """Prueba 10: Validación de tipos incorrectos. Error 422."""
    corrupted_patient = SAMPLE_PATIENT.copy()
    corrupted_patient["serum_creatinine"] = "un_texto_cualquiera"
    response = client.post("/predict", json=corrupted_patient)
    assert response.status_code == 422