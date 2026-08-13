from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, status

from app.config import settings
from app.predictor import load_model, predict_single
from app.schemas import (
    BatchPredictionInput,
    BatchPredictionOutput,
    PatientFeatures,
    PredictionOutput,
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        load_model()
        print("✅ Modelo cargado correctamente al arrancar el servicio.")
    except Exception as e:
        print(f"⚠️ Alerta: No se pudo cargar el modelo al arrancar: {e}")
    yield


app = FastAPI(
    title=settings.APP_NAME,
    version="1.0.0",
    lifespan=lifespan
)


@app.get("/health", status_code=status.HTTP_200_OK)
def health_check():
    try:
        load_model()
        return {"status": "ok", "model_loaded": True}
    except Exception:
        return {"status": "degraded", "model_loaded": False}


@app.get("/model/schema")
def get_model_schema():
    return PatientFeatures.model_json_schema()


@app.post("/predict", response_model=PredictionOutput, status_code=status.HTTP_200_OK)
def predict(payload: PatientFeatures):
    try:
        result = predict_single(payload.model_dump())
        return result
    except Exception as exc:
        raise HTTPException(
            status_code=500, detail=f"Error durante la inferencia: {str(exc)}"
        ) from exc


@app.post("/predict/batch", response_model=BatchPredictionOutput, status_code=status.HTTP_200_OK)
def predict_batch(payload: BatchPredictionInput):
    try:
        results = [predict_single(patient.model_dump()) for patient in payload.patients]
        return {"predictions": results}
    except Exception as exc:
        raise HTTPException(
            status_code=500, detail=f"Error durante la inferencia en lote: {str(exc)}"
        ) from exc