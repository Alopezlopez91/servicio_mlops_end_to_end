from functools import lru_cache
from pathlib import Path

import joblib
import pandas as pd

from app.config import settings


@lru_cache(maxsize=1)
def load_model():
    model_path = Path(settings.MODEL_PATH)
    if not model_path.exists():
        raise FileNotFoundError(f"No se encontró el artefacto del modelo en {model_path}")
    return joblib.load(model_path)


def predict_single(data_dict: dict) -> dict:
    model = load_model()
    df = pd.DataFrame([data_dict])

    pred = int(model.predict(df)[0])
    prob = float(model.predict_proba(df)[0][1])

    return {"death_event": pred, "probability": prob}