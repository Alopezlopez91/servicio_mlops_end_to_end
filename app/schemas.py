from pydantic import BaseModel, Field


class PatientFeatures(BaseModel):
    age: float = Field(..., ge=0, le=120, description="Edad del paciente", json_schema_extra={"example": 60.0})
    anaemia: int = Field(..., ge=0, le=1, description="Reducción de glóbulos rojos (0: No, 1: Sí)", json_schema_extra={"example": 0})
    creatinine_phosphokinase: float = Field(..., ge=0, description="Nivel de enzima CPK (mcg/L)", json_schema_extra={"example": 582.0})
    diabetes: int = Field(..., ge=0, le=1, description="Si el paciente tiene diabetes (0: No, 1: Sí)", json_schema_extra={"example": 0})
    ejection_fraction: float = Field(..., ge=0, le=100, description="Porcentaje de sangre expulsada", json_schema_extra={"example": 38.0})
    high_blood_pressure: int = Field(..., ge=0, le=1, description="Si tiene hipertensión (0: No, 1: Sí)", json_schema_extra={"example": 0})
    platelets: float = Field(..., ge=0, description="Plaquetas en sangre (kiloplatelets/mL)", json_schema_extra={"example": 265000.0})
    serum_creatinine: float = Field(..., ge=0, description="Nivel de creatinina en suero (mg/dL)", json_schema_extra={"example": 1.1})
    serum_sodium: float = Field(..., ge=0, description="Nivel de sodio en suero (mEq/L)", json_schema_extra={"example": 136.0})
    sex: int = Field(..., ge=0, le=1, description="Mujer (0) u Hombre (1)", json_schema_extra={"example": 1})
    smoking: int = Field(..., ge=0, le=1, description="Fuma (0: No, 1: Sí)", json_schema_extra={"example": 0})
    time: float = Field(..., ge=0, description="Días del período de seguimiento", json_schema_extra={"example": 130.0})


class PredictionOutput(BaseModel):
    death_event: int = Field(..., description="Predicción de mortalidad (0: Sobrevive, 1: Fallece)")
    probability: float = Field(..., description="Probabilidad asociada a la clase positiva (fallecimiento)")


class BatchPredictionInput(BaseModel):
    patients: list[PatientFeatures]


class BatchPredictionOutput(BaseModel):
    predictions: list[PredictionOutput]