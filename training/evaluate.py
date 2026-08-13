import json
import sys
from pathlib import Path

METRICS_PATH = Path("models/metrics.json")

MIN_ACCURACY = 0.70
MIN_ROC_AUC = 0.75


def evaluate_quality_gate() -> bool:
    if not METRICS_PATH.exists():
        print(f"❌ Error: {METRICS_PATH} no existe. Ejecuta el entrenamiento primero.")
        return False

    metrics = json.loads(METRICS_PATH.read_text())
    print("=== Evaluando Quality Gate del Modelo ===")
    print(f"Accuracy: {metrics['accuracy']:.4f} (Mínimo: {MIN_ACCURACY})")
    print(f"ROC AUC:  {metrics['roc_auc']:.4f} (Mínimo: {MIN_ROC_AUC})")

    failures = []
    if metrics["accuracy"] < MIN_ACCURACY:
        failures.append(f"Accuracy por debajo de {MIN_ACCURACY}")
    if metrics["roc_auc"] < MIN_ROC_AUC:
        failures.append(f"ROC AUC por debajo de {MIN_ROC_AUC}")

    if failures:
        print("❌ Quality Gate FALLIDO:")
        for fail in failures:
            print(f"  - {fail}")
        return False

    print("✅ Quality Gate APROBADO.")
    return True


if __name__ == "__main__":
    passed = evaluate_quality_gate()
    sys.exit(0 if passed else 1)