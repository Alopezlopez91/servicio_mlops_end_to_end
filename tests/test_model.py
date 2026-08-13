from training.evaluate import evaluate_quality_gate
from training.train import METRICS_PATH, MODEL_PATH, train


def test_training_and_artifacts_generation():
    """Prueba 1: Verifica que train() genera el modelo y las métricas."""
    train()
    assert MODEL_PATH.exists()
    assert METRICS_PATH.exists()


def test_quality_gate_passes():
    """Prueba 2: Verifica que el Quality Gate aprueba cuando el modelo es bueno."""
    assert evaluate_quality_gate() is True