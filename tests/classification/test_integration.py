import os

import numpy as np
import pytest

from src.classification.model_loader import (
    load_config,
    load_model,
    BETHESDA_CLASSES,
)

from src.classification.predict import predict_bethesda


# Запускаем интеграционные тесты только по запросу
pytestmark = pytest.mark.skipif(
    os.getenv("RUN_MLFLOW_INTEGRATION") != "1",
    reason="Требуется запущенный локальный MLflow",
)


MODEL_KEYS = (
    "logreg",
    "calibrated_logreg",
    "calibrated_svm",
)


# Искусственное описание с высокой уверенностью
HIGH_CONFIDENCE_TEXT = (
    "В мазках определяются группы клеток "
    "фолликулярного эпителия без признаков атипии, "
    "обильный коллоид."
)


# Посторонний текст с низкой уверенностью
LOW_CONFIDENCE_TEXT = "Привет, как дела?"


@pytest.mark.parametrize("model_key", MODEL_KEYS)
@pytest.mark.parametrize(
    "text, expected_review",
    [
        (HIGH_CONFIDENCE_TEXT, False),
        (LOW_CONFIDENCE_TEXT, True),
    ],
)
def test_real_model_prediction(
    model_key,
    text,
    expected_review,
):
    """Проверяет классификацию на реальных моделях."""

    # Получаем конфигурацию из MLflow
    config = load_config()

    # Выполняем классификацию
    result = predict_bethesda(text, model_key)

    # Проверяем выбранную модель и категорию
    assert result["model"] == model_key
    assert result["category"] in BETHESDA_CLASSES

    # Проверяем соответствие порога конфигурации
    assert result["threshold"] == pytest.approx(
        config[model_key]["threshold"]
    )

    # Проверяем наличие всех категорий
    assert list(result["probabilities"]) == list(
        BETHESDA_CLASSES
    )

    probabilities = np.array(
        list(result["probabilities"].values())
    )

    # Проверяем корректность вероятностей
    assert np.isfinite(probabilities).all()
    assert np.all(probabilities >= 0)
    assert np.all(probabilities <= 1)
    assert probabilities.sum() == pytest.approx(1.0)

    # Проверяем уверенность и категорию
    assert result["confidence"] == pytest.approx(
        probabilities.max()
    )

    assert result["category"] == max(
        result["probabilities"],
        key=result["probabilities"].get,
    )

    # Сравниваем результат с прямым вызовом модели
    model, threshold = load_model(model_key)

    direct_probabilities = model.predict_proba([text])[0]

    for category, probability in zip(
        model.classes_,
        direct_probabilities,
    ):
        assert result["probabilities"][category] == (
            pytest.approx(float(probability))
        )

    # Проверяем механизм отказа
    assert result["needs_review"] == (
        result["confidence"] < threshold
    )

    assert result["needs_review"] is expected_review

    # Проверяем сообщение пользователю
    if expected_review:
        assert result["message"] == (
            "Требуется проверка врача"
        )
    else:
        assert result["message"] == (
            "Предполагаемая категория Bethesda "
            f"{result['category']}"
        )