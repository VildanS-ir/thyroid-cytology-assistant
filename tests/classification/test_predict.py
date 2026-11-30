import numpy as np
import pytest

import src.classification.predict as predict_module

from src.classification.predict import predict_bethesda


class MockModel:
    """Искусственная модель для проверки логики предсказания."""

    def __init__(self, probabilities, classes=None):

        self.probabilities = np.array(probabilities)

        if classes is None:
            classes = ["I", "II", "III", "IV", "V", "VI"]

        self.classes_ = np.array(classes)

        self.received_text = None

    def predict_proba(self, texts):

        self.received_text = texts

        return np.array([self.probabilities])


@pytest.fixture(autouse=True)
def disable_mlflow(monkeypatch):
    """Исключает обращение к реальному MLflow в unit-тестах."""

    def unexpected_load(model_key):
        pytest.fail("Неожиданное обращение к загрузчику моделей.")

    monkeypatch.setattr(
        predict_module,
        "load_model",
        unexpected_load,
    )


def mock_model(monkeypatch, probabilities, threshold, classes=None):
    """Подменяет загрузчик модели искусственной моделью."""

    model = MockModel(probabilities, classes)

    monkeypatch.setattr(
        predict_module,
        "load_model",
        lambda model_key: (model, threshold),
    )

    return model


def test_successful_prediction(monkeypatch):
    """Проверяет корректность результата классификации."""

    mock_model(
        monkeypatch,
        [0.02, 0.90, 0.03, 0.02, 0.02, 0.01],
        0.79,
    )

    result = predict_bethesda(
        "Цитологическое описание",
        "calibrated_svm",
    )

    assert result["model"] == "calibrated_svm"
    assert result["category"] == "II"
    assert result["confidence"] == pytest.approx(0.90)
    assert result["threshold"] == pytest.approx(0.79)

    assert result["needs_review"] is False

    assert result["message"] == (
        "Предполагаемая категория Bethesda II"
    )

    assert len(result["probabilities"]) == 6

    assert list(result["probabilities"]) == [
        "I", "II", "III", "IV", "V", "VI"
    ]

    assert sum(
        result["probabilities"].values()
    ) == pytest.approx(1.0)


@pytest.mark.parametrize(
    "confidence, threshold, expected_review",
    [
        (0.90, 0.79, False),
        (0.60, 0.79, True),
        (0.79, 0.79, False),
        (0.789999, 0.79, True),
    ],
)
def test_confidence_threshold(
    monkeypatch,
    confidence,
    threshold,
    expected_review,
):
    """Проверяет механизм отказа по порогу уверенности."""

    mock_model(
        monkeypatch,
        [0, confidence, 1 - confidence, 0, 0, 0],
        threshold,
    )

    result = predict_bethesda("Описание")

    assert result["category"] == "II"
    assert result["needs_review"] is expected_review

    if expected_review:
        assert result["message"] == (
            "Требуется проверка врача"
        )


@pytest.mark.parametrize(
    "invalid_text",
    [None, 123, [], {}, True],
)
def test_invalid_text_type(invalid_text):
    """Проверяет обработку некорректных типов данных."""

    with pytest.raises(TypeError):
        predict_bethesda(invalid_text)


@pytest.mark.parametrize(
    "empty_text",
    ["", "   ", "\n\t"],
)
def test_empty_text(empty_text):
    """Проверяет обработку пустых строк."""

    with pytest.raises(ValueError):
        predict_bethesda(empty_text)


@pytest.mark.parametrize(
    "model_key",
    [None, 123, [], {}],
)
def test_invalid_model_type(model_key):
    """Проверяет тип идентификатора модели."""

    with pytest.raises(TypeError):
        predict_bethesda("Описание", model_key)


@pytest.mark.parametrize(
    "model_key",
    ["logreg", "calibrated_logreg", "calibrated_svm"],
)
def test_model_selection(monkeypatch, model_key):
    """Проверяет передачу выбранной модели в загрузчик."""

    received_keys = []

    def fake_load_model(key):

        received_keys.append(key)

        model = MockModel(
            [0.02, 0.90, 0.03, 0.02, 0.02, 0.01]
        )

        return model, 0.80

    monkeypatch.setattr(
        predict_module,
        "load_model",
        fake_load_model,
    )

    result = predict_bethesda("Описание", model_key)

    assert received_keys == [model_key]
    assert result["model"] == model_key


def test_class_order(monkeypatch):
    """Проверяет соответствие вероятностей категориям."""

    mock_model(
        monkeypatch,
        [0.90, 0.02, 0.02, 0.02, 0.02, 0.02],
        0.79,
        classes=["VI", "V", "IV", "III", "II", "I"],
    )

    result = predict_bethesda("Описание")

    assert result["category"] == "VI"
    assert result["probabilities"]["VI"] == pytest.approx(0.90)

    assert list(result["probabilities"]) == [
        "I", "II", "III", "IV", "V", "VI"
    ]


@pytest.mark.parametrize(
    "probabilities",
    [
        [0.5, 0.5],
        [0.1, 0.1, 0.1, 0.1, 0.1, 0.1],
        [-0.1, 0.3, 0.2, 0.2, 0.2, 0.2],
        [1.2, 0, 0, 0, 0, 0],
        [np.nan, 0, 0, 0, 0, 0],
        [np.inf, 0, 0, 0, 0, 0],
    ],
)
def test_invalid_probabilities(monkeypatch, probabilities):
    """Проверяет обработку некорректных вероятностей."""

    mock_model(monkeypatch, probabilities, 0.79)

    with pytest.raises(RuntimeError):
        predict_bethesda("Описание")


def test_text_stripping(monkeypatch):
    """Проверяет удаление лишних пробелов."""

    model = mock_model(
        monkeypatch,
        [0.02, 0.90, 0.03, 0.02, 0.02, 0.01],
        0.79,
    )

    predict_bethesda("  Цитологическое описание \n")

    assert model.received_text == [
        "Цитологическое описание"
    ]