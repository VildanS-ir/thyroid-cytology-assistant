import numpy as np

from .model_loader import (
    load_model,
    BETHESDA_CLASSES,
)


def predict_bethesda(
    text: str,
    model_key: str = "logreg",
) -> dict:
    """Определяет предполагаемую категорию Bethesda."""

    # Проверяем тип входных данных
    if not isinstance(text, str):
        raise TypeError("Входные данные должны быть строкой.")

    # Удаляем пробелы в начале и конце текста
    text = text.strip()

    # Проверяем наличие текста
    if not text:
        raise ValueError("Цитологическое описание пустое.")

    # Проверяем идентификатор модели
    if not isinstance(model_key, str):
        raise TypeError("Идентификатор модели должен быть строкой.")

    # Загружаем модель и соответствующий ей порог
    model, threshold = load_model(model_key)

    # Получаем вероятности всех категорий
    probabilities = model.predict_proba([text])[0]

    # Проверяем корректность вероятностей
    if (
        probabilities.shape != (len(BETHESDA_CLASSES),)
        or not np.isfinite(probabilities).all()
        or np.any(probabilities < 0)
        or np.any(probabilities > 1)
        or not np.isclose(probabilities.sum(), 1.0)
    ):
        raise RuntimeError(
            "Модель вернула некорректные вероятности."
        )

    # Сопоставляем вероятности с категориями модели
    probability_map = {
        str(category): float(probability)
        for category, probability in zip(
            model.classes_,
            probabilities,
        )
    }

    # Располагаем категории в порядке Bethesda I-VI
    probability_map = {
        category: probability_map[category]
        for category in BETHESDA_CLASSES
    }

    # Определяем наиболее вероятную категорию
    best_index = int(np.argmax(probabilities))

    category = str(model.classes_[best_index])
    confidence = float(probabilities[best_index])

    # Проверяем достаточность уверенности
    needs_review = confidence < threshold

    if needs_review:
        message = "Требуется проверка врача"
    else:
        message = f"Предполагаемая категория Bethesda {category}"

    # Формируем результат классификации
    return {
        "model": model_key,
        "category": category,
        "confidence": confidence,
        "threshold": threshold,
        "probabilities": probability_map,
        "needs_review": needs_review,
        "message": message,
    }