import os
import json
from functools import lru_cache

import mlflow
import mlflow.sklearn


MLFLOW_TRACKING_URI = "http://127.0.0.1:5000"

SUMMARY_RUN_ID = "ac3d9c0b9ddf4fd384ae9acfeeca5ea5"

BETHESDA_CLASSES = ("I", "II", "III", "IV", "V", "VI")


def configure_mlflow():
    """Настраивает подключение к локальному MLflow."""

    # Исключаем локальные адреса из прокси
    os.environ["NO_PROXY"] = "localhost,127.0.0.1"
    os.environ["no_proxy"] = "localhost,127.0.0.1"

    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)


@lru_cache(maxsize=1)
def load_config():
    """Загружает конфигурацию моделей и порогов уверенности."""

    configure_mlflow()

    # Проверяем статус итогового эксперимента
    summary_run = mlflow.get_run(SUMMARY_RUN_ID)

    if summary_run.info.status != "FINISHED":
        raise RuntimeError(
            "Итоговый эксперимент калибровки не завершён."
        )

    # Загружаем JSON-артефакт из MLflow
    config_path = mlflow.artifacts.download_artifacts(
        artifact_uri=(
            f"runs:/{SUMMARY_RUN_ID}/confidence_thresholds.json"
        )
    )

    # Читаем конфигурацию
    with open(config_path, "r", encoding="utf-8") as file:
        config = json.load(file)

    if not isinstance(config, dict) or not config:
        raise RuntimeError("Некорректная конфигурация моделей.")

    return config


@lru_cache(maxsize=3)
def load_model(model_key):
    """Загружает обученную модель и её порог уверенности."""

    config = load_config()

    # Проверяем наличие выбранной модели
    if model_key not in config:
        raise ValueError(f"Неизвестная модель: {model_key}")

    model_config = config[model_key]

    run_id = model_config["model_run_id"]
    threshold = float(model_config["threshold"])

    # Проверяем корректность порога
    if not 0 <= threshold <= 1:
        raise ValueError("Некорректный порог уверенности.")

    configure_mlflow()

    # Получаем информацию об эксперименте модели
    run = mlflow.get_run(run_id)

    if run.info.status != "FINISHED":
        raise RuntimeError("Эксперимент модели не завершён.")

    # Находим сохранённую модель
    models = mlflow.search_logged_models(
        experiment_ids=[run.info.experiment_id],
        filter_string=f"source_run_id = '{run_id}'",
        output_format="list",
    )

    models = [model for model in models if model.name == "model"]

    # Проверяем однозначность найденной модели
    if len(models) != 1:
        raise RuntimeError(
            f"Для run {run_id} найдено моделей: {len(models)}"
        )

    # Загружаем обученную модель
    model_uri = f"models:/{models[0].model_id}"

    model = mlflow.sklearn.load_model(model_uri)

    # Проверяем возможность получения вероятностей
    if not callable(getattr(model, "predict_proba", None)):
        raise RuntimeError(
            "Модель не поддерживает predict_proba()."
        )

    # Проверяем наличие всех категорий Bethesda
    if (
        len(model.classes_) != len(BETHESDA_CLASSES)
        or set(model.classes_) != set(BETHESDA_CLASSES)
    ):
        raise RuntimeError(
            "Модель содержит некорректные категории Bethesda."
        )

    return model, threshold