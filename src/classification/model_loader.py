import os
import json
from functools import lru_cache
from pathlib import Path

import mlflow
import mlflow.sklearn

from src.common.artifact_source import get_artifact_root, get_artifact_source, verify_artifact_file


MLFLOW_TRACKING_URI = "http://127.0.0.1:5000"

SUMMARY_RUN_ID = "ac3d9c0b9ddf4fd384ae9acfeeca5ea5"
SUMMARY_RUN_ID_ENV = "CLASSIFICATION_SUMMARY_RUN_ID"

BETHESDA_CLASSES = ("I", "II", "III", "IV", "V", "VI")
CONFIG_FILENAME = "confidence_thresholds.json"


class ClassificationLoadError(RuntimeError):
    """Локальный комплект классификации отсутствует или повреждён."""


def _classification_file(relative_path: str) -> Path:
    root = get_artifact_root() / "classification"
    try:
        manifest = json.loads((root / "export_manifest.json").read_text(encoding="utf-8"))
        checksums = manifest.get("sha256") if isinstance(manifest, dict) else None
        if not isinstance(checksums, dict):
            raise ValueError("В export_manifest.json отсутствуют контрольные суммы.")
        return verify_artifact_file(root, relative_path, checksums)
    except FileNotFoundError as error:
        missing_file = error.filename or str(error)
        raise ClassificationLoadError(f"Комплект классификации неполон: {missing_file}") from error
    except (OSError, ValueError) as error:
        raise ClassificationLoadError(f"Не удалось проверить комплект классификации: {error}") from error


def configure_mlflow():
    """Настраивает подключение к локальному MLflow."""

    # Исключаем локальные адреса из прокси
    os.environ["NO_PROXY"] = "localhost,127.0.0.1"
    os.environ["no_proxy"] = "localhost,127.0.0.1"

    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)


@lru_cache(maxsize=1)
def load_config():
    """Загружает конфигурацию моделей и порогов уверенности."""

    if get_artifact_source() == "folder":
        config_path = _classification_file(CONFIG_FILENAME)
    else:
        configure_mlflow()
        summary_run_id = os.environ.get(SUMMARY_RUN_ID_ENV, "").strip() or SUMMARY_RUN_ID

        summary_run = mlflow.get_run(summary_run_id)
        if summary_run.info.status != "FINISHED":
            raise RuntimeError("Итоговый эксперимент калибровки не завершён.")

        config_path = mlflow.artifacts.download_artifacts(
            artifact_uri=f"runs:/{summary_run_id}/{CONFIG_FILENAME}"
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

    threshold = float(model_config["threshold"])

    # Проверяем корректность порога
    if not 0 <= threshold <= 1:
        raise ValueError("Некорректный порог уверенности.")

    if get_artifact_source() == "folder":
        model_config_path = _classification_file(f"{model_key}/MLmodel")
        _classification_file(f"{model_key}/model.skops")
        model_uri = model_config_path.parent.as_uri()
    else:
        model_uri = _logged_model_uri(model_config["model_run_id"])
    model = mlflow.sklearn.load_model(model_uri)

    if not callable(getattr(model, "predict_proba", None)):
        raise RuntimeError("Модель не поддерживает predict_proba().")

    if tuple(getattr(model, "classes_", ())) != BETHESDA_CLASSES:
        raise RuntimeError("Порядок категорий модели должен быть Bethesda I–VI.")

    return model, threshold


def _logged_model_uri(run_id):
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

    return f"models:/{models[0].model_id}"
