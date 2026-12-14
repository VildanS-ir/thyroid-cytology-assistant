import json

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

import src.classification.model_loader as loader
from src.common.dataset_versioning import calculate_sha256


@pytest.fixture(autouse=True)
def clear_cache():
    """Очищает кеш до и после каждого теста."""

    loader.load_config.cache_clear()
    loader.load_model.cache_clear()

    yield

    loader.load_config.cache_clear()
    loader.load_model.cache_clear()


@pytest.fixture
def fake_mlflow(monkeypatch, tmp_path):
    """Создаёт искусственное окружение MLflow."""

    monkeypatch.setenv("ARTIFACT_SOURCE", "mlflow")
    monkeypatch.delenv(loader.SUMMARY_RUN_ID_ENV, raising=False)

    # Подготавливаем тестовую конфигурацию
    config = {
        "logreg": {
            "model_name": "Logistic Regression",
            "threshold": 0.73,
            "model_run_id": "test_run_logreg",
            "oof_run_id": "test_oof_logreg",
        },
        "calibrated_svm": {
            "model_name": "Calibrated Linear SVM",
            "threshold": 0.81,
            "model_run_id": "test_run_svm",
            "oof_run_id": "test_oof_svm",
        },
    }

    # Создаём временный JSON-файл
    config_path = tmp_path / "confidence_thresholds.json"

    config_path.write_text(
        json.dumps(config),
        encoding="utf-8",
    )

    # Создаём искусственные эксперименты
    summary_run = SimpleNamespace(
        info=SimpleNamespace(
            status="FINISHED",
            experiment_id="1",
        )
    )

    model_run = SimpleNamespace(
        info=SimpleNamespace(
            status="FINISHED",
            experiment_id="1",
        )
    )

    def get_run(run_id):

        if run_id == loader.SUMMARY_RUN_ID:
            return summary_run

        return model_run

    # Создаём информацию о сохранённой модели
    logged_model = SimpleNamespace(
        name="model",
        model_id="test_model_id",
    )

    # Создаём искусственную обученную модель
    model = SimpleNamespace(
        classes_=["I", "II", "III", "IV", "V", "VI"],
        predict_proba=Mock(),
    )

    # Подготавливаем подмены методов MLflow
    configure_mock = Mock()
    get_run_mock = Mock(side_effect=get_run)

    download_mock = Mock(
        return_value=str(config_path)
    )

    search_mock = Mock(
        return_value=[logged_model]
    )

    load_mock = Mock(return_value=model)

    # Исключаем обращения к настоящему серверу
    monkeypatch.setattr(
        loader,
        "configure_mlflow",
        configure_mock,
    )

    monkeypatch.setattr(
        loader.mlflow,
        "get_run",
        get_run_mock,
    )

    monkeypatch.setattr(
        loader.mlflow.artifacts,
        "download_artifacts",
        download_mock,
    )

    monkeypatch.setattr(
        loader.mlflow,
        "search_logged_models",
        search_mock,
    )

    monkeypatch.setattr(
        loader.mlflow.sklearn,
        "load_model",
        load_mock,
    )

    return SimpleNamespace(
        config=config,
        config_path=config_path,
        summary_run=summary_run,
        model_run=model_run,
        logged_model=logged_model,
        model=model,
        get_run=get_run_mock,
        download=download_mock,
        search=search_mock,
        load=load_mock,
    )


@pytest.fixture
def local_bundle(fake_mlflow, monkeypatch, tmp_path):
    monkeypatch.setenv("ARTIFACT_SOURCE", "folder")
    monkeypatch.setenv("ARTIFACT_ROOT", str(tmp_path))
    root = tmp_path / "classification"
    model_dir = root / "logreg"
    model_dir.mkdir(parents=True)
    config_path = root / "confidence_thresholds.json"
    config_path.write_text(json.dumps(fake_mlflow.config), encoding="utf-8")
    (model_dir / "MLmodel").write_text("model metadata", encoding="utf-8")
    (model_dir / "model.skops").write_bytes(b"model contents")
    checksums = {
        path.relative_to(root).as_posix(): calculate_sha256(path)
        for path in (config_path, model_dir / "MLmodel", model_dir / "model.skops")
    }
    (root / "export_manifest.json").write_text(
        json.dumps({"sha256": checksums}), encoding="utf-8"
    )
    return model_dir


def test_load_local_model(fake_mlflow, local_bundle):
    model, threshold = loader.load_model("logreg")

    assert model is fake_mlflow.model
    assert threshold == fake_mlflow.config["logreg"]["threshold"]
    fake_mlflow.load.assert_called_once_with(local_bundle.as_uri())
    fake_mlflow.get_run.assert_not_called()
    fake_mlflow.download.assert_not_called()
    fake_mlflow.search.assert_not_called()


def test_reject_local_model_with_mismatched_checksum(fake_mlflow, local_bundle):
    (local_bundle / "model.skops").write_bytes(b"different model contents")

    with pytest.raises(loader.ClassificationLoadError, match="SHA-256.*model.skops"):
        loader.load_model("logreg")

    fake_mlflow.load.assert_not_called()


def test_load_config(fake_mlflow):
    """Проверяет загрузку конфигурации."""

    config = loader.load_config()

    assert config == fake_mlflow.config

    fake_mlflow.download.assert_called_once_with(
        artifact_uri=(
            f"runs:/{loader.SUMMARY_RUN_ID}/"
            "confidence_thresholds.json"
        )
    )


def test_config_cache(fake_mlflow):
    """Проверяет кеширование конфигурации."""

    first = loader.load_config()
    second = loader.load_config()

    assert first is second
    assert fake_mlflow.download.call_count == 1


def test_unfinished_summary_run(fake_mlflow):
    """Проверяет статус итогового эксперимента."""

    fake_mlflow.summary_run.info.status = "RUNNING"

    with pytest.raises(RuntimeError):
        loader.load_config()

    fake_mlflow.download.assert_not_called()


@pytest.mark.parametrize("config", [{}, [], None])
def test_invalid_config(fake_mlflow, config):
    """Проверяет некорректную конфигурацию."""

    fake_mlflow.config_path.write_text(
        json.dumps(config),
        encoding="utf-8",
    )

    with pytest.raises(RuntimeError):
        loader.load_config()


@pytest.mark.parametrize(
    "model_key",
    ["logreg", "calibrated_svm"],
)
def test_load_model(fake_mlflow, model_key):
    """Проверяет загрузку модели и её порога."""

    model, threshold = loader.load_model(model_key)

    expected_config = fake_mlflow.config[model_key]

    assert model is fake_mlflow.model

    assert threshold == pytest.approx(
        expected_config["threshold"]
    )

    run_id = expected_config["model_run_id"]

    fake_mlflow.search.assert_called_once_with(
        experiment_ids=["1"],
        filter_string=f"source_run_id = '{run_id}'",
        output_format="list",
    )

    fake_mlflow.load.assert_called_once_with(
        "models:/test_model_id"
    )


def test_model_cache(fake_mlflow):
    """Проверяет кеширование обученной модели."""

    first_model, first_threshold = loader.load_model(
        "logreg"
    )

    second_model, second_threshold = loader.load_model(
        "logreg"
    )

    assert first_model is second_model
    assert first_threshold == second_threshold

    assert fake_mlflow.load.call_count == 1


@pytest.mark.parametrize(
    "model_key",
    ["unknown", "", "svm"],
)
def test_unknown_model(fake_mlflow, model_key):
    """Проверяет неизвестные идентификаторы моделей."""

    with pytest.raises(ValueError):
        loader.load_model(model_key)

    fake_mlflow.load.assert_not_called()


@pytest.mark.parametrize(
    "threshold",
    [-0.1, 1.1, "nan", "invalid"],
)
def test_invalid_threshold(fake_mlflow, threshold):
    """Проверяет некорректные пороги уверенности."""

    fake_mlflow.config["logreg"]["threshold"] = threshold

    fake_mlflow.config_path.write_text(
        json.dumps(fake_mlflow.config),
        encoding="utf-8",
    )

    with pytest.raises(ValueError):
        loader.load_model("logreg")

    fake_mlflow.load.assert_not_called()


def test_unfinished_model_run(fake_mlflow):
    """Проверяет статус эксперимента модели."""

    fake_mlflow.model_run.info.status = "FAILED"

    with pytest.raises(RuntimeError):
        loader.load_model("logreg")

    fake_mlflow.load.assert_not_called()


@pytest.mark.parametrize("model_count", [0, 2])
def test_invalid_model_count(fake_mlflow, model_count):
    """Проверяет неоднозначный результат поиска."""

    fake_mlflow.search.return_value = [
        fake_mlflow.logged_model
    ] * model_count

    with pytest.raises(RuntimeError):
        loader.load_model("logreg")

    fake_mlflow.load.assert_not_called()


def test_missing_predict_proba(fake_mlflow):
    """Проверяет наличие метода predict_proba."""

    del fake_mlflow.model.predict_proba

    with pytest.raises(RuntimeError):
        loader.load_model("logreg")


@pytest.mark.parametrize(
    "classes",
    [
        ["I", "II", "III", "IV", "V"],
        ["I", "II", "III", "IV", "V", "VII"],
    ],
)
def test_invalid_classes(fake_mlflow, classes):
    """Проверяет соответствие категорий Bethesda."""

    fake_mlflow.model.classes_ = classes

    with pytest.raises(RuntimeError):
        loader.load_model("logreg")
