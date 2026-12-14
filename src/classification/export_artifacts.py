"""Экспорт моделей Bethesda из MLflow в комплекты Demo и Medical."""

import argparse
import json
import os
import shutil
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

import mlflow
import mlflow.sklearn
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException
from mlflow.models import Model

from src.common.artifact_source import PROJECT_ROOT
from src.common.dataset_versioning import calculate_sha256

from .model_loader import BETHESDA_CLASSES, CONFIG_FILENAME, MLFLOW_TRACKING_URI, SUMMARY_RUN_ID


MODELS = ("logreg", "calibrated_logreg", "calibrated_svm")
MODES = ("demo", "medical")
MANIFEST = "export_manifest.json"


def _read_config(path: Path) -> dict:
    """Проверяет названия моделей, их запуски и пороги уверенности."""
    config = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(config, dict) or set(config) != set(MODELS):
        raise ValueError(f"В {CONFIG_FILENAME} ожидаются модели: {', '.join(MODELS)}.")

    for model_key, entry in config.items():
        try:
            name, run_id, threshold = entry["model_name"], entry["model_run_id"], float(entry["threshold"])
        except (KeyError, TypeError, ValueError, OverflowError) as error:
            raise ValueError(f"Некорректная конфигурация модели {model_key}.") from error
        if (
            not isinstance(name, str) or not name.strip()
            or not isinstance(run_id, str) or not run_id.strip()
            or not 0 <= threshold <= 1
        ):
            raise ValueError(f"Некорректная конфигурация модели {model_key}.")
    return config


def _file_hashes(root: Path) -> dict[str, str]:
    """Считает SHA-256 файлов комплекта, кроме самого манифеста."""
    if root.is_symlink() or not root.is_dir():
        raise ValueError(f"Ожидается каталог артефактов: {root}")

    hashes = {}
    def raise_walk_error(error: OSError) -> None:
        raise error

    for current, directories, filenames in os.walk(root, followlinks=False, onerror=raise_walk_error):
        folder = Path(current)
        if any((folder / name).is_symlink() for name in directories):
            raise ValueError(f"Символическая ссылка в комплекте: {folder}")
        for name in filenames:
            path = folder / name
            if path.is_symlink() or not path.is_file():
                raise ValueError(f"Ожидается обычный файл: {path}")
            relative = path.relative_to(root).as_posix()
            if relative != MANIFEST:
                hashes[relative] = calculate_sha256(path)
    return hashes


def _validate_model(path: Path) -> None:
    """Проверяет сериализацию модели и классы Bethesda I–VI."""
    try:
        flavor = Model.load(str(path / "MLmodel")).flavors.get("sklearn", {})
        if flavor.get("serialization_format") != "skops" or flavor.get("pickled_model") != "model.skops":
            raise ValueError("ожидается формат sklearn/skops и файл model.skops")

        code = flavor.get("code")
        code_path = (path / code).resolve() if code else None
        if code and (Path(code).is_absolute() or not code_path.is_relative_to(path.resolve()) or not code_path.is_dir()):
            raise ValueError("каталог кода из MLmodel должен быть внутри модели")
        model = mlflow.sklearn.load_model(path.as_uri())
        if not callable(getattr(model, "predict_proba", None)):
            raise ValueError("модель не поддерживает predict_proba")
        if tuple(getattr(model, "classes_", ())) != BETHESDA_CLASSES:
            raise ValueError("порядок классов должен быть Bethesda I–VI")
    except Exception as error:
        raise ValueError(f"Не удалось проверить модель {path.name}: {error}") from error


def _validate_bundle(root: Path) -> dict:
    """Проверяет структуру комплекта, конфигурацию и контрольные суммы."""
    hashes = _file_hashes(root)
    manifest = json.loads((root / MANIFEST).read_text(encoding="utf-8"))
    if not isinstance(manifest, dict) or manifest.get("sha256") != hashes:
        raise ValueError("Файлы комплекта не совпадают с SHA-256 в манифесте.")

    required = {CONFIG_FILENAME, *(f"{key}/{name}" for key in MODELS for name in ("MLmodel", "model.skops"))}
    if not required <= hashes.keys():
        raise ValueError("В комплекте отсутствует конфигурация или файл модели.")

    config = _read_config(root / CONFIG_FILENAME)
    model_info = manifest.get("models")
    if not manifest.get("summary_run_id") or not isinstance(model_info, dict) or set(model_info) != set(MODELS):
        raise ValueError("В манифесте отсутствуют итоговый запуск или модели.")

    for key, entry in config.items():
        info = model_info[key]
        expected = (key, entry["model_name"], entry["model_run_id"], float(entry["threshold"]), entry.get("oof_run_id"))
        fields = ("path", "model_name", "model_run_id", "threshold", "oof_run_id")
        actual = tuple(info.get(field) for field in fields) if isinstance(info, dict) else None
        if actual != expected or not info.get("model_id"):
            raise ValueError(f"Метаданные модели {key} расходятся с {CONFIG_FILENAME}.")
    return manifest


def download_config(client: MlflowClient, run_id: str, work_dir: Path) -> tuple[Path, dict]:
    """Скачивает конфигурацию из завершённого итогового запуска MLflow."""
    if client.get_run(run_id).info.status != "FINISHED":
        raise ValueError(f"Итоговый запуск {run_id} не завершён.")
    config_path = Path(client.download_artifacts(run_id, CONFIG_FILENAME, str(work_dir)))
    return config_path, _read_config(config_path)


def download_models(
    client: MlflowClient,
    config: dict,
    root: Path,
    work_dir: Path,
    tracking_uri: str,
) -> dict:
    """Скачивает полные каталоги трёх обученных моделей из MLflow."""
    model_info = {}
    for key in MODELS:
        entry = config[key]
        model_run_id = entry["model_run_id"]
        run = client.get_run(model_run_id)
        if run.info.status != "FINISHED":
            raise ValueError(f"Запуск модели {key} ({model_run_id}) не завершён.")

        logged_models = client.search_logged_models(
            experiment_ids=[run.info.experiment_id],
            filter_string=f"source_run_id = '{run.info.run_id}' AND name = 'model'", max_results=2,
        )
        if len(logged_models) != 1 or logged_models[0].status.name != "READY":
            raise ValueError(f"Для {key} ожидалась одна готовая модель с именем model.")

        logged = logged_models[0]
        download_dir = work_dir / f"download-{key}"
        download_dir.mkdir()
        downloaded = Path(mlflow.artifacts.download_artifacts(
            artifact_uri=logged.artifact_location, dst_path=str(download_dir), tracking_uri=tracking_uri,
        ))
        if downloaded.is_symlink() or not downloaded.is_dir():
            raise ValueError(f"MLflow не вернул каталог модели {key}.")
        shutil.copytree(downloaded, root / key, symlinks=True)
        model_info[key] = {
            "model_name": entry["model_name"],
            "model_run_id": model_run_id,
            "model_id": logged.model_id,
            "oof_run_id": entry.get("oof_run_id"),
            "threshold": float(entry["threshold"]),
            "path": key,
        }
    return model_info


def create_manifest(root: Path, run_id: str, model_info: dict) -> dict:
    """Создаёт совместимый с загрузчиком манифест и контрольные суммы."""
    hashes = _file_hashes(root)
    for key in MODELS:
        _validate_model(root / key)
    manifest = {"exported_at_utc": datetime.now(timezone.utc).isoformat(),
                "summary_run_id": run_id, "mlflow_version": mlflow.__version__,
                "models": model_info, "sha256": hashes}
    (root / MANIFEST).write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return manifest


def _download_bundle(run_id: str, tracking_uri: str, root: Path, work_dir: Path) -> dict:
    """Готовит и проверяет полный комплект во временном каталоге."""
    client = MlflowClient(tracking_uri=tracking_uri)
    config_path, config = download_config(client, run_id, work_dir)
    root.mkdir()
    shutil.copy2(config_path, root / CONFIG_FILENAME)
    model_info = download_models(client, config, root, work_dir, tracking_uri)
    return create_manifest(root, run_id, model_info)


def _existing_bundle(target: Path, run_id: str) -> tuple[dict | None, bool]:
    """Возвращает проверенный комплект и отмечает занятый каталог."""
    if target.is_symlink() or (target.exists() and not target.is_dir()):
        raise ValueError(f"Ожидается обычный каталог: {target}")
    if not target.exists() or not any(target.iterdir()):
        return None, False
    try:
        manifest = _validate_bundle(target)
    except (OSError, ValueError, TypeError) as error:
        print(f"{target}: существующий комплект повреждён или несовместим ({error}).")
        return None, True
    if manifest["summary_run_id"] != run_id:
        print(f"{target}: комплект относится к запуску {manifest['summary_run_id']}.")
        return None, True
    print(f"{target}: найден проверенный комплект для запуска {run_id}.")
    return manifest, False


def install_artifacts(source: Path, targets: list[Path], manifest: dict) -> None:
    """Готовит копии рядом с целями и откатывает замену при ошибке."""
    stages: dict[Path, Path] = {}

    try:
        for target in targets:
            target.parent.mkdir(parents=True, exist_ok=True)
            stage = Path(tempfile.mkdtemp(prefix=".classification-stage-", dir=target.parent))
            stages[target] = stage
            staged_bundle = stage / "new"
            shutil.copytree(source, staged_bundle)
            if _validate_bundle(staged_bundle) != manifest:
                raise ValueError(f"Временная копия для {target} отличается от источника.")

        for target in targets:
            stage = stages[target]
            if target.exists():
                target.rename(stage / "previous")
            (stage / "new").rename(target)
    except BaseException:
        rollback_errors = []
        for target, stage in reversed(list(stages.items())):
            try:
                staged_bundle, backup = stage / "new", stage / "previous"
                # Отсутствие new означает, что он уже опубликован по пути target.
                if not staged_bundle.exists() and target.exists():
                    target.rename(staged_bundle)
                if backup.exists():
                    backup.rename(target)
            except OSError as error:
                rollback_errors.append(f"Не удалось восстановить {target}: {error}; резервная копия: {stage}")
        if rollback_errors:
            raise RuntimeError("Откат не завершён; сохранены staging-каталоги: " + "; ".join(rollback_errors))
        for stage in stages.values():
            shutil.rmtree(stage, ignore_errors=True)
        raise

    for target, stage in stages.items():
        try:
            shutil.rmtree(stage)
        except OSError as error:
            print(f"Комплект установлен. Не удалось удалить резервную копию {stage}: {error}", file=sys.stderr)
        print(f"{target}: комплект установлен.")


def export_artifacts(run_id: str, tracking_uri: str, mode: str, *, force: bool) -> None:
    """Экспортирует выбранные комплекты, скачивая MLflow-модели один раз."""
    paths = {
        name: PROJECT_ROOT / "artifacts" / name / "v1" / "classification"
        for name in MODES
    }
    targets = [paths[name] for name in MODES if mode in ("both", name)]
    existing = {target: _existing_bundle(target, run_id) for target in targets}
    targets = [target for target in targets if existing[target][0] is None]
    if not targets:
        print("Все выбранные комплекты уже содержат эту версию моделей.")
        return
    if not force:
        blocked = [target for target in targets if existing[target][1]]
        if blocked:
            raise ValueError(f"Для замены {blocked[0]} требуется --force. Комплекты не изменены.")
    with TemporaryDirectory(prefix="bethesda-export-") as temporary:
        work_dir = Path(temporary)
        bundle = work_dir / "classification"
        manifest = _download_bundle(run_id, tracking_uri, bundle, work_dir)
        install_artifacts(bundle, targets, manifest)


def main() -> int:
    """Обрабатывает параметры командной строки и запускает экспорт."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("both", *MODES), default="both")
    parser.add_argument("--run-id", help="ID итогового запуска калибровки")
    parser.add_argument("--tracking-uri", help="Адрес сервера MLflow")
    parser.add_argument("--force", action="store_true", help="разрешить замену существующих комплектов")
    args = parser.parse_args()
    run_id = args.run_id or os.environ.get("CLASSIFICATION_SUMMARY_RUN_ID", "").strip() or SUMMARY_RUN_ID
    tracking_uri = args.tracking_uri or os.environ.get("MLFLOW_TRACKING_URI", "").strip() or MLFLOW_TRACKING_URI

    try:
        export_artifacts(run_id, tracking_uri, args.mode, force=args.force)
    except (MlflowException, OSError, RuntimeError, ValueError, TypeError) as error:
        print(f"Ошибка экспорта: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
