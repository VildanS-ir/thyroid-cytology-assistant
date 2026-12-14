"""Экспорт моделей Bethesda из MLflow в локальные комплекты Demo и Medical."""

import argparse
import fcntl
import json
import os
import shutil
import signal
import sys
from contextlib import ExitStack, contextmanager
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
PENDING = ".classification-update"


def _read_config(path: Path) -> dict:
    config = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(config, dict) or set(config) != set(MODELS):
        raise ValueError(f"В {CONFIG_FILENAME} ожидаются модели {', '.join(MODELS)}.")
    for key, entry in config.items():
        try:
            name = entry["model_name"]
            model_run_id = entry["model_run_id"]
            threshold = float(entry["threshold"])
        except (KeyError, TypeError, ValueError, OverflowError) as error:
            raise ValueError(f"Некорректная конфигурация модели {key}.") from error
        if (
            not isinstance(name, str) or not name.strip()
            or not isinstance(model_run_id, str) or not model_run_id.strip()
            or not 0 <= threshold <= 1
        ):
            raise ValueError(f"Некорректная конфигурация модели {key}.")
    return config


def _raise_walk_error(error: OSError) -> None:
    raise error


def _checksums(root: Path) -> dict[str, str]:
    if root.is_symlink() or not root.is_dir():
        raise ValueError(f"Ожидается обычный каталог: {root}")
    result = {}
    for folder, directories, filenames in root.walk(on_error=_raise_walk_error):
        for name in directories:
            if (folder / name).is_symlink():
                raise ValueError(f"Символическая ссылка в комплекте: {folder / name}")
        for name in filenames:
            path = folder / name
            if path.is_symlink() or not path.is_file():
                raise ValueError(f"В комплекте ожидается обычный файл: {path}")
            relative = path.relative_to(root).as_posix()
            if relative != MANIFEST:
                result[relative] = calculate_sha256(path)
    return result


def _validate_model(path: Path) -> None:
    try:
        flavor = Model.load(str(path / "MLmodel")).flavors.get("sklearn", {})
        if flavor.get("serialization_format") != "skops" or flavor.get("pickled_model") != "model.skops":
            raise ValueError("ожидается формат sklearn/skops и файл model.skops")
        code = flavor.get("code")
        if code:
            code_path = (path / code).resolve()
            if Path(code).is_absolute() or not code_path.is_relative_to(path.resolve()) or not code_path.is_dir():
                raise ValueError("каталог кода из MLmodel должен находиться внутри модели")
        model = mlflow.sklearn.load_model(path.as_uri())
        if not callable(getattr(model, "predict_proba", None)):
            raise ValueError("отсутствует predict_proba")
        if tuple(getattr(model, "classes_", ())) != BETHESDA_CLASSES:
            raise ValueError("порядок классов должен быть Bethesda I–VI")
    except Exception as error:
        raise ValueError(f"Не удалось проверить модель {path.name}: {error}") from error


def _validate_bundle(root: Path, *, load_models: bool = True) -> dict:
    checksums = _checksums(root)
    manifest = json.loads((root / MANIFEST).read_text(encoding="utf-8"))
    if not isinstance(manifest, dict) or manifest.get("sha256") != checksums:
        raise ValueError("Список файлов или SHA-256 не совпадает с манифестом.")
    required = {CONFIG_FILENAME} | {f"{key}/{name}" for key in MODELS for name in ("MLmodel", "model.skops")}
    if not required <= checksums.keys():
        raise ValueError("В комплекте отсутствует конфигурация или файлы моделей.")
    config = _read_config(root / CONFIG_FILENAME)
    models = manifest.get("models")
    if not manifest.get("summary_run_id") or not isinstance(models, dict) or set(models) != set(MODELS):
        raise ValueError("В манифесте отсутствуют идентификатор итогового запуска или модели.")
    for key, entry in config.items():
        info = models[key]
        if (
            not isinstance(info, dict) or not info.get("model_id") or info.get("path") != key
            or info.get("model_name") != entry["model_name"]
            or info.get("model_run_id") != entry["model_run_id"]
            or info.get("threshold") != float(entry["threshold"])
            or info.get("oof_run_id") != entry.get("oof_run_id")
        ):
            raise ValueError(f"Метаданные модели {key} расходятся с {CONFIG_FILENAME}.")
        if load_models:
            _validate_model(root / key)
    return manifest


def _download_bundle(root: Path, work: Path, run_id: str, tracking_uri: str) -> dict:
    client = MlflowClient(tracking_uri=tracking_uri)
    if client.get_run(run_id).info.status != "FINISHED":
        raise ValueError(f"Итоговый запуск {run_id} не завершён.")
    config_path = Path(client.download_artifacts(run_id, CONFIG_FILENAME, str(work)))
    config = _read_config(config_path)
    root.mkdir()
    shutil.copy2(config_path, root / CONFIG_FILENAME)

    models = {}
    for key in MODELS:
        entry = config[key]
        model_run_id = entry["model_run_id"]
        run = client.get_run(model_run_id)
        if run.info.status != "FINISHED":
            raise ValueError(f"Запуск модели {key} ({model_run_id}) не завершён.")
        logged_models = client.search_logged_models(
            experiment_ids=[run.info.experiment_id],
            filter_string=f"source_run_id = '{run.info.run_id}' AND name = 'model'",
            max_results=2,
        )
        if len(logged_models) != 1 or logged_models[0].status.name != "READY":
            raise ValueError(f"Для {key} ожидается одна готовая модель с именем model.")
        logged = logged_models[0]
        download_dir = work / f"download-{key}"
        download_dir.mkdir()
        downloaded = Path(mlflow.artifacts.download_artifacts(
            artifact_uri=logged.artifact_location, dst_path=str(download_dir), tracking_uri=tracking_uri,
        ))
        # Сохраняем весь каталог модели, включая файлы окружения и метаданные.
        _checksums(downloaded)
        shutil.copytree(downloaded, root / key)
        models[key] = {
            "model_name": entry["model_name"],
            "model_run_id": model_run_id,
            "model_id": logged.model_id,
            "oof_run_id": entry.get("oof_run_id"),
            "threshold": float(entry["threshold"]),
            "path": key,
        }

    manifest = {
        "exported_at_utc": datetime.now(timezone.utc).isoformat(),
        "summary_run_id": run_id,
        "mlflow_version": mlflow.__version__,
        "models": models,
        "sha256": _checksums(root),
    }
    (root / MANIFEST).write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return _validate_bundle(root)


@contextmanager
def _lock(parent: Path):
    if parent.resolve() != parent:
        raise ValueError(f"Ожидается каталог без перенаправлений: {parent}")
    parent.mkdir(parents=True, exist_ok=True)
    # Файл блокировки остаётся на месте, чтобы все процессы блокировали один inode.
    with (parent / ".classification-export.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(f"Уже выполняется экспорт в {parent}.") from error
        yield


def _work_dir(target: Path) -> Path:
    return target.parent / PENDING


def _recovery(target: Path) -> str:
    work = _work_dir(target)
    if (work / "published").is_file():
        return (
            f"Уборка после установки не завершена в {work}. Проверьте рабочий комплект {target}, "
            "затем переместите служебный каталог в резервное место. Старую копию могли удалить частично."
        )
    return (
        f"Незавершённое обновление в {work}. Остановите экспорт и приложение. "
        f"Если есть previous, отложите текущий {target}, если он существует, и восстановите "
        f"{work / 'previous'} под именем {target}. Если есть только new, рабочая папка ещё не заменялась. "
        "Если обе папки отсутствуют, проверьте текущий комплект: это может быть прерванная подготовка, "
        "первая установка или уборка после успешного обновления. "
        "После проверки всех затронутых режимов переместите служебный каталог в резервное место."
    )


def _existing(target: Path, run_id: str) -> tuple[dict | None, bool]:
    if target.is_symlink() or (target.exists() and not target.is_dir()):
        raise ValueError(f"Ожидается обычный каталог: {target}")
    if not target.exists() or not any(target.iterdir()):
        print(f"{target}: комплект отсутствует или пуст.")
        return None, False
    try:
        manifest = _validate_bundle(target)
    except (OSError, ValueError) as error:
        print(f"{target}: комплект повреждён или несовместим. {error}")
        return None, True
    if manifest["summary_run_id"] != run_id:
        print(f"{target}: комплект относится к запуску {manifest['summary_run_id']}.")
        return None, True
    print(f"{target}: проверен для запуска {run_id}.")
    return manifest, True


def _install(source: Path, manifest: dict, targets: list[Path]) -> None:
    manifest_hash = calculate_sha256(source / MANIFEST)
    prepared = []
    attempted = []
    try:
        for target in targets:
            work = _work_dir(target)
            work.mkdir()
            prepared.append(target)
            staging = work / "new"
            shutil.copytree(source, staging, symlinks=True)
            if (
                _validate_bundle(staging, load_models=False) != manifest
                or calculate_sha256(staging / MANIFEST) != manifest_hash
            ):
                raise ValueError(f"Временная копия {target} отличается от источника.")

        for target in targets:
            attempted.append(target)
            work = _work_dir(target)
            if target.exists():
                target.rename(work / "previous")
            (work / "new").rename(target)
    except BaseException:
        errors = []
        for target in reversed(attempted):
            work = _work_dir(target)
            try:
                # Отсутствие new означает, что оно уже опубликовано по пути target.
                if not (work / "new").exists():
                    target.rename(work / "new")
                if (work / "previous").exists():
                    (work / "previous").rename(target)
            except OSError as error:
                errors.append(f"{error}\n{_recovery(target)}")
        if errors:
            raise RuntimeError("Откат не завершён:\n" + "\n".join(errors))
        for target in prepared:
            if _work_dir(target).is_dir():
                shutil.rmtree(_work_dir(target))
        raise

    # После публикации отмечаем все копии до начала удаления старых файлов.
    for target in targets:
        (_work_dir(target) / "published").touch()
    for target in targets:
        try:
            work = _work_dir(target)
            previous = work / "previous"
            if previous.exists():
                shutil.rmtree(previous)
            shutil.rmtree(work)
        except OSError as error:
            print(f"Комплект установлен. Не удалось убрать резервные файлы в {_work_dir(target)}: {error}", file=sys.stderr)
        print(f"{target}: комплект установлен.")


def export_artifacts(run_id: str, tracking_uri: str, mode: str, *, force: bool) -> None:
    paths = {name: PROJECT_ROOT / "artifacts" / name / "v1" / "classification" for name in MODES}
    selected = [paths[name] for name in MODES if mode in ("both", name)]
    print(f"Итоговый Run ID: {run_id}\nРежим: {mode}")
    with ExitStack() as stack:
        for target in selected:
            stack.enter_context(_lock(target.parent))
        for target in selected:
            work = _work_dir(target)
            if work.exists() or work.is_symlink():
                raise RuntimeError(_recovery(target))

        states = {target: _existing(target, run_id) for target in selected}
        local_source = next((target for target, (manifest, _) in states.items() if manifest is not None), None)
        source_manifest = states[local_source][0] if local_source is not None else None
        if source_manifest is None and len(selected) == 1:
            peer = next(path for path in paths.values() if path not in states)
            if not _work_dir(peer).exists() and peer.is_dir() and not peer.is_symlink():
                source_manifest, _ = _existing(peer, run_id)
                if source_manifest is not None:
                    local_source = peer

        manifest_hash = calculate_sha256(local_source / MANIFEST) if local_source is not None else None
        targets = []
        for target, (current, occupied) in states.items():
            if (
                current is not None and current == source_manifest
                and calculate_sha256(target / MANIFEST) == manifest_hash
            ):
                print(f"{target}: оставлен текущий комплект.")
                continue
            if current is not None:
                print(f"{target}: отличается от проверенного комплекта {local_source}.")
            if occupied and not force:
                raise ValueError(f"Для замены {target} требуется --force. Рабочие комплекты не изменены.")
            targets.append(target)
        if not targets:
            return

        if local_source is not None and source_manifest is not None:
            print(f"Повторно использую проверенный комплект {local_source}.")
            _install(local_source, source_manifest, targets)
        else:
            with TemporaryDirectory(prefix="bethesda-export-") as temporary:
                work = Path(temporary)
                source = work / "classification"
                manifest = _download_bundle(source, work, run_id, tracking_uri)
                _install(source, manifest, targets)


def _interrupted(_signal, _frame):
    raise KeyboardInterrupt


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("both", *MODES), default="both")
    parser.add_argument("--run-id", help="ID итогового запуска калибровки")
    parser.add_argument("--tracking-uri", help="Адрес сервера MLflow")
    parser.add_argument("--force", action="store_true", help="разрешить замену существующего отличающегося комплекта")
    args = parser.parse_args()
    run_id = args.run_id or os.environ.get("CLASSIFICATION_SUMMARY_RUN_ID", "").strip() or SUMMARY_RUN_ID
    tracking_uri = args.tracking_uri or os.environ.get("MLFLOW_TRACKING_URI", "").strip() or MLFLOW_TRACKING_URI
    signal.signal(signal.SIGTERM, _interrupted)
    try:
        export_artifacts(run_id, tracking_uri, args.mode, force=args.force)
    except KeyboardInterrupt:
        print("Экспорт прерван. При необходимости проверьте сообщения о восстановлении.", file=sys.stderr)
        return 130
    except (MlflowException, OSError, RuntimeError, ValueError) as error:
        print(f"Ошибка экспорта: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
