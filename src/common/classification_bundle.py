"""Локальное копирование готового комплекта Bethesda между режимами."""

import json
from pathlib import Path
from shutil import copytree
from tempfile import TemporaryDirectory
from uuid import uuid4

from .artifact_source import artifact_write_lock
from .dataset_versioning import calculate_sha256


EXPORT_MANIFEST = "export_manifest.json"
CONFIDENCE_CONFIG = "confidence_thresholds.json"


class ClassificationBundleError(RuntimeError):
    """Локальный комплект Bethesda недоступен или неполон."""


def _raise_walk_error(error):
    raise error


def _inventory(root: Path) -> tuple[set[str], dict[str, str]]:
    directories = set()
    files = {}
    if not root.is_dir() or root.is_symlink() or root.is_junction():
        raise ValueError("Ожидается локальный каталог классификации.")
    for folder, subdirs, names in root.walk(on_error=_raise_walk_error):
        for name in subdirs:
            path = folder / name
            if path.is_symlink() or path.is_junction():
                raise ValueError("В комплекте классификации обнаружено перенаправление.")
            directories.add(path.relative_to(root).as_posix())
        for name in names:
            path = folder / name
            if path.is_symlink() or path.is_junction() or not path.is_file():
                raise ValueError("В комплекте классификации ожидаются обычные файлы.")
            files[path.relative_to(root).as_posix()] = calculate_sha256(path)
    return directories, files


def _required_model_files(config: dict) -> set[str]:
    if not isinstance(config, dict) or not config:
        raise ValueError("Некорректная конфигурация классификации.")
    required = {CONFIDENCE_CONFIG}
    for key, model in config.items():
        if (
            not key or key in {".", ".."} or any(char in key for char in "/\\:")
            or not isinstance(model, dict)
            or not isinstance(model.get("model_name"), str)
            or not model["model_name"].strip()
            or not 0 <= float(model["threshold"]) <= 1
        ):
            raise ValueError("Некорректное описание модели классификации.")
        required.update({f"{key}/MLmodel", f"{key}/model.skops"})
    return required


def _validated_inventory(root: Path) -> tuple[set[str], dict[str, str]]:
    directories, files = _inventory(root)
    if EXPORT_MANIFEST not in files or CONFIDENCE_CONFIG not in files:
        raise ValueError("Отсутствует манифест или конфигурация классификации.")
    manifest = json.loads((root / EXPORT_MANIFEST).read_text(encoding="utf-8"))
    checksums = manifest.get("sha256") if isinstance(manifest, dict) else None
    config = json.loads((root / CONFIDENCE_CONFIG).read_text(encoding="utf-8"))
    if not isinstance(checksums, dict) or not _required_model_files(config) <= checksums.keys():
        raise ValueError("В манифесте классификации отсутствуют обязательные файлы.")
    if any(name not in files or files[name] != digest for name, digest in checksums.items()):
        raise ValueError("Контрольные суммы экспорта классификации не совпадают.")
    return directories, files


def install_classification_bundle(
    source: Path, destination: Path, *, sync: bool = False,
) -> str:
    """Копирует готовый экспорт. Для замены существующего комплекта нужен sync."""
    try:
        resolved_source, resolved_destination = source.resolve(), destination.resolve()
        if (
            resolved_source.is_relative_to(resolved_destination)
            or resolved_destination.is_relative_to(resolved_source)
        ):
            raise ClassificationBundleError("Каталоги классификации источника и назначения пересекаются.")
        if not source.exists() and not source.is_symlink():
            return "missing"
        if source.is_dir() and not source.is_symlink() and not source.is_junction() and not any(source.iterdir()):
            return "missing"
        source_inventory = _validated_inventory(source)

        destination.parent.mkdir(parents=True, exist_ok=True)
        with artifact_write_lock(destination.parent / ".classification.lock"):
            return _publish_classification(source, destination, source_inventory, sync)
    except ClassificationBundleError:
        raise
    except (OSError, ValueError, TypeError, KeyError, OverflowError, RuntimeError):
        raise ClassificationBundleError(
            "Не удалось проверить или скопировать локальный комплект Bethesda. "
            "Проверьте экспорт, права доступа и состояние блокировки."
        ) from None


def _publish_classification(source, destination, source_inventory, sync):
    if destination.is_symlink() or destination.is_junction():
        raise ClassificationBundleError("Каталог назначения классификации перенаправлен.")
    previous_exists = destination.exists()
    if previous_exists:
        if not destination.is_dir():
            raise ClassificationBundleError("Для классификации нужен каталог назначения.")
        previous_inventory = _inventory(destination)
        if previous_inventory == source_inventory:
            return "current"
        if any(previous_inventory) and not sync:
            return "needs_sync"

    with TemporaryDirectory(prefix=".classification-", dir=destination.parent) as temp_dir:
        staged = Path(temp_dir) / "classification"
        copytree(source, staged, symlinks=True)
        if _validated_inventory(staged) != source_inventory:
            raise ClassificationBundleError("Скопированный комплект Bethesda отличается от источника.")
        if not previous_exists:
            staged.rename(destination)
            return "installed"

        backups = destination.parent / ".classification-backups"
        if backups.is_symlink() or backups.is_junction():
            raise ClassificationBundleError("Каталог резервных копий классификации перенаправлен.")
        backups.mkdir(exist_ok=True)
        backup = backups / uuid4().hex
        destination.rename(backup)
        try:
            staged.rename(destination)
        except OSError:
            try:
                backup.rename(destination)
            except OSError:
                raise ClassificationBundleError(
                    "Не удалось восстановить комплект автоматически. "
                    "Предыдущая копия доступна в .classification-backups."
                ) from None
            raise
        return "synced"
