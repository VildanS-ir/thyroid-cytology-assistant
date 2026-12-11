"""Настройки источника артефактов для запуска Streamlit."""

import os
from contextlib import contextmanager
from pathlib import Path

from .dataset_versioning import calculate_sha256


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEMO_ARTIFACT_ROOT = PROJECT_ROOT / "artifacts" / "demo" / "v1"
SYNTHETIC_EXAMPLES_PATH = PROJECT_ROOT / "data" / "synthetic" / "thyroid_bethesda_examples.csv"


@contextmanager
def artifact_write_lock(path: Path):
    """Сериализует публикацию файлов в одном локальном каталоге."""
    lock = path.open("x", encoding="ascii")
    try:
        with lock:
            lock.write(f"{os.getpid()}\n")
        yield
    finally:
        path.unlink()


def get_artifact_source() -> str:
    """Возвращает выбранный при запуске источник артефактов."""
    source = os.environ.get("ARTIFACT_SOURCE", "mlflow").strip().lower()
    if source not in {"folder", "mlflow"}:
        raise ValueError("Укажите ARTIFACT_SOURCE=folder или ARTIFACT_SOURCE=mlflow.")
    return source


def get_artifact_root() -> Path:
    """Возвращает каталог комплекта для режима folder."""
    configured_root = os.environ.get("ARTIFACT_ROOT", "").strip()
    return Path(configured_root).expanduser().resolve() if configured_root else DEMO_ARTIFACT_ROOT


def verify_artifact_file(root: Path, relative_path: str, checksums: dict) -> Path:
    """Проверяет путь и контрольную сумму файла из манифеста."""
    path = (root / relative_path).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError(f"Файл {relative_path} находится вне комплекта артефактов.")
    if not path.is_file():
        raise FileNotFoundError(f"В комплекте артефактов отсутствует {relative_path}.")
    if calculate_sha256(path) != checksums.get(relative_path):
        raise ValueError(f"Не совпадает SHA-256 файла {relative_path}.")
    return path
