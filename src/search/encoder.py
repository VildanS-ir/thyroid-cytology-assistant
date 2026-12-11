"""Подготовка и проверка локального комплекта Sentence Transformers."""

import json
import re
from dataclasses import dataclass
from hashlib import sha1, sha256
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

from src.common.artifact_source import artifact_write_lock, verify_artifact_file
from src.common.dataset_versioning import calculate_sha256

from .model_loader import (
    ENCODER_REVISION,
    SENTENCE_TRANSFORMER_NAME,
    SearchLoadError,
    load_encoder,
    open_local_encoder,
)


HUB_ENDPOINT = "https://huggingface.co"
ENCODER_FILES = (
    "1_Pooling/config.json",
    "config.json",
    "config_sentence_transformers.json",
    "model.safetensors",
    "modules.json",
    "sentence_bert_config.json",
    "sentencepiece.bpe.model",
    "special_tokens_map.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "unigram.json",
)


@dataclass(frozen=True)
class EncoderPackage:
    model_path: Path
    fingerprint: str
    checksums: tuple[tuple[str, str], ...]
    dimension: int
    max_seq_length: int


def read_encoder_package(root: Path) -> EncoderPackage:
    """Проверяет ревизию и содержимое доверенного локального комплекта."""
    package = root / ENCODER_REVISION
    try:
        return _read_package(package)
    except (OSError, ValueError):
        raise SearchLoadError(
            "Локальный комплект энкодера отсутствует или повреждён. "
            "Подключите проверенный комплект или запустите prepare_artifacts --encoder-only --allow-download "
            "с чистым SEARCH_ENCODER_ROOT."
        ) from None


def load_package_encoder(package: EncoderPackage):
    encoder = load_encoder(
        ENCODER_REVISION, encoder_path=package.model_path, encoder_checksums=package.checksums,
    )
    if (
        encoder.get_embedding_dimension() != package.dimension
        or encoder.max_seq_length != package.max_seq_length
    ):
        raise SearchLoadError("Параметры локального энкодера отличаются от манифеста.")
    return encoder


def prepare_encoder(root: Path, *, allow_download: bool = False) -> EncoderPackage:
    """Переиспользует существующий комплект или загружает закреплённый публичный снимок."""
    destination = root / ENCODER_REVISION
    if destination.exists() or destination.is_symlink() or not allow_download:
        return read_encoder_package(root)

    root.mkdir(parents=True, exist_ok=True)
    try:
        with artifact_write_lock(root / ".encoder.lock"):
            if not destination.exists():
                with TemporaryDirectory(prefix=".encoder-", dir=root) as temp_dir:
                    package = Path(temp_dir) / "package"
                    _download_package(package)
                    package.rename(destination)
    except FileExistsError:
        raise SearchLoadError("Подготовка энкодера уже выполняется. Проверьте блокировку.") from None
    return read_encoder_package(root)


def _read_package(package: Path) -> EncoderPackage:
    model_path = package / "model"
    manifest_path = package / "manifest.json"
    for path in (package, model_path, model_path / "1_Pooling", manifest_path):
        if path.is_symlink() or path.is_junction():
            raise ValueError("Перенаправленный путь в комплекте энкодера.")
    payload = manifest_path.read_bytes()
    manifest = json.loads(payload)
    if (
        not isinstance(manifest, dict)
        or manifest.get("schema_version") != 1
        or manifest.get("model_name") != SENTENCE_TRANSFORMER_NAME
        or manifest.get("model_revision") != ENCODER_REVISION
    ):
        raise ValueError("Манифест не соответствует закреплённой ревизии.")
    checksums = manifest.get("sha256")
    if not isinstance(checksums, dict) or set(checksums) != set(ENCODER_FILES):
        raise ValueError("Неполный комплект энкодера.")

    expected_root = (set(ENCODER_FILES) - {"1_Pooling/config.json"}) | {"1_Pooling"}
    if {path.name for path in model_path.iterdir()} != expected_root:
        raise ValueError("Содержимое каталога модели отличается от манифеста.")
    if {path.name for path in (model_path / "1_Pooling").iterdir()} != {"config.json"}:
        raise ValueError("Содержимое каталога pooling отличается от манифеста.")
    for name in ENCODER_FILES:
        if (model_path / name).is_symlink() or (model_path / name).is_junction():
            raise ValueError("Перенаправленный файл модели.")
        verify_artifact_file(model_path, name, checksums)

    dimension = manifest.get("embedding_dimension")
    max_seq_length = manifest.get("max_seq_length")
    if any(type(value) is not int or value < 1 for value in (dimension, max_seq_length)):
        raise ValueError("Некорректные размеры энкодера в манифесте.")

    return EncoderPackage(
        model_path=model_path,
        fingerprint=sha256(payload).hexdigest(),
        checksums=tuple((f"model/{name}", checksums[name]) for name in ENCODER_FILES),
        dimension=dimension,
        max_seq_length=max_seq_length,
    )


def _download_package(package: Path) -> None:
    from huggingface_hub import get_hf_file_metadata, hf_hub_download, hf_hub_url

    hub = dict(repo_id=SENTENCE_TRANSFORMER_NAME, revision=ENCODER_REVISION, endpoint=HUB_ENDPOINT)
    checksums = {}
    model_path = package / "model"
    try:
        for name in ENCODER_FILES:
            metadata = get_hf_file_metadata(
                hf_hub_url(filename=name, **hub), token=False, endpoint=HUB_ENDPOINT,
            )
            if metadata.commit_hash != ENCODER_REVISION:
                raise ValueError("Hub вернул другую ревизию модели.")
            cached = Path(hf_hub_download(filename=name, token=False, **hub))
            path = model_path / name
            path.parent.mkdir(parents=True, exist_ok=True)
            copyfile(cached, path)
            checksums[name] = _verify_download(path, metadata.etag, metadata.size)
    except Exception:
        raise SearchLoadError("Не удалось получить и проверить закреплённый снимок Hugging Face.") from None

    encoder = open_local_encoder(ENCODER_REVISION, encoder_path=model_path)
    manifest = {
        "schema_version": 1,
        "model_name": SENTENCE_TRANSFORMER_NAME,
        "model_revision": ENCODER_REVISION,
        "embedding_dimension": encoder.get_embedding_dimension(),
        "max_seq_length": encoder.max_seq_length,
        "sha256": checksums,
    }
    (package / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    _read_package(package)


def _verify_download(path: Path, etag: str | None, size: int | None) -> str:
    """Сверяет ETag закреплённого файла и возвращает SHA-256 для работы офлайн."""
    if path.stat().st_size != size or not isinstance(etag, str):
        raise ValueError("Размер или ETag файла отличается от ожидаемого.")
    digest = calculate_sha256(path)
    if re.fullmatch(r"[a-f0-9]{40}", etag):
        git_blob = f"blob {size}\0".encode("ascii") + path.read_bytes()
        actual_etag = sha1(git_blob, usedforsecurity=False).hexdigest()
    else:
        actual_etag = digest
    if actual_etag != etag:
        raise ValueError("Файл модели отличается от версии на Hugging Face.")
    return digest
