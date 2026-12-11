"""Загрузка локальных поисковых индексов и соответствующего корпуса."""

import json
import os
import re
from dataclasses import dataclass, field
from functools import lru_cache
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from typing import BinaryIO

from src.common.artifact_source import DEMO_ARTIFACT_ROOT, PROJECT_ROOT, verify_artifact_file


CORPUS_PATH = PROJECT_ROOT / "data" / "processed" / "prepared_dataset.csv"
DEMO_SEARCH_ROOT = DEMO_ARTIFACT_ROOT / "search"
MEDICAL_ARTIFACT_ROOT = PROJECT_ROOT / "artifacts" / "medical" / "v1"
DEFAULT_ENCODER_ROOT = PROJECT_ROOT / "artifacts" / "shared" / "encoder"
DEFAULT_PREPARED_ROOT = PROJECT_ROOT / "data" / "processed" / "search_corpora"
SENTENCE_TRANSFORMER_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
ENCODER_REVISION = "e8f8c211226b894fcb81acc59f3b34ba3efd5f42"
MEDICAL_TEXT_PROCESSING = {
    "field": "description",
    "strip_whitespace": False,
    "exclude_blank_descriptions": True,
}
RESULT_FIELDS = ["description", "bethesda", "conclusion"]
FOLDER_CORPUS = "corpus.csv"
FOLDER_TFIDF = "tfidf_index.joblib"
FOLDER_FAISS = "sentence_transformers.faiss"
FOLDER_FAISS_METADATA = "sentence_transformers.json"


class SearchLoadError(RuntimeError):
    """Поисковый индекс или корпус не удалось подготовить к запросу."""


def get_search_source() -> str:
    """Возвращает настройку поиска для текущего запуска Streamlit."""
    source = os.environ.get("SEARCH_SOURCE", "demo").strip().lower()
    if source not in {"demo", "medical"}:
        raise SearchLoadError("Укажите SEARCH_SOURCE=demo или SEARCH_SOURCE=medical.")
    return source


def search_path_setting(name: str, default: Path | None = None) -> Path | None:
    value = os.environ.get(name, "").strip()
    return Path(value).expanduser() if value else default


def get_search_bundle_root(mode: str) -> Path:
    default = DEMO_SEARCH_ROOT if mode == "demo" else MEDICAL_ARTIFACT_ROOT / "search"
    return search_path_setting("SEARCH_ARTIFACT_ROOT", default)


def read_search_corpus(path: Path):
    """Читает описание без изменения текста и вычисляет SHA-256 тех же байтов."""
    try:
        payload = path.read_bytes()
    except OSError as error:
        raise SearchLoadError(f"Не удалось прочитать поисковый корпус {path.name}.") from error
    return parse_search_corpus(payload, filename=path.name)


def parse_search_corpus(payload: bytes, *, filename: str):
    """Проверяет корпус и возвращает строки в порядке индекса."""
    import pandas as pd

    try:
        cases = pd.read_csv(
            BytesIO(payload), sep=";", encoding="utf-8-sig",
            usecols=["case_id", *RESULT_FIELDS], dtype={"case_id": "string"},
        )
    except (OSError, ValueError) as error:
        raise SearchLoadError(f"Не удалось прочитать поисковый корпус {filename}.") from error

    case_ids = cases["case_id"]
    if case_ids.isna().any() or case_ids.str.strip().eq("").any() or case_ids.duplicated().any():
        raise SearchLoadError("В корпусе есть пустые или повторяющиеся идентификаторы случаев.")
    descriptions = cases["description"].dropna()
    if descriptions.empty:
        raise SearchLoadError("В корпусе нет непустых описаний для поиска.")
    if not pd.api.types.is_string_dtype(descriptions):
        raise SearchLoadError("В поисковом корпусе ожидаются текстовые описания.")
    indexed_rows = descriptions.index[descriptions.str.strip().ne("")]
    cases = cases.loc[indexed_rows].reset_index(drop=True)
    if cases.empty:
        raise SearchLoadError("В корпусе нет непустых описаний для поиска.")
    return cases[RESULT_FIELDS], {
        "dataset_version_sha256": sha256(payload).hexdigest(),
        "case_ids": cases["case_id"].tolist(),
    }


def _check_corpus_metadata(index_metadata, corpus_metadata):
    if index_metadata.get("dataset_version_sha256") != corpus_metadata["dataset_version_sha256"]:
        raise SearchLoadError("SHA-256 корпуса отличается от версии в поисковом индексе.")
    if index_metadata.get("case_ids") != corpus_metadata["case_ids"]:
        raise SearchLoadError("Порядок случаев в корпусе отличается от порядка в поисковом индексе.")


def read_tfidf_artifact(path: Path | BinaryIO) -> dict:
    import joblib
    from sklearn.feature_extraction.text import TfidfVectorizer

    try:
        artifact = joblib.load(path)
    except Exception as error:
        raise SearchLoadError("Не удалось прочитать файл TF-IDF. Проверьте файл и зависимости.") from error
    vectorizer = artifact.get("vectorizer") if isinstance(artifact, dict) else None
    if not isinstance(vectorizer, TfidfVectorizer) or not getattr(vectorizer, "vocabulary_", None):
        raise SearchLoadError("В файле TF-IDF отсутствует обученный векторизатор.")
    return artifact


def check_tfidf_index(artifact, corpus_metadata, *, medical=False):
    from scipy.sparse import issparse

    _check_corpus_metadata(artifact, corpus_metadata)
    if medical and artifact.get("text_processing") != MEDICAL_TEXT_PROCESSING:
        raise SearchLoadError("Настройки обработки корпуса в TF-IDF не соответствуют поиску.")
    vectorizer = artifact["vectorizer"]
    matrix = artifact.get("tfidf_matrix")
    if not issparse(matrix) or matrix.shape != (
        len(corpus_metadata["case_ids"]), len(vectorizer.vocabulary_),
    ):
        raise SearchLoadError("Размер матрицы TF-IDF не совпадает с корпусом или словарём.")
    return vectorizer, matrix


def read_faiss_index(index_path, metadata_path, corpus_metadata, *, checksums=None):
    """Проверяет контрольные суммы, порядок случаев и структуру FAISS."""
    try:
        metadata_bytes = metadata_path.read_bytes()
        index_bytes = index_path.read_bytes()
        metadata = json.loads(metadata_bytes)
    except FileNotFoundError as error:
        name = Path(error.filename).name
        raise SearchLoadError(f"Отсутствует компонент FAISS {name}.") from error
    except (OSError, ValueError) as error:
        raise SearchLoadError("Не удалось прочитать файлы индекса FAISS.") from error

    index_sha256 = sha256(index_bytes).hexdigest()
    if checksums is not None and (
        sha256(metadata_bytes).hexdigest() != checksums.get(FOLDER_FAISS_METADATA)
        or index_sha256 != checksums.get(FOLDER_FAISS)
    ):
        raise SearchLoadError("SHA-256 файлов FAISS отличается от манифеста.")
    if (
        not isinstance(metadata, dict)
        or metadata.get("model_name") != SENTENCE_TRANSFORMER_NAME
        or metadata.get("normalize_embeddings") is not True
        or metadata.get("faiss_index_type") != "IndexFlatIP"
    ):
        raise SearchLoadError("Метаданные индекса FAISS расходятся с настройками поиска.")
    if index_sha256 != metadata.get("index_sha256"):
        raise SearchLoadError("SHA-256 файла FAISS отличается от метаданных.")
    revision = metadata.get("model_revision")
    if not isinstance(revision, str) or not re.fullmatch(r"[0-9a-fA-F]{40}", revision):
        raise SearchLoadError("В метаданных FAISS отсутствует полная ревизия энкодера.")
    _check_corpus_metadata(metadata, corpus_metadata)

    try:
        import faiss
        import numpy as np

        index = faiss.deserialize_index(np.frombuffer(index_bytes, dtype=np.uint8))
    except Exception as error:
        raise SearchLoadError("Не удалось загрузить индекс FAISS.") from error
    if (
        not isinstance(index, faiss.IndexFlatIP)
        or index.metric_type != faiss.METRIC_INNER_PRODUCT
        or index.ntotal != len(corpus_metadata["case_ids"])
        or index.ntotal != metadata.get("index_size_cases")
        or index.d != metadata.get("embedding_dimension")
    ):
        raise SearchLoadError("Тип или размеры индекса FAISS расходятся с корпусом или метаданными.")
    return index, metadata


@lru_cache(maxsize=2)
def load_encoder(revision: str, *, encoder_path: Path | None = None, encoder_checksums=()):
    """Загружает локальный энкодер. Хеши файлов различают версии демокомплекта в кеше."""
    if encoder_path is not None:
        checksums = dict(encoder_checksums)
        for name in checksums:
            verify_artifact_file(encoder_path.parent, name, checksums)
    return open_local_encoder(revision, encoder_path=encoder_path)


def open_local_encoder(revision: str, *, encoder_path: Path | None = None):
    """Открывает локальные файлы энкодера без записи модели в кеш приложения."""
    try:
        from sentence_transformers import SentenceTransformer

        return SentenceTransformer(
            str(encoder_path) if encoder_path is not None else SENTENCE_TRANSFORMER_NAME,
            revision=revision if encoder_path is None else None,
            device="cpu",
            local_files_only=True,
            trust_remote_code=False,
            token=False,
        )
    except Exception as error:
        location = "локального комплекта" if encoder_path is not None else "локального кеша"
        raise SearchLoadError(
            f"Не удалось загрузить энкодер ревизии {revision} из {location}. "
            "Проверьте наличие файлов энкодера и версии зависимостей."
        ) from error


@dataclass(frozen=True)
class SearchBundle:
    source: str
    path: Path
    manifest_revision: tuple[int, ...]
    corpus_path: Path
    corpus_revision: tuple[int, ...]
    manifest: dict = field(compare=False, hash=False)


def _file_revision(path: Path) -> tuple[int, ...]:
    stat = path.stat()
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


def _preparation_hint(source: str, method: str | None = None) -> str:
    command = f"python -m src.search.prepare_artifacts --mode {source}"
    if method:
        command += f" --method {method}"
    if source == "medical":
        command += " --medical-corpus PATH"
    return f"Подготовьте комплект командой: {command}"


def get_runtime_bundle(
    source: str | None = None, *, prepared_csv: Path | None = None,
) -> SearchBundle:
    """Выбирает опубликованную версию и фиксирует путь к её корпусу."""
    from .artifact_bundle import MANIFEST_FILE, read_current_bundle

    source = get_search_source() if source is None else source
    if source not in {"demo", "medical"}:
        raise SearchLoadError("Укажите SEARCH_SOURCE=demo или SEARCH_SOURCE=medical.")
    try:
        path, manifest = read_current_bundle(get_search_bundle_root(source), source)
        corpus_path = _published_corpus_path(source, path, manifest, prepared_csv)
        return SearchBundle(
            source, path, _file_revision(path / MANIFEST_FILE),
            corpus_path, _file_revision(corpus_path), manifest,
        )
    except SearchLoadError as error:
        raise SearchLoadError(f"{error} {_preparation_hint(source)}") from None
    except (OSError, ValueError, RuntimeError) as error:
        raise SearchLoadError(
            f"Рабочий комплект поиска или его корпус отсутствует либо повреждён. {_preparation_hint(source)}"
        ) from error


def _published_corpus_path(
    source: str, bundle_path: Path, manifest: dict, prepared_csv: Path | None,
) -> Path:
    if source == "demo":
        root = bundle_path
        name = FOLDER_CORPUS
    else:
        external = prepared_csv or search_path_setting("SEARCH_CORPUS_PATH")
        if external is not None:
            path = external.resolve(strict=True)
            if not path.is_file():
                raise SearchLoadError("Указанный медицинский корпус должен быть CSV-файлом.")
            return path
        root = search_path_setting("SEARCH_PREPARED_ROOT", DEFAULT_PREPARED_ROOT)
        name = manifest["corpus"].get("filename")
        if not isinstance(name, str) or not re.fullmatch(r"prepared_[a-f0-9]{64}\.csv", name):
            raise SearchLoadError("Укажите путь к готовому медицинскому CSV в SEARCH_CORPUS_PATH.")
    path = (root / name).resolve(strict=True)
    if not path.is_relative_to(root.resolve()) or not path.is_file():
        raise SearchLoadError("Путь к корпусу в опубликованном комплекте некорректен.")
    return path


def require_search_corpus(source: str | None = None) -> Path:
    return get_runtime_bundle(source).corpus_path


def get_search_bundle_version(source: str | None = None) -> tuple:
    """Возвращает идентификатор данных для инвалидации выдачи в сессии."""
    from .artifact_bundle import METHOD_FILES

    bundle = get_runtime_bundle(source)
    index_revisions = []
    for method, filenames in METHOD_FILES.items():
        if method not in bundle.manifest["methods"]:
            continue
        for filename in filenames:
            path = bundle.path / filename
            try:
                revision = _file_revision(path)
            except OSError:
                revision = None
            index_revisions.append((filename, revision))
    return (
        bundle.source, bundle.path, bundle.manifest_revision,
        bundle.corpus_path, bundle.corpus_revision, tuple(index_revisions),
    )


@lru_cache(maxsize=4)
def _load_published_corpus(source: str, path: Path, revision: tuple[int, ...]):
    from .corpus import read_published_corpus

    return read_published_corpus(path, source)


@lru_cache(maxsize=2)
def _load_published_encoder(root: Path, revision: tuple):
    from .encoder import read_encoder_package

    return read_encoder_package(root)


def _get_published_encoder():
    from .encoder import ENCODER_FILES

    root = search_path_setting("SEARCH_ENCODER_ROOT", DEFAULT_ENCODER_ROOT).resolve()
    package = root / ENCODER_REVISION
    model = package / "model"
    paths = (package, package / "manifest.json", model, model / "1_Pooling")
    paths += tuple(model / name for name in ENCODER_FILES)
    try:
        revision = tuple(_file_revision(path) for path in paths)
    except OSError:
        raise SearchLoadError(
            "Локальный энкодер неполон. Подключите проверенный комплект или запустите "
            "python -m src.search.prepare_artifacts --encoder-only --allow-download."
        ) from None
    return _load_published_encoder(root, revision)


@lru_cache(maxsize=4)
def _load_published_index(bundle: SearchBundle, method: str, files_revision: tuple, encoder_package):
    from .artifact_bundle import validate_bundle_method, verify_bundle_corpus

    cases, corpus = _load_published_corpus(bundle.source, bundle.corpus_path, bundle.corpus_revision)
    verify_bundle_corpus(corpus, bundle.manifest["corpus"])
    if bundle.source == "demo" and bundle.manifest["sha256"].get(FOLDER_CORPUS) != corpus.dataset_version_sha256:
        raise SearchLoadError("SHA-256 синтетического корпуса отличается от манифеста.")

    resource = validate_bundle_method(
        bundle.path, bundle.manifest, method, corpus, encoder_package=encoder_package,
    )
    if method == "tfidf":
        vectorizer, matrix = resource
        return vectorizer, matrix, cases

    from .encoder import load_package_encoder

    return load_package_encoder(encoder_package), resource, cases


def load_search_bundle_method(bundle: SearchBundle, method: str):
    """Проверяет и загружает выбранный индекс без построения или сетевых запросов."""
    from .artifact_bundle import METHOD_FILES

    try:
        if method not in METHOD_FILES or method not in bundle.manifest["methods"]:
            raise SearchLoadError(f"В текущем комплекте отсутствует индекс {method}.")
        revisions = tuple(_file_revision(bundle.path / name) for name in METHOD_FILES[method])
        encoder_package = _get_published_encoder() if method == "sentence_transformers" else None
        return _load_published_index(bundle, method, revisions, encoder_package)
    except SearchLoadError as error:
        raise SearchLoadError(f"{error} {_preparation_hint(bundle.source, method)}") from None
    except (OSError, ValueError, RuntimeError, ImportError) as error:
        raise SearchLoadError(
            f"Не удалось загрузить компоненты поиска. {_preparation_hint(bundle.source, method)}"
        ) from error


def load_tfidf_index(source: str | None = None):
    """Возвращает векторизатор, матрицу и случаи в порядке строк индекса."""
    return load_search_bundle_method(get_runtime_bundle(source), "tfidf")


def load_sentence_transformers_index(source: str | None = None):
    """Возвращает энкодер, индекс FAISS и случаи в порядке строк индекса."""
    return load_search_bundle_method(get_runtime_bundle(source), "sentence_transformers")
