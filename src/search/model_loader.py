"""Загрузка локальных поисковых индексов и соответствующего корпуса."""

import json
import os
import re
from functools import lru_cache
from hashlib import sha256
from io import BytesIO
from pathlib import Path

from src.common.artifact_source import DEMO_ARTIFACT_ROOT, PROJECT_ROOT, verify_artifact_file
from src.common.dataset_versioning import calculate_sha256


CORPUS_PATH = PROJECT_ROOT / "data" / "processed" / "prepared_dataset.csv"
MEDICAL_SEARCH_ROOT = PROJECT_ROOT / "artifacts" / "medical" / "v1" / "search"
ENCODER_PATH = PROJECT_ROOT / "artifacts" / "shared" / "encoder"
DEMO_SEARCH_ROOT = DEMO_ARTIFACT_ROOT / "search"
SENTENCE_TRANSFORMER_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
ENCODER_REVISION = "e8f8c211226b894fcb81acc59f3b34ba3efd5f42"
TEXT_PROCESSING = {
    "demo": {"field": "description", "strip_whitespace": True, "exclude_blank_descriptions": True},
    "medical": {"field": "description", "strip_whitespace": False, "exclude_blank_descriptions": True},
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


def local_path(path: Path) -> Path:
    """Проверяет, что рабочий путь находится в проекте и не перенаправлен."""
    try:
        if path.resolve() == path:
            return path
    except (OSError, RuntimeError) as error:
        raise SearchLoadError("Не удалось проверить локальный путь поиска.") from error
    raise SearchLoadError("Поисковые файлы должны находиться в локальном каталоге проекта.")


def search_root(source: str) -> Path:
    if source == "demo":
        return local_path(DEMO_SEARCH_ROOT)
    if source == "medical":
        return local_path(MEDICAL_SEARCH_ROOT)
    raise SearchLoadError("Укажите режим demo или medical.")


def require_search_corpus(source: str | None = None) -> Path:
    source = get_search_source() if source is None else source
    if source == "demo":
        path = local_path(DEMO_SEARCH_ROOT / FOLDER_CORPUS)
        hint = "Подготовьте комплект командой python -m src.search.prepare_artifacts --mode demo."
    elif source == "medical":
        path = local_path(CORPUS_PATH)
        hint = "Подготовьте корпус командой python -m src.common.prepare_data."
    else:
        raise SearchLoadError("Укажите SEARCH_SOURCE=demo или SEARCH_SOURCE=medical.")
    location = path.relative_to(PROJECT_ROOT).as_posix()
    try:
        exists = path.is_file()
    except OSError as error:
        raise SearchLoadError(f"Нет доступа к поисковому корпусу {location}.") from error
    if not exists:
        raise SearchLoadError(f"Отсутствует поисковый корпус {location}. {hint}")
    return path


def search_checksums(root: Path, source: str) -> dict:
    try:
        manifest = json.loads(local_path(root / "manifest.json").read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise SearchLoadError("В рабочем комплекте поиска отсутствует или повреждён manifest.json.") from error
    if (
        not isinstance(manifest, dict)
        or manifest.get("schema_version") != 2
        or manifest.get("mode") != source
        or not isinstance(manifest.get("sha256"), dict)
    ):
        raise SearchLoadError("Манифест не соответствует формату комплекта или режиму поиска.")
    checksums = manifest["sha256"]
    if any(
        not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value)
        for value in checksums.values()
    ):
        raise SearchLoadError("Некорректные контрольные суммы в манифесте поиска.")
    return checksums


def read_search_corpus(path: Path):
    """Читает описание без изменения текста и вычисляет SHA-256 тех же байтов."""
    import pandas as pd

    try:
        payload = path.read_bytes()
        cases = pd.read_csv(
            BytesIO(payload), sep=";", encoding="utf-8-sig",
            usecols=["case_id", *RESULT_FIELDS], dtype={"case_id": "string"},
        )
    except (OSError, ValueError) as error:
        raise SearchLoadError(f"Не удалось прочитать поисковый корпус {path.name}.") from error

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


def read_tfidf_artifact(path: Path) -> dict:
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


def check_tfidf_index(artifact, corpus_metadata, source):
    from scipy.sparse import issparse

    _check_corpus_metadata(artifact, corpus_metadata)
    if artifact.get("fit_corpus_sha256") != corpus_metadata["dataset_version_sha256"]:
        raise SearchLoadError("TF-IDF должен быть обучен на корпусе выбранного режима.")
    if artifact.get("text_processing") != TEXT_PROCESSING[source]:
        raise SearchLoadError("Настройки обработки корпуса в TF-IDF не соответствуют поиску.")
    vectorizer = artifact["vectorizer"]
    matrix = artifact.get("tfidf_matrix")
    if not issparse(matrix) or matrix.shape != (
        len(corpus_metadata["case_ids"]), len(vectorizer.vocabulary_),
    ):
        raise SearchLoadError("Размер матрицы TF-IDF не совпадает с корпусом или словарём.")
    return vectorizer, matrix


def load_tfidf_index(source: str | None = None):
    """Возвращает векторизатор, матрицу и случаи в порядке строк индекса."""
    source = get_search_source() if source is None else source
    try:
        cases, corpus_metadata = read_search_corpus(require_search_corpus(source))
        root = search_root(source)
        checksums = _corpus_checksums(root, source, corpus_metadata)
        path = verify_artifact_file(root, FOLDER_TFIDF, checksums)
        vectorizer, matrix = check_tfidf_index(read_tfidf_artifact(path), corpus_metadata, source)
    except (OSError, ValueError, SearchLoadError) as error:
        raise _index_load_error("TF-IDF", source, error) from error
    return vectorizer, matrix, cases


def _corpus_checksums(root, source, corpus_metadata):
    checksums = search_checksums(root, source)
    if source == "demo" and checksums.get(FOLDER_CORPUS) != corpus_metadata["dataset_version_sha256"]:
        raise SearchLoadError("SHA-256 демонстрационного корпуса отличается от манифеста.")
    return checksums


def _index_load_error(method, source, error):
    return SearchLoadError(
        f"Поиск {method} недоступен. {error} "
        f"Проверьте комплект или используйте python -m src.search.prepare_artifacts --mode {source}."
    )


def read_faiss_index(index_path, metadata_path, corpus_metadata, source, checksums):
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
    if (
        sha256(metadata_bytes).hexdigest() != checksums.get(FOLDER_FAISS_METADATA)
        or index_sha256 != checksums.get(FOLDER_FAISS)
    ):
        raise SearchLoadError("SHA-256 файлов FAISS отличается от манифеста.")
    if (
        not isinstance(metadata, dict)
        or metadata.get("model_name") != SENTENCE_TRANSFORMER_NAME
        or metadata.get("model_revision") != ENCODER_REVISION
        or metadata.get("text_processing") != TEXT_PROCESSING[source]
        or metadata.get("normalize_embeddings") is not True
        or metadata.get("faiss_index_type") != "IndexFlatIP"
    ):
        raise SearchLoadError("Метаданные индекса FAISS расходятся с настройками поиска.")
    if index_sha256 != metadata.get("index_sha256"):
        raise SearchLoadError("SHA-256 файла FAISS отличается от метаданных.")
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


@lru_cache(maxsize=1)
def load_encoder():
    """Загружает общий локальный энкодер и вычисляет SHA-256 его файлов."""
    try:
        if not (ENCODER_PATH / "modules.json").is_file():
            raise FileNotFoundError(ENCODER_PATH / "modules.json")

        files = {
            path.relative_to(ENCODER_PATH).as_posix(): calculate_sha256(path)
            for path in sorted(ENCODER_PATH.rglob("*")) if path.is_file()
        }
        fingerprint = sha256(json.dumps(files, sort_keys=True).encode("utf-8")).hexdigest()

        from sentence_transformers import SentenceTransformer

        encoder = SentenceTransformer(
            str(ENCODER_PATH), device="cpu", local_files_only=True, trust_remote_code=False,
        )
    except Exception as error:
        raise SearchLoadError(
            f"Не удалось загрузить локальный энкодер ревизии {ENCODER_REVISION}. "
            "Проверьте artifacts/shared/encoder и инструкцию в README."
        ) from error
    return encoder, fingerprint


def load_sentence_transformers_index(source: str | None = None):
    """Возвращает энкодер, индекс FAISS и случаи в порядке строк индекса."""
    source = get_search_source() if source is None else source
    try:
        cases, corpus_metadata = read_search_corpus(require_search_corpus(source))
        root = search_root(source)
        checksums = _corpus_checksums(root, source, corpus_metadata)
        index, metadata = read_faiss_index(
            local_path(root / FOLDER_FAISS), local_path(root / FOLDER_FAISS_METADATA),
            corpus_metadata, source, checksums,
        )
        encoder, fingerprint = load_encoder()
        if (
            fingerprint != metadata.get("encoder_sha256")
            or encoder.get_embedding_dimension() != index.d
            or encoder.max_seq_length != metadata.get("max_seq_length")
        ):
            raise SearchLoadError("Локальный энкодер расходится с метаданными FAISS.")
    except (OSError, ValueError, SearchLoadError) as error:
        raise _index_load_error("FAISS", source, error) from error
    return encoder, index, cases
