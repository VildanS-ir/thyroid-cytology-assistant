"""Загрузка локальных поисковых индексов и соответствующего корпуса."""

import json
import os
import re
from functools import lru_cache
from hashlib import sha256
from io import BytesIO
from pathlib import Path

from src.common.artifact_source import DEMO_ARTIFACT_ROOT, PROJECT_ROOT, verify_artifact_file


CORPUS_PATH = PROJECT_ROOT / "data" / "processed" / "prepared_dataset.csv"
MEDICAL_INDEX_ROOT = CORPUS_PATH.parent / "search_indexes"
DEMO_SEARCH_ROOT = DEMO_ARTIFACT_ROOT / "search"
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


def medical_path(path: Path) -> Path:
    """Проверяет, что локальный медицинский путь не перенаправлен."""
    try:
        if path.resolve() == path:
            return path
    except (OSError, RuntimeError) as error:
        raise SearchLoadError("Не удалось проверить локальный путь медицинского поиска.") from error
    raise SearchLoadError("Пути медицинского поиска должны находиться в локальном каталоге проекта.")


def require_search_corpus(source: str | None = None) -> Path:
    source = get_search_source() if source is None else source
    if source == "demo":
        path = DEMO_SEARCH_ROOT / FOLDER_CORPUS
        hint = "Соберите демонстрационный комплект поиска."
    elif source == "medical":
        path = medical_path(CORPUS_PATH)
        hint = "Подготовьте корпус и соберите медицинские индексы по инструкции в README."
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


def demo_search_checksums() -> dict:
    try:
        manifest = json.loads((DEMO_SEARCH_ROOT / "manifest.json").read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise SearchLoadError("Соберите демонстрационный комплект с файлом search/manifest.json.") from error
    if (
        not isinstance(manifest, dict)
        or manifest.get("schema_version") != 1
        or not isinstance(manifest.get("sha256"), dict)
    ):
        raise SearchLoadError("Некорректный манифест демонстрационного комплекта поиска.")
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


def medical_tfidf_path(corpus_sha256: str) -> Path:
    return medical_path(MEDICAL_INDEX_ROOT / f"tfidf_{corpus_sha256}.joblib")


def load_tfidf_index(source: str | None = None):
    """Возвращает векторизатор, матрицу и случаи в порядке строк индекса."""
    source = get_search_source() if source is None else source
    cases, corpus_metadata = read_search_corpus(require_search_corpus(source))
    try:
        if source == "demo":
            checksums = demo_search_checksums()
            _check_demo_corpus(checksums, corpus_metadata)
            path = verify_artifact_file(DEMO_SEARCH_ROOT, FOLDER_TFIDF, checksums)
        else:
            path = medical_tfidf_path(corpus_metadata["dataset_version_sha256"])
            if not path.is_file():
                raise SearchLoadError("Отсутствует файл TF-IDF для текущей версии корпуса.")
        vectorizer, matrix = check_tfidf_index(
            read_tfidf_artifact(path), corpus_metadata, medical=source == "medical",
        )
    except (OSError, ValueError, SearchLoadError) as error:
        raise _index_load_error("TF-IDF", source, error) from error
    return vectorizer, matrix, cases


def _check_demo_corpus(checksums, corpus_metadata):
    if checksums.get(FOLDER_CORPUS) != corpus_metadata["dataset_version_sha256"]:
        raise SearchLoadError("SHA-256 демонстрационного корпуса отличается от манифеста.")


def _index_load_error(method, source, error):
    hint = (
        "Запустите сборщик медицинских индексов по инструкции в README."
        if source == "medical" else "Проверьте демонстрационный комплект поиска."
    )
    return SearchLoadError(f"Поиск {method} недоступен. {error} {hint}")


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
    try:
        from sentence_transformers import SentenceTransformer

        return SentenceTransformer(
            str(encoder_path) if encoder_path is not None else SENTENCE_TRANSFORMER_NAME,
            revision=revision if encoder_path is None else None,
            device="cpu",
            local_files_only=True,
            trust_remote_code=False,
        )
    except Exception as error:
        location = "демонстрационного комплекта" if encoder_path is not None else "локального кеша"
        raise SearchLoadError(
            f"Не удалось загрузить энкодер ревизии {revision} из {location}. "
            "Проверьте наличие файлов энкодера и версии зависимостей."
        ) from error


def _check_encoder(encoder, index, metadata):
    if (
        encoder.get_embedding_dimension() != index.d
        or encoder.max_seq_length != metadata.get("max_seq_length")
    ):
        raise SearchLoadError("Настройки энкодера расходятся с метаданными индекса FAISS.")


def medical_faiss_prefix(corpus_sha256: str) -> str:
    return f"sentence_transformers_{corpus_sha256}_{ENCODER_REVISION}_"


def medical_faiss_candidates(corpus_sha256: str):
    root = medical_path(MEDICAL_INDEX_ROOT)
    prefix = medical_faiss_prefix(corpus_sha256)
    for path in sorted(root.glob(f"{prefix}*")):
        suffix = path.name.removeprefix(prefix)
        if re.fullmatch(r"(?:cpu|cuda(?:_\d+)?)\.json", suffix):
            yield path.with_suffix(".faiss"), path, suffix.removesuffix(".json")
        elif re.fullmatch(r"local-[0-9a-f]{32}", suffix):
            yield path / FOLDER_FAISS, path / FOLDER_FAISS_METADATA, None


def _check_medical_faiss_metadata(metadata, legacy_device):
    if metadata["model_revision"] != ENCODER_REVISION:
        raise SearchLoadError("Ревизия индекса FAISS отличается от закреплённой ревизии энкодера.")
    if legacy_device is None:
        matches = metadata.get("text_processing") == MEDICAL_TEXT_PROCESSING
    else:
        # У этого экспорта ноутбука правила отбора заданы в коде.
        matches = (
            "text_processing" not in metadata
            and metadata.get("device") == legacy_device.replace("_", ":")
            and metadata.get("batch_size") == 32
            and metadata.get("random_seed") == 42
            and metadata.get("faiss_device") == "cpu"
        )
    if not matches:
        raise SearchLoadError("Настройки обработки корпуса в FAISS не соответствуют поиску.")


def find_medical_faiss(candidates, corpus_metadata, encoder):
    """Возвращает первый совместимый индекс из локальных сборок или экспорта ноутбука."""
    last_error = None
    for index_path, metadata_path, legacy_device in candidates:
        try:
            index, metadata = read_faiss_index(
                medical_path(index_path), medical_path(metadata_path), corpus_metadata,
            )
            _check_medical_faiss_metadata(metadata, legacy_device)
            _check_encoder(encoder, index, metadata)
        except SearchLoadError as error:
            last_error = error
        else:
            return index
    if last_error is None:
        raise SearchLoadError("Отсутствует пара FAISS и JSON для текущей версии корпуса.")
    raise SearchLoadError(f"Не найдена совместимая пара FAISS и JSON. {last_error}") from last_error


def load_sentence_transformers_index(source: str | None = None):
    """Возвращает энкодер, индекс FAISS и случаи в порядке строк индекса."""
    source = get_search_source() if source is None else source
    cases, corpus_metadata = read_search_corpus(require_search_corpus(source))
    try:
        if source == "medical":
            candidates = list(medical_faiss_candidates(corpus_metadata["dataset_version_sha256"]))
            if not candidates:
                raise SearchLoadError("Отсутствует пара FAISS и JSON для текущей версии корпуса.")
            encoder = load_encoder(ENCODER_REVISION)
            index = find_medical_faiss(candidates, corpus_metadata, encoder)
        else:
            checksums = demo_search_checksums()
            _check_demo_corpus(checksums, corpus_metadata)
            index, metadata = read_faiss_index(
                DEMO_SEARCH_ROOT / FOLDER_FAISS, DEMO_SEARCH_ROOT / FOLDER_FAISS_METADATA,
                corpus_metadata, checksums=checksums,
            )
            encoder_checksums = tuple(sorted(
                (name, value) for name, value in checksums.items() if name.startswith("encoder/")
            ))
            encoder_files = dict(encoder_checksums)
            if "encoder/modules.json" not in encoder_files or not any(
                name.endswith(".safetensors") for name in encoder_files
            ):
                raise SearchLoadError("В манифесте отсутствуют конфигурация или веса энкодера.")
            encoder = load_encoder(
                metadata["model_revision"], encoder_path=DEMO_SEARCH_ROOT / "encoder",
                encoder_checksums=encoder_checksums,
            )
            _check_encoder(encoder, index, metadata)
    except (OSError, ValueError, SearchLoadError) as error:
        raise _index_load_error("FAISS", source, error) from error
    return encoder, index, cases
