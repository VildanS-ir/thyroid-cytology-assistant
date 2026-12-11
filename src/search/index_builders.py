"""Подготовка индексов из упорядоченного поискового корпуса."""

import json
import random
from hashlib import sha256
from importlib.metadata import version
from io import BytesIO
from pathlib import Path

from src.common.dataset_versioning import calculate_sha256

from .corpus import SearchCorpus
from .encoder import EncoderPackage, load_package_encoder
from .model_loader import (
    ENCODER_REVISION,
    FOLDER_FAISS,
    FOLDER_FAISS_METADATA,
    SENTENCE_TRANSFORMER_NAME,
    SearchLoadError,
    check_tfidf_index,
    read_faiss_index,
    read_tfidf_artifact,
)


TFIDF_FORMAT_VERSION = 2
TFIDF_PARAMETERS = {"ngram_range": (1, 2)}
FAISS_BATCH_SIZE = 32
FAISS_SEED = 42


def describe_tfidf(vectorizer, corpus: SearchCorpus) -> dict:
    """Возвращает сохраняемую конфигурацию TF-IDF с параметрами по умолчанию."""
    import numpy as np

    parameters = vectorizer.get_params(deep=False)
    parameters["dtype"] = np.dtype(parameters["dtype"]).name
    try:
        parameters = json.loads(json.dumps(parameters, allow_nan=False))
    except (TypeError, ValueError):
        raise SearchLoadError("Конфигурация TF-IDF должна содержать сериализуемые параметры.") from None
    return {
        "format_version": TFIDF_FORMAT_VERSION,
        "parameters": parameters,
        "text_processing": corpus.text_processing,
        "similarity": "cosine",
        "versions": {
            name: version(name)
            for name in ("joblib", "numpy", "scikit-learn", "scipy")
        },
    }


def build_tfidf(
    corpus: SearchCorpus,
    destination: Path,
    *,
    parameters: dict | None = None,
) -> dict:
    """Обучает векторизатор на описаниях и сохраняет проверенный разреженный индекс."""
    import joblib
    from sklearn.feature_extraction.text import TfidfVectorizer

    vectorizer = TfidfVectorizer(**(TFIDF_PARAMETERS | (parameters or {})))
    configuration = describe_tfidf(vectorizer, corpus)
    try:
        matrix = vectorizer.fit_transform(corpus.descriptions).tocsr()
    except ValueError:
        raise SearchLoadError("Не удалось обучить TF-IDF. Проверьте непустой словарь и конфигурацию.") from None
    artifact = {
        "dataset_version_sha256": corpus.dataset_version_sha256,
        "case_ids": list(corpus.case_ids),
        "text_processing": corpus.text_processing,
        "format_version": TFIDF_FORMAT_VERSION,
        "configuration": configuration,
        "vectorizer": vectorizer,
        "tfidf_matrix": matrix,
    }
    _check_working_tfidf(artifact, corpus, configuration)
    joblib.dump(artifact, destination, compress=3)
    return configuration


def validate_tfidf(
    path: Path, corpus: SearchCorpus, configuration: dict, *, expected_sha256: str,
):
    """Сверяет и десериализует одни и те же байты доверенного файла TF-IDF."""
    payload = path.read_bytes()
    if sha256(payload).hexdigest() != expected_sha256:
        raise SearchLoadError("SHA-256 файла TF-IDF отличается от манифеста.")
    return _check_working_tfidf(read_tfidf_artifact(BytesIO(payload)), corpus, configuration)


def _check_working_tfidf(artifact: dict, corpus: SearchCorpus, configuration: dict):
    import numpy as np
    from scipy.sparse import issparse

    vectorizer, matrix = check_tfidf_index(artifact, {
        "dataset_version_sha256": corpus.dataset_version_sha256,
        "case_ids": list(corpus.case_ids),
    })
    if (
        artifact.get("format_version") != TFIDF_FORMAT_VERSION
        or artifact.get("text_processing") != corpus.text_processing
        or artifact.get("configuration") != configuration
        or describe_tfidf(vectorizer, corpus) != configuration
    ):
        raise SearchLoadError("Конфигурация TF-IDF не соответствует манифесту комплекта.")
    if not issparse(matrix) or matrix.format != "csr" or matrix.nnz == 0 or not np.isfinite(matrix.data).all():
        raise SearchLoadError("Матрица TF-IDF должна быть непустой разреженной матрицей CSR.")
    return vectorizer, matrix


def describe_faiss(corpus: SearchCorpus, package: EncoderPackage) -> dict:
    return {
        "format_version": 2,
        "model_name": SENTENCE_TRANSFORMER_NAME,
        "model_revision": ENCODER_REVISION,
        "encoder_manifest_sha256": package.fingerprint,
        "embedding_dimension": package.dimension,
        "max_seq_length": package.max_seq_length,
        "batch_size": FAISS_BATCH_SIZE,
        "random_seed": FAISS_SEED,
        "embedding_dtype": "float32",
        "normalize_embeddings": True,
        "convert_to_numpy": True,
        "faiss_index_type": "IndexFlatIP",
        "device": "cpu",
        "faiss_device": "cpu",
        "text_processing": corpus.text_processing,
        "versions": {
            name: version(name)
            for name in (
                "faiss-cpu", "huggingface-hub", "numpy", "safetensors", "sentence-transformers",
                "tokenizers", "torch", "transformers",
            )
        },
    }


def build_faiss(corpus: SearchCorpus, destination: Path, package: EncoderPackage) -> None:
    """Кодирует описания в порядке case_id и сохраняет локальный IndexFlatIP."""
    import faiss
    import numpy as np
    import torch

    encoder = load_package_encoder(package)
    random.seed(FAISS_SEED)
    np.random.seed(FAISS_SEED)
    torch.manual_seed(FAISS_SEED)
    try:
        embeddings = encoder.encode(
            list(corpus.descriptions), batch_size=FAISS_BATCH_SIZE,
            normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False,
        )
        embeddings = np.ascontiguousarray(embeddings, dtype=np.float32)
    except Exception:
        raise SearchLoadError("Не удалось построить эмбеддинги поискового корпуса.") from None

    if (
        embeddings.shape != (len(corpus.case_ids), package.dimension)
        or not np.isfinite(embeddings).all()
        or not np.allclose(np.linalg.norm(embeddings, axis=1), 1.0, atol=1e-5)
    ):
        raise SearchLoadError("Энкодер вернул векторы с неверной формой, значениями или нормой.")

    index = faiss.IndexFlatIP(package.dimension)
    index.add(embeddings)
    index_path = destination / FOLDER_FAISS
    faiss.write_index(index, str(index_path))
    metadata = {
        **describe_faiss(corpus, package),
        "dataset_version_sha256": corpus.dataset_version_sha256,
        "case_ids": list(corpus.case_ids),
        "index_size_cases": index.ntotal,
        "index_sha256": calculate_sha256(index_path),
    }
    (destination / FOLDER_FAISS_METADATA).write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
    )


def read_working_faiss(root: Path, corpus: SearchCorpus, configuration: dict, checksums: dict):
    """Проверяет совместимость FAISS с корпусом, энкодером и манифестом."""
    index, metadata = read_faiss_index(
        root / FOLDER_FAISS, root / FOLDER_FAISS_METADATA,
        {
            "dataset_version_sha256": corpus.dataset_version_sha256,
            "case_ids": list(corpus.case_ids),
        },
        checksums=checksums,
    )
    if any(metadata.get(key) != value for key, value in configuration.items()):
        raise SearchLoadError("Конфигурация FAISS не соответствует рабочему комплекту.")
    return index
