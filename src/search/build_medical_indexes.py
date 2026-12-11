"""Сборка локальных индексов по подготовленному медицинскому корпусу."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

from src.common.artifact_source import verify_artifact_file
from src.common.dataset_versioning import calculate_sha256

from .model_loader import (
    DEMO_SEARCH_ROOT,
    ENCODER_REVISION,
    FOLDER_FAISS,
    FOLDER_FAISS_METADATA,
    FOLDER_TFIDF,
    MEDICAL_INDEX_ROOT,
    MEDICAL_TEXT_PROCESSING,
    SENTENCE_TRANSFORMER_NAME,
    SearchLoadError,
    check_tfidf_index,
    demo_search_checksums,
    find_medical_faiss,
    load_encoder,
    medical_faiss_candidates,
    medical_faiss_prefix,
    medical_path,
    medical_tfidf_path,
    read_search_corpus,
    read_tfidf_artifact,
    require_search_corpus,
)


def _build_tfidf(descriptions, corpus_metadata, output_dir: Path) -> bool:
    import joblib

    checksums = demo_search_checksums()
    try:
        source = verify_artifact_file(DEMO_SEARCH_ROOT, FOLDER_TFIDF, checksums)
    except (OSError, ValueError) as error:
        raise SearchLoadError(
            "Проверьте файл artifacts/demo/v1/search/tfidf_index.joblib и его SHA-256 в манифесте."
        ) from error
    source_sha256 = checksums[FOLDER_TFIDF]
    path = medical_tfidf_path(corpus_metadata["dataset_version_sha256"])
    if path.is_file():
        try:
            artifact = read_tfidf_artifact(path)
            check_tfidf_index(artifact, corpus_metadata, medical=True)
        except SearchLoadError:
            pass
        else:
            if artifact.get("vectorizer_source_sha256") == source_sha256:
                return False

    vectorizer = read_tfidf_artifact(source)["vectorizer"]
    try:
        matrix = vectorizer.transform(descriptions)
    except Exception as error:
        raise SearchLoadError("Не удалось преобразовать корпус обученным векторизатором TF-IDF.") from error
    artifact = {
        **corpus_metadata,
        "vectorizer_source_sha256": source_sha256,
        "text_processing": MEDICAL_TEXT_PROCESSING,
        "vectorizer": vectorizer,
        "tfidf_matrix": matrix,
    }
    check_tfidf_index(artifact, corpus_metadata, medical=True)
    with TemporaryDirectory(prefix=".tfidf-", dir=output_dir) as temporary_dir:
        staged = Path(temporary_dir) / FOLDER_TFIDF
        joblib.dump(artifact, staged, compress=3)
        staged.replace(path)
    return True


def _build_faiss(descriptions, corpus_metadata, output_dir: Path) -> bool:
    corpus_sha256 = corpus_metadata["dataset_version_sha256"]
    candidates = list(medical_faiss_candidates(corpus_sha256))
    encoder = load_encoder(ENCODER_REVISION)
    try:
        find_medical_faiss(candidates, corpus_metadata, encoder)
    except SearchLoadError:
        pass
    else:
        return False

    import faiss
    import numpy as np

    dimension = encoder.get_embedding_dimension()
    try:
        embeddings = encoder.encode(
            descriptions, batch_size=32, normalize_embeddings=True,
            convert_to_numpy=True, show_progress_bar=False,
        )
        embeddings = np.ascontiguousarray(embeddings, dtype=np.float32)
    except Exception as error:
        raise SearchLoadError("Не удалось построить эмбеддинги корпуса.") from error
    if (
        embeddings.shape != (len(descriptions), dimension)
        or not np.isfinite(embeddings).all()
        or not np.allclose(np.linalg.norm(embeddings, axis=1), 1.0, atol=1e-5)
    ):
        raise SearchLoadError("Энкодер вернул некорректные векторы корпуса.")
    index = faiss.IndexFlatIP(dimension)
    index.add(embeddings)

    name = f"{medical_faiss_prefix(corpus_sha256)}local-{uuid4().hex}"
    with TemporaryDirectory(prefix=".faiss-", dir=output_dir) as temporary_dir:
        staged = Path(temporary_dir) / "index"
        staged.mkdir()
        index_path = staged / FOLDER_FAISS
        faiss.write_index(index, str(index_path))
        metadata = {
            **corpus_metadata,
            "model_name": SENTENCE_TRANSFORMER_NAME,
            "model_revision": ENCODER_REVISION,
            "text_processing": MEDICAL_TEXT_PROCESSING,
            "normalize_embeddings": True,
            "max_seq_length": encoder.max_seq_length,
            "embedding_dimension": index.d,
            "index_size_cases": index.ntotal,
            "faiss_index_type": "IndexFlatIP",
            "index_sha256": calculate_sha256(index_path),
        }
        (staged / FOLDER_FAISS_METADATA).write_text(
            json.dumps(metadata, indent=2), encoding="utf-8",
        )
        staged.rename(output_dir / name)
    return True


def build_medical_indexes() -> None:
    cases, corpus_metadata = read_search_corpus(require_search_corpus("medical"))
    descriptions = cases["description"].tolist()
    output_dir = medical_path(MEDICAL_INDEX_ROOT)
    output_dir.mkdir(parents=True, exist_ok=True)

    tfidf_created = _build_tfidf(descriptions, corpus_metadata, output_dir)
    print("TF-IDF сохранён." if tfidf_created else "Использован существующий TF-IDF.")
    faiss_created = _build_faiss(descriptions, corpus_metadata, output_dir)
    print("FAISS сохранён." if faiss_created else "Использован существующий FAISS.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    try:
        build_medical_indexes()
    except SearchLoadError as error:
        parser.exit(1, f"{error}\n")
    except (OSError, ValueError, ImportError, RuntimeError):
        parser.exit(1, "Не удалось собрать индексы. Проверьте локальные файлы и зависимости.\n")
