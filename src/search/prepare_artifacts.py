"""Подготовка локальных поисковых артефактов для Demo или Medical."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from src.common.artifact_source import SYNTHETIC_EXAMPLES_PATH
from src.common.dataset_versioning import calculate_sha256

from .model_loader import (
    ENCODER_REVISION,
    FOLDER_CORPUS,
    FOLDER_FAISS,
    FOLDER_FAISS_METADATA,
    FOLDER_TFIDF,
    RESULT_FIELDS,
    SENTENCE_TRANSFORMER_NAME,
    TEXT_PROCESSING,
    SearchLoadError,
    check_tfidf_index,
    load_encoder,
    load_sentence_transformers_index,
    load_tfidf_index,
    read_search_corpus,
    require_search_corpus,
    search_root,
)


def _write_demo_corpus(path: Path):
    import pandas as pd

    cases = pd.read_csv(
        SYNTHETIC_EXAMPLES_PATH, sep=";", encoding="utf-8-sig",
        usecols=RESULT_FIELDS, dtype=str,
    )
    cases["description"] = cases["description"].str.strip()
    cases = cases.loc[cases["description"].notna() & cases["description"].ne("")].copy()
    cases.insert(0, "case_id", [f"demo-{position + 1:04d}" for position in cases.index])
    cases.to_csv(path, sep=";", encoding="utf-8-sig", index=False)


def _write_tfidf(output, descriptions, corpus_metadata, source):
    import joblib
    from sklearn.feature_extraction.text import TfidfVectorizer

    vectorizer = TfidfVectorizer(ngram_range=(1, 2))
    try:
        matrix = vectorizer.fit_transform(descriptions)
    except ValueError as error:
        raise SearchLoadError("Не удалось построить словарь TF-IDF из описаний корпуса.") from error
    artifact = {
        **corpus_metadata,
        "fit_corpus_sha256": corpus_metadata["dataset_version_sha256"],
        "text_processing": TEXT_PROCESSING[source],
        "vectorizer": vectorizer,
        "tfidf_matrix": matrix,
    }
    check_tfidf_index(artifact, corpus_metadata, source)
    joblib.dump(artifact, output / FOLDER_TFIDF, compress=3)


def _write_faiss(output, descriptions, corpus_metadata, source, encoder, encoder_sha256):
    import faiss
    import numpy as np

    dimension = encoder.get_embedding_dimension()
    embeddings = encoder.encode(
        descriptions, batch_size=32, normalize_embeddings=True,
        convert_to_numpy=True, show_progress_bar=False,
    )
    embeddings = np.ascontiguousarray(embeddings, dtype=np.float32)
    if (
        embeddings.shape != (len(descriptions), dimension)
        or not np.isfinite(embeddings).all()
        or not np.allclose(np.linalg.norm(embeddings, axis=1), 1.0, atol=1e-5)
    ):
        raise SearchLoadError("Энкодер вернул некорректные векторы корпуса.")
    index = faiss.IndexFlatIP(dimension)
    index.add(embeddings)
    index_path = output / FOLDER_FAISS
    faiss.write_index(index, str(index_path))
    metadata = {
        **corpus_metadata,
        "model_name": SENTENCE_TRANSFORMER_NAME,
        "model_revision": ENCODER_REVISION,
        "encoder_sha256": encoder_sha256,
        "text_processing": TEXT_PROCESSING[source],
        "normalize_embeddings": True,
        "max_seq_length": encoder.max_seq_length,
        "embedding_dimension": index.d,
        "index_size_cases": index.ntotal,
        "faiss_index_type": "IndexFlatIP",
        "index_sha256": calculate_sha256(index_path),
    }
    (output / FOLDER_FAISS_METADATA).write_text(json.dumps(metadata, indent=2), encoding="utf-8")


def prepare_artifacts(source: str) -> Path:
    destination = search_root(source)
    if destination.exists():
        try:
            load_tfidf_index(source)
            load_sentence_transformers_index(source)
        except SearchLoadError as error:
            raise SearchLoadError(
                f"Комплект уже существует в {destination}. {error} "
                "Если нужна новая сборка, сначала переместите существующий комплект."
            ) from error
        print(f"Использован существующий совместимый комплект {destination}.")
        return destination

    medical_corpus = require_search_corpus(source) if source == "medical" else None
    encoder, encoder_sha256 = load_encoder()
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="search-", dir=destination.parent) as temp_dir:
        output = Path(temp_dir) / "search"
        output.mkdir()
        corpus_path = medical_corpus
        if source == "demo":
            corpus_path = output / FOLDER_CORPUS
            _write_demo_corpus(corpus_path)
        cases, corpus_metadata = read_search_corpus(corpus_path)
        descriptions = cases["description"].tolist()
        _write_tfidf(output, descriptions, corpus_metadata, source)
        _write_faiss(output, descriptions, corpus_metadata, source, encoder, encoder_sha256)
        manifest = {
            "schema_version": 2,
            "mode": source,
            "sha256": {path.name: calculate_sha256(path) for path in sorted(output.iterdir())},
        }
        (output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        output.rename(destination)

    print(f"Поисковый комплект сохранён в {destination}.")
    return destination


def main(source: str | None = None):
    parser = argparse.ArgumentParser(description=__doc__)
    if source is None:
        parser.add_argument("--mode", required=True, choices=("demo", "medical"))
        source = parser.parse_args().mode
    else:
        parser.parse_args()
    try:
        prepare_artifacts(source)
    except SearchLoadError as error:
        parser.exit(1, f"{error}\n")
    except (OSError, ValueError, ImportError, RuntimeError):
        parser.exit(1, "Не удалось сохранить поисковый комплект. Проверьте файлы и зависимости.\n")


if __name__ == "__main__":
    main()
