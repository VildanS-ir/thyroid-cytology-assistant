"""Сборка комплекта поиска по синтетическим примерам для Streamlit."""

import argparse
import json
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory

from src.common.artifact_source import DEMO_ARTIFACT_ROOT, SYNTHETIC_EXAMPLES_PATH
from src.common.dataset_versioning import calculate_sha256

from .model_loader import (
    ENCODER_REVISION,
    FOLDER_CORPUS,
    FOLDER_FAISS,
    FOLDER_FAISS_METADATA,
    FOLDER_TFIDF,
    RESULT_FIELDS,
    SENTENCE_TRANSFORMER_NAME,
)


TRACKING_URI = "http://127.0.0.1:5000"
TFIDF_ARTIFACT_PATH = "model/tfidf_index.joblib"


def build_demo_search(run_id: str) -> Path:
    """Строит оба индекса по одному синтетическому корпусу и сохраняет комплект."""
    import faiss
    import joblib
    import numpy as np
    import pandas as pd
    from mlflow import MlflowClient
    from sentence_transformers import SentenceTransformer
    from sklearn.feature_extraction.text import TfidfVectorizer

    destination = DEMO_ARTIFACT_ROOT / "search"
    if destination.exists():
        raise FileExistsError(f"Комплект уже существует: {destination}")

    source_bytes = SYNTHETIC_EXAMPLES_PATH.read_bytes()
    cases = pd.read_csv(
        BytesIO(source_bytes), sep=";", encoding="utf-8-sig", usecols=RESULT_FIELDS, dtype=str,
    )
    cases["description"] = cases["description"].str.strip()
    cases = cases.loc[cases["description"].notna() & cases["description"].ne("")].copy()
    if cases.empty:
        raise ValueError("В синтетическом корпусе нет непустых описаний.")
    cases.insert(0, "case_id", [f"demo-{position + 1:04d}" for position in cases.index])
    descriptions = cases["description"].tolist()

    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="demo-search-", dir=destination.parent) as temp_dir:
        client = MlflowClient(tracking_uri=TRACKING_URI)
        source_artifact = client.download_artifacts(
            run_id, TFIDF_ARTIFACT_PATH, dst_path=temp_dir
        )
        artifact = joblib.load(source_artifact)
        vectorizer = artifact.get("vectorizer") if isinstance(artifact, dict) else None
        if not isinstance(vectorizer, TfidfVectorizer) or not getattr(vectorizer, "vocabulary_", None):
            raise ValueError("В артефакте поиска отсутствует обученный векторизатор TF-IDF.")

        output = Path(temp_dir) / "search"
        output.mkdir()
        corpus_path = output / FOLDER_CORPUS
        cases.to_csv(corpus_path, sep=";", encoding="utf-8-sig", index=False)
        corpus_metadata = {
            "dataset_version_sha256": calculate_sha256(corpus_path),
            "case_ids": cases["case_id"].tolist(),
        }

        matrix = vectorizer.transform(descriptions)
        if matrix.nnz == 0:
            raise ValueError("В синтетическом корпусе нет признаков из словаря TF-IDF.")
        joblib.dump(
            {**corpus_metadata, "vectorizer": vectorizer, "tfidf_matrix": matrix},
            output / FOLDER_TFIDF,
        )

        encoder = SentenceTransformer(
            SENTENCE_TRANSFORMER_NAME, revision=ENCODER_REVISION, device="cpu",
            local_files_only=True, trust_remote_code=False,
        )
        embeddings = encoder.encode(descriptions, normalize_embeddings=True, convert_to_numpy=True)
        embeddings = np.ascontiguousarray(embeddings, dtype=np.float32)
        dimension = encoder.get_embedding_dimension()
        if (
            embeddings.shape != (len(cases), dimension)
            or not np.isfinite(embeddings).all()
            or not np.allclose(np.linalg.norm(embeddings, axis=1), 1.0, atol=1e-5)
        ):
            raise ValueError("Энкодер вернул некорректные векторы корпуса.")

        index = faiss.IndexFlatIP(dimension)
        index.add(embeddings)
        index_path = output / FOLDER_FAISS
        faiss.write_index(index, str(index_path))
        encoder.save_pretrained(str(output / "encoder"), safe_serialization=True)

        metadata = {
            **corpus_metadata,
            "model_name": SENTENCE_TRANSFORMER_NAME,
            "model_revision": ENCODER_REVISION,
            "normalize_embeddings": True,
            "max_seq_length": encoder.max_seq_length,
            "embedding_dimension": index.d,
            "index_size_cases": index.ntotal,
            "faiss_index_type": "IndexFlatIP",
            "index_sha256": calculate_sha256(index_path),
            "text_processing": {"field": "description", "strip_whitespace": True},
        }
        (output / FOLDER_FAISS_METADATA).write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        manifest = {
            "schema_version": 1,
            "source_dataset_sha256": sha256(source_bytes).hexdigest(),
            "sha256": {
                path.relative_to(output).as_posix(): calculate_sha256(path)
                for path in sorted(output.rglob("*")) if path.is_file()
            },
        }
        (output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        output.rename(destination)

    return destination


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True, help="Run ID артефакта TF-IDF в локальном MLflow")
    args = parser.parse_args()
    print(f"Демонстрационные индексы сохранены: {build_demo_search(args.run_id.strip())}")
