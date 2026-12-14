"""Поиск похожих цитологических описаний."""

from __future__ import annotations

from typing import TYPE_CHECKING

from .model_loader import load_sentence_transformers_index, load_tfidf_index

if TYPE_CHECKING:
    from pandas import DataFrame


def find_similar_cases(
    text: str, top_k: int = 5, method: str = "tfidf", *, source: str | None = None,
) -> DataFrame:
    """Возвращает до top_k случаев в порядке убывания сходства описаний."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Введите цитологическое описание.")
    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1:
        raise ValueError("Количество результатов должно быть положительным целым числом.")
    text = text.strip()
    if method == "tfidf":
        cases, positions, scores = _search_tfidf(text, top_k, source)
    elif method == "sentence_transformers":
        cases, positions, scores = _search_sentence_transformers(text, top_k, source)
    else:
        raise ValueError("Выберите TF-IDF или Sentence Transformers.")

    results = cases.iloc[positions].copy()
    results.insert(0, "similarity", scores)
    results.insert(0, "rank", range(1, len(results) + 1))
    return results.reset_index(drop=True)


def _search_tfidf(text: str, top_k: int, source: str | None):
    from sklearn.metrics.pairwise import cosine_similarity

    vectorizer, matrix, cases = load_tfidf_index(source)
    query_vector = vectorizer.transform([text])
    if query_vector.nnz == 0:
        raise ValueError("В запросе нет слов из словаря TF-IDF.")

    similarities = cosine_similarity(query_vector, matrix).ravel()
    positions = (-similarities).argsort(kind="stable")[:top_k]
    return cases, positions, similarities[positions]


def _search_sentence_transformers(text: str, top_k: int, source: str | None):
    import numpy as np

    encoder, index, cases = load_sentence_transformers_index(source)
    try:
        embedding = encoder.encode(
            [text], normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False
        )
        query_vector = np.ascontiguousarray(embedding, dtype=np.float32)
    except Exception as error:
        raise ValueError("Sentence Transformers не удалось построить вектор запроса.") from error

    if query_vector.shape != (1, index.d) or not np.isfinite(query_vector).all():
        raise ValueError("Вектор запроса не соответствует индексу FAISS.")
    if not np.allclose(np.linalg.norm(query_vector, axis=1), 1.0, atol=1e-5):
        raise ValueError("Вектор запроса должен иметь единичную норму.")

    scores, positions = index.search(query_vector, min(top_k, index.ntotal))
    if (positions < 0).any() or not np.isfinite(scores).all():
        raise ValueError("FAISS вернул некорректную выдачу.")
    return cases, positions[0], scores[0]
