"""Метрики двух поисковых выдач по ручной разметке."""

import argparse
import csv
import sys
from collections.abc import Sequence
from itertools import zip_longest
from math import ceil, fsum, log2
from pathlib import Path
from random import Random
from statistics import fmean
from tempfile import TemporaryDirectory
from typing import TextIO

from src.search.annotation import (
    LABELED_PATHS,
    RESULT_COLUMNS,
    SCALE,
    AnnotationError,
    read_csv,
)


QUERY_COUNT = 30
POOL_DEPTH = 20
CUTOFFS = (5, 10)
METHODS = ("tfidf", "sentence_transformers")
STATISTICS_SEED = 20261205
BOOTSTRAP_SAMPLES = 10_000
PERMUTATION_TRIALS = 100_000
PERMUTATION_TOLERANCE = 1e-12
REPORT_PATH = Path(__file__).resolve().parents[2] / "reports" / "search" / "evaluation.txt"

Ranking = list[tuple[str, int]]


def evaluate_query(
    tfidf: Sequence[tuple[str, int]],
    sentence_transformers: Sequence[tuple[str, int]],
) -> dict[str, dict[str, float | None]]:
    """Принять два top-20 из пар (case_id, оценка) в порядке ранга.

    Вернуть шесть метрик для каждого метода. Оценки 1 и 2 считаются
    релевантными для Precision и pooled Recall. Если в общем пуле нет
    релевантных случаев, pooled Recall и nDCG возвращаются как None.
    """
    rankings = {"tfidf": tfidf, "sentence_transformers": sentence_transformers}
    pool = {}
    for ranking in rankings.values():
        if len(ranking) != POOL_DEPTH:
            raise ValueError(f"Каждый метод должен передать ровно {POOL_DEPTH} результатов.")
        seen = set()
        for case_id, relevance in ranking:
            if not case_id.strip() or case_id in seen:
                raise ValueError("В выдаче есть пустые или повторяющиеся case_id.")
            if type(relevance) is not int or relevance not in (0, 1, 2):
                raise ValueError("Оценка релевантности должна быть целым числом 0, 1 или 2.")
            if pool.setdefault(case_id, relevance) != relevance:
                raise ValueError("Оценки общего случая в двух выдачах различаются.")
            seen.add(case_id)

    ideal_labels = sorted(pool.values(), reverse=True)
    relevant_in_pool = sum(label > 0 for label in ideal_labels)
    gains = (0, 1, 3)  # 2 ** label - 1
    discounts = [1 / log2(rank + 1) for rank in range(1, max(CUTOFFS) + 1)]
    metrics = {method: {} for method in rankings}
    for k in CUTOFFS:
        ideal_dcg = sum(gains[label] * weight for label, weight in zip(ideal_labels[:k], discounts))
        for method, ranking in rankings.items():
            top_k = ranking[:k]
            relevant_at_k = sum(label > 0 for _, label in top_k)
            dcg = sum(gains[label] * weight for (_, label), weight in zip(top_k, discounts))
            metrics[method][f"precision@{k}"] = relevant_at_k / k
            metrics[method][f"pooled_recall@{k}"] = (
                relevant_at_k / relevant_in_pool if relevant_in_pool else None
            )
            metrics[method][f"ndcg@{k}"] = dcg / ideal_dcg if ideal_dcg else None

    return metrics


def evaluate_labeled_files(
    tfidf_path: Path = LABELED_PATHS[0],
    sentence_transformers_path: Path = LABELED_PATHS[1],
) -> dict[str, dict[str, dict[str, float | None]]]:
    """Вернуть метрики по query_id для двух CSV, подготовленных annotation apply."""
    rankings = load_labeled_rankings(tfidf_path, sentence_transformers_path)
    return {query_id: evaluate_query(*pair) for query_id, pair in rankings.items()}


def load_labeled_rankings(
    tfidf_path: Path, sentence_transformers_path: Path
) -> dict[str, tuple[Ranking, Ranking]]:
    """Сгруппировать две выдачи по query_id и восстановить порядок рангов."""
    expected_ranks = range(1, POOL_DEPTH + 1)
    expected_columns = (*RESULT_COLUMNS, "manual_relevance")
    query_descriptions = {}
    rankings = []

    for path in (tfidf_path, sentence_transformers_path):
        _, rows = read_csv(path, expected_columns)
        by_query: dict[str, dict[int, tuple[str, int]]] = {}
        for row in rows:
            query_id = row["query_id"]
            query_description = row["query_description"]
            if not query_id.strip() or not query_description.strip():
                raise AnnotationError("Пустой query_id или текст запроса.")
            if query_descriptions.setdefault(query_id, query_description) != query_description:
                raise AnnotationError("Текст запроса различается для одного query_id.")

            relevance = row["manual_relevance"]
            if relevance not in SCALE:
                raise AnnotationError("manual_relevance должна содержать оценку 0, 1 или 2.")
            try:
                rank = int(row["rank"])
            except ValueError:
                raise AnnotationError("Ранг должен быть целым числом.") from None

            by_rank = by_query.setdefault(query_id, {})
            if rank not in expected_ranks or rank in by_rank:
                raise AnnotationError(f"Ранги запроса должны быть уникальны и лежать в 1–{POOL_DEPTH}.")
            by_rank[rank] = (row["case_id"], int(relevance))

        if len(by_query) != QUERY_COUNT:
            raise AnnotationError(f"Каждый CSV должен содержать ровно {QUERY_COUNT} запросов.")
        if any(len(by_rank) != POOL_DEPTH for by_rank in by_query.values()):
            raise AnnotationError(f"Для каждого запроса нужны все {POOL_DEPTH} позиций.")
        rankings.append(by_query)

    tfidf, sentence_transformers = rankings
    if tfidf.keys() != sentence_transformers.keys():
        raise AnnotationError("Оба файла должны содержать одинаковый набор query_id.")

    return {
        query_id: (
            [by_rank[rank] for rank in expected_ranks],
            [sentence_transformers[query_id][rank] for rank in expected_ranks],
        )
        for query_id, by_rank in tfidf.items()
    }


def bootstrap_intervals(
    pairs: Sequence[tuple[float, float]],
) -> tuple[tuple[float, float], ...]:
    """Вернуть 95% интервалы для средних TF-IDF, ST и разности ST − TF-IDF."""
    rng = Random(STATISTICS_SEED)
    samples = ([], [], [])
    for _ in range(BOOTSTRAP_SAMPLES):
        baseline, semantic = map(fmean, zip(*rng.choices(pairs, k=len(pairs))))
        for values, mean in zip(samples, (baseline, semantic, semantic - baseline)):
            values.append(mean)

    intervals = []
    for values in samples:
        values.sort()
        lower, upper = (.025 * (len(values) - 1), .975 * (len(values) - 1))
        intervals.append(tuple(
            values[int(pos)] + (pos % 1) * (values[ceil(pos)] - values[int(pos)])
            for pos in (lower, upper)
        ))
    return tuple(intervals)


def permutation_p_values(differences: dict[str, list[float]]) -> dict[str, float]:
    """Вычислить двусторонние p-значения при общей последовательности смен знаков."""
    query_count = len(next(iter(differences.values())))
    observed = {metric: abs(fsum(values)) for metric, values in differences.items()}
    exceedances = dict.fromkeys(differences, 0)
    rng = Random(STATISTICS_SEED)
    for _ in range(PERMUTATION_TRIALS):
        bits = rng.getrandbits(query_count)
        signs = [-1 if bits & (1 << i) else 1 for i in range(query_count)]
        for metric, values in differences.items():
            null_sum = abs(fsum(sign * delta for sign, delta in zip(signs, values)))
            if null_sum + PERMUTATION_TOLERANCE >= observed[metric]:
                exceedances[metric] += 1
    return {
        metric: (count + 1) / (PERMUTATION_TRIALS + 1)
        for metric, count in exceedances.items()
    }


def holm_adjust(p_values: dict[str, float]) -> dict[str, float]:
    adjusted = {}
    running_maximum = 0.0
    for remaining, metric in enumerate(sorted(p_values, key=p_values.__getitem__)):
        scaled = (len(p_values) - remaining) * p_values[metric]
        running_maximum = min(1.0, max(running_maximum, scaled))
        adjusted[metric] = running_maximum
    return adjusted


def print_statistical_comparison(
    rankings: dict[str, tuple[Ranking, Ranking]],
    per_query: dict[str, dict[str, dict[str, float | None]]],
    stream: TextIO | None = None,
) -> None:
    # Исторический пул отсортирован по строковым query_id и case_id.
    metrics = {"nDCG@5": [], "P@5 (rel ≥ 1)": [], "P@5 (rel = 2)": []}
    for query_id in sorted(per_query):
        scores = per_query[query_id]
        metrics["nDCG@5"].append(tuple(scores[method]["ndcg@5"] for method in METHODS))
        metrics["P@5 (rel ≥ 1)"].append(tuple(scores[method]["precision@5"] for method in METHODS))
        metrics["P@5 (rel = 2)"].append(tuple(
            sum(label == 2 for _, label in ranking[:5]) / 5
            for ranking in rankings[query_id]
        ))

    print("\nСтатистическое сравнение по протоколу НИРС. Разность ST − TF-IDF.", file=stream)
    if not per_query or any(None in pair for pairs in metrics.values() for pair in pairs):
        print("NA. Для сравнения нужны определённые значения трёх метрик по всем запросам.", file=stream)
        return

    differences = {
        metric: [semantic - baseline for baseline, semantic in pairs]
        for metric, pairs in metrics.items()
    }
    p_values = permutation_p_values(differences)
    adjusted = holm_adjust(p_values)
    print(
        f"Запросов {len(per_query)}, seed {STATISTICS_SEED}. Парный бутстрэп "
        f"({BOOTSTRAP_SAMPLES} повторов), 95% перцентильный ДИ. "
        f"Двусторонний перестановочный тест ({PERMUTATION_TRIALS} повторов), "
        "поправка Холма по трём метрикам, α = 0.05.",
        file=stream,
    )
    print("Метрика | TF-IDF [ДИ] | ST [ДИ] | ST − TF-IDF [ДИ] | p | p Холма", file=stream)
    for metric, pairs in metrics.items():
        means = (*map(fmean, zip(*pairs)), fmean(differences[metric]))
        intervals = bootstrap_intervals(pairs)
        cells = [f"{mean:.4f} [{lo:.4f}; {hi:.4f}]" for mean, (lo, hi) in zip(means, intervals)]
        print(" | ".join([metric, *cells, f"{p_values[metric]:.5f}", f"{adjusted[metric]:.5f}"]), file=stream)
    print(
        "Интервалы и p-значения условны для данного пула и неслучайного набора запросов. "
        "Тест предполагает обменность результатов методов внутри пар.",
        file=stream,
    )


def print_metric_report(
    rankings: dict[str, tuple[Ranking, Ranking]], stream: TextIO | None = None
) -> None:
    """Вывести сводку, метрики по запросам и примеры преимущества в nDCG@10."""
    per_query = {query_id: evaluate_query(*pair) for query_id, pair in rankings.items()}
    metric_names = [
        f"{metric}@{k}"
        for metric in ("precision", "pooled_recall", "ndcg")
        for k in CUTOFFS
    ]
    metric_titles = ("P@5", "P@10", "pR@5", "pR@10", "nDCG@5", "nDCG@10")
    column_width = 15
    header = f"{'Метод':<23}" + "".join(f"{title:>{column_width}}" for title in metric_titles)
    print("P — Precision, pR — pooled Recall.", file=stream)
    print("Сводка. Среднее по запросам, в скобках число запросов с определённой метрикой.", file=stream)
    print(header, file=stream)
    for method in METHODS:
        cells = []
        for metric in metric_names:
            values = (scores[method][metric] for scores in per_query.values())
            defined_values = [value for value in values if value is not None]
            mean = f"{fmean(defined_values):.4f}" if defined_values else "NA"
            cells.append(f"{mean} ({len(defined_values)})")
        print(f"{method:<23}" + "".join(f"{cell:>{column_width}}" for cell in cells), file=stream)

    print("\nПо запросам. Разница = Sentence Transformers минус TF-IDF.", file=stream)
    print(header, file=stream)
    gaps = []
    for query_id, scores in per_query.items():
        tfidf, semantic = rankings[query_id]
        pool = dict(tfidf + semantic)
        count_1 = sum(label == 1 for label in pool.values())
        count_2 = sum(label == 2 for label in pool.values())
        print(f"Запрос {query_id}, пул {len(pool)}, оценки 1: {count_1}, оценки 2: {count_2}", file=stream)
        for method in METHODS:
            values = [scores[method][metric] for metric in metric_names]
            cells = [f"{value:.4f}" if value is not None else "NA" for value in values]
            print(f"{method:<23}" + "".join(f"{cell:>{column_width}}" for cell in cells), file=stream)

        deltas = []
        for metric in metric_names:
            first = scores["tfidf"][metric]
            second = scores["sentence_transformers"][metric]
            delta = second - first if second is not None and first is not None else None
            deltas.append(f"{delta:+.4f}" if delta is not None else "NA")
            if metric == "ndcg@10" and delta:
                gaps.append((query_id, delta))
        print(f"{'Разница':<23}" + "".join(f"{cell:>{column_width}}" for cell in deltas), file=stream)

    print("\nНаибольшее преимущество по nDCG@10, до трёх запросов на метод.", file=stream)
    for method, direction in zip(METHODS, (-1, 1)):
        winners = [(query_id, delta) for query_id, delta in gaps if delta * direction > 0]
        winners.sort(key=lambda item: abs(item[1]), reverse=True)
        print(method, file=stream)
        if not winners:
            print("  Запросов с преимуществом нет.", file=stream)
        for query_id, delta in winners[:3]:
            tfidf, semantic = rankings[query_id]
            tfidf_labels = " ".join(str(label) for _, label in tfidf[:10])
            semantic_labels = " ".join(str(label) for _, label in semantic[:10])
            print(f"  Запрос {query_id}, разница {delta:+.4f}", file=stream)
            print(f"  Оценки по рангам 1–10: TF-IDF [{tfidf_labels}], ST [{semantic_labels}]", file=stream)

    print_statistical_comparison(rankings, per_query, stream)


def print_failure_examples(
    rankings: dict[str, tuple[Ranking, Ranking]], stream: TextIO | None = None
) -> None:
    """Вывести до десяти разных пар для ручного разбора без идентификаторов случаев."""
    groups = {(method, label): [] for label in (0, 2) for method in METHODS}
    for query_id, (tfidf, semantic) in rankings.items():
        tfidf_ranks = {case_id: rank for rank, (case_id, _) in enumerate(tfidf, 1)}
        semantic_ranks = {case_id: rank for rank, (case_id, _) in enumerate(semantic, 1)}
        for case_id, label in dict(tfidf + semantic).items():
            first = tfidf_ranks.get(case_id)
            second = semantic_ranks.get(case_id)
            for method, own, other in (
                ("tfidf", first, second),
                ("sentence_transformers", second, first),
            ):
                if label == 0 and own is not None and own <= 5:
                    groups[(method, label)].append((own, query_id, case_id, first, second))
                elif label == 2 and (own is None or own > 10):
                    priority = other if other is not None else POOL_DEPTH + 1
                    groups[(method, label)].append((priority, query_id, case_id, first, second))

    ordered_groups = []
    for (method, label), entries in groups.items():
        entries.sort(key=lambda entry: entry[0])
        ordered_groups.append([
            (method, label, query_id, case_id, first, second)
            for _, query_id, case_id, first, second in entries
        ])
    candidates = [
        item for batch in zip_longest(*ordered_groups) for item in batch if item is not None
    ]

    print("\nПримеры для разбора ошибок. «—» означает отсутствие в top-20 метода.", file=stream)
    seen_pairs = set()
    seen_queries = set()
    for require_new_query in (True, False):
        for method, label, query_id, case_id, first, second in candidates:
            pair = (query_id, case_id)
            if pair in seen_pairs or (require_new_query and query_id in seen_queries):
                continue
            seen_pairs.add(pair)
            seen_queries.add(query_id)
            symptom = "нерелевантный результат в top-5" if label == 0 else "близкий случай вне top-10"
            print(
                f"  {len(seen_pairs)}. Запрос {query_id}, {method}: {symptom}, оценка {label}. "
                f"Ранги TF-IDF {first or '—'}, ST {second or '—'}.",
                file=stream,
            )
            if len(seen_pairs) == 10:
                return
    print(f"  Под выбранные критерии подошло {len(seen_pairs)} уникальных пар.", file=stream)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Сравнить две размеченные поисковые выдачи.")
    parser.add_argument("--tfidf", type=Path, default=LABELED_PATHS[0], metavar="CSV")
    parser.add_argument("--sentence-transformers", type=Path, default=LABELED_PATHS[1], metavar="CSV")
    args = parser.parse_args(argv)
    try:
        rankings = load_labeled_rankings(args.tfidf, args.sentence_transformers)
        REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=REPORT_PATH.parent) as temporary_dir:
            temporary_report = Path(temporary_dir) / REPORT_PATH.name
            with temporary_report.open("w", encoding="utf-8") as stream:
                print_metric_report(rankings, stream)
                print_failure_examples(rankings, stream)
            temporary_report.replace(REPORT_PATH)
    except (OSError, UnicodeError, csv.Error):
        print("Ошибка чтения CSV или записи отчёта. Проверьте пути и кодировку.", file=sys.stderr)
        return 1
    except (AnnotationError, ValueError) as error:
        print(f"Ошибка проверки разметки: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
