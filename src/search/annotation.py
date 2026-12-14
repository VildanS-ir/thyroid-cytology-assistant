"""Подготовка слепого пула релевантности и перенос заполненных оценок.

Файлы выдач читаются только при явном запуске команды.
Импорт модуля не выполняет операций ввода-вывода.
"""

import argparse
import csv
import json
import sys
from contextlib import ExitStack
from pathlib import Path

from src.common.dataset_versioning import calculate_sha256


RESULT_COLUMNS = (
    "query_id", "query_description", "rank", "similarity",
    "case_id", "description", "conclusion", "bethesda",
)
POOL_COLUMNS = (
    "query_id", "case_id", "query_description", "description", "manual_relevance",
)
FORMAT_VERSION = 1
SCALE = {
    "0": "нерелевантный результат",
    "1": "частичная похожесть",
    "2": "высокая содержательная похожесть",
}
RESULTS_DIR = (
    Path(__file__).resolve().parents[2] / "data" / "processed" / "search_results"
)
SOURCE_NAMES = (
    "tfidf_30_queries_results.csv",
    "sentence_transformers_30_queries_results.csv",
)
ANNOTATION_DIR = RESULTS_DIR / "annotation"
POOL_PATH = ANNOTATION_DIR / "annotation_pool.csv"
MANIFEST_PATH = ANNOTATION_DIR / "annotation_manifest.json"
LABELED_PATHS = tuple(
    ANNOTATION_DIR / f"{Path(name).stem}_labeled.csv" for name in SOURCE_NAMES
)


class AnnotationError(Exception):
    """Ошибка проверки, сообщение которой не содержит значений из строк."""


def require_absent(paths):
    """Запретить запись при наличии полного или частичного набора файлов."""
    for path in paths:
        if path.exists():
            raise AnnotationError(f"Файл уже существует; перезапись запрещена: {path}")


def read_csv(path, expected_columns):
    """Прочитать все поля как текст, включая идентификаторы, пустые ячейки и 'nan'."""
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream, delimiter=";", strict=True)
        columns = next(reader, None)
        if (
            columns is None
            or len(columns) != len(expected_columns)
            or set(columns) != set(expected_columns)
        ):
            raise AnnotationError(f"Неверный набор колонок: {path}")
        rows = []
        for fields in reader:
            if len(fields) != len(columns):
                raise AnnotationError(f"Неверное число полей в строке CSV: {path}")
            rows.append(dict(zip(columns, fields)))
    return columns, rows


def pair(row):
    return row["query_id"], row["case_id"]


def load_sources():
    """Проверить обе выдачи и объединить их только по парам идентификаторов."""
    sources = []
    fingerprints = []
    query_texts = {}
    descriptions = {}
    query_sets = []
    union = {}
    for name in SOURCE_NAMES:
        path = RESULTS_DIR / name
        digest = calculate_sha256(path)
        columns, rows = read_csv(path, RESULT_COLUMNS)
        if calculate_sha256(path) != digest:
            raise AnnotationError(f"Исходный файл изменился во время чтения: {path}")
        seen = set()
        queries = set()
        for row in rows:
            for column in ("query_id", "case_id", "query_description", "description"):
                if not row[column].strip():
                    raise AnnotationError(f"Пустые обязательные поля в выдаче: {path}")
            key = pair(row)
            if key in seen:
                raise AnnotationError(f"Повторные пары query_id + case_id: {path}")
            seen.add(key)
            queries.add(row["query_id"])
            for mapping, identifier, text_column in (
                (query_texts, row["query_id"], "query_description"),
                (descriptions, row["case_id"], "description"),
            ):
                text = row[text_column]
                if identifier in mapping and mapping[identifier] != text:
                    raise AnnotationError(
                        f"Несогласованные тексты в исходных выдачах ({text_column})."
                    )
                mapping[identifier] = text
            union[key] = row
        sources.append((columns, rows))
        fingerprints.append({"name": name, "sha256": digest})
        query_sets.append(queries)
    if query_sets[0] != query_sets[1] or len(query_sets[0]) != 30:
        raise AnnotationError("Обе выдачи должны содержать одинаковые 30 query_id.")
    manifest = {
        "format_version": FORMAT_VERSION,
        "sources": fingerprints,
        "query_count": len(query_sets[0]),
        "pair_count": len(union),
        "relevance_scale": SCALE,
    }
    return sources, union, manifest


def write_csv(stream, columns, rows):
    """Записать CSV с разделителем ';' без дополнительного столбца индекса."""
    writer = csv.DictWriter(stream, fieldnames=columns, delimiter=";")
    writer.writeheader()
    writer.writerows(rows)


def report_sources(sources, union):
    for name, (_, rows) in zip(SOURCE_NAMES, sources):
        print(f"{RESULTS_DIR / name}: строк {len(rows)}")
    overlap = sum(len(rows) for _, rows in sources) - len(union)
    print(f"Совпадающих пар между методами: {overlap}; уникальных пар: {len(union)}")


def prepare():
    require_absent((POOL_PATH, MANIFEST_PATH))
    sources, union, manifest = load_sources()
    pool = [
        {column: "" if column == "manual_relevance" else union[key][column]
         for column in POOL_COLUMNS}
        for key in sorted(union)
    ]
    ANNOTATION_DIR.mkdir(parents=True, exist_ok=True)
    # Режим 'x' запрещает перезапись и файлов, появившихся после проверки.
    # Сбой записи может оставить частичный набор; не удаляем и не перезаписываем его.
    with ExitStack() as stack:
        pool_stream = stack.enter_context(
            POOL_PATH.open("x", encoding="utf-8-sig", newline="")
        )
        manifest_stream = stack.enter_context(
            MANIFEST_PATH.open("x", encoding="utf-8")
        )
        write_csv(pool_stream, POOL_COLUMNS, pool)
        json.dump(manifest, manifest_stream, ensure_ascii=False, indent=2)
        manifest_stream.write("\n")
    report_sources(sources, union)
    print(f"Запросов: {manifest['query_count']}; пустых оценок: {len(pool)}")
    print(f"Созданы: {POOL_PATH}\n{MANIFEST_PATH}")


def apply():
    require_absent(LABELED_PATHS)
    with MANIFEST_PATH.open("r", encoding="utf-8") as stream:
        manifest = json.load(stream)
    sources, union, expected_manifest = load_sources()
    if manifest != expected_manifest:
        raise AnnotationError(
            "Manifest не соответствует формату, SHA256 исходных выдач, "
            "числу запросов/пар или шкале."
        )
    _, pool = read_csv(POOL_PATH, POOL_COLUMNS)
    labels = {}
    missing_labels = 0
    for row in pool:
        key = pair(row)
        if key in labels:
            raise AnnotationError("В пуле есть повторные пары query_id + case_id.")
        if key not in union:
            raise AnnotationError("В пуле есть пары, отсутствующие в исходных выдачах.")
        if any(row[column] != union[key][column]
               for column in ("query_description", "description")):
            raise AnnotationError("В пуле изменены тексты запросов или описаний.")
        label = row["manual_relevance"]
        if not label.strip():
            missing_labels += 1
        elif label not in SCALE:
            raise AnnotationError("manual_relevance допускает только 0, 1, 2 или пустое значение.")
        labels[key] = label
    missing_pairs = len(union.keys() - labels.keys())
    if missing_pairs:
        raise AnnotationError(f"В пуле отсутствуют пары: {missing_pairs}.")
    if missing_labels:
        raise AnnotationError(
            f"Пустых оценок: {missing_labels}. Требуется полная разметка; файлы не созданы."
        )
    # Все проверки завершаются до открытия выходных файлов.
    with ExitStack() as stack:
        streams = [
            stack.enter_context(path.open("x", encoding="utf-8-sig", newline=""))
            for path in LABELED_PATHS
        ]
        for stream, (columns, rows) in zip(streams, sources):
            labeled_rows = (
                {**row, "manual_relevance": labels[pair(row)]} for row in rows
            )
            write_csv(stream, [*columns, "manual_relevance"], labeled_rows)
    report_sources(sources, union)
    for label in SCALE:
        print(f"Оценка {label}: {sum(value == label for value in labels.values())}")
    for path in LABELED_PATHS:
        print(f"Создан: {path}")


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Общий пул ручной разметки двух поисковых выдач (30 запросов).",
        epilog="CSV: разделитель ';', UTF-8 с BOM. Существующие файлы не перезаписываются.",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("prepare", help="создать пул с пустыми оценками и manifest")
    commands.add_parser("apply", help="перенести полную разметку в копии исходных выдач")
    args = parser.parse_args(argv)
    try:
        if args.command == "prepare":
            prepare()
        else:
            apply()
    except AnnotationError as error:
        print(f"Ошибка: {error}", file=sys.stderr)
        return 1
    except (OSError, UnicodeError, csv.Error, ValueError, RecursionError):
        # Подробности ошибок разбора и ОС могут содержать медицинские тексты; не выводим их.
        print(
            "Ошибка чтения или записи файлов. Проверьте пути, доступ, UTF-8, CSV/JSON. "
            "При сбое записи возможен частичный набор файлов; автоматической очистки нет.",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
