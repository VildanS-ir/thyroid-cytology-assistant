"""Подготовка входа для рабочих поисковых индексов."""

from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
from pathlib import Path

import pandas as pd

from src.common.artifact_source import SYNTHETIC_EXAMPLES_PATH

from .model_loader import (
    FOLDER_CORPUS,
    MEDICAL_TEXT_PROCESSING,
    RESULT_FIELDS,
    SearchLoadError,
    parse_search_corpus,
)


DEMO_TEXT_PROCESSING = {**MEDICAL_TEXT_PROCESSING, "strip_whitespace": True}


@dataclass(frozen=True)
class SearchCorpus:
    mode: str
    descriptions: tuple[str, ...]
    case_ids: tuple[str, ...]
    dataset_version_sha256: str
    source_sha256: dict[str, str]
    formation: dict
    text_processing: dict
    csv_filename: str | None
    generated_csv: bytes | None


def load_demo_corpus(source: Path = SYNTHETIC_EXAMPLES_PATH) -> SearchCorpus:
    """Формирует синтетический корпус с идентификаторами по исходному порядку."""
    try:
        payload = source.read_bytes()
        cases = pd.read_csv(
            BytesIO(payload), sep=";", encoding="utf-8-sig", usecols=RESULT_FIELDS, dtype=str,
        )
    except (OSError, ValueError):
        raise SearchLoadError("Не удалось прочитать исходный синтетический CSV.") from None

    cases["description"] = cases["description"].str.strip()
    cases = cases.loc[cases["description"].notna() & cases["description"].ne("")].copy()
    cases.insert(0, "case_id", [f"demo-{position + 1:04d}" for position in cases.index])
    csv_bytes = cases.to_csv(sep=";", index=False, lineterminator="\n").encode("utf-8-sig")
    search_cases, metadata = parse_search_corpus(csv_bytes, filename=FOLDER_CORPUS)
    return SearchCorpus(
        mode="demo",
        descriptions=tuple(search_cases["description"]),
        case_ids=tuple(metadata["case_ids"]),
        dataset_version_sha256=metadata["dataset_version_sha256"],
        source_sha256={"synthetic_csv": sha256(payload).hexdigest()},
        formation={"input": "synthetic_csv", "case_id": "demo-{source_row:04d}", "row_order": "source"},
        text_processing=DEMO_TEXT_PROCESSING.copy(),
        csv_filename=FOLDER_CORPUS,
        generated_csv=csv_bytes,
    )


def load_medical_corpus(
    *,
    prepared_csv: Path | None = None,
    annotated_csv: Path | None = None,
    raw_tables: tuple[Path, Path] | None = None,
) -> SearchCorpus:
    """Формирует корпус только из явно указанного медицинского источника."""
    if sum(source is not None for source in (prepared_csv, annotated_csv, raw_tables)) != 1:
        raise SearchLoadError("Укажите один источник медицинского корпуса.")

    try:
        if prepared_csv is not None:
            payload = prepared_csv.read_bytes()
            source_sha256 = {"prepared_csv": sha256(payload).hexdigest()}
            formation = {"input": "prepared_csv", "row_order": "source"}
        else:
            payload, source_sha256, formation = _prepare_medical_csv(annotated_csv, raw_tables)
    except (OSError, ValueError, KeyError, TypeError, IndexError):
        raise SearchLoadError("Не удалось подготовить медицинский корпус из указанного источника.") from None

    search_cases, metadata = parse_search_corpus(payload, filename="prepared_dataset.csv")
    dataset_sha256 = metadata["dataset_version_sha256"]
    generated = prepared_csv is None
    return SearchCorpus(
        mode="medical",
        descriptions=tuple(search_cases["description"]),
        case_ids=tuple(metadata["case_ids"]),
        dataset_version_sha256=dataset_sha256,
        source_sha256=source_sha256,
        formation=formation,
        text_processing=MEDICAL_TEXT_PROCESSING.copy(),
        csv_filename=f"prepared_{dataset_sha256}.csv" if generated else None,
        generated_csv=payload if generated else None,
    )


def read_published_corpus(path: Path, mode: str) -> tuple[pd.DataFrame, SearchCorpus]:
    """Читает уже подготовленный корпус без применения правил формирования заново."""
    try:
        payload = path.read_bytes()
    except OSError:
        raise SearchLoadError("Не удалось прочитать подготовленный поисковый корпус.") from None
    cases, metadata = parse_search_corpus(payload, filename="corpus.csv")
    text_processing = DEMO_TEXT_PROCESSING if mode == "demo" else MEDICAL_TEXT_PROCESSING
    return cases, SearchCorpus(
        mode=mode,
        descriptions=tuple(cases["description"]),
        case_ids=tuple(metadata["case_ids"]),
        dataset_version_sha256=metadata["dataset_version_sha256"],
        source_sha256={},
        formation={},
        text_processing=text_processing.copy(),
        csv_filename=path.name,
        generated_csv=None,
    )


def _prepare_medical_csv(annotated_csv, raw_tables):
    from src.common.prepare_dataset import (
        OUTPUT_SEPARATOR,
        RECOGNIZED_DESCRIPTION_MARKERS,
        prepare_annotated_rows,
        read_annotated_dataset,
    )

    if annotated_csv is not None:
        master_bytes = annotated_csv.read_bytes()
        source_sha256 = {}
        input_kind = "annotated_csv"
    else:
        from src.common.annotate_dataset import annotate_tables, load_table_1, load_table_2

        table_1, table_2 = raw_tables
        first_bytes, second_bytes = table_1.read_bytes(), table_2.read_bytes()
        tables = annotate_tables(
            load_table_1(BytesIO(first_bytes)),
            load_table_2(BytesIO(second_bytes)),
            table_1_name=table_1.name,
            table_2_name=table_2.name,
        )
        # Сохраняем те же правила разбора CSV, что при запуске двух старых команд.
        master_bytes = tables.to_csv(index=False, lineterminator="\n").encode("utf-8-sig")
        source_sha256 = {
            "raw_table_1": sha256(first_bytes).hexdigest(),
            "raw_table_2": sha256(second_bytes).hexdigest(),
        }
        input_kind = "raw_tables"

    source_sha256["annotated_csv"] = sha256(master_bytes).hexdigest()
    master = read_annotated_dataset(BytesIO(master_bytes))
    prepared, _, statistics = prepare_annotated_rows(master)
    csv_bytes = prepared.to_csv(
        sep=OUTPUT_SEPARATOR, index=False, lineterminator="\n",
    ).encode("utf-8-sig")
    formation = {
        "input": input_kind,
        "preparation_version": 1,
        "eligibility": {
            "require_description": True,
            "bethesda": ["I", "II", "III", "IV", "V", "VI"],
            "exclude_needs_review": True,
            "exclude_target_leakage": True,
        },
        "duplicate_group": "keep_first",
        "row_order": "source",
        "short_description_percentile": 5,
        "short_description_percentile_method": "nearest_rank",
        "short_description_threshold": statistics["threshold"],
        "short_description_keep_markers": list(RECOGNIZED_DESCRIPTION_MARKERS),
    }
    return csv_bytes, source_sha256, formation
