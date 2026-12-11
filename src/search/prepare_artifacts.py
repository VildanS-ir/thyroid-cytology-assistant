"""Подготовка и проверка локальных комплектов поиска."""

import argparse
import sys
from pathlib import Path

from src.common.artifact_source import DEMO_ARTIFACT_ROOT
from src.common.classification_bundle import ClassificationBundleError, install_classification_bundle

from .artifact_bundle import METHOD_FILES, prepare_search_bundle
from .corpus import SearchCorpus, load_demo_corpus, load_medical_corpus
from .encoder import load_package_encoder, prepare_encoder
from .model_loader import (
    DEFAULT_ENCODER_ROOT,
    DEFAULT_PREPARED_ROOT,
    MEDICAL_ARTIFACT_ROOT,
    SearchLoadError,
    get_runtime_bundle,
    get_search_bundle_root,
    get_search_source,
    load_search_bundle_method,
    search_path_setting,
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("demo", "medical", "all"))
    parser.add_argument("--method", choices=("all", *METHOD_FILES), default="all")
    parser.add_argument("--force", action="store_true", help="Пересобрать выбранные индексы.")
    parser.add_argument("--check", action="store_true", help="Проверить готовый комплект без записи.")
    parser.add_argument("--encoder-only", action="store_true", help="Подготовить или проверить только энкодер.")
    parser.add_argument("--allow-download", action="store_true", help="Разрешить получение энкодера из Hugging Face.")
    medical = parser.add_mutually_exclusive_group()
    medical.add_argument("--medical-corpus", type=Path, help="Подготовленный медицинский CSV.")
    medical.add_argument("--medical-annotated", type=Path, help="Размеченный медицинский master CSV.")
    medical.add_argument("--medical-raw", type=Path, nargs=2, metavar=("TABLE1", "TABLE2"))
    parser.add_argument("--classification-source", type=Path, help="Локальный исходный каталог classification/.")
    parser.add_argument(
        "--sync-classification", action="store_true",
        help="Обновить копию Bethesda. Перед заменой остановите Medical Streamlit.",
    )
    return parser


def _validate_arguments(parser, args, mode: str) -> None:
    medical_input = any((args.medical_corpus, args.medical_annotated, args.medical_raw))
    classification = args.classification_source is not None or args.sync_classification
    if args.encoder_only:
        if args.mode is not None or args.method != "all" or args.force or medical_input or classification:
            parser.error("--encoder-only используется отдельно от подготовки поиска и классификации.")
    elif mode == "demo" and (medical_input or classification):
        parser.error("Медицинские входы и параметры копирования доступны в medical и all.")
    elif mode != "demo" and not args.check and not medical_input:
        parser.error("Для medical и all укажите один медицинский источник явно.")
    if args.allow_download and not args.encoder_only and (mode != "demo" or args.method == "tfidf"):
        parser.error("--allow-download доступен для энкодера и Demo с FAISS.")
    if args.check and (args.force or args.allow_download or args.medical_annotated or args.medical_raw or classification):
        parser.error("--check проверяет готовые файлы. При необходимости укажите --medical-corpus.")
    if mode == "all" and not args.encoder_only and search_path_setting("SEARCH_ARTIFACT_ROOT") is not None:
        parser.error("Для --mode all используйте стандартные раздельные каталоги поиска.")


def check_search_bundle(
    mode: str, methods: tuple[str, ...], *, prepared_csv: Path | None = None,
) -> None:
    """Проверяет корпус, выбранные индексы и локальный энкодер готового комплекта."""
    bundle = get_runtime_bundle(mode, prepared_csv=prepared_csv)
    for method in methods:
        load_search_bundle_method(bundle, method)


def prepare_local_search(
    corpus: SearchCorpus,
    methods: tuple[str, ...],
    *,
    force: bool = False,
    allow_download: bool = False,
) -> tuple[Path, bool]:
    package = None
    if "sentence_transformers" in methods:
        package = prepare_encoder(
            search_path_setting("SEARCH_ENCODER_ROOT", DEFAULT_ENCODER_ROOT),
            allow_download=allow_download and corpus.mode == "demo",
        )
    return prepare_search_bundle(
        corpus, get_search_bundle_root(corpus.mode), methods=methods, force=force,
        prepared_root=search_path_setting("SEARCH_PREPARED_ROOT", DEFAULT_PREPARED_ROOT),
        encoder_package=package,
    )


def prepare_medical_classification(source: Path, *, sync: bool) -> int:
    try:
        outcome = install_classification_bundle(
            source, MEDICAL_ARTIFACT_ROOT / "classification", sync=sync,
        )
    except ClassificationBundleError as error:
        print(f"Bethesda: {error}", file=sys.stderr)
        return int(sync)
    messages = {
        "missing": "Исходный комплект Bethesda отсутствует. Поиск подготовлен.",
        "needs_sync": "Исходный комплект Bethesda отличается. Для обновления используйте --sync-classification.",
        "current": "Комплект Bethesda актуален.",
        "installed": "Комплект Bethesda скопирован.",
        "synced": "Комплект Bethesda обновлён. Предыдущая копия сохранена.",
    }
    print(messages[outcome], file=sys.stderr if outcome in {"missing", "needs_sync"} else sys.stdout)
    return int(sync and outcome == "missing")


def main(argv: list[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    try:
        mode = "demo" if args.encoder_only else args.mode or get_search_source()
        _validate_arguments(parser, args, mode)
        if args.encoder_only:
            root = search_path_setting("SEARCH_ENCODER_ROOT", DEFAULT_ENCODER_ROOT)
            package = prepare_encoder(root, allow_download=args.allow_download)
            load_package_encoder(package)
            print("Локальный энкодер проверен.")
            return 0

        modes = ("demo", "medical") if mode == "all" else (mode,)
        methods = tuple(METHOD_FILES) if args.method == "all" else (args.method,)
        if args.check:
            for name in modes:
                check_search_bundle(name, methods, prepared_csv=args.medical_corpus)
                print(f"{name}: поисковый комплект готов.")
            return 0

        corpora = {}
        if "medical" in modes:
            corpora["medical"] = load_medical_corpus(
                prepared_csv=args.medical_corpus, annotated_csv=args.medical_annotated,
                raw_tables=tuple(args.medical_raw) if args.medical_raw else None,
            )
        if "demo" in modes:
            corpora["demo"] = load_demo_corpus()
        for name in modes:
            _, changed = prepare_local_search(
                corpora[name], methods, force=args.force, allow_download=args.allow_download,
            )
            status = "поисковый комплект опубликован" if changed else "поисковый комплект уже актуален"
            print(f"{name}: {status}.")
        if "medical" in modes:
            source = args.classification_source or DEMO_ARTIFACT_ROOT / "classification"
            return prepare_medical_classification(source, sync=args.sync_classification)
    except SearchLoadError as error:
        print(error, file=sys.stderr)
        return 1
    except (OSError, ValueError, ImportError, RuntimeError, KeyError):
        print(
            "Не удалось подготовить или проверить поисковый комплект. "
            "Проверьте входные файлы, локальные зависимости и доступ к каталогам.",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
