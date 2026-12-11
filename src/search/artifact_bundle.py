"""Публикация рабочих поисковых комплектов и проверка их контрольных сумм."""

import json
import re
from importlib.metadata import version
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
from uuid import uuid4

from src.common.artifact_source import artifact_write_lock, verify_artifact_file
from src.common.dataset_versioning import calculate_sha256

from .corpus import SearchCorpus
from .encoder import EncoderPackage
from .index_builders import (
    TFIDF_PARAMETERS,
    build_faiss,
    build_tfidf,
    describe_faiss,
    describe_tfidf,
    read_working_faiss,
    validate_tfidf,
)
from .model_loader import FOLDER_CORPUS, FOLDER_FAISS, FOLDER_FAISS_METADATA, FOLDER_TFIDF, SearchLoadError


BUNDLE_SCHEMA_VERSION = 2
CURRENT_FILE = "current.json"
MANIFEST_FILE = "manifest.json"
METHOD_FILES = {
    "tfidf": (FOLDER_TFIDF,),
    "sentence_transformers": (FOLDER_FAISS, FOLDER_FAISS_METADATA),
}


def read_current_bundle(root: Path, mode: str) -> tuple[Path, dict]:
    pointer = json.loads((root / CURRENT_FILE).read_text(encoding="utf-8"))
    if not isinstance(pointer, dict):
        raise ValueError("Некорректный указатель поискового комплекта.")
    pointer_mode = pointer.get("mode")
    if pointer_mode in ("demo", "medical") and pointer_mode != mode:
        raise SearchLoadError("Каталог поисковых комплектов предназначен для другого режима.")
    build_id = pointer.get("build_id")
    if (
        pointer_mode != mode
        or not isinstance(build_id, str)
        or not re.fullmatch(r"[a-f0-9]{32}", build_id)
    ):
        raise ValueError("Некорректный идентификатор поискового комплекта.")
    manifest_name = f"builds/{build_id}/{MANIFEST_FILE}"
    manifest_path = verify_artifact_file(
        root, manifest_name, {manifest_name: pointer.get("manifest_sha256")},
    )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if (
        not isinstance(manifest, dict)
        or manifest.get("schema_version") != BUNDLE_SCHEMA_VERSION
        or manifest.get("mode") != mode
        or not isinstance(manifest.get("sha256"), dict)
        or not isinstance(manifest.get("methods"), dict)
        or not isinstance(manifest.get("corpus"), dict)
    ):
        raise ValueError("Некорректный манифест поискового комплекта.")
    return manifest_path.parent, manifest


def prepare_tfidf_bundle(
    corpus: SearchCorpus,
    root: Path,
    *,
    prepared_root: Path | None = None,
    parameters: dict | None = None,
    force: bool = False,
) -> tuple[Path, bool]:
    """Готовит TF-IDF и сохраняет совместимый FAISS, если он уже опубликован."""
    return prepare_search_bundle(
        corpus, root, methods=("tfidf",), prepared_root=prepared_root,
        tfidf_parameters=parameters, force=force,
    )


def prepare_search_bundle(
    corpus: SearchCorpus,
    root: Path,
    *,
    methods: tuple[str, ...],
    prepared_root: Path | None = None,
    tfidf_parameters: dict | None = None,
    encoder_package: EncoderPackage | None = None,
    force: bool = False,
) -> tuple[Path, bool]:
    """Проверяет и публикует выбранные методы в доверенном локальном каталоге."""
    prepared_path = None
    if corpus.mode == "medical" and corpus.generated_csv is not None:
        if prepared_root is None:
            raise SearchLoadError("Укажите выходной каталог для подготовленного медицинского корпуса.")
        prepared_path = prepared_root / corpus.csv_filename

    requested = {}
    if "tfidf" in methods:
        from sklearn.feature_extraction.text import TfidfVectorizer

        vectorizer = TfidfVectorizer(**(TFIDF_PARAMETERS | (tfidf_parameters or {})))
        requested["tfidf"] = describe_tfidf(vectorizer, corpus)
    if "sentence_transformers" in methods:
        if encoder_package is None:
            raise SearchLoadError("Для построения FAISS нужен локальный комплект энкодера.")
        requested["sentence_transformers"] = describe_faiss(corpus, encoder_package)
    if not requested or set(methods) != requested.keys():
        raise SearchLoadError("Выберите TF-IDF или Sentence Transformers.")

    root.mkdir(parents=True, exist_ok=True)
    try:
        with artifact_write_lock(root / ".prepare.lock"):
            return _prepare_bundle(
                corpus, root, prepared_path, requested, tfidf_parameters, encoder_package, force,
            )
    except FileExistsError:
        raise SearchLoadError("Каталог занят другой подготовкой. Проверьте состояние сборки.") from None


def _prepare_bundle(corpus, root, prepared_path, requested, tfidf_parameters, encoder_package, force):
    corpus_metadata = {
        "filename": corpus.csv_filename,
        "dataset_version_sha256": corpus.dataset_version_sha256,
        "case_count": len(corpus.case_ids),
        "case_ids": list(corpus.case_ids),
    }
    inputs = {
        "source_sha256": corpus.source_sha256,
        "formation": corpus.formation,
        "versions": {"pandas": version("pandas")},
    }
    if corpus.formation["input"] == "raw_tables":
        inputs["versions"]["openpyxl"] = version("openpyxl")
    current_path, current, reusable = _find_reusable(root, corpus, corpus_metadata, requested, force)
    if current_path is not None and requested.keys() <= reusable and current.get("inputs") == inputs:
        try:
            if corpus.mode == "demo":
                verify_artifact_file(current_path, FOLDER_CORPUS, current["sha256"])
                if current["sha256"][FOLDER_CORPUS] != corpus.dataset_version_sha256:
                    raise ValueError("SHA-256 синтетического корпуса отличается от манифеста.")
            _save_prepared_corpus(corpus, prepared_path)
        except (OSError, ValueError):
            pass
        else:
            return current_path, False

    with TemporaryDirectory(prefix=".prepare-", dir=root) as temp_dir:
        staging = Path(temp_dir)
        bundle = staging / "bundle"
        bundle.mkdir()
        checksums = {}
        build_methods = {}
        for method, files in METHOD_FILES.items():
            if method in reusable:
                for name in files:
                    old_file = verify_artifact_file(current_path, name, current["sha256"])
                    copyfile(old_file, bundle / name)
                    checksums[name] = current["sha256"][name]
                    verify_artifact_file(bundle, name, checksums)
                build_methods[method] = current["methods"][method]
            elif method in requested:
                if method == "tfidf":
                    build_tfidf(corpus, bundle / FOLDER_TFIDF, parameters=tfidf_parameters)
                else:
                    build_faiss(corpus, bundle, encoder_package)
                checksums.update({name: calculate_sha256(bundle / name) for name in files})
                build_methods[method] = requested[method]
                _validate_method(bundle, method, corpus, requested[method], checksums)

        if corpus.mode == "demo":
            (bundle / FOLDER_CORPUS).write_bytes(corpus.generated_csv)
            checksums[FOLDER_CORPUS] = calculate_sha256(bundle / FOLDER_CORPUS)
            if checksums[FOLDER_CORPUS] != corpus.dataset_version_sha256:
                raise SearchLoadError("SHA-256 записанного корпуса отличается от исходного.")

        manifest_path = bundle / MANIFEST_FILE
        _write_json(manifest_path, {
            "schema_version": BUNDLE_SCHEMA_VERSION,
            "mode": corpus.mode,
            "inputs": inputs,
            "corpus": corpus_metadata,
            "methods": build_methods,
            "sha256": checksums,
        })
        _save_prepared_corpus(corpus, prepared_path)

        build_id = uuid4().hex
        pointer = staging / CURRENT_FILE
        _write_json(pointer, {
            "build_id": build_id,
            "mode": corpus.mode,
            "manifest_sha256": calculate_sha256(manifest_path),
        })
        destination = root / "builds" / build_id
        if destination.parent.is_symlink() or destination.parent.is_junction():
            raise SearchLoadError("Каталог версий поиска перенаправлен.")
        destination.parent.mkdir(exist_ok=True)
        bundle.rename(destination)
        pointer.replace(root / CURRENT_FILE)
        return destination, True


def _find_reusable(root, corpus, corpus_metadata, requested, force):
    try:
        path, manifest = read_current_bundle(root, corpus.mode)
    except (OSError, ValueError):
        return None, None, set()
    if manifest["corpus"] != corpus_metadata:
        return None, None, set()

    reusable = set()
    for method, files in METHOD_FILES.items():
        configuration = manifest["methods"].get(method)
        if not isinstance(configuration, dict) or configuration.get("text_processing") != corpus.text_processing:
            continue
        if method in requested and (force or configuration != requested[method]):
            continue
        try:
            if method in requested:
                _validate_method(path, method, corpus, configuration, manifest["sha256"])
            else:
                for name in files:
                    verify_artifact_file(path, name, manifest["sha256"])
        except (OSError, ValueError, SearchLoadError):
            continue
        reusable.add(method)
    return path, manifest, reusable


def verify_bundle_corpus(corpus: SearchCorpus, metadata: dict) -> None:
    if corpus.dataset_version_sha256 != metadata.get("dataset_version_sha256"):
        raise SearchLoadError("SHA-256 корпуса отличается от версии в манифесте.")
    if metadata.get("case_count") != len(corpus.case_ids) or metadata.get("case_ids") != list(corpus.case_ids):
        raise SearchLoadError("Число или порядок случаев отличается от манифеста.")


def validate_bundle_method(
    path: Path, manifest: dict, method: str, corpus: SearchCorpus,
    *, encoder_package: EncoderPackage | None = None,
):
    configuration = manifest["methods"].get(method)
    if not isinstance(configuration, dict):
        raise SearchLoadError(f"В текущем комплекте отсутствует индекс {method}.")
    if method == "sentence_transformers" and (
        encoder_package is None or describe_faiss(corpus, encoder_package) != configuration
    ):
        raise SearchLoadError("Конфигурация FAISS отличается от параметров локального энкодера.")
    return _validate_method(path, method, corpus, configuration, manifest["sha256"])


def _validate_method(path, method, corpus, configuration, checksums):
    for name in METHOD_FILES[method]:
        verify_artifact_file(path, name, checksums)
    if method == "tfidf":
        return validate_tfidf(
            path / FOLDER_TFIDF, corpus, configuration, expected_sha256=checksums[FOLDER_TFIDF],
        )
    return read_working_faiss(path, corpus, configuration, checksums)


def _save_prepared_corpus(corpus: SearchCorpus, destination: Path | None) -> None:
    if destination is None:
        return

    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        if calculate_sha256(destination) != corpus.dataset_version_sha256:
            raise SearchLoadError("Контрольная сумма сохранённой версии корпуса отличается от ожидаемой.")
        return

    with TemporaryDirectory(prefix=".corpus-", dir=destination.parent) as temp_dir:
        staged = Path(temp_dir) / destination.name
        staged.write_bytes(corpus.generated_csv)
        if calculate_sha256(staged) != corpus.dataset_version_sha256:
            raise SearchLoadError("SHA-256 записанного корпуса отличается от исходного.")
        staged.replace(destination)


def _write_json(path: Path, content: dict) -> None:
    path.write_text(json.dumps(content, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
