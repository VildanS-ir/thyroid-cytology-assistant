import builtins
import csv
from pathlib import Path

import pytest

from src.common.artifact_source import artifact_write_lock
from src.common.dataset_versioning import calculate_sha256
from src.search import find_similar_cases, model_loader, prepare_artifacts
from src.search.artifact_bundle import METHOD_FILES, prepare_search_bundle, prepare_tfidf_bundle, read_current_bundle
from src.search.corpus import load_demo_corpus, load_medical_corpus


def test_tfidf_from_scratch_without_mlflow(demo_source, no_network, monkeypatch):
    real_import = builtins.__import__

    def without_mlflow(name, *args, **kwargs):
        if name.split(".")[0] == "mlflow":
            pytest.fail("TF-IDF preparation imported MLflow")
        return real_import(name, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(builtins, "__import__", without_mlflow)
        assert prepare_artifacts.main(["--mode", "demo", "--method", "tfidf"]) == 0

    bundle, manifest = read_current_bundle(model_loader.get_search_bundle_root("demo"), "demo")
    vectorizer, matrix, cases = model_loader.load_tfidf_index("demo")
    assert matrix.shape == (len(cases), len(vectorizer.vocabulary_))
    assert manifest["corpus"]["case_ids"] == ["demo-0001", "demo-0002", "demo-0003"]
    assert manifest["corpus"]["dataset_version_sha256"] == calculate_sha256(bundle / "corpus.csv")
    assert "red apple" in vectorizer.vocabulary_
    assert "display" not in vectorizer.vocabulary_
    assert prepare_artifacts.main(["--mode", "demo", "--method", "tfidf", "--check"]) == 0


def test_repeated_build_and_force(demo_source, fake_encoder):
    package, stub = fake_encoder
    corpus = load_demo_corpus(demo_source)
    root = model_loader.get_search_bundle_root("demo")
    methods = tuple(METHOD_FILES)
    first, changed = prepare_search_bundle(corpus, root, methods=methods, encoder_package=package)
    assert changed
    assert stub.passes == 1
    assert prepare_search_bundle(corpus, root, methods=methods, encoder_package=package) == (first, False)
    assert stub.passes == 1

    forced, changed = prepare_tfidf_bundle(corpus, root, force=True)
    assert changed and forced != first
    assert stub.passes == 1
    assert (forced / "sentence_transformers.faiss").read_bytes() == (first / "sentence_transformers.faiss").read_bytes()
    assert first.is_dir()


def test_changed_tfidf_config_reuses_faiss(demo_source, fake_encoder):
    package, stub = fake_encoder
    corpus = load_demo_corpus(demo_source)
    root = model_loader.get_search_bundle_root("demo")
    methods = tuple(METHOD_FILES)
    first, _ = prepare_search_bundle(corpus, root, methods=methods, encoder_package=package)
    second, changed = prepare_search_bundle(
        corpus, root, methods=methods, encoder_package=package, tfidf_parameters={"ngram_range": (1, 1)},
    )
    assert changed and second != first
    assert stub.passes == 1
    _, manifest = read_current_bundle(root, "demo")
    assert manifest["methods"]["tfidf"]["parameters"]["ngram_range"] == [1, 1]


def test_changed_encoding_config_reuses_tfidf(demo_source, fake_encoder, monkeypatch):
    from src.search import index_builders

    package, stub = fake_encoder
    corpus = load_demo_corpus(demo_source)
    root = model_loader.get_search_bundle_root("demo")
    methods = tuple(METHOD_FILES)
    first, _ = prepare_search_bundle(corpus, root, methods=methods, encoder_package=package)
    monkeypatch.setattr(index_builders, "FAISS_SEED", index_builders.FAISS_SEED + 1)
    second, changed = prepare_search_bundle(corpus, root, methods=methods, encoder_package=package)
    assert changed and second != first
    assert stub.passes == 2
    assert calculate_sha256(first / "tfidf_index.joblib") == calculate_sha256(second / "tfidf_index.joblib")


def test_demo_and_medical_do_not_need_search_files_from_other_mode(workdir, demo_source, write_corpus, no_network):
    medical_path = write_corpus(workdir / "prepared-input.csv", ["winter snow", "summer sun"])
    medical_root = model_loader.get_search_bundle_root("medical")
    demo_root = model_loader.get_search_bundle_root("demo")
    assert prepare_artifacts.main(["--mode", "medical", "--method", "tfidf", "--medical-corpus", str(medical_path)]) == 0
    assert not demo_root.exists()
    medical_pointer = (medical_root / "current.json").read_bytes()
    assert prepare_artifacts.main(["--mode", "demo", "--method", "tfidf"]) == 0
    assert (medical_root / "current.json").read_bytes() == medical_pointer
    vectorizer, _, _ = model_loader.load_tfidf_index("demo")
    medical = model_loader.get_runtime_bundle("medical", prepared_csv=medical_path)
    medical_vectorizer, _, _ = model_loader.load_search_bundle_method(medical, "tfidf")
    assert "snow" not in vectorizer.vocabulary_
    assert "apple" not in medical_vectorizer.vocabulary_


def test_all_requires_explicit_medical_input(workdir):
    with pytest.raises(SystemExit) as failure:
        prepare_artifacts.main(["--mode", "all", "--method", "tfidf"])
    assert failure.value.code != 0
    assert not model_loader.get_search_bundle_root("demo").exists()
    assert not model_loader.get_search_bundle_root("medical").exists()


def test_updated_master_rebuilds_despite_existing_prepared_csv(workdir):
    def write_master(path, description):
        fields = (
            "case_id", "source_table", "source_row", "description", "conclusion", "bethesda",
            "duplicate_group", "duplicate_type", "needs_review", "target_leakage",
        )
        with path.open("w", encoding="utf-8-sig", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(fields)
            writer.writerow(("test-case", "fixture", 1, description, "", "II", "", "", False, False))

    master = workdir / "master.csv"
    prepared = workdir / "prepared"
    root = model_loader.get_search_bundle_root("medical")
    write_master(master, "winter snow")
    first = load_medical_corpus(annotated_csv=master)
    first_build, _ = prepare_tfidf_bundle(first, root, prepared_root=prepared)
    write_master(master, "bright sunshine")
    second = load_medical_corpus(annotated_csv=master)
    second_build, changed = prepare_tfidf_bundle(second, root, prepared_root=prepared)
    assert changed and second_build != first_build
    assert first.source_sha256 != second.source_sha256
    assert (prepared / first.csv_filename).exists()
    assert (prepared / second.csv_filename).exists()
    hits = find_similar_cases("bright sunshine", source="medical")
    assert hits["description"].tolist() == ["bright sunshine"]


def test_failure_at_publication_preserves_previous_build(demo_source, monkeypatch):
    corpus = load_demo_corpus(demo_source)
    root = model_loader.get_search_bundle_root("demo")
    first, _ = prepare_tfidf_bundle(corpus, root)
    real_replace = Path.replace

    def fail_pointer_replace(path, target):
        if Path(target) == root / "current.json":
            raise OSError("simulated failure before pointer publication")
        return real_replace(path, target)

    monkeypatch.setattr(Path, "replace", fail_pointer_replace)
    with pytest.raises(OSError, match="simulated failure"):
        prepare_tfidf_bundle(corpus, root, force=True)
    current, _ = read_current_bundle(root, "demo")
    assert current == first
    assert not (root / ".prepare.lock").exists()


def test_concurrent_publication_stops_at_writer_lock(demo_source):
    root = model_loader.get_search_bundle_root("demo")
    root.mkdir(parents=True)
    corpus = load_demo_corpus(demo_source)
    with artifact_write_lock(root / ".prepare.lock"):
        with pytest.raises(model_loader.SearchLoadError, match="занят"):
            prepare_tfidf_bundle(corpus, root)
        assert not (root / "current.json").exists()


def test_encode_with_invalid_norm_leaves_current_build(demo_source, fake_encoder, monkeypatch):
    package, stub = fake_encoder
    root = model_loader.get_search_bundle_root("demo")
    corpus = load_demo_corpus(demo_source)
    first, _ = prepare_tfidf_bundle(corpus, root)
    real_encode = stub.encode
    monkeypatch.setattr(stub, "encode", lambda *args, **kwargs: real_encode(*args, **kwargs) * 2)
    with pytest.raises(model_loader.SearchLoadError, match="Энкодер"):
        prepare_search_bundle(corpus, root, methods=("sentence_transformers",), encoder_package=package)
    assert read_current_bundle(root, "demo")[0] == first
