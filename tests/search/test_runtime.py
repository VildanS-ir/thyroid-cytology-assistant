import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from src.common.dataset_versioning import calculate_sha256
from src.search import SearchLoadError, find_similar_cases, model_loader
from src.search.artifact_bundle import METHOD_FILES, prepare_search_bundle, prepare_tfidf_bundle
from src.search.corpus import load_demo_corpus
from src.search.encoder import read_encoder_package


def _update_manifest(bundle, mutate):
    manifest_path = bundle / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    mutate(manifest)
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    pointer_path = bundle.parent.parent / "current.json"
    pointer = json.loads(pointer_path.read_text(encoding="utf-8"))
    pointer["manifest_sha256"] = calculate_sha256(manifest_path)
    pointer_path.write_text(json.dumps(pointer), encoding="utf-8")


@pytest.mark.parametrize("method", tuple(METHOD_FILES))
def test_search_offline_and_top_k(demo_source, fake_encoder, no_network, method):
    package, _ = fake_encoder
    corpus = load_demo_corpus(demo_source)
    root = model_loader.get_search_bundle_root("demo")
    prepare_search_bundle(corpus, root, methods=(method,), encoder_package=package)

    top = find_similar_cases(" red apple ", top_k=1, method=method)
    assert top["description"].tolist() == ["red apple"]
    assert top["rank"].tolist() == [1]
    assert top["similarity"].tolist() == pytest.approx([1.0], abs=1e-6)
    all_cases = find_similar_cases("red apple", top_k=20, method=method)
    assert all_cases["rank"].tolist() == [1, 2, 3]
    assert all_cases["similarity"].is_monotonic_decreasing


def test_tfidf_keeps_corpus_order_for_equal_scores(workdir, write_corpus):
    source = write_corpus(workdir / "ties.csv", ["common first", "common second"])
    prepare_tfidf_bundle(load_demo_corpus(source), model_loader.get_search_bundle_root("demo"))
    results = find_similar_cases("common", top_k=2)
    assert results["description"].tolist() == ["common first", "common second"]
    assert results["similarity"].iloc[0] == pytest.approx(results["similarity"].iloc[1])


@pytest.mark.parametrize("method", tuple(METHOD_FILES))
def test_empty_query_is_rejected_before_loading(workdir, method):
    with pytest.raises(ValueError, match="Введите"):
        find_similar_cases(" \t", method=method)


@pytest.mark.parametrize("top_k", [0, -1, True, 2.5])
def test_invalid_top_k_is_rejected_before_loading(workdir, top_k):
    with pytest.raises(ValueError, match="положительным"):
        find_similar_cases("red apple", top_k=top_k)


def test_missing_bundle_and_missing_index_have_preparation_hint(demo_source):
    with pytest.raises(SearchLoadError, match=r"prepare_artifacts --mode demo"):
        find_similar_cases("red apple")
    prepare_tfidf_bundle(load_demo_corpus(demo_source), model_loader.get_search_bundle_root("demo"))
    with pytest.raises(SearchLoadError, match=r"--method sentence_transformers"):
        find_similar_cases("red apple", method="sentence_transformers")


def test_tfidf_corruption_invalidates_cached_index(demo_source, monkeypatch):
    from src.search import index_builders

    bundle, _ = prepare_tfidf_bundle(load_demo_corpus(demo_source), model_loader.get_search_bundle_root("demo"))
    assert find_similar_cases("red apple", top_k=1)["description"].tolist() == ["red apple"]
    (bundle / "tfidf_index.joblib").write_bytes(b"damaged")

    def reject_load(*args, **kwargs):
        pytest.fail("Corrupt Joblib payload reached deserialization")

    monkeypatch.setattr(index_builders, "read_tfidf_artifact", reject_load)
    with pytest.raises(SearchLoadError, match="prepare_artifacts"):
        find_similar_cases("red apple")


def test_corpus_hash_is_checked_even_after_cache_is_warm(demo_source):
    bundle, _ = prepare_tfidf_bundle(load_demo_corpus(demo_source), model_loader.get_search_bundle_root("demo"))
    assert not find_similar_cases("red apple").empty
    path = bundle / "corpus.csv"
    path.write_bytes(path.read_bytes().replace(b"yellow lemon", b"orange fruit"))
    with pytest.raises(SearchLoadError, match="SHA-256"):
        find_similar_cases("red apple")


def test_case_id_order_is_checked(demo_source):
    bundle, _ = prepare_tfidf_bundle(load_demo_corpus(demo_source), model_loader.get_search_bundle_root("demo"))
    _update_manifest(bundle, lambda manifest: manifest["corpus"]["case_ids"].reverse())
    with pytest.raises(SearchLoadError, match="порядок"):
        find_similar_cases("red apple")


def test_faiss_dimension_is_rejected(demo_source, fake_encoder):
    import faiss

    package, _ = fake_encoder
    root = model_loader.get_search_bundle_root("demo")
    bundle, _ = prepare_search_bundle(
        load_demo_corpus(demo_source), root, methods=("sentence_transformers",), encoder_package=package,
    )
    index_path = bundle / "sentence_transformers.faiss"
    metadata_path = bundle / "sentence_transformers.json"
    wrong_index = faiss.IndexFlatIP(2)
    wrong_index.add(np.array([[1, 0], [0, 1], [1, 0]], dtype=np.float32))
    faiss.write_index(wrong_index, str(index_path))
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata["index_sha256"] = calculate_sha256(index_path)
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")

    def mutate(manifest):
        for path in (index_path, metadata_path):
            manifest["sha256"][path.name] = calculate_sha256(path)

    _update_manifest(bundle, mutate)
    with pytest.raises(SearchLoadError, match="размеры"):
        find_similar_cases("red apple", method="sentence_transformers")


def test_faiss_rejects_replaced_encoder_file(demo_source, fake_encoder):
    package, _ = fake_encoder
    prepare_search_bundle(
        load_demo_corpus(demo_source), model_loader.get_search_bundle_root("demo"),
        methods=("sentence_transformers",), encoder_package=package,
    )
    assert not find_similar_cases("red apple", method="sentence_transformers").empty
    (package.model_path / "tokenizer.json").write_text("wrong tokenizer", encoding="utf-8")
    with pytest.raises(SearchLoadError, match="энкодера"):
        find_similar_cases("red apple", method="sentence_transformers")


def test_encoder_constructor_receives_local_only_settings(workdir, no_network, monkeypatch):
    def create(model_path, **params):
        assert model_path == str(workdir)
        assert params["device"] == "cpu"
        assert params["local_files_only"] is True
        assert params["trust_remote_code"] is False
        return "loaded"

    monkeypatch.setitem(sys.modules, "sentence_transformers", SimpleNamespace(SentenceTransformer=create))
    assert model_loader.open_local_encoder(model_loader.ENCODER_REVISION, encoder_path=workdir) == "loaded"


def test_switching_published_bundle_changes_cached_results(demo_source, write_corpus):
    root = model_loader.get_search_bundle_root("demo")
    prepare_tfidf_bundle(load_demo_corpus(demo_source), root)
    version = model_loader.get_search_bundle_version()
    initial = find_similar_cases("apple", top_k=1)
    assert initial["description"].tolist() == ["red apple"]
    write_corpus(demo_source, ["blue apple", "green pear"])
    prepare_tfidf_bundle(load_demo_corpus(demo_source), root)
    assert version != model_loader.get_search_bundle_version()
    assert find_similar_cases("apple", top_k=1)["description"].tolist() == ["blue apple"]


def test_streamlit_search_when_classification_export_is_missing(demo_source, fake_encoder, no_network):
    from streamlit.testing.v1 import AppTest

    package, _ = fake_encoder
    corpus = load_demo_corpus(demo_source)
    root = model_loader.get_search_bundle_root("demo")
    prepare_search_bundle(corpus, root, methods=tuple(METHOD_FILES), encoder_package=package)
    app = AppTest.from_file(str(model_loader.PROJECT_ROOT / "app.py"), default_timeout=15).run()
    assert app.error
    app.sidebar.radio[0].set_value("Поиск похожих случаев").run()
    assert not app.error
    for method in METHOD_FILES:
        app.selectbox(key="search_method").set_value(method)
        app.text_area(key="search_text").set_value("red apple")
        app.button[0].click().run()
        assert not app.exception
        assert app.session_state["search_submission"]["results"]["description"].iloc[0] == "red apple"
    prepare_search_bundle(corpus, root, methods=tuple(METHOD_FILES), encoder_package=package, force=True)
    app.run()
    assert not app.exception
    assert "search_submission" not in app.session_state


def test_real_pinned_encoder_on_synthetic_corpus(demo_source, no_network, monkeypatch):
    from src.search.encoder import load_package_encoder

    configured = os.environ.get("THYROID_TEST_ENCODER_ROOT", "").strip()
    if not configured:
        pytest.skip("Set THYROID_TEST_ENCODER_ROOT to an authorized local encoder package root")
    root = Path(configured)
    monkeypatch.setenv("SEARCH_ENCODER_ROOT", str(root))
    package = read_encoder_package(root)
    corpus = load_demo_corpus(demo_source)
    prepare_search_bundle(
        corpus, model_loader.get_search_bundle_root("demo"),
        methods=("sentence_transformers",), encoder_package=package,
    )
    results = find_similar_cases("red apple", top_k=3, method="sentence_transformers")
    encoder = load_package_encoder(package)
    vectors = encoder.encode(list(corpus.descriptions), normalize_embeddings=True, convert_to_numpy=True)
    expected = dict(zip(corpus.descriptions, vectors @ vectors[0], strict=True))
    assert results["description"].iloc[0] == "red apple"
    assert results["similarity"].tolist() == pytest.approx(
        [expected[text] for text in results["description"]], abs=1e-5,
    )
