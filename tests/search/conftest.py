import csv
import json
import socket

import numpy as np
import pytest

from src.common.dataset_versioning import calculate_sha256
from src.search import encoder, model_loader, prepare_artifacts
from src.search.corpus import load_demo_corpus


@pytest.fixture
def workdir(tmp_path, monkeypatch):
    demo = tmp_path / "demo" / "v1"
    medical = tmp_path / "medical" / "v1"
    monkeypatch.setattr(model_loader, "DEMO_SEARCH_ROOT", demo / "search")
    monkeypatch.setattr(model_loader, "MEDICAL_ARTIFACT_ROOT", medical)
    monkeypatch.setattr(prepare_artifacts, "DEMO_ARTIFACT_ROOT", demo)
    monkeypatch.setattr(prepare_artifacts, "MEDICAL_ARTIFACT_ROOT", medical)
    monkeypatch.setenv("SEARCH_ENCODER_ROOT", str(tmp_path / "encoder"))
    monkeypatch.setenv("SEARCH_PREPARED_ROOT", str(tmp_path / "prepared"))
    monkeypatch.setenv("SEARCH_SOURCE", "demo")
    monkeypatch.setenv("ARTIFACT_ROOT", str(demo))
    monkeypatch.setenv("ARTIFACT_SOURCE", "folder")
    monkeypatch.delenv("SEARCH_CORPUS_PATH", raising=False)
    monkeypatch.delenv("SEARCH_ARTIFACT_ROOT", raising=False)
    return tmp_path


@pytest.fixture
def write_corpus():
    def write(path, descriptions):
        with path.open("w", encoding="utf-8-sig", newline="") as output:
            writer = csv.writer(output, delimiter=";")
            writer.writerow(("case_id", "description", "bethesda", "conclusion"))
            for position, description in enumerate(descriptions, start=1):
                writer.writerow((f"test-{position:02d}", description, "II", "display-only"))
        return path

    return write


@pytest.fixture
def demo_source(workdir, write_corpus, monkeypatch):
    source = write_corpus(workdir / "synthetic.csv", ["red apple", "green pear", "yellow lemon"])
    monkeypatch.setattr(prepare_artifacts, "load_demo_corpus", lambda: load_demo_corpus(source))
    return source


@pytest.fixture
def no_network(monkeypatch):
    def reject(*args, **kwargs):
        pytest.fail("The local search attempted network access")

    monkeypatch.setattr(socket.socket, "connect", reject)
    monkeypatch.setattr(socket.socket, "connect_ex", reject)
    monkeypatch.setattr(socket, "create_connection", reject)


@pytest.fixture
def fake_encoder(workdir, monkeypatch):
    root = workdir / "encoder"
    package = root / model_loader.ENCODER_REVISION
    model_path = package / "model"
    checksums = {}
    for name in encoder.ENCODER_FILES:
        path = model_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"Test file for {name}", encoding="utf-8")
        checksums[name] = calculate_sha256(path)
    manifest = {
        "schema_version": 1,
        "model_name": model_loader.SENTENCE_TRANSFORMER_NAME,
        "model_revision": model_loader.ENCODER_REVISION,
        "embedding_dimension": 3,
        "max_seq_length": 128,
        "sha256": checksums,
    }
    (package / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    class FakeEncoder:
        max_seq_length = 128

        def __init__(self):
            self.passes = 0

        def get_embedding_dimension(self):
            return 3

        def encode(self, texts, *, normalize_embeddings, convert_to_numpy, show_progress_bar, batch_size=None):
            assert normalize_embeddings and convert_to_numpy and not show_progress_bar
            assert batch_size in (None, 32)
            self.passes += 1
            basis = np.eye(3, dtype=np.float32)
            positions = {"apple": 0, "red": 0, "pear": 1, "green": 1}
            return np.stack([basis[positions.get(text.lower().split()[0], 2)] for text in texts])

    stub = FakeEncoder()

    def load(revision, *, encoder_path, encoder_checksums):
        assert revision == model_loader.ENCODER_REVISION
        assert encoder_path.resolve() == model_path.resolve()
        assert len(encoder_checksums) == len(checksums)
        return stub

    monkeypatch.setattr(encoder, "load_encoder", load)
    return encoder.read_encoder_package(root), stub
