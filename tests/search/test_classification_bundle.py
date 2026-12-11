import json
from pathlib import Path

import pytest

from src.common.classification_bundle import ClassificationBundleError, install_classification_bundle
from src.common.dataset_versioning import calculate_sha256
from src.search import prepare_artifacts


def _write_export(root, threshold):
    model = root / "logreg"
    details = model / "metadata"
    details.mkdir(parents=True, exist_ok=True)
    (details / "empty").mkdir(exist_ok=True)
    files = {
        "confidence_thresholds.json": json.dumps({"logreg": {"model_name": "Logistic Regression", "threshold": threshold}}),
        "logreg/MLmodel": "flavors: {}\n",
        "logreg/model.skops": "test placeholder",
        "logreg/metadata/README.txt": "extra file",
    }
    for name, value in files.items():
        (root / name).write_text(value, encoding="utf-8")
    checksums = {name: calculate_sha256(root / name) for name in files}
    (root / "export_manifest.json").write_text(json.dumps({"sha256": checksums}), encoding="utf-8")


def test_classification_install_and_controlled_sync(workdir):
    source = workdir / "demo" / "v1" / "classification"
    destination = workdir / "medical" / "v1" / "classification"
    _write_export(source, 0.6)
    old_config = (source / "confidence_thresholds.json").read_bytes()
    assert install_classification_bundle(source, destination) == "installed"
    assert (destination / "logreg" / "metadata" / "README.txt").read_text(encoding="utf-8") == "extra file"
    assert (destination / "logreg" / "metadata" / "empty").is_dir()
    assert install_classification_bundle(source, destination) == "current"

    _write_export(source, 0.7)
    assert install_classification_bundle(source, destination) == "needs_sync"
    assert (destination / "confidence_thresholds.json").read_bytes() == old_config
    assert install_classification_bundle(source, destination, sync=True) == "synced"
    assert (destination / "export_manifest.json").read_bytes() == (source / "export_manifest.json").read_bytes()
    backups = list((destination.parent / ".classification-backups").iterdir())
    assert len(backups) == 1
    assert (backups[0] / "confidence_thresholds.json").read_bytes() == old_config


def test_invalid_export_preserves_active_bethesda_package(workdir):
    source = workdir / "demo" / "v1" / "classification"
    destination = workdir / "medical" / "v1" / "classification"
    _write_export(source, 0.6)
    install_classification_bundle(source, destination)
    saved = (destination / "export_manifest.json").read_bytes()
    (source / "logreg" / "model.skops").write_text("corrupt", encoding="utf-8")
    with pytest.raises(ClassificationBundleError):
        install_classification_bundle(source, destination, sync=True)
    assert (destination / "export_manifest.json").read_bytes() == saved


def test_classification_sync_restores_previous_copy_on_failed_rename(workdir, monkeypatch):
    source = workdir / "demo" / "v1" / "classification"
    destination = workdir / "medical" / "v1" / "classification"
    _write_export(source, 0.6)
    install_classification_bundle(source, destination)
    old_config = (destination / "confidence_thresholds.json").read_bytes()
    _write_export(source, 0.7)
    rename = Path.rename

    def fail_new_install(path, target):
        if (
            target == destination and path.parent.name.startswith(".classification-")
            and path.parent.name != ".classification-backups"
        ):
            raise OSError("simulated failure when installing updated classification")
        return rename(path, target)

    monkeypatch.setattr(Path, "rename", fail_new_install)
    with pytest.raises(ClassificationBundleError):
        install_classification_bundle(source, destination, sync=True)
    assert (destination / "confidence_thresholds.json").read_bytes() == old_config


def test_missing_classification_does_not_block_preparation(workdir, write_corpus, capsys):
    prepared = write_corpus(workdir / "medical-fixture.csv", ["winter snow"])
    exit_code = prepare_artifacts.main(
        ["--mode", "medical", "--medical-corpus", str(prepared), "--method", "tfidf"],
    )
    assert exit_code == 0
    assert "Bethesda" in capsys.readouterr().err
    assert (workdir / "medical" / "v1" / "search" / "current.json").is_file()
