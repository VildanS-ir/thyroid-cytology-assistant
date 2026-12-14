from io import StringIO

import pytest

from src.search import evaluation


def test_bootstrap_preserves_pairing(monkeypatch):
    monkeypatch.setattr(evaluation, "BOOTSTRAP_SAMPLES", 100)
    pairs = [(0.0, 0.25), (0.25, 0.5), (0.5, 0.75)]

    intervals = evaluation.bootstrap_intervals(pairs)

    assert intervals[2] == pytest.approx((0.25, 0.25))
    assert intervals == evaluation.bootstrap_intervals(pairs)


def test_permutation_with_identical_methods(monkeypatch):
    monkeypatch.setattr(evaluation, "PERMUTATION_TRIALS", 100)

    assert evaluation.permutation_p_values({"metric": [0.0, 0.0]}) == {"metric": 1.0}


def test_holm_adjustment():
    adjusted = evaluation.holm_adjust({"a": 0.01, "b": 0.02, "c": 0.03})

    assert adjusted == {"a": 0.03, "b": 0.04, "c": 0.04}


def test_report_distinguishes_precision_thresholds(monkeypatch):
    monkeypatch.setattr(evaluation, "BOOTSTRAP_SAMPLES", 10)
    monkeypatch.setattr(evaluation, "PERMUTATION_TRIALS", 10)
    left = [(f"left-{i}", int(i < 5)) for i in range(20)]
    right = [(f"right-{i}", 2 * int(i < 2)) for i in range(20)]
    stream = StringIO()

    evaluation.print_metric_report({"1": (left, right)}, stream)

    report = stream.getvalue()
    assert "P@5 (rel ≥ 1) | 1.0000" in report
    assert "P@5 (rel = 2) | 0.0000 [0.0000; 0.0000] | 0.4000" in report
