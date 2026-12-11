"""Совместимая точка входа для подготовки демонстрационного поиска."""

import argparse
import sys
import warnings
from pathlib import Path

from .artifact_bundle import METHOD_FILES
from .corpus import load_demo_corpus
from .prepare_artifacts import main, prepare_local_search


def build_demo_search(run_id: str | None = None) -> Path:
    if run_id is not None:
        warnings.warn("Параметр run_id устарел. TF-IDF обучается на синтетическом корпусе.", stacklevel=2)
    path, _ = prepare_local_search(load_demo_corpus(), tuple(METHOD_FILES))
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", help="Устаревший параметр. Для новых запусков используйте prepare_artifacts.")
    args = parser.parse_args()
    if args.run_id is not None:
        print("Параметр --run-id устарел. TF-IDF обучается на синтетическом корпусе.", file=sys.stderr)
    raise SystemExit(main(["--mode", "demo"]))
