"""Совместимая точка входа для подготовки поиска по стандартному медицинскому CSV."""

import argparse

from .model_loader import CORPUS_PATH, SearchLoadError
from .prepare_artifacts import main


def build_medical_indexes() -> None:
    result = main(["--mode", "medical", "--medical-corpus", str(CORPUS_PATH)])
    if result:
        raise SearchLoadError("Подготовка медицинских индексов завершилась с ошибкой.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    raise SystemExit(main(["--mode", "medical", "--medical-corpus", str(CORPUS_PATH)]))
