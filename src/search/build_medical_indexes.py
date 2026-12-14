"""Команда подготовки медицинского поискового комплекта."""

from .prepare_artifacts import main, prepare_artifacts


def build_medical_indexes():
    return prepare_artifacts("medical")


if __name__ == "__main__":
    main("medical")
