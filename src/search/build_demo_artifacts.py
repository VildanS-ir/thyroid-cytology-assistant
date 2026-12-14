"""Команда подготовки демонстрационного поискового комплекта."""

from .prepare_artifacts import main, prepare_artifacts


def build_demo_search():
    return prepare_artifacts("demo")


if __name__ == "__main__":
    main("demo")
