"""Единая команда аннотации и подготовки корпуса."""

from .annotate_dataset import main as annotate
from .prepare_dataset import main as prepare


def main():
    annotate()
    prepare()


if __name__ == "__main__":
    main()
