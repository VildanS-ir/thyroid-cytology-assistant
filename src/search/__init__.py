"""Публичный интерфейс поиска похожих случаев."""

from .model_loader import SearchLoadError
from .search import find_similar_cases

__all__ = ["SearchLoadError", "find_similar_cases"]
