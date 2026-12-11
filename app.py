import streamlit as st

from src.common.artifact_source import get_artifact_source
from src.interface import (
    render_classification_page,
    render_search_page,
    render_disclaimer,
)


def main():
    """Запускает интерфейс исследовательского прототипа."""

    # Настройки приложения
    st.set_page_config(
        page_title="Thyroid Cytology Assistant",
        page_icon="🔬",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    # Общий заголовок приложения
    st.title("Thyroid Cytology Assistant")

    st.caption(
        "Исследовательская система поддержки анализа "
        "цитологических описаний щитовидной железы"
    )

    render_disclaimer()

    # Боковая панель навигации
    with st.sidebar:
        st.header("Навигация")
        page = st.radio(
            "Выберите раздел",
            [
                "Классификация Bethesda",
                "Поиск похожих случаев",
            ],
        )

    # Отображение выбранной страницы
    if page == "Классификация Bethesda":
        try:
            source = get_artifact_source()
        except ValueError as error:
            st.error(str(error))
            return
        st.sidebar.caption(
            "Источник моделей — папка" if source == "folder" else "Источник моделей — MLflow"
        )
        render_classification_page()
    else:
        render_search_page()


if __name__ == "__main__":
    main()
