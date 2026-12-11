import pandas as pd
import streamlit as st

from src.search import SearchLoadError, find_similar_cases
from src.search.model_loader import get_search_bundle_version, get_search_source


SEARCH_METHODS = {
    "tfidf": "TF-IDF",
    "sentence_transformers": "Sentence Transformers + FAISS",
}


def clear_search():
    """Сбрасывает форму и сохранённую выдачу."""
    st.session_state.pop("search_submission", None)
    st.session_state["search_text"] = ""
    st.session_state["search_top_k"] = 5
    st.session_state["search_method"] = "tfidf"


def render_search_page():
    """Отображает страницу поиска похожих случаев."""

    st.header("Поиск похожих цитологических случаев")

    try:
        source = get_search_source()
        version = get_search_bundle_version(source)
    except SearchLoadError as error:
        clear_search()
        st.error(str(error))
        return

    if "search_bundle_version" in st.session_state and st.session_state["search_bundle_version"] != version:
        clear_search()
    st.session_state["search_bundle_version"] = version
    source_label = "Синтетический корпус" if source == "demo" else "Подготовленный медицинский корпус"
    st.caption(source_label)
    submission = st.session_state.get("search_submission")
    if submission is not None:
        st.session_state.setdefault("search_text", submission["text"])
        st.session_state.setdefault("search_top_k", submission["top_k"])
        st.session_state.setdefault("search_method", submission.get("method", "tfidf"))

    with st.form("search_form"):
        method = st.selectbox(
            "Метод поиска",
            options=list(SEARCH_METHODS),
            format_func=lambda key: SEARCH_METHODS[key],
            key="search_method",
        )

        top_k = st.selectbox(
            "Количество похожих случаев",
            options=[5, 10, 20],
            key="search_top_k",
        )

        description = st.text_area(
            "Цитологическое описание",
            placeholder="Введите текст для поиска похожих случаев...",
            height=200,
            key="search_text",
        )

        st.caption(
            "Используйте только описательную часть "
            "без персональных данных пациентов."
        )

        submitted = st.form_submit_button("Найти похожие случаи", type="primary")

    st.button(
        "Очистить форму и результат",
        on_click=clear_search,
        key="clear_search_button",
    )

    if submitted:
        st.session_state.pop("search_submission", None)
        try:
            with st.spinner("Ищем похожие случаи…"):
                results = find_similar_cases(description, top_k=top_k, method=method, source=source)
            if get_search_bundle_version(source) != version:
                st.warning("Поисковый комплект обновился. Отправьте запрос повторно.")
                return
        except (ValueError, SearchLoadError) as error:
            st.error(str(error))
            return

        submission = {
            "text": description,
            "top_k": top_k,
            "method": method,
            "results": results,
        }
        st.session_state["search_submission"] = submission

    if submission is not None:
        st.subheader("Результаты поиска")
        st.caption(SEARCH_METHODS[submission.get("method", "tfidf")])
        for case in submission["results"].itertuples(index=False):
            with st.container(border=True):
                st.markdown(f"**Случай {case.rank}**")
                st.caption(f"Косинусное сходство описаний — {case.similarity:.3f}")
                for label, value in (
                    ("Цитологическое описание", case.description),
                    ("Категория Bethesda", case.bethesda),
                    ("Заключение", case.conclusion),
                ):
                    st.markdown(f"**{label}**")
                    st.text("Не указано" if pd.isna(value) else str(value))
