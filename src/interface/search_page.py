import streamlit as st


SEARCH_METHODS = {
    "tfidf": "TF-IDF + Cosine Similarity",
    "sentence_transformers": "Sentence Transformers + FAISS",
}


def clear_search():
    """Очищает поле поискового запроса."""

    st.session_state["search_text"] = ""


def render_search_page():
    """Отображает страницу поиска похожих случаев."""

    st.header("Поиск похожих цитологических случаев")

    st.write(
        "Поиск наиболее похожих цитологических описаний "
        "в исследовательском корпусе."
    )

    # Статус доступности поискового модуля
    st.info(
        "Поисковый модуль пока не подключён. "
        "Ожидается интеграция обученных моделей "
        "и поисковых индексов."
    )

    # Форма настройки поиска
    with st.form("search_form"):

        method = st.selectbox(
            "Метод поиска",
            options=list(SEARCH_METHODS.keys()),
            format_func=lambda key: SEARCH_METHODS[key],
            key="search_method",
        )

        top_k = st.selectbox(
            "Количество похожих случаев",
            options=[5, 10, 20],
            index=0,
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

        # Поиск недоступен до подключения модуля
        st.form_submit_button(
            "Найти похожие случаи",
            type="primary",
            disabled=True,
        )

    st.button(
        "Очистить форму и результат",
        on_click=clear_search,
        key="clear_search_button",
    )

    st.divider()

    st.subheader("Результаты поиска")

    st.caption(
        "Здесь будут отображаться найденные "
        "цитологические случаи."
    )