import streamlit as st

from src.classification import (
    load_config,
    predict_bethesda,
)
from src.classification.model_loader import ClassificationLoadError
from src.common.artifact_source import get_artifact_source


def clear_classification():
    """Очищает форму и сохранённый результат."""

    # Удаляем предыдущий результат
    st.session_state.pop("classification_result", None)
    st.session_state.pop("classification_submitted_text", None)

    # Очищаем поле ввода, сохраняя выбранную модель
    st.session_state["classification_text"] = ""


def render_classification_result(result, model_name):
    """Отображает результат классификации."""

    st.subheader("Результат классификации")

    st.caption(f"Использованная модель: {model_name}")

    # Проверяем результат прохождения порога
    if result["needs_review"]:
        st.warning(result["message"])

        st.write(
            "Уверенность модели ниже установленного порога. "
            "Категория не принята системой."
        )

    else:
        st.info(result["message"])

    # Отображаем уверенность и порог
    col1, col2 = st.columns(2)

    col1.metric(
        "Уверенность модели",
        f'{result["confidence"]:.2%}',
    )

    col2.metric(
        "Порог уверенности",
        f'{result["threshold"]:.2%}',
    )

    st.divider()

    st.subheader("Распределение вероятностей")

    # Отображаем вероятности всех категорий
    for category, probability in result["probabilities"].items():

        st.progress(
            value=probability,
            text=f"Bethesda {category}: {probability:.2%}",
        )

    st.caption(
        "Уверенность модели не гарантирует правильность "
        "определения категории."
    )


def render_classification_page():
    """Отображает страницу классификации Bethesda."""

    st.header("Определение категории Bethesda")

    st.write(
        "Определение предполагаемой категории Bethesda "
        "по текстовому цитологическому описанию."
    )

    source_name = "папку артефактов" if get_artifact_source() == "folder" else "локальный MLflow"
    try:
        config = load_config()
    except ClassificationLoadError as error:
        st.error(str(error))
        return
    except Exception:
        st.error(f"Не удалось загрузить конфигурацию моделей. Проверьте {source_name}.")
        return

    # Получаем ранее сохранённый результат
    saved_result = st.session_state.get(
        "classification_result"
    )

    model_keys = list(config.keys())

    default_model = (
        saved_result["model"]
        if saved_result
        else "logreg"
    )

    default_index = (
        model_keys.index(default_model)
        if default_model in model_keys
        else 0
    )

    # Восстанавливаем описание при возвращении на страницу
    if "classification_text" not in st.session_state:
        st.session_state["classification_text"] = (
            st.session_state.get(
                "classification_submitted_text", ""
            )
        )

    # Форма ввода данных
    with st.form("classification_form"):

        model_key = st.selectbox(
            "Модель классификации",
            options=model_keys,
            index=default_index,
            format_func=lambda key: config[key]["model_name"],
            key="classification_model",
        )

        description = st.text_area(
            "Цитологическое описание",
            placeholder="Введите текст цитологического описания...",
            height=200,
            key="classification_text",
        )

        st.caption(
            "Используйте только описательную часть "
            "без заключения и категории Bethesda. "
            "Не вводите персональные данные пациентов."
        )

        submitted = st.form_submit_button(
            "Определить категорию",
            type="primary",
        )

    # Кнопка очистки формы и результата
    st.button(
        "Очистить форму и результат",
        on_click=clear_classification,
    )

    # Обрабатываем отправку формы
    if submitted:

        # Удаляем предыдущий результат
        st.session_state.pop(
            "classification_result", None
        )

        st.session_state.pop(
            "classification_submitted_text", None
        )

        # Проверяем наличие описания
        if not description.strip():
            st.warning("Введите цитологическое описание.")
            return

        # Выполняем классификацию
        try:
            with st.spinner("Выполняется классификация..."):

                result = predict_bethesda(
                    text=description,
                    model_key=model_key,
                )

            # Сохраняем результат в текущей сессии
            st.session_state["classification_result"] = result

            st.session_state[
                "classification_submitted_text"
            ] = description

        except ClassificationLoadError as error:
            st.error(str(error))
            return
        except Exception:
            st.error(f"Не удалось выполнить классификацию. Проверьте модель и {source_name}.")
            return

    # Получаем последний сохранённый результат
    result = st.session_state.get(
        "classification_result"
    )

    # Отображаем результат классификации
    if result is not None:

        st.caption(
            "Результат относится к последней отправленной форме."
        )

        model_name = config.get(
            result["model"], {}
        ).get("model_name", result["model"])

        render_classification_result(
            result,
            model_name,
        )
