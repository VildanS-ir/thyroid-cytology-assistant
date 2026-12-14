import streamlit as st


DISCLAIMER = (
    "Исследовательский прототип. "
    "Результат требует проверки врачом "
    "и не является медицинским заключением."
)


def render_disclaimer():
    """Отображает обязательное предупреждение."""
    st.warning(DISCLAIMER)