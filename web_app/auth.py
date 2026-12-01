import os
import hmac
import streamlit as st
from dotenv import load_dotenv

load_dotenv()


def check_auth():
    if st.session_state.get("authenticated", False):
        return True

    st.title("CardAgent")
    st.caption("Войдите в систему для продолжения")

    with st.form("login_form"):
        email = st.text_input("Электронная почта")
        password = st.text_input("Пароль", type="password")
        submitted = st.form_submit_button(
            "Войти",
            use_container_width=True
        )

    if submitted:
        expected_email = os.getenv("DEMO_EMAIL", "")
        expected_password = os.getenv("DEMO_PASSWORD", "")

        if not expected_email or not expected_password:
            st.error("Не настроены данные для входа")
            return False

        if (
            hmac.compare_digest(
                email.encode(), expected_email.encode()
            )
            and hmac.compare_digest(
                password.encode(), expected_password.encode()
            )
        ):
            st.session_state["authenticated"] = True
            st.rerun()
        else:
            st.error("Неверная почта или пароль")

    return False


def logout():
    st.session_state.clear()
    st.rerun()
