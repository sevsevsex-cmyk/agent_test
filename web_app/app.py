import sys
import os
from pathlib import Path

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1])
)

import streamlit as st
from dotenv import load_dotenv

from card_agent import CardAgent, MockDB
from agent_eval.llm import make_client

from web_app.auth import check_auth, logout
from web_app.database import (
    init_db,
    init_agent_storage,
    create_chat,
    get_chats,
    rename_chat,
    save_message,
    get_messages,
    save_trace,
    get_traces,
    save_agent_state,
    get_agent_state,
)


load_dotenv()

st.set_page_config(
    page_title="CardAgent",
    page_icon="💳",
    layout="wide"
)

init_db()
init_agent_storage()

if not check_auth():
    st.stop()


BASE_URL = os.getenv(
    "BASE_URL", "https://polza.ai/api/v1/"
)

AGENT_MODEL = os.getenv(
    "AGENT_MODEL", "openai/gpt-4.1"
)


@st.cache_resource
def get_client():
    return make_client(BASE_URL)


# Создание первого чата

if "chat_id" not in st.session_state:
    chats = get_chats()

    if chats:
        st.session_state.chat_id = chats[0]["id"]
    else:
        st.session_state.chat_id = create_chat()


# Левая панель

with st.sidebar:
    st.title("💳 CardAgent")

    if st.button(
        "＋ Новый чат",
        use_container_width=True
    ):
        st.session_state.chat_id = create_chat()
        st.rerun()

    st.divider()
    st.subheader("История чатов")

    for chat in get_chats():
        selected = (
            chat["id"] == st.session_state.chat_id
        )

        if st.button(
            chat["title"],
            key=f"chat_{chat['id']}",
            use_container_width=True,
            type="primary" if selected else "secondary"
        ):
            st.session_state.chat_id = chat["id"]
            st.rerun()

    st.divider()

    if st.button(
        "Выйти",
        use_container_width=True
    ):
        logout()


chat_id = st.session_state.chat_id

chat_col, trace_col = st.columns([3, 2])


# Центральная панель

with chat_col:
    st.header("Диалог с агентом")
    st.caption(f"Модель: {AGENT_MODEL}")

    messages = get_messages(chat_id)

    chat_container = st.container(height=500)

    with chat_container:
        if not messages:
            st.info(
                "Начните диалог с банковским агентом"
            )

        for message in messages:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])

    text = st.chat_input("Введите сообщение...")

    if text:
        with chat_container:
            with st.chat_message("user"):
                st.markdown(text)

            try:
                with st.spinner("Агент отвечает..."):
                    history, state = get_agent_state(
                        chat_id
                    )

                    db = MockDB(initial_state=state)

                    events = []

                    def on_event(event):
                        events.append(event)

                        if (
                            event.get("type") == "agent_message"
                            and event.get("preliminary")
                        ):
                            with chat_container:
                                with st.chat_message("assistant"):
                                    st.markdown(event["content"])

                    agent = CardAgent(
                        client=get_client(),
                        model=AGENT_MODEL,
                        db=db,
                        on_event=on_event,
                        history=history
                    )

                    answer = agent.reply(text) or ""

                    if not messages:
                        rename_chat(chat_id, text[:40])

                    save_message(
                        chat_id, "user", text
                    )

                    for event in events:
                        if (
                            event.get("type") == "agent_message"
                            and event.get("preliminary")
                        ):
                            save_message(
                                chat_id,
                                "assistant",
                                event["content"],
                            )

                    save_message(
                        chat_id, "assistant", answer
                    )

                    for event in events:
                        save_trace(chat_id, event)

                    save_agent_state(
                        chat_id,
                        agent.messages[1:],
                        db.state
                    )

                st.rerun()

            except Exception as error:
                st.error(f"Ошибка агента: {error}")


# Правая панель

with trace_col:
    st.header("Trace")

    events = get_traces(chat_id)

    tool_calls = [
        event for event in events
        if event.get("type") == "tool_call"
    ]

    st.metric(
        "Вызовов инструментов",
        len(tool_calls)
    )

    if not tool_calls:
        st.info("Вызовов инструментов пока нет")

    with st.container(height=500):
        for index, event in enumerate(
            reversed(tool_calls), 1
        ):
            name = event.get("tool", "unknown")
            latency = event.get("latency_ms", 0)

            with st.expander(
                f"🔧 {name} · {latency} ms",
                expanded=(index == 1)
            ):
                st.markdown("**Аргументы**")
                st.json(event.get("args", {}))

                st.markdown("**Результат**")
                st.json(event.get("result", {}))

                st.caption(
                    f"Время выполнения: {latency} мс"
                )
