"""Сессия: разговор агента с симулятором клиента вместо живого человека.

Одна сессия — это одна попытка по одной таске. Цикл всегда один:

    реплика клиента → ход агента → критерии останова → следующая реплика клиента

Кто дает реплики клиента, цикл не знает: ему передают функцию.
Это может быть iron user или scripted user.
"""

from card_agent import CardAgent, MockDB
from agent_eval.traces import Tracer


IRON_USER_RULES = """
Ты играешь роль клиента в переписке с ассистентом банка.
Пиши коротко, как в мессенджере, одним сообщением.
Отвечай только на то, что спросили. Не выдумывай фактов, которых нет в твоей роли.
Не выходи из роли и никогда не говори, что ты модель."""


def iron_user(client, model, system_prompt):
    """Симулятор клиента: LLM, которая отвечает агенту по инструкции из таблицы."""

    def reply(dialog):
        # Для симулятора роли перевернуты.
        messages = [
            {
                "role": "system",
                "content": system_prompt + IRON_USER_RULES
            }
        ]

        messages += [
            {
                "role": "assistant" if role == "user" else "user",
                "content": text
            }
            for role, text in dialog
        ]

        response = client.chat.completions.create(
            model=model,
            messages=messages
        )

        return response.choices[0].message.content.strip()

    return reply


def scripted_user(script=None):
    """Клиент без модели: реплики записаны заранее и подаются по очереди.

    Когда реплики кончились, повторяем последнюю.
    Пустой script — режим одного шага.
    """

    replies = list(script or [])
    step = 0

    def reply(dialog):
        nonlocal step

        if not replies:
            return ""

        text = replies[min(step, len(replies) - 1)]
        step += 1

        return text

    return reply


def _tool_calls(events):
    """Возвращает названия всех вызванных инструментов."""

    return [
        event["tool"]
        for event in events
        if event["type"] == "tool_call"
    ]


def _successful_order_created(events):
    """Проверяет, был ли заказ действительно создан."""

    return any(
        event.get("type") == "tool_call"
        and event.get("tool") == "create_order"
        and isinstance(event.get("result"), dict)
        and event["result"].get("status") == "created"
        for event in events
    )


def _agent_stop(criteria, events):
    """Проверяет критерии остановки после хода агента."""

    for criterion in criteria:

        if criterion["type"] == "tool_called":

            tool_name = criterion["args"]["tool"]

            # Для create_order недостаточно самого вызова.
            # Заказ должен быть действительно создан.
            if tool_name == "create_order":

                if _successful_order_created(events):
                    return "tool_called"

            # Для остальных инструментов сохраняем
            # исходное поведение.
            elif tool_name in _tool_calls(events):
                return "tool_called"

        if (
            criterion["type"] == "handoff"
            and "handoff_to_operator" in _tool_calls(events)
        ):
            return "handoff"

    return None


def _user_stop(criteria, reply):
    """Критерий, который проверяется после реплики клиента."""

    for criterion in criteria:

        if (
            criterion["type"] == "stop_phrase"
            and criterion["args"]["phrase"].lower()
            in reply.lower()
        ):
            return "stop_phrase"

    return None


def run_session(
    client,
    task,
    agent_model,
    user_reply,
    price_input,
    price_output
):
    """Одна попытка: прогнать таску до критерия останова
    или до max_iterations.

    Возвращает trace, диалог и причину остановки.
    """

    start_state = task["start_state"] or {}
    criteria = task["stopping_criteria"] or []
    history = start_state.get("messages", [])

    if not history or history[-1]["role"] != "user":
        raise ValueError(
            f"{task['task_id']}: последней репликой "
            "в start_state должна быть реплика клиента"
        )

    db = MockDB(start_state.get("db"))

    tracer = Tracer(
        task["task_id"],
        agent_model
    )

    agent = CardAgent(
        client,
        agent_model,
        db,
        on_event=tracer,
        history=history[:-1]
    )

    dialog = [
        (message["role"], message["content"])
        for message in history[:-1]
    ]

    text = history[-1]["content"]
    stop_reason = "max_iterations"

    for _ in range(int(task["max_iterations"])):

        dialog.append(("user", text))

        answer = agent.reply(text)

        dialog.append(("assistant", answer))

        # Проверяем результат действий агента.
        stop_reason = _agent_stop(
            criteria,
            tracer.events
        )

        if stop_reason:
            break

        # Если критерий не выполнен, продолжаем диалог.
        text = user_reply(dialog)

        stop_reason = _user_stop(
            criteria,
            text
        )

        if stop_reason:
            dialog.append(("user", text))
            break

        stop_reason = "max_iterations"

    return {
        "stop_reason": stop_reason,
        "dialog": dialog,
        "trace": tracer.trace(
            db.snapshot(),
            price_input,
            price_output
        ),
    }