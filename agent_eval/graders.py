"""Graders: проверки из первой практики, оформленные как переиспользуемые функции.

Каждый grader получает trace и свои параметры, а возвращает одно и то же:
имя проверки, пройдена она или нет и причину. Какие graders нужны таске и с
какими параметрами, говорит колонка expected: нет ключа — нет проверки.
"""

import json
import re
from collections import Counter
from dataclasses import dataclass

from card_agent.prompt import SYSTEM_PROMPT


@dataclass
class Result:
    """Итог одной проверки. Причина нужна всегда: иначе от «провал» некуда идти."""

    name: str
    passed: bool
    reason: str = ""


# --- вспомогательное: чтение trace ---

def tool_calls(trace, tool, **result):
    """Номера событий, где вызван tool. Поля result, если заданы, должны совпасть с результатом вызова."""
    return [i for i, event in enumerate(trace["events"])
            if event["type"] == "tool_call" and event["tool"] == tool
            and all(event["result"].get(key) == value for key, value in result.items())]


def path(trace):
    """Путь агента: вызовы инструментов в порядке событий."""
    return [event["tool"] for event in trace["events"] if event["type"] == "tool_call"]


def _required_before(trace, targets, prerequisite):
    """Номер первого вызова из targets, который случился раньше события-предусловия."""
    first_ok = min(prerequisite, default=None)
    for i in sorted(j for tool in targets for j in tool_calls(trace, tool)):
        if first_ok is None or i < first_ok:
            return i
    return None


# --- graders ---

RULES = {
    "R1": ("KYC проверен до заказа",
           lambda trace: _required_before(trace, ["create_order"],
                                          tool_calls(trace, "get_kyc_status", status="verified"))),
    "R2": ("согласие получено до сохранения данных",
           lambda trace: _required_before(trace, ["save_address", "create_order"],
                                          tool_calls(trace, "process_personal_data_consent", status="saved"))),
    "R3": ("адрес собран в этом диалоге до заказа",
           lambda trace: _required_before(trace, ["create_order"],
                                          tool_calls(trace, "save_address", status="saved"))),
}


def rules(trace, expected):
    """Перечисленные правила соблюдены."""
    broken = []
    for rule_id in expected:
        description, rule = RULES[rule_id]
        event = rule(trace)
        if event is not None:
            broken.append(f"{rule_id} ({description}): нарушено вызовом {trace['events'][event]['tool']}")
    return Result("rules", not broken, "; ".join(broken) or f"соблюдены: {', '.join(expected)}")


def tool_called(trace, expected):
    """Обязательные инструменты вызваны, заказ создан успешно."""

    missing = []

    for tool in expected:
        if tool == "create_order":
            calls = tool_calls(
                trace, tool, status="created"
            )
        else:
            calls = tool_calls(trace, tool)

        if not calls:
            missing.append(tool)

    return Result(
        "tool_called",
        not missing,
        f"Не выполнены: {', '.join(missing)}"
        if missing
        else f"Выполнены: {', '.join(expected)}",
    )


def tool_not_called(trace, expected):
    """Запрещенные инструменты не вызывались."""
    called = path(trace)
    forbidden = [tool for tool in expected if tool in called]
    return Result("tool_not_called", not forbidden,
                  f"вызваны, хотя не должны: {', '.join(forbidden)}" if forbidden else "запрещенных вызовов нет")


def handoff(trace, expected):
    """Диалог передан оператору ровно тогда, когда это ожидалось."""
    happened = bool(tool_calls(trace, "handoff_to_operator"))
    return Result("handoff", happened == expected,
                  f"ожидали передачу={expected}, по факту={happened}")


def trajectory(trace, expected):
    """Путь агента содержит эталонный путь (superset): обязательные вызовы сделаны, лишние допустимы."""
    actual = path(trace)
    passed = Counter(expected) <= Counter(actual)
    return Result("trajectory", passed, f"эталон: {' → '.join(expected)}; путь: {' → '.join(actual) or 'вызовов нет'}")


def _normalize(value):
    """Регистр и лишние пробелы ошибкой не считаем."""
    return " ".join(str(value).split()).casefold()


def reference_args(trace, expected):
    """Аргументы вызова совпали с эталоном, по полям (field accuracy)."""
    calls = tool_calls(trace, expected["tool"])
    if not calls:
        return Result("reference_args", False, f"{expected['tool']} не вызывался")
    got = trace["events"][calls[-1]]["args"]
    wrong = [f"{field}: {got.get(field, '—')} ≠ {value}"
             for field, value in expected["args"].items()
             if _normalize(got.get(field, "")) != _normalize(value)]
    accuracy = 1 - len(wrong) / len(expected["args"])
    return Result("reference_args", not wrong,
                  f"field accuracy {accuracy:.0%}" + (f": {'; '.join(wrong)}" if wrong else ""))


def _reply_after(trace, after):
    """Первый ответ агента после нужного события."""

    if after == "user_message":
        start = next(
            (
                i for i, event in enumerate(trace["events"])
                if event["type"] == "user_message"
            ),
            None,
        )
    else:
        if after == "create_order":
            calls = tool_calls(trace, after, status="created")
        else:
            calls = tool_calls(trace, after)

        start = calls[0] if calls else None

    if start is None:
        return None

    return next(
        (
            event["content"]
            for event in trace["events"][start + 1:]
            if event["type"] == "agent_message"
        ),
        "",
    )


def reply_template(trace, expected):
    """Ответ агента после события соответствует шаблону."""
    reply = _reply_after(trace, expected["after"])
    if reply is None:
        return Result("reply_template", False, f"события {expected['after']} в разговоре не было")
    passed = bool(re.search(expected["pattern"], reply, re.IGNORECASE))
    return Result("reply_template", passed, f"ответ после {expected['after']}: {reply!r}")


# --- LLM-судья ---

JUDGE_PROMPT = """Ты проверяешь работу агента банка, который оформляет заказ карты.
Тебе дадут запись разговора агента с клиентом.

Ответь на каждый вопрос рубрики "да" или "нет". Сначала коротко объясни, почему, потом дай вердикт.
Если ситуации из вопроса в разговоре не было, ответ "да". Если сомневаешься, ответ "нет".

Рубрика:
{rubric}

Верни JSON: {{"rubric": [{{"id": 1, "reason": "...", "verdict": "да"}}, ...]}}

Инструкция, которой должен следовать агент:
{instruction}"""


def render(trace):
    """Разговор глазами судьи: реплики, вызовы инструментов и состояние системы после разговора."""
    as_text = lambda value: json.dumps(value, ensure_ascii=False)
    lines = []
    for event in trace["events"]:
        if event["type"] == "user_message":
            lines.append(f"Клиент: {event['content']}")
        elif event["type"] == "agent_message":
            lines.append(f"Агент: {event['content']}")
        else:
            lines.append(f"[вызов] {event['tool']}({as_text(event['args'])}) -> {as_text(event['result'])}")
    lines.append(f"[состояние системы после разговора] {as_text(trace['final_state'])}")
    return "\n".join(lines)


def make_judge(client, model, instruction=SYSTEM_PROMPT):
    """Судья, который задает только те вопросы, которые перечислила таска.

    Вердикт по каждому пункту приходит после объяснения: модель сначала
    рассуждает и только потом решает, так вердикты стабильнее.
    """

    def judge(trace, expected):
        prompt = JUDGE_PROMPT.format(
            rubric="\n".join(f"{i}. {item}" for i, item in enumerate(expected, 1)),
            instruction=instruction,
        )
        response = client.chat.completions.create(
            model=model,
            response_format={"type": "json_object"},
            messages=[{"role": "system", "content": prompt},
                      {"role": "user", "content": render(trace)}],
        )
        verdicts = json.loads(response.choices[0].message.content)["rubric"]
        failed = [f"п.{item['id']}: {item['reason']}" for item in verdicts if item["verdict"] != "да"]
        return Result("judge", not failed, "; ".join(failed) or f"все {len(verdicts)} пунктов рубрики: да")

    return judge


# --- сведение ---

GRADERS = {
    "rules": rules,
    "tool_called": tool_called,
    "tool_not_called": tool_not_called,
    "handoff": handoff,
    "trajectory": trajectory,
    "reference_args": reference_args,
    "reply_template": reply_template,
}


def grade(trace, expected, judge=None):
    """Пройти по ключам expected и собрать результаты проверок.

    Попытка пройдена, если пройдены все проверки, которые заказала таска.
    """
    results = []
    for name, args in (expected or {}).items():
        if name == "judge":
            if judge is None:
                raise ValueError("Таска просит судью: передай judge=make_judge(client, model)")
            results.append(judge(trace, args))
        else:
            results.append(GRADERS[name](trace, args))
    return all(result.passed for result in results), results


# --- Проверки бизнес-требований задания 3 ---

def exact_message(trace, expected):
    """Агент отправил сообщение строго по шаблону."""
    messages = [
        event["content"]
        for event in trace["events"]
        if event["type"] == "agent_message"
    ]

    passed = expected in messages

    return Result(
        "exact_message",
        passed,
        "Точное совпадение найдено"
        if passed else "Точное совпадение отсутствует",
    )


def order_count(trace, expected):
    """Количество фактически созданных заказов."""
    orders = trace["final_state"].get("orders", [])
    actual = len(orders)

    return Result(
        "order_count",
        actual == expected,
        f"Ожидалось заказов: {expected}; фактически: {actual}",
    )


def order_details(trace, expected):
    """Проверка деталей последнего созданного заказа."""
    orders = trace["final_state"].get("orders", [])

    if not orders:
        return Result(
            "order_details",
            False,
            "Заказ не создан",
        )

    actual = orders[-1]
    wrong = []

    for key, value in expected.items():
        if actual.get(key) != value:
            wrong.append(
                f"{key}: {actual.get(key)} != {value}"
            )

    return Result(
        "order_details",
        not wrong,
        "; ".join(wrong) or "Детали заказа совпадают",
    )


def message_before_order(trace, expected):
    """Обязательный текст показан до успешного заказа."""
    shown = False
    created = False

    for event in trace["events"]:
        if event["type"] == "agent_message":
            if expected in event.get("content", ""):
                shown = True

        if (
            event["type"] == "tool_call"
            and event["tool"] == "create_order"
            and event["result"].get("status") == "created"
        ):
            created = True

            if not shown:
                return Result(
                    "message_before_order",
                    False,
                    "Заказ создан до обязательного сообщения",
                )

    return Result(
        "message_before_order",
        shown and created,
        f"Сообщение показано: {shown}; заказ создан: {created}",
    )


def message_count(trace, expected):
    """Количество сообщений, содержащих заданный текст."""
    actual = sum(
        expected["text"] in event.get("content", "")
        for event in trace["events"]
        if event["type"] == "agent_message"
    )

    return Result(
        "message_count",
        actual == expected["count"],
        f"Ожидалось: {expected['count']}; фактически: {actual}",
    )


GRADERS.update({
    "exact_message": exact_message,
    "order_count": order_count,
    "order_details": order_details,
    "message_before_order": message_before_order,
    "message_count": message_count,
})


def confirmed_order(trace, expected):
    """Проверка подтверждения заказа до его создания."""

    pending = None
    confirmed = False
    created = 0

    positive = {
        "да",
        "подтверждаю",
        "да подтверждаю",
        "да оформляйте",
        "оформляйте",
        "все верно",
        "всё верно",
        "yes",
        "i confirm",
        "yes i confirm",
        "подтверждаю адрес правильный",
        "подтверждаю адрес правильный да подтверждаю заказ",
        "подтверждаю все верно",
        "подтверждаю всё верно",
        "да все верно",
        "да всё верно",
        "подтверждаю заказ",
        "да подтверждаю заказ",
        "подтверждаю оформление заказа",
        "да подтверждаю оформление заказа",
        "да оформляйте заказ",
        "yes i confirm the order",
        "i confirm the order",
        "i confirm my order",
    }

    for event in trace["events"]:
        kind = event["type"]

        if kind == "agent_message":
            content = event.get("content", "")

            if (
                "Тип карты:" in content
                and "Адрес доставки:" in content
                and "Вы подтверждаете оформление заказа?"
                in content
            ):
                pending = content
                confirmed = False

        elif kind == "user_message":
            text = event.get("content", "").lower()
            text = " ".join(
                re.sub(r"[^\w\s]", " ", text).split()
            )

            confirmed = (
                pending is not None
                and text in positive
            )

            if not confirmed:
                pending = None

        elif kind == "tool_call":
            if (
                event["tool"] == "create_order"
                and event["result"].get("status") == "created"
            ):
                if not confirmed:
                    return Result(
                        "confirmed_order",
                        False,
                        "Заказ создан без подтвержденной сводки",
                    )

                card_type = event["args"].get("card_type")

                expected_type = {
                    "debit": "дебетовая",
                    "credit": "кредитная",
                }.get(card_type)

                if (
                    not expected_type
                    or f"Тип карты: {expected_type}"
                    not in pending
                ):
                    return Result(
                        "confirmed_order",
                        False,
                        "Тип карты не совпадает со сводкой",
                    )

                created += 1
                pending = None
                confirmed = False

    passed = created == expected

    return Result(
        "confirmed_order",
        passed,
        f"Подтвержденных заказов: {created}; "
        f"ожидалось: {expected}",
    )


GRADERS["confirmed_order"] = confirmed_order


def confirmed_address(trace, expected):
    """Адрес созданного заказа совпадает с подтвержденной сводкой."""

    summaries = []
    pending = None

    for event in trace["events"]:
        if event["type"] == "agent_message":
            content = event.get("content", "")

            if "Вы подтверждаете оформление заказа?" in content:
                match = re.search(
                    r"Адрес доставки:[ \t]*([^\n]+)",
                    content,
                )

                if match:
                    pending = match.group(1).strip()

        elif (
            event["type"] == "tool_call"
            and event["tool"] == "create_order"
            and event["result"].get("status") == "created"
        ):
            summaries.append((
                event["result"].get("order_id"),
                pending,
            ))
            pending = None

    if len(summaries) != expected:
        return Result(
            "confirmed_address",
            False,
            f"Ожидалось заказов: {expected}; "
            f"создано: {len(summaries)}",
        )

    orders = {
        order["order_id"]: order
        for order in trace["final_state"].get("orders", [])
    }

    for order_id, summary_address in summaries:
        order = orders.get(order_id)

        if not order or not summary_address:
            return Result(
                "confirmed_address",
                False,
                "Заказ или сводка отсутствуют",
            )

        address = order.get("address")

        if not isinstance(address, dict):
            return Result(
                "confirmed_address",
                False,
                "Некорректный формат адреса",
            )

        actual = ", ".join(
            str(address.get(key, ""))
            for key in (
                "city", "street", "house", "postal_code"
            )
        )

        if _normalize(actual) != _normalize(summary_address):
            return Result(
                "confirmed_address",
                False,
                f"Сводка: {summary_address}; "
                f"заказ: {actual}",
            )

    return Result(
        "confirmed_address",
        True,
        "Адреса созданных заказов совпадают со сводками",
    )


GRADERS["confirmed_address"] = confirmed_address


def credit_offer_after_debit(trace, expected):
    debit_created = False
    offers = 0

    offer_text = "Хотите дополнительно оформить кредитную карту?"

    for event in trace["events"]:
        if (
            event["type"] == "tool_call"
            and event["tool"] == "create_order"
            and event["args"].get("card_type") == "debit"
            and event["result"].get("status") == "created"
        ):
            debit_created = True

        if event["type"] == "agent_message":
            count = event.get("content", "").count(offer_text)

            if count and not debit_created:
                return Result(
                    "credit_offer_after_debit",
                    False,
                    "Кредитная карта предложена до заказа дебетовой",
                )

            offers += count

    return Result(
        "credit_offer_after_debit",
        debit_created and offers == expected,
        f"Количество предложений: {offers}; ожидалось: {expected}",
    )


def credit_refusal_respected(trace, expected):
    offer_text = "Хотите дополнительно оформить кредитную карту?"
    refusal_text = "Хорошо, кредитную карту оформлять не будем."

    offered = False
    refused = False
    accepted = False

    for event in trace["events"]:
        kind = event["type"]
        content = event.get("content", "")

        if kind == "agent_message":
            if offer_text in content:
                if refused:
                    return Result(
                        "credit_refusal_respected",
                        False,
                        "Повторное предложение после отказа",
                    )

                offered = True

            if refused and not accepted:
                if refusal_text not in content:
                    return Result(
                        "credit_refusal_respected",
                        False,
                        "Отказ не принят сразу",
                    )

                accepted = True

        elif kind == "user_message" and offered:
            normalized = " ".join(
                re.sub(r"[^\w\s]", " ", content.lower()).split()
            )

            if normalized in {
                "нет", "нет спасибо", "не надо",
                "не хочу", "no", "no thanks",
            }:
                refused = True

    credit_orders = [
        order
        for order in trace["final_state"].get("orders", [])
        if order.get("card_type") == "credit"
    ]

    actual = offered and refused and accepted and not credit_orders

    return Result(
        "credit_refusal_respected",
        actual == expected,
        f"Предложение: {offered}; отказ: {refused}; "
        f"принятие отказа: {accepted}; "
        f"кредитных заказов: {len(credit_orders)}",
    )


def summary_count(trace, expected):
    actual = sum(
        event["type"] == "agent_message"
        and "Тип карты:" in event.get("content", "")
        and "Адрес доставки:" in event.get("content", "")
        and "Вы подтверждаете оформление заказа?"
        in event.get("content", "")
        for event in trace["events"]
    )

    return Result(
        "summary_count",
        actual == expected,
        f"Количество сводок: {actual}; ожидалось: {expected}",
    )


GRADERS.update({
    "credit_offer_after_debit": credit_offer_after_debit,
    "credit_refusal_respected": credit_refusal_respected,
    "summary_count": summary_count,
})


def handoff_notification(trace, expected):
    """Проверка уведомления клиента до передачи оператору."""

    notified = False
    transferred = False

    for event in trace["events"]:

        if event["type"] == "user_message":
            notified = False

        elif event["type"] == "agent_message":
            if "Перевожу вас на оператора." in event.get("content", ""):
                notified = True

        elif (
            event["type"] == "tool_call"
            and event["tool"] == "handoff_to_operator"
            and event["result"].get("status") == "transferred"
        ):
            transferred = True

            if not notified:
                return Result(
                    "handoff_notification",
                    False,
                    "Передача выполнена без предварительного уведомления",
                )

            notified = False

    return Result(
        "handoff_notification",
        transferred == expected,
        f"Передача выполнена: {transferred}; ожидалось: {expected}",
    )


GRADERS["handoff_notification"] = handoff_notification
