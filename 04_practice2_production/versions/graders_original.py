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
    """Нужные инструменты вызваны."""
    called = path(trace)
    missing = [tool for tool in expected if tool not in called]
    return Result("tool_called", not missing,
                  f"не вызваны: {', '.join(missing)}" if missing else f"вызваны: {', '.join(expected)}")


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
    """Первый ответ агента после события: вызова инструмента или реплики клиента."""
    if after == "user_message":
        start = next((i for i, event in enumerate(trace["events"]) if event["type"] == "user_message"), None)
    else:
        calls = tool_calls(trace, after)
        start = calls[0] if calls else None
    if start is None:
        return None
    return next((event["content"] for event in trace["events"][start:] if event["type"] == "agent_message"), "")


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
