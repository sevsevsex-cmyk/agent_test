"""Агент заказа карты с контролем бизнес-правил."""

import json
import time
import re
from copy import deepcopy

from card_agent.prompt import (
    SYSTEM_PROMPT,
    CONSENT_TEXT,
    CREDIT_TERMS,
)
from card_agent.tools import SCHEMAS, TOOLS

MAX_STEPS = 10

CONFIRMATION_QUESTION = (
    "Вы подтверждаете оформление заказа?"
)

CREDIT_OFFER = (
    "Хотите дополнительно оформить кредитную карту?"
)

POSITIVE_ANSWERS = {
    "да",
    "подтверждаю",
    "да подтверждаю",
    "да оформляйте",
    "оформляйте",
    "согласен",
    "согласна",
    "да согласен",
    "да согласна",
    "yes",
    "i confirm",
    "yes i confirm",
    "i agree",
    "yes please",
    "подтверждаю всё верно",
    "подтверждаю все верно",
    "да всё верно",
    "да все верно",
    "всё верно",
    "все верно",
    "да подтверждаю заказ",
    "подтверждаю заказ",
    "да данные верны",
    "подтверждаю оформляйте",
    "yes everything is correct",
    "i confirm everything is correct",
    "подтверждаю оформление заказа",
    "да подтверждаю оформление заказа",
    "подтверждаю оформление",
    "да оформляйте заказ",
    "согласен на оформление заказа",
    "согласна на оформление заказа",
    "подтверждаю заказ карты",
    "да подтверждаю заказ карты",
    "i confirm the order",
    "i confirm my order",
}

NEGATIVE_ANSWERS = {
    "нет",
    "нет спасибо",
    "не надо",
    "не хочу",
    "отказываюсь",
    "не согласен",
    "не согласна",
    "no",
    "no thanks",
    "no thank you",
}


def _ms(start):
    return round((time.perf_counter() - start) * 1000)


def _normalize(text):
    return " ".join(
        re.sub(r"[^\w\s]", " ", text.lower()).split()
    )



def _is_order_confirmation(text, pending_order):
    """Распознавание подтверждения текущей сводки."""

    normalized = _normalize(text).replace("ё", "е")

    # Отказ, сомнение или изменение заказа.
    if re.search(
        r"\b(не|нет|но|вместо|если|пока|позже|"
        r"друг\w*|измен\w*|помен\w*|исправ\w*|"
        r"замен\w*|отмен\w*|невер\w*|"
        r"ошиб\w*|not|no|but|instead|change|"
        r"cancel|wrong|different|if)\b",
        normalized,
    ):
        return False

    if _normalize(text) in POSITIVE_ANSWERS:
        return True

    if not pending_order:
        return False

    # Удаляем только детали уже показанной сводки.
    address = pending_order.get("address", {})

    details = [
        str(address.get(key, ""))
        for key in ("city", "street", "house", "postal_code")
    ]

    card_type = pending_order.get("card_type")

    if card_type == "debit":
        details.extend(["дебетовая", "дебетовую", "debit"])
    elif card_type == "credit":
        details.extend(["кредитная", "кредитную", "credit"])

    remaining = normalized

    for detail in sorted(details, key=len, reverse=True):
        detail = _normalize(detail).replace("ё", "е")

        if detail:
            remaining = re.sub(
                r"(?<!\w)" + re.escape(detail) + r"(?!\w)",
                " ",
                remaining,
            )

    words = remaining.split()

    confirmation_words = {
        "подтверждаю", "оформляйте", "confirm"
    }

    if not confirmation_words.intersection(words):
        return False

    # Допускаем только слова подтверждения и ссылки
    # на уже известные детали. Новые данные не разрешаем.
    allowed = {
        "да", "подтверждаю", "оформляйте",
        "оформление", "заказ", "заказа",
        "карты", "карту", "адрес", "адресом",
        "доставки", "правильный", "правильно",
        "верный", "верно", "все", "данные",
        "с", "и", "типом", "тип", "указанным",
        "указанный", "пожалуйста", "спасибо",
        "yes", "i", "confirm", "the", "order",
        "my", "address", "is", "correct",
        "with", "and", "card", "type", "please",
    }

    return all(word in allowed for word in words)


class CardAgent:
    def __init__(
        self,
        client,
        model,
        db,
        on_event=lambda event: None,
        history=None,
    ):
        self.client = client
        self.model = model
        self.db = db
        self.on_event = on_event

        self.messages = [
            {"role": "system", "content": SYSTEM_PROMPT}
        ] + list(history or [])

    def _last_assistant_message(self):
        for message in reversed(self.messages):
            if (
                message.get("role") == "assistant"
                and message.get("content")
            ):
                return message["content"]

        return ""

    def _process_user_reply(self, text):
        state = self.db.state
        previous = self._last_assistant_message()
        normalized = _normalize(text)

        positive = normalized in POSITIVE_ANSWERS
        negative = normalized in NEGATIVE_ANSWERS

        # Подтверждение относится только к предыдущей сводке.
        state["order_confirmed"] = False

        if state["pending_order"]:
            if (
                CONFIRMATION_QUESTION in previous
                and _is_order_confirmation(
                    text, state["pending_order"]
                )
            ):
                state["order_confirmed"] = True
            else:
                state["order_confirmed"] = False

        # Фиксируем отказ от дополнительной кредитной карты.
        if (
            state["credit_offer_made"]
            and CREDIT_OFFER in previous
            and negative
        ):
            state["credit_offer_declined"] = True
            return "Хорошо, кредитную карту оформлять не будем."

        return None

    def _process_agent_answer(self, answer):
        state = self.db.state

        if CONSENT_TEXT in answer:
            state["consent_requested"] = True

        if CREDIT_TERMS in answer:
            state["credit_terms_shown"] = True

        # Сводка считается показанной только в итоговом
        # сообщении, которое действительно увидит клиент.
        if CONFIRMATION_QUESTION in answer:
            address = state["address"]

            match = re.search(
                r"Тип карты:\s*(дебетовая|кредитная)",
                answer,
                re.IGNORECASE,
            )

            if address and match:
                card_type = (
                    "debit"
                    if match.group(1).lower() == "дебетовая"
                    else "credit"
                )

                expected_address = ", ".join(
                    address[key]
                    for key in (
                        "city", "street", "house", "postal_code"
                    )
                )

                # Формируем сводку из фактического состояния БД.
                answer = (
                    "Подтвердите заказ:\n"
                    f"Тип карты: {match.group(1).lower()}\n"
                    f"Адрес доставки: {expected_address}\n"
                    f"{CONFIRMATION_QUESTION}"
                )

                state["pending_order"] = {
                    "card_type": card_type,
                    "address": deepcopy(address),
                }

                state["order_confirmed"] = False

        return answer

    def _finish(self, answer, started):
        answer = self._process_agent_answer(answer or "")

        self._add(
            {"role": "assistant", "content": answer},
            {
                "type": "agent_message",
                "content": answer,
                "latency_ms": _ms(started),
            },
        )

        return answer

    def reply(self, text):
        started = time.perf_counter()

        previous = self._last_assistant_message()

        self._consent_allowed = (
            CONSENT_TEXT in previous
            and _normalize(text) in POSITIVE_ANSWERS
        )

        immediate_answer = self._process_user_reply(text)

        self._add(
            {"role": "user", "content": text},
            {"type": "user_message", "content": text},
        )

        if immediate_answer:
            return self._finish(immediate_answer, started)

        # Обрабатываем явный ответ на запрос согласия.
        if previous == CONSENT_TEXT:
            normalized = _normalize(text)

            if normalized in POSITIVE_ANSWERS:
                self._execute_direct_tool(
                    "process_personal_data_consent",
                    {"consent": True},
                )

            elif normalized in NEGATIVE_ANSWERS or normalized in {
                "нет не согласна",
                "нет не согласен",
                "нет не оформляйте",
            }:
                self._execute_direct_tool(
                    "process_personal_data_consent",
                    {"consent": False},
                )

                return self._finish(
                    "Без согласия на обработку персональных "
                    "данных оформление карты невозможно.",
                    started,
                )

        # Определяем явный запрос на оформление карты.
        normalized = _normalize(text)

        order_intent = bool(re.search(
            r"\b(хочу|оформить|оформите|заказать|закажите|"
            r"получить|want|order|apply|get)\b",
            normalized,
        ))

        card_intent = bool(re.search(
            r"дебетов|кредитн|карт|debit|credit|card",
            normalized,
        ))

        credit_intent = bool(re.search(
            r"кредитн|credit",
            normalized,
        ))

        handoff_intent = bool(re.search(
            r"потер|украл|оператор|заблокир|"
            r"lost|stolen|human|operator|block",
            normalized,
        ))

        state = self.db.state
        self._handoff_intent = handoff_intent

        address_intent = bool(re.search(
            r"адрес|доставк|address|delivery",
            normalized,
        ))

        change_intent = bool(re.search(
            r"друг|измен|помен|исправ|замен|"
            r"новый|новому|change|different|update",
            normalized,
        ))

        if (
            state["orders"]
            and not state["pending_order"]
            and address_intent
            and change_intent
            and not (order_intent and card_intent)
        ):
            self._notify_handoff()

            result = self._execute_direct_tool(
                "handoff_to_operator",
                {
                    "reason": (
                        "Изменение адреса доставки "
                        "после оформления заказа"
                    )
                },
            )

            if result.get("status") == "transferred":
                return self._finish(
                    "Заказ уже оформлен. Для изменения "
                    "адреса доставки ваш диалог передан "
                    "оператору. Адрес заказа пока не изменен.",
                    started,
                )

            return self._finish(
                "Не удалось передать диалог оператору. "
                "Адрес заказа не изменен.",
                started,
            )

        if (
            order_intent
            and card_intent
            and not handoff_intent
            and not state["orders"]
        ):
            if credit_intent and not state["credit_terms_shown"]:
                result = self._execute_direct_tool(
                    "show_credit_terms", {}
                )
                return self._finish(result["text"], started)

            if not state["consent_saved"]:
                result = self._execute_direct_tool(
                    "request_consent", {}
                )
                return self._finish(result["text"], started)

        # Продолжение оформления после показа условий кредита.
        if (
            previous == CREDIT_TERMS
            and normalized in POSITIVE_ANSWERS
        ):
            if not state["consent_saved"]:
                result = self._execute_direct_tool(
                    "request_consent", {}
                )
                return self._finish(result["text"], started)

            if state["address"]:
                kyc = self._execute_direct_tool(
                    "get_kyc_status", {}
                )

                if kyc.get("status") == "verified":
                    result = self._execute_direct_tool(
                        "prepare_order",
                        {"card_type": "credit"},
                    )

                    if "text" in result:
                        return self._finish(
                            result["text"], started
                        )

        for _ in range(MAX_STEPS):
            start = time.perf_counter()

            response = self.client.chat.completions.create(
                model=self.model,
                messages=self.messages,
                tools=SCHEMAS,
            )

            self.on_event({
                "type": "llm_call",
                "latency_ms": _ms(start),
                "usage": response.usage.model_dump(),
            })

            message = response.choices[0].message

            if not message.tool_calls:
                answer = message.content or ""

                return self._finish(answer, started)

            self.messages.append(
                message.model_dump(exclude_none=True)
            )

            direct_answer = None
            retry_card_type = None

            for call in message.tool_calls:
                if direct_answer is not None:
                    self._add(
                        {
                            "role": "tool",
                            "tool_call_id": call.id,
                            "content": json.dumps({
                                "error": "wait_for_user_reply"
                            }),
                        },
                        {
                            "type": "tool_call",
                            "tool": call.function.name,
                            "args": json.loads(
                                call.function.arguments or "{}"
                            ),
                            "result": {
                                "error": "wait_for_user_reply"
                            },
                            "latency_ms": 0,
                        },
                    )
                    continue

                if call.function.name == "handoff_to_operator":
                    state = self.db.state

                    blocked = (
                        state["pending_order"]
                        and not state["orders"]
                        and not getattr(
                            self, "_handoff_intent", False
                        )
                    )

                    if not blocked:
                        self._notify_handoff()

                name, args, result = self._call_tool(call)

                if name == "handoff_to_operator":
                    if result.get("status") == "transferred":
                        direct_answer = (
                            "Ваш диалог передан оператору."
                        )
                        continue


                # Не сообщаем об успехе, если заказ не создан.
                if name == "create_order":
                    if result.get("status") != "created":
                        if result.get("error") == "order_confirmation_required":
                            pending = self.db.state.get("pending_order")

                            if pending:
                                retry_card_type = pending["card_type"]
                                direct_answer = "Заказ пока не оформлен."
                            else:
                                direct_answer = (
                                    "Заказ пока не оформлен. "
                                    "Необходимо уточнить детали заказа."
                                )
                        else:
                            direct_answer = (
                                "Не удалось оформить заказ. "
                                "Заказ не создан."
                            )
                    else:
                        direct_answer = (
                            "Заказ на карту оформлен. "
                            "Доставка займет до 10 рабочих дней."
                        )

                        if args.get("card_type") == "debit":
                            if (
                                not self.db.state["credit_offer_made"]
                                and not self.db.state["credit_offer_declined"]
                            ):
                                direct_answer += "\n\n" + CREDIT_OFFER
                                self.db.state["credit_offer_made"] = True

                    continue

                if name in (
                    "request_consent",
                    "show_credit_terms",
                    "prepare_order",
                ) and "text" in result:
                    direct_answer = result["text"]

            # Повторно показываем саммари, если подтверждение
            # заказа не было распознано.
            if retry_card_type is not None:
                summary = self._execute_direct_tool(
                    "prepare_order",
                    {"card_type": retry_card_type}
                )

                direct_answer = summary.get(
                    "text", direct_answer
                )

            if direct_answer is not None:
                return self._finish(direct_answer, started)

        return self._finish(
            "Не получилось обработать запрос, попробуй еще раз.",
            started,
        )

    def _notify_handoff(self):
        """Уведомление клиента без нарушения истории LLM."""
        if self.on_event:
            self.on_event({
                "type": "agent_message",
                "content": "Перевожу вас на оператора.",
                "preliminary": True,
                "latency_ms": 0,
            })

    def _execute_direct_tool(self, name, args):
        """Программный вызов инструмента с записью в trace."""
        start = time.perf_counter()
        result = TOOLS[name](self.db, **args)

        self.on_event({
            "type": "tool_call",
            "tool": name,
            "args": args,
            "result": result,
            "latency_ms": _ms(start),
        })

        # Передаем результат модели через корректную пару
        # assistant tool_calls и tool.
        call_id = f"direct_{time.time_ns()}"

        self.messages.append({
            "role": "assistant",
            "tool_calls": [{
                "id": call_id,
                "type": "function",
                "function": {
                    "name": name,
                    "arguments": json.dumps(
                        args, ensure_ascii=False
                    ),
                },
            }],
        })

        self.messages.append({
            "role": "tool",
            "tool_call_id": call_id,
            "content": json.dumps(
                result, ensure_ascii=False
            ),
        })

        return result

    def _call_tool(self, call):
        name = call.function.name
        args = json.loads(call.function.arguments or "{}")

        start = time.perf_counter()

        try:
            if (
                name == "handoff_to_operator"
                and self.db.state["pending_order"]
                and not self.db.state["orders"]
                and not getattr(self, "_handoff_intent", False)
            ):
                result = {
                    "error": "draft_can_be_modified",
                    "instruction": (
                        "Заказ еще не создан. Обнови данные "
                        "черновика и вызови prepare_order."
                    ),
                }

            elif (
                name == "process_personal_data_consent"
                and args.get("consent") is True
                and self.db.state["consent_saved"]
            ):
                result = {
                    "status": "already_saved",
                    "instruction": (
                        "Согласие уже получено. Не запрашивай "
                        "его повторно. Продолжи обработку запроса."
                    ),
                }

            elif (
                name == "process_personal_data_consent"
                and args.get("consent") is True
                and not getattr(self, "_consent_allowed", False)
            ):
                result = {
                    "error": "explicit_user_consent_required"
                }

            else:
                result = TOOLS[name](self.db, **args)

        except (KeyError, TypeError) as error:
            result = {
                "error": f"{type(error).__name__}: {error}"
            }

        self._add(
            {
                "role": "tool",
                "tool_call_id": call.id,
                "content": json.dumps(
                    result,
                    ensure_ascii=False,
                ),
            },
            {
                "type": "tool_call",
                "tool": name,
                "args": args,
                "result": result,
                "latency_ms": _ms(start),
            },
        )

        return name, args, result

    def _add(self, message, event):
        self.messages.append(message)
        self.on_event(event)