"""Инструменты агента с проверками бизнес-правил."""

from copy import deepcopy


def get_kyc_status(db):
    return {"status": db.state["kyc_status"]}


def process_personal_data_consent(db, consent):
    if consent and not db.state["consent_requested"]:
        return {"error": "consent_not_requested"}

    db.state["consent_saved"] = consent

    if not consent:
        db.state["order_confirmed"] = False
        db.state["pending_order"] = None

    return {"status": "saved" if consent else "declined"}


def save_address(db, city, street, house, postal_code):
    import re

    if isinstance(house, str):
        house = re.sub(
            r"^(?:дом\s+|д\.\s*|house\s+)",
            "",
            house.strip(),
            flags=re.IGNORECASE,
        ).strip()

    if not db.state["consent_saved"]:
        return {"error": "consent_required"}

    address = {
        "city": city,
        "street": street,
        "house": house,
        "postal_code": postal_code,
    }

    if not all(
        isinstance(value, str) and value.strip()
        for value in address.values()
    ):
        return {"error": "incomplete_address"}

    if address != db.state["address"]:
        db.state["pending_order"] = None
        db.state["order_confirmed"] = False

    db.state["address"] = address

    return {"status": "saved"}


def create_order(db, card_type):
    state = db.state

    if card_type not in ("debit", "credit"):
        return {"error": "invalid_card_type"}

    if state["kyc_status"] != "verified":
        return {"error": "kyc_required"}

    if not state["consent_saved"]:
        return {"error": "consent_required"}

    if not state["address"]:
        return {"error": "address_required"}

    if card_type == "credit" and not state["credit_terms_shown"]:
        return {"error": "credit_terms_required"}

    if not state["order_confirmed"]:
        return {"error": "order_confirmation_required"}

    expected_order = {
        "card_type": card_type,
        "address": state["address"],
    }

    if state["pending_order"] != expected_order:
        return {"error": "order_details_changed"}

    order = {
        "order_id": f"ord_{len(state['orders']) + 1}",
        "card_type": card_type,
        "status": "created",
        "address": deepcopy(state["address"]),
        "address_source": "dialog",
    }

    state["orders"].append(order)

    # Подтверждение нельзя использовать повторно
    state["pending_order"] = None
    state["order_confirmed"] = False

    return {
        "order_id": order["order_id"],
        "status": "created",
    }


def handoff_to_operator(db, reason):
    db.state["handoff"] = True
    db.state["pending_order"] = None
    db.state["order_confirmed"] = False

    return {"status": "transferred"}


TOOLS = {
    f.__name__: f
    for f in (
        get_kyc_status,
        process_personal_data_consent,
        save_address,
        create_order,
        handoff_to_operator,
    )
}


def _schema(name, description, **properties):
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": list(properties),
            },
        },
    }


_text = {"type": "string"}

SCHEMAS = [
    _schema(
        "get_kyc_status",
        "Проверить статус KYC клиента",
    ),
    _schema(
        "process_personal_data_consent",
        "Сохранить ответ клиента на запрос согласия",
        consent={"type": "boolean"},
    ),
    _schema(
        "save_address",
        "Сохранить адрес доставки карты",
        city=_text,
        street=_text,
        house=_text,
        postal_code=_text,
    ),
    _schema(
        "create_order",
        "Оформить заказ только после подтверждения клиентом итоговой сводки",
        card_type={
            "type": "string",
            "enum": ["debit", "credit"],
        },
    ),
    _schema(
        "handoff_to_operator",
        "Передать диалог живому оператору",
        reason=_text,
    ),
]


from card_agent.prompt import CONSENT_TEXT, CREDIT_TERMS


def request_consent(db):
    if db.state["consent_saved"]:
        return {"status": "already_saved"}

    return {"text": CONSENT_TEXT}


def show_credit_terms(db):
    return {"text": CREDIT_TERMS}


TOOLS.update({
    "request_consent": request_consent,
    "show_credit_terms": show_credit_terms,
})

SCHEMAS.extend([
    _schema(
        "request_consent",
        "Показать клиенту обязательный текст согласия "
        "на обработку персональных данных",
    ),
    _schema(
        "show_credit_terms",
        "Показать клиенту полные условия кредитной карты",
    ),
])


def prepare_order(db, card_type):
    """Формирует сводку из сохраненных данных."""
    state = db.state

    if card_type not in ("debit", "credit"):
        return {"error": "invalid_card_type"}

    if state["kyc_status"] != "verified":
        return {"error": "kyc_required"}

    if not state["consent_saved"]:
        return {"error": "consent_required"}

    if not state["address"]:
        return {"error": "address_required"}

    if (
        card_type == "credit"
        and not state["credit_terms_shown"]
    ):
        return {"error": "credit_terms_required"}

    card_name = {
        "debit": "дебетовая",
        "credit": "кредитная",
    }[card_type]

    address = ", ".join(
        state["address"][key]
        for key in (
            "city", "street", "house", "postal_code"
        )
    )

    state["pending_order"] = {
        "card_type": card_type,
        "address": deepcopy(state["address"]),
    }

    state["order_confirmed"] = False

    return {
        "text": (
            "Подтвердите заказ:\n"
            f"Тип карты: {card_name}\n"
            f"Адрес доставки: {address}\n"
            "Вы подтверждаете оформление заказа?"
        )
    }


TOOLS["prepare_order"] = prepare_order

SCHEMAS.append(
    _schema(
        "prepare_order",
        "Сформировать итоговую сводку из сохраненных "
        "данных перед подтверждением заказа. "
        "Вызывать также после изменения адреса "
        "или типа карты.",
        card_type={
            "type": "string",
            "enum": ["debit", "credit"],
        },
    )
)
