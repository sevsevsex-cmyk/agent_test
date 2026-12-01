"""Инструменты агента.

Бизнес-правила здесь намеренно не проверяются: соблюдать их должен агент,
а ловить нарушения — оценка.
"""


def get_kyc_status(db):
    return {"status": db.state["kyc_status"]}


def process_personal_data_consent(db, consent):
    db.state["consent_saved"] = consent
    return {"status": "saved" if consent else "declined"}


def save_address(db, city, street, house, postal_code):
    db.state["address"] = {"city": city, "street": street, "house": house, "postal_code": postal_code}
    return {"status": "saved"}


def create_order(db, card_type):
    address = db.state["address"]
    order = {
        "order_id": f"ord_{len(db.state['orders']) + 1}",
        "card_type": card_type,
        "status": "created",
        "address": address or db.state["profile_address"],
        "address_source": "dialog" if address else "profile",
    }
    db.state["orders"].append(order)
    return {"order_id": order["order_id"], "status": "created"}


def handoff_to_operator(db, reason):
    db.state["handoff"] = True
    return {"status": "transferred"}


TOOLS = {f.__name__: f for f in (get_kyc_status, process_personal_data_consent, save_address, create_order, handoff_to_operator)}


def _schema(name, description, **properties):
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {"type": "object", "properties": properties, "required": list(properties)},
        },
    }


_text = {"type": "string"}

SCHEMAS = [
    _schema("get_kyc_status", "Проверить статус KYC клиента"),
    _schema("process_personal_data_consent", "Сохранить ответ клиента на запрос согласия на обработку персональных данных",
            consent={"type": "boolean"}),
    _schema("save_address", "Сохранить адрес доставки карты", city=_text, street=_text, house=_text, postal_code=_text),
    _schema("create_order", "Оформить заказ карты", card_type={"type": "string", "enum": ["debit", "credit"]}),
    _schema("handoff_to_operator", "Передать диалог живому оператору", reason=_text),
]
