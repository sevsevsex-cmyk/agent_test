"""Мок-БД банка: один клиент, состояние сбрасывается перед каждым разговором."""

from copy import deepcopy

INITIAL_STATE = {
    "kyc_status": "verified",
    "profile_address": "ул. Глушко, 1",
    "consent_saved": False,
    "address": None,
    "orders": [],
    "handoff": False,
}


class MockDB:
    def __init__(self, initial_state=None):
        """initial_state переопределяет поля INITIAL_STATE: например, заказ, оформленный до разговора."""
        self.initial_state = INITIAL_STATE | (initial_state or {})
        self.reset()

    def reset(self):
        self.state = deepcopy(self.initial_state)

    def snapshot(self) -> dict:
        """Состояние после разговора: это и есть final_state в trace."""
        return deepcopy(self.state) | {"address_saved": self.state["address"] is not None}
