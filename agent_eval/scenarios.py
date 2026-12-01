"""Карточки сценариев: роль ученика, эталон адреса, ожидаемое состояние."""

from pathlib import Path

import yaml


def load_scenarios(path):
    cards = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    return {card["id"]: card for card in cards}
