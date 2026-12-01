"""Клиент LLM для агента и судьи.

Ключ берётся из .env в корне проекта, адрес провайдера и модели задаются в тетрадке.
Подходит любой провайдер с OpenAI-совместимым API.
"""

from __future__ import annotations

import os

from dotenv import find_dotenv, load_dotenv
from openai import OpenAI


def make_client(base_url: str) -> OpenAI:
    """Создать клиент по адресу провайдера; ключ читается из LLM_API_KEY."""
    load_dotenv(find_dotenv(usecwd=True))
    api_key = os.getenv("LLM_API_KEY")
    if not api_key:
        raise RuntimeError("Не найден LLM_API_KEY: скопируй .env.example в .env в корне проекта и подставь ключ")
    if not base_url:
        raise RuntimeError("Не задан BASE_URL: укажи адрес API провайдера в ячейке настроек")
    return OpenAI(api_key=api_key, base_url=base_url)
