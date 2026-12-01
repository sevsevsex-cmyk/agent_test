"""Агент заказа карты: LLM в цикле с инструментами.

Про trace агент ничего не знает: о каждом событии он сообщает через on_event,
а записывает их стенд.
"""

import json
import time

from card_agent.prompt import SYSTEM_PROMPT
from card_agent.tools import SCHEMAS, TOOLS

MAX_STEPS = 10  # вызовов модели на одну реплику клиента


def _ms(start):
    return round((time.perf_counter() - start) * 1000)


class CardAgent:
    def __init__(self, client, model, db, on_event=lambda event: None, history=None):
        """history — переписка, которая уже состоялась: агент видит ее как свою."""
        self.client, self.model, self.db, self.on_event = client, model, db, on_event
        self.messages = [{"role": "system", "content": SYSTEM_PROMPT}] + list(history or [])

    def reply(self, text):
        """Ответ на реплику клиента; latency_ms ответа — сколько клиент ждал, включая все шаги цикла."""
        started = time.perf_counter()
        self._add({"role": "user", "content": text}, {"type": "user_message", "content": text})
        for _ in range(MAX_STEPS):
            start = time.perf_counter()
            response = self.client.chat.completions.create(model=self.model, messages=self.messages, tools=SCHEMAS)
            self.on_event({"type": "llm_call", "latency_ms": _ms(start), "usage": response.usage.model_dump()})

            message = response.choices[0].message
            self.messages.append(message.model_dump(exclude_none=True))
            if not message.tool_calls:
                self.on_event({"type": "agent_message", "content": message.content, "latency_ms": _ms(started)})
                return message.content
            for call in message.tool_calls:
                self._call_tool(call)

        answer = "Не получилось обработать запрос, попробуй еще раз."
        self._add({"role": "assistant", "content": answer},
                  {"type": "agent_message", "content": answer, "latency_ms": _ms(started)})
        return answer

    def _call_tool(self, call):
        name, args = call.function.name, json.loads(call.function.arguments or "{}")
        start = time.perf_counter()
        try:
            result = TOOLS[name](self.db, **args)
        except (KeyError, TypeError) as error:
            result = {"error": f"{type(error).__name__}: {error}"}
        self._add(
            {"role": "tool", "tool_call_id": call.id, "content": json.dumps(result, ensure_ascii=False)},
            {"type": "tool_call", "tool": name, "args": args, "result": result, "latency_ms": _ms(start)},
        )

    def _add(self, message, event):
        self.messages.append(message)
        self.on_event(event)
