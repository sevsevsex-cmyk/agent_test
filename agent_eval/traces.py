"""Trace разговора: сбор из событий агента, сохранение и загрузка."""

import json
import time
from datetime import datetime
from pathlib import Path


class Tracer:
    """Подписывается на события агента и собирает из них trace в формате статьи."""

    def __init__(self, scenario_id, model):
        self.scenario_id, self.model = scenario_id, model
        self.events, self.llm_calls = [], []
        self.started = None

    def __call__(self, event):
        now = time.perf_counter()
        if self.started is None:
            self.started = now
        event = event | {"t_ms": round((now - self.started) * 1000)}  # время от первой реплики клиента
        (self.llm_calls if event["type"] == "llm_call" else self.events).append(event)

    def trace(self, final_state, price_input, price_output):
        input_tokens = sum(c["usage"]["prompt_tokens"] for c in self.llm_calls)
        output_tokens = sum(c["usage"]["completion_tokens"] for c in self.llm_calls)
        latency = sum(e["latency_ms"] for e in self.events if e["type"] == "agent_message")
        return {
            "case_id": f"{datetime.now():%Y%m%d_%H%M%S}_{self.scenario_id}",
            "scenario_id": self.scenario_id,
            "model": self.model,
            "events": self.events,
            "final_state": final_state,
            "usage": {
                "steps": len(self.llm_calls),
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "cost_usd": round((input_tokens * price_input + output_tokens * price_output) / 1e6, 6),
                "total_latency_ms": latency,  # сумма задержек ответов агента, без времени, пока человек печатает
            },
        }


def save_trace(trace, folder):
    path = Path(folder) / f"{trace['case_id']}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(trace, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def load_traces(folder):
    """Все trace из папки в порядке времени."""
    return [json.loads(p.read_text(encoding="utf-8")) for p in sorted(Path(folder).glob("*.json"))]
