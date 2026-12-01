"""Окно чата с агентом прямо в тетрадке. По «Завершить» разговор сохраняется как trace."""

import html

import ipywidgets as widgets
from card_agent import CardAgent, MockDB

from agent_eval.traces import Tracer, save_trace

# column-reverse держит ленту прокрученной вниз; полупрозрачные фоны читаются в светлой и темной теме
STYLE = """<style>
.chat-log {display: flex; flex-direction: column-reverse; gap: 6px; height: 360px; overflow-y: auto;
           padding: 10px; border: 1px solid rgba(128,128,128,.3); border-radius: 8px}
.chat-log .msg {max-width: 75%; padding: 6px 10px; border-radius: 12px; white-space: pre-wrap; line-height: 1.4}
.chat-log .user {align-self: flex-end; background: rgba(70,140,255,.2)}
.chat-log .agent {align-self: flex-start; background: rgba(128,128,128,.15)}
.chat-log .note {align-self: center; opacity: .6; font-size: 12px}
</style>"""


def chat(client, model, scenario, price_input, price_output, folder="data/traces/live", max_turns=15):
    db = MockDB()
    tracer = Tracer(scenario["id"], model)
    agent = CardAgent(client, model, db, on_event=tracer)
    messages = []  # (роль, текст), роль: user | agent | note

    card = widgets.HTML(f"<b>{scenario['title']}</b><div style='white-space: pre-wrap'>{html.escape(scenario['brief'].strip())}</div>")
    log = widgets.HTML()
    box = widgets.Text(placeholder="Напиши сообщение и нажми Enter", continuous_update=False, layout=widgets.Layout(flex="1"))
    finish = widgets.Button(description="Завершить")
    counter = widgets.Label()

    def turns():
        return sum(role == "user" for role, _ in messages)

    def render():
        bubbles = "".join(f'<div class="msg {role}">{html.escape(text)}</div>' for role, text in reversed(messages))
        log.value = f'{STYLE}<div class="chat-log">{bubbles}</div>'
        counter.value = f"{turns()}/{max_turns}"

    def say(role, text):
        messages.append((role, text))
        render()

    def on_submit(change):
        text = change["new"].strip()
        if not text or box.disabled:
            return
        box.value = ""
        say("user", text)
        say("note", "агент печатает…")
        try:
            messages[-1] = ("agent", agent.reply(text) or "")
        except Exception as error:  # ошибка API не должна ронять чат
            messages[-1] = ("note", f"Ошибка: {error}")
        render()
        if turns() >= max_turns:
            end("Лимит сообщений исчерпан")

    def end(reason):
        box.disabled = finish.disabled = True
        if not tracer.events:
            return say("note", "Разговора не было, trace не сохранен")
        path = save_trace(tracer.trace(db.snapshot(), price_input, price_output), folder)
        say("note", f"{reason}. Trace сохранен: {path.name}")

    box.observe(on_submit, names="value")
    finish.on_click(lambda _: end("Разговор завершен"))
    render()
    return widgets.VBox([card, log, widgets.HBox([box, finish, counter])])
