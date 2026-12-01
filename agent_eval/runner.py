"""Прогон: k попыток на таску, вся корзина в потоках, метрики по итогам.

Попытка (trial) — один разговор по таске с чистого листа: то же начальное
состояние, своя мок-БД, новый диалог. Одна попытка ничего не доказывает,
поэтому каждую таску прогоняют k раз.
"""

from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd
from tqdm.auto import tqdm

from agent_eval.graders import grade
from agent_eval.session import iron_user, run_session, scripted_user


def make_user(client, model, task):
    """Кто играет клиента в этой таске: решает колонка entity."""
    if task["entity"] == "iron user":
        return iron_user(client, model, task["iron_user_description"]["system_prompt"])
    return scripted_user(task["script"])


def run_trial(client, task, trial, *, agent_model, user_model, judge, price_input, price_output,
              agent_version="v1"):
    """Одна попытка: разговор, оценка, результат одной строкой.

    Если попытка упала (например, провайдер вернул ошибку), это не провал
    агента: пишем error, а passed оставляем пустым и в метрики не берем.
    """
    row = {"task_id": task["task_id"], "trial": trial, "agent_version": agent_version}
    try:
        session = run_session(client, task, agent_model, make_user(client, user_model, task),
                              price_input, price_output)
        passed, checks = grade(session["trace"], task["expected"], judge=judge)
        return row | {
            "passed": passed,
            "stop_reason": session["stop_reason"],
            "checks": checks,
            "failed": [check.name for check in checks if not check.passed],
            "cost_usd": session["trace"]["usage"]["cost_usd"],
            "dialog": session["dialog"],
            "trace": session["trace"],
            "error": None,
        }
    except Exception as error:
        return row | {"passed": None, "stop_reason": "error", "checks": [], "failed": [],
                      "cost_usd": 0.0, "dialog": [], "trace": None, "error": f"{type(error).__name__}: {error}"}


def run_bucket(client, tasks, k, *, agent_model, user_model, judge, price_input, price_output,
               agent_version="v1", workers=8):
    """Все таски по k попыток. Попытки независимы, поэтому идут параллельно."""
    jobs = [(task, trial) for _, task in tasks.iterrows() for trial in range(1, k + 1)]
    run = lambda job: run_trial(client, job[0], job[1], agent_model=agent_model, user_model=user_model,
                                judge=judge, price_input=price_input, price_output=price_output,
                                agent_version=agent_version)
    trials = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(run, job) for job in jobs]
        # as_completed, а не map: бар двигается по мере готовности попыток, а не по порядку очереди
        bar = tqdm(as_completed(futures), total=len(futures), desc=f"{len(tasks)} тасок × k={k}",
                   unit="попытка", dynamic_ncols=True)
        for future in bar:
            trial = future.result()
            trials.append(trial)
            bar.set_postfix_str(
                "пройдено {}, провал {}, ERROR {}, ${:.3f}".format(
                    sum(row["passed"] is True for row in trials),
                    sum(row["passed"] is False for row in trials),
                    sum(row["error"] is not None for row in trials),
                    sum(row["cost_usd"] for row in trials),
                ))
    order = {(task_id, trial): i for i, (task_id, trial) in enumerate((job[0]["task_id"], job[1]) for job in jobs)}
    trials.sort(key=lambda row: order[(row["task_id"], row["trial"])])
    return pd.DataFrame(trials)


def summary(trials):
    """Метрики по каждой таске: pass@k, pass^k, pass rate, ошибки и стоимость."""
    rows = []
    for task_id, task_trials in trials.groupby("task_id", sort=False):
        done = task_trials["passed"].dropna().astype(bool)
        rows.append({
            "task_id": task_id,
            "попыток": len(task_trials),
            "pass@k": bool(done.any()) if len(done) else None,
            "pass^k": bool(done.all()) if len(done) else None,
            "pass rate": done.mean() if len(done) else None,
            "ERROR": int(task_trials["error"].notna().sum()),
            "cost_usd": round(task_trials["cost_usd"].sum(), 4),
        })
    return pd.DataFrame(rows).set_index("task_id")
