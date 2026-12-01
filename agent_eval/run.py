"""Прогон корзины одной командой: срез тасок, k попыток, артефакты на диск.

    python -m agent_eval.run --trials 3
    python -m agent_eval.run --trials 3 --tags address
    python -m agent_eval.run --bucket handoff --agent-version v2

Артефакты складываются как в живом проекте: папка на прогон, внутри по JSON на
каждую таску со всеми ее попытками и summary.json со сводкой. Папка нумерованная,
поэтому прогоны не перетирают друг друга и их можно сравнивать между собой.
"""

import argparse
import json
import re
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import pandas as pd

from agent_eval.graders import make_judge
from agent_eval.llm import make_client
from agent_eval.runner import run_bucket, summary

ROOT = Path(__file__).resolve().parents[1]  # пути по умолчанию не зависят от того, откуда запускают
TASKS_PATH = ROOT / "04_practice2_production/data/tasks.csv"
RUNS_PATH = ROOT / "04_practice2_production/data/runs"
JSON_COLUMNS = ("iron_user_description", "start_state", "script", "stopping_criteria", "expected")


def load_tasks(path=TASKS_PATH):
    """Таблица тасок: вложенные колонки лежат в ячейках JSON-строками."""
    parse = lambda cell: json.loads(cell) if cell.strip() else None
    return pd.read_csv(path, converters={column: parse for column in JSON_COLUMNS})


def select(tasks, bucket=None, tags=None, task_id=None):
    """Срез корзины: по корзине, по любому из тегов, по одной таске."""
    if bucket:
        tasks = tasks[tasks["bucket"] == bucket]
    if tags:
        wanted = set(tags)
        tasks = tasks[tasks["tags"].fillna("").apply(
            lambda cell: bool(wanted & {tag.strip() for tag in cell.split(",")}))]
    if task_id:
        tasks = tasks[tasks["task_id"] == task_id]
    return tasks


def next_run_dir(root=RUNS_PATH):
    """Следующая папка прогона: run_001_041126, run_002_041126, …"""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    used = [int(match.group(1)) for path in root.iterdir()
            if (match := re.match(r"run_(\d+)_", path.name))]
    index = max(used, default=0) + 1
    while (run_dir := root / f"run_{index:03d}_{datetime.now():%d%m%y}").exists():
        index += 1
    run_dir.mkdir(parents=True)
    return run_dir


def save_run(run_dir, tasks, trials, metrics, settings):
    """Один JSON на таску со всеми попытками плюс summary.json со сводкой."""
    run_dir = Path(run_dir)
    descriptions = tasks.set_index("task_id")

    for task_id, task_trials in trials.groupby("task_id", sort=False):
        task = descriptions.loc[task_id]
        artifact = {
            "task_id": task_id,
            "description": task["description"],
            "bucket": task["bucket"],
            "tags": task["tags"],
            "entity": task["entity"],
            "expected": task["expected"],
            "metrics": json.loads(metrics.loc[[task_id]].to_json(orient="records"))[0],
            "trials": [{
                "trial": row["trial"],
                "agent_version": row["agent_version"],
                "passed": row["passed"],
                "stop_reason": row["stop_reason"],
                "failed": row["failed"],
                "checks": [asdict(check) for check in row["checks"]],
                "cost_usd": row["cost_usd"],
                "error": row["error"],
                "dialog": row["dialog"],
                "trace": row["trace"],
            } for _, row in task_trials.iterrows()],
        }
        (run_dir / f"{task_id}.json").write_text(
            json.dumps(artifact, ensure_ascii=False, indent=2), encoding="utf-8")

    done = trials["passed"].dropna()
    report = {
        "settings": settings,
        "totals": {
            "тасок": int(trials["task_id"].nunique()),
            "попыток": int(len(trials)),
            "пройдено попыток": int(done.astype(bool).sum()),
            "ERROR": int(trials["error"].notna().sum()),
            "cost_usd": round(float(trials["cost_usd"].sum()), 4),
        },
        "tasks": json.loads(metrics.reset_index().to_json(orient="records")),
        "failed": sorted(metrics.index[metrics["pass^k"] != True].tolist()),  # noqa: E712 — None тоже не прошёл
    }
    (run_dir / "summary.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def load_run(run_dir):
    """Сводка прогона и артефакты тасок из папки."""
    run_dir = Path(run_dir)
    report = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    tasks = {path.stem: json.loads(path.read_text(encoding="utf-8"))
             for path in sorted(run_dir.glob("*.json")) if path.name != "summary.json"}
    return report, tasks


def main():
    parser = argparse.ArgumentParser(description="Прогон корзины тасок по агенту заказа карты")
    parser.add_argument("--tasks", default=str(TASKS_PATH), help="таблица тасок")
    parser.add_argument("--bucket", help="гонять только эту корзину")
    parser.add_argument("--tags", nargs="+", help="гонять таски с любым из тегов")
    parser.add_argument("--task", help="гонять одну таску")
    parser.add_argument("--trials", type=int, default=1, help="попыток на таску (это k)")
    parser.add_argument("--agent-version", default="v1", help="метка версии агента в артефактах")
    parser.add_argument("--base-url", default="https://polza.ai/api/v1/")
    parser.add_argument("--agent-model", default="openai/gpt-4.1")
    parser.add_argument("--iron-model", default="openai/gpt-4.1-mini")
    parser.add_argument("--judge-model", default="openai/gpt-4.1")
    parser.add_argument("--price-input", type=float, default=2.0, help="$ за 1M входных токенов")
    parser.add_argument("--price-output", type=float, default=8.0, help="$ за 1M выходных токенов")
    parser.add_argument("--workers", type=int, default=8, help="попыток одновременно")
    parser.add_argument("--out", default=str(RUNS_PATH), help="куда складывать артефакты")
    args = parser.parse_args()

    tasks = select(load_tasks(args.tasks), args.bucket, args.tags, args.task)
    if tasks.empty:
        raise SystemExit("Под такой срез не попала ни одна таска")

    print(f"тасок: {len(tasks)}, k = {args.trials} -> попыток: {len(tasks) * args.trials}")
    client = make_client(args.base_url)
    trials = run_bucket(
        client, tasks, args.trials,
        agent_model=args.agent_model,
        user_model=args.iron_model,
        judge=make_judge(client, args.judge_model),
        price_input=args.price_input,
        price_output=args.price_output,
        agent_version=args.agent_version,
        workers=args.workers,
    )
    metrics = summary(trials)

    run_dir = next_run_dir(args.out)
    settings = {
        "agent_version": args.agent_version,
        "k": args.trials,
        "срез": {"bucket": args.bucket, "tags": args.tags, "task": args.task},
        "модели": {"агент": args.agent_model, "клиент": args.iron_model, "судья": args.judge_model},
        "время": f"{datetime.now():%Y-%m-%d %H:%M:%S}",
    }
    report = save_run(run_dir, tasks, trials, metrics, settings)

    print()
    print(metrics.to_string())
    print()
    print(json.dumps(report["totals"], ensure_ascii=False, indent=2))
    print("артефакты:", run_dir)


if __name__ == "__main__":
    main()
