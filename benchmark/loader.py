"""Load and validate the benchmark's JSON task catalog."""

import json
from pathlib import Path

from benchmark.types import CATEGORIES, DIFFICULTIES, TaskSpec

__all__ = ["CATEGORIES", "DEFAULT_CHALLENGES_DIR", "DIFFICULTIES", "load_tasks"]

DEFAULT_CHALLENGES_DIR = Path(__file__).resolve().parent.parent / "challenges"


def load_tasks(directory: Path = DEFAULT_CHALLENGES_DIR) -> list[TaskSpec]:
    """Read the catalog and return tasks in task ID order."""
    tasks: dict[str, TaskSpec] = {}
    for path in sorted(directory.glob("*.json")):
        with path.open(encoding="utf-8") as file:
            record = json.load(file)
        record["tags"] = tuple(record.get("tags", ()))
        task = TaskSpec(**record)
        task.validate()
        if task.task_id in tasks:
            raise ValueError(f"Duplicate task_id {task.task_id!r} in {path}")
        tasks[task.task_id] = task

    return [tasks[task_id] for task_id in sorted(tasks)]
