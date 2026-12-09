"""Loading a task module from `tasks/<name>/`.

A task is a Python package under `training/tasks/` that tells the shared tools what is
specific to one kind of adaptation. Every attribute is optional unless marked:

    DESCRIPTION: str                      one line, shown by --help
    VARIANTS: dict[str, str]              variant name -> what it does (needed by augment.py
                                          and consistency.py --synthetic)
    DEFAULT_VARIANTS: str                 comma-separated, augment.py's default --variants
    QUESTIONS: pathlib.Path               default --questions for distill.py / consistency.py
    add_args(ap, tool) -> None            extra options; tool is "augment", "distill" or
                                          "consistency"
    make_noise(args, rng) -> fn           fn(variant, text) -> text; needed with VARIANTS
    group_key(text) -> str                rows with equal keys are duplicates and stay on the
                                          same side of a train/eval split
    accept(text, args) -> bool            distill.py keeps only texts it accepts

Tools load a task with --task <name>.
"""

from __future__ import annotations

import argparse
import importlib
import re
from types import ModuleType

from common.textio import default_key


def load_task(name: str) -> ModuleType:
    if not re.fullmatch(r"[a-z][a-z0-9_]*", name):
        raise SystemExit(f"--task {name!r}: use the folder name under training/tasks/ (a-z, 0-9, _)")
    try:
        return importlib.import_module(f"tasks.{name}")
    except ModuleNotFoundError as e:
        if e.name in (f"tasks.{name}", "tasks"):
            raise SystemExit(f"--task {name}: no training/tasks/{name}/ package")
        raise


def task_from_argv(argv) -> ModuleType | None:
    """Read --task before the full parser is built, so the task can add its own options."""
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--task")
    known, _ = pre.parse_known_args(argv)
    return load_task(known.task) if known.task else None


def group_key_of(task: ModuleType | None):
    return getattr(task, "group_key", default_key) if task else default_key


def noise_of(task: ModuleType, args, rng):
    if not getattr(task, "VARIANTS", None) or not hasattr(task, "make_noise"):
        raise SystemExit(f"task {task.__name__} defines no noise variants")
    return task.make_noise(args, rng)
