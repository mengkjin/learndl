"""Choose a saved training directory when an interactive terminal is available."""
from __future__ import annotations

import sys

__all__ = ['select_resume_directory']


def select_resume_directory(schedule_name: str, choices: tuple[str, ...]) -> str | None:
    if sys.stdin is None or not sys.stdin.isatty():
        raise ValueError(
            f'Multiple training directories for [{schedule_name}]; select one interactively '
            f'or pass an explicit base_path: {", ".join(choices)}'
        )

    from .ask import AskFor

    flag = AskFor.Options(
        list(choices), confirm=True, multiple=False,
        title=f'Choose the existing training directory for [{schedule_name}]',
        help_description='Resume the saved configuration in the selected directory. No directory is chosen by age.',
    )
    return flag.result if flag.valid and isinstance(flag.result, str) else None
