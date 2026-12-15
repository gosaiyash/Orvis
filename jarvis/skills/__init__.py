"""Skills package for Jarvis assistant."""

from __future__ import annotations


def load_all_skills() -> None:
    """Discover and import all skill modules so their @tool decorators execute."""
    from jarvis.skills.basics import calc_tool, time_tools, timer_tool
    from jarvis.skills.files import file_tools
    from jarvis.skills.github import github_read_tools, github_write_tools
    from jarvis.skills.memory import memory_tools
    from jarvis.skills.productivity import productivity_tools
    from jarvis.skills.rag import rag_tools
    from jarvis.skills.system import app_tool, system_tools
    from jarvis.skills.web import web_tools
