"""Drill registry. To add a drill: write drills/<name>.py with a SPEC (see base.py and
docs/ADDING_A_DRILL.md), add its thresholds to config.Config as <name>_* fields, and list it here."""
from .base import DrillContext, DrillSpec
from . import tick_tock

DRILLS = {spec.name: spec for spec in (tick_tock.SPEC,)}
DEFAULT_DRILL = "tick_tock"


def get(name: str | None = None) -> DrillSpec:
    """The drill with this name (also accepts "tick-tock" style names). None gives the default."""
    key = (name or DEFAULT_DRILL).strip().lower().replace("-", "_").replace(" ", "_")
    if key not in DRILLS:
        raise KeyError(f"unknown drill {name!r}; known drills: {', '.join(sorted(DRILLS))}")
    return DRILLS[key]


__all__ = ["DRILLS", "DEFAULT_DRILL", "DrillContext", "DrillSpec", "get"]
