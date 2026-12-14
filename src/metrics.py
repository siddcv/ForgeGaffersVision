"""Streaming drill metrics: the entry point the pipeline, tools and tests call. Standard library only,
and never reads future frames.

Call step(state, observation, cfg, drill) once per frame; drill defaults to the tick-tock. cfg is any
object with the threshold fields of config.Config, passed in so this package imports nothing but the
standard library.

The work is split so a new drill reuses everything but its own rule:
  core.py        Observation (per-frame input) and Event
  features.py    shared per-frame measurements (ball motion and scale, feet, ball vs feet)
  detectors/     always-on detectors: control (lost control / reset), rhythm, head, rate
  blocks/        building blocks drills compose: motion, proximity, speed window, sequence
  drills/        one module per drill (its rules), with a registry (drills.get)
  engine.py      runs the always-on parts and the selected drill in a fixed order each frame

Event kinds, always on: lost_control (source "spatial" or "rhythm"), reset, head_down, head_up.
Plus the drill's own; tick-tock: contact (any touch on the ball, reported at once), speed, and touch
(a contact that sent the ball across to the other foot, reported about one touch gap later).
"""
from . import drills, engine
from .core import Event, Observation
from .detectors.rate import RepRate
from .drills import DrillSpec
from .engine import EngineState
from .blocks.motion import is_flip as is_reversal  # noqa: F401  (re-exported helpers)
from .blocks.proximity import (  # noqa: F401
    crossed_midpoint, foot_by_direction, foot_distance, mean_x, nearer_foot,
)
from .features import smooth_diameter  # noqa: F401

State = EngineState
TouchRate = RepRate  # the tick-tock's reps are touches


def initial_state(drill: DrillSpec | str | None = None) -> EngineState:
    return engine.initial_state(_spec(drill))


def step(state: EngineState, obs: Observation, cfg, drill: DrillSpec | str | None = None) -> tuple:
    """Advance one frame. Returns (new_state, events)."""
    return engine.step(state, obs, _spec(drill), cfg)


def rep_rate(state: EngineState, t_s: float, cfg) -> RepRate:
    """The drill's reps per minute as of t_s, for a live readout. Call on any frame."""
    return engine.rep_rate(state, t_s, cfg)


touch_rate = rep_rate


def count_lost_control(events) -> dict:
    """Number of lost_control events from each detector."""
    counts = {"spatial": 0, "rhythm": 0}
    for event in events:
        if event.kind == "lost_control" and event.source in counts:
            counts[event.source] += 1
    return counts


def _spec(drill) -> DrillSpec:
    return drill if isinstance(drill, DrillSpec) else drills.get(drill)


__all__ = [
    "Event", "Observation", "RepRate", "State", "TouchRate", "count_lost_control", "initial_state",
    "rep_rate", "step", "touch_rate",
]
