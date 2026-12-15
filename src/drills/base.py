"""What a drill module provides. Standard library only.

A drill is the rule-based part specific to one exercise, built from the blocks in src/blocks/. The
engine runs the always-on parts for every drill (features, spatial lost control, rhythm, head, reps
per minute) and only the selected drill's step, once per frame, with a DrillContext. The drill
returns its own events (tick-tock: speed, contact, touch).

Drill thresholds are flat fields of config.Config named <drill>_*, like every other threshold, so the
config stays one flat record that ports and test vectors read the same way.
"""
from dataclasses import dataclass
from typing import Any, Callable

from ..detectors.control import ControlState
from ..features import Features


@dataclass(frozen=True)
class DrillContext:
    """What a drill sees on one frame, after the always-on parts have run."""
    features: Features
    events: tuple  # this frame's always-on events so far: spatial lost_control / reset
    control: ControlState  # after this frame (control.lost)


@dataclass(frozen=True)
class DrillSpec:
    name: str  # registry key, CLI --drill value and data/manifest.csv "take"
    title: str  # shown on the overlay
    rep_kind: str  # the headline event: counted per foot, scored first, and the per-minute rate
    count_kinds: tuple  # event kinds counted per foot on the overlay and in reports, headline first
    rhythm_kind: str | None  # event kind the rhythm ball-loss detector times, or None for no rhythm check
    goal_field: str  # Config field with this drill's reps-per-minute goal (<drill>_per_minute_goal)
    initial_state: Callable[[], Any]
    step: Callable  # (state, DrillContext, cfg) -> (state, events); pure, causal
    # Hand labels and scoring (label_clip.py, evaluate.py). Shared kinds (lost_control, reset,
    # head_down) are added by those tools for every drill.
    rep_label_tolerance_field: str = "eval_touch_tolerance_s"  # Config field: rep match window
    rep_per_foot: bool = True  # labels and reports split reps by foot
