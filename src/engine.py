"""The streaming metrics engine: the always-on parts plus the selected drill. Standard library only,
and never reads future frames.

Call step(state, observation, drill, cfg) once per frame; drill is a DrillSpec (drills.get(name)).
Each frame, in this order:
  1. features   ball scale and motion, feet, ball relative to the feet      (always on)
  2. control    spatial lost control and reset                             (always on)
  3. drill      the selected drill's rules only (tick-tock: speed, contact, touch)
  4. rhythm     lost control from a broken rhythm of the drill's rhythm_kind events  (always on)
  5. head       head down / up                                             (always on)
  6. rate       reps per minute, from the drill's rep_kind events          (always on)
Events come back as: drill, control, rhythm, head. Control runs before the drill (a drill may react
to lost control on the same frame) but its events are listed after the drill's. Ports must keep this.
"""
from dataclasses import dataclass
from typing import Any

from . import features as features_module
from .core import Event, Observation
from .detectors import control, head, rate, rhythm
from .drills import DrillContext, DrillSpec
from .features import FeatureState


@dataclass(frozen=True)
class EngineState:
    features: FeatureState
    control: control.ControlState
    rhythm: rhythm.RhythmState
    head: head.HeadState
    rate: rate.RateState
    drill: Any


def initial_state(drill: DrillSpec) -> EngineState:
    return EngineState(
        features=features_module.initial_state(),
        control=control.initial_state(),
        rhythm=rhythm.initial_state(),
        head=head.initial_state(),
        rate=rate.initial_state(),
        drill=drill.initial_state(),
    )


def step(state: EngineState, obs: Observation, drill: DrillSpec, cfg) -> tuple:
    """Advance one frame. Returns (new_state, events)."""
    feature_state, f = features_module.step(state.features, obs, cfg)
    control_state, control_events = control.step(state.control, f, cfg)

    ctx = DrillContext(features=f, events=tuple(control_events), control=control_state)
    drill_state, drill_events = drill.step(state.drill, ctx, cfg)

    rhythm_state, rhythm_events = rhythm.step(
        state.rhythm, drill_events + control_events, drill.rhythm_kind, cfg,
    )
    head_state, head_events = head.step(state.head, obs.t_s, obs.head_pitch_deg, cfg)

    rate_state = state.rate
    for event in drill_events:
        if event.kind == drill.rep_kind:
            rate_state = rate.record(rate_state, event.t_s, cfg)

    events = drill_events + control_events + rhythm_events + head_events
    new_state = EngineState(
        features=feature_state, control=control_state,
        rhythm=rhythm_state, head=head_state, rate=rate_state, drill=drill_state,
    )
    return new_state, events


def rep_rate(state: EngineState, t_s: float, cfg) -> rate.RepRate:
    """Reps per minute as of t_s (see detectors/rate.py)."""
    return rate.rate(state.rate, t_s, cfg)


__all__ = ["EngineState", "Event", "Observation", "initial_state", "rep_rate", "step"]
