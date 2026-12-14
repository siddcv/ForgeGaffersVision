"""Head down: pitch below head_down_pitch_deg continuously for head_down_min_s.

head_down is stamped when the head went low and reported once it has stayed low long enough;
head_up ends it, with the time spent down as its value. Standard library only, causal.
"""
from dataclasses import dataclass, replace

from ..core import Event


@dataclass(frozen=True)
class HeadState:
    low_since_s: float | None = None
    down_since_s: float | None = None


def initial_state() -> HeadState:
    return HeadState()


def step(state: HeadState, t_s: float, pitch: float | None, cfg) -> tuple:
    """Advance one frame. pitch is None when no head pitch is known this frame."""
    if pitch is None:
        return state, []

    if state.down_since_s is not None:
        if pitch >= cfg.head_down_pitch_deg:
            duration = t_s - state.down_since_s
            return HeadState(), [Event("head_up", t_s, t_s, value=duration)]
        return state, []

    if pitch >= cfg.head_down_pitch_deg:
        return replace(state, low_since_s=None), []
    since = state.low_since_s if state.low_since_s is not None else t_s
    state = replace(state, low_since_s=since)
    if t_s - since >= cfg.head_down_min_s:
        return replace(state, down_since_s=since), [Event("head_down", since, t_s)]
    return state, []
