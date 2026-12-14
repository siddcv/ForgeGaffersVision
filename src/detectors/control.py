"""Spatial lost control and reset.

Lost control: the ball is farther than lost_distance_diam from both feet, or not found by a
full-frame search, for lost_control_min_s. A miss in the foot crop alone never counts.
Reset: after lost control, the ball is back within touch_foot_distance_diam of a foot.
Standard library only, causal.
"""
from dataclasses import dataclass, replace

from ..core import Event
from ..features import Features, nearer_foot


@dataclass(frozen=True)
class ControlState:
    lost: bool = False
    far_since_s: float | None = None
    not_found_since_s: float | None = None


def initial_state() -> ControlState:
    return ControlState()


def step(state: ControlState, f: Features, cfg) -> tuple:
    """Advance one frame. Returns (new_state, events)."""
    if f.ball_xy is None:
        # A miss in the foot crop proves nothing; only a full-frame search counts.
        if not f.searched_full_frame:
            return state, []
        since = state.not_found_since_s if state.not_found_since_s is not None else f.t_s
        state = replace(state, not_found_since_s=since, far_since_s=None)
        if not state.lost and f.t_s - since >= cfg.lost_control_min_s:
            return replace(state, lost=True), [Event("lost_control", since, f.t_s, source="spatial")]
        return state, []

    state = replace(state, not_found_since_s=None)
    _, nearest = nearer_foot(f.distances)
    if nearest is None:
        return replace(state, far_since_s=None), []

    if state.lost:
        if nearest <= cfg.touch_foot_distance_diam * f.diameter_px:
            return replace(state, lost=False, far_since_s=None), [Event("reset", f.t_s, f.t_s)]
        return state, []

    if nearest <= cfg.lost_distance_diam * f.diameter_px:
        return replace(state, far_since_s=None), []
    since = state.far_since_s if state.far_since_s is not None else f.t_s
    state = replace(state, far_since_s=since)
    if f.t_s - since >= cfg.lost_control_min_s:
        return replace(state, lost=True), [Event("lost_control", since, f.t_s, source="spatial")]
    return state, []
