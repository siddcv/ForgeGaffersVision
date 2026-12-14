"""Reps per minute: a rolling count of the drill's headline events (DrillSpec.rep_kind), for the
per-minute goal and a live pace readout. Standard library only, causal.

The thresholds keep their touch_* names (touch_minute_s, touch_pace_window_s, touch_pace_min_s);
they apply to whatever the drill counts as a rep.
"""
from dataclasses import dataclass, replace


@dataclass(frozen=True)
class RateState:
    first_t_s: float | None = None
    recent_t_s: tuple = ()  # rep times within the last touch_minute_s, oldest first


@dataclass(frozen=True)
class RepRate:
    last_minute: int  # reps in the last touch_minute_s, the number the goal is set on
    minute_complete: bool  # a full minute has passed since the first rep
    pace_per_min: float | None  # reps in the last touch_pace_window_s, scaled to a minute


def initial_state() -> RateState:
    return RateState()


def record(state: RateState, t_s: float, cfg) -> RateState:
    """Add a rep to the rolling window, dropping reps older than a minute."""
    recent = tuple(t for t in state.recent_t_s if t_s - t < cfg.touch_minute_s) + (t_s,)
    first = state.first_t_s if state.first_t_s is not None else t_s
    return replace(state, recent_t_s=recent, first_t_s=first)


def rate(state: RateState, t_s: float, cfg) -> RepRate:
    """Reps per minute as of t_s, for a live readout. Call on any frame.

    The pace uses a shorter window so it responds within seconds and falls when the player
    stops. Before touch_pace_window_s has passed since the first rep it uses the time so far,
    and it stays None until touch_pace_min_s, when a couple of reps would give a wild number.
    """
    if state.first_t_s is None:
        return RepRate(0, False, None)
    elapsed = t_s - state.first_t_s
    last_minute = sum(0 <= t_s - t < cfg.touch_minute_s for t in state.recent_t_s)
    window = min(cfg.touch_pace_window_s, elapsed)
    pace = None
    if window >= cfg.touch_pace_min_s:
        pace = sum(0 <= t_s - t <= window for t in state.recent_t_s) / window * 60
    return RepRate(last_minute, elapsed >= cfg.touch_minute_s, pace)
