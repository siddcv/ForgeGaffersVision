"""Speed over a window: the in-plane distance the ball covers in the time after a moment (e.g. a
touch), as average speed.

Pure, standard library only. open() at the moment, add() on each later frame where the ball moved,
and event() when the window is due or the next touch comes first.
"""
from dataclasses import dataclass, replace

from ..core import Event


@dataclass(frozen=True)
class SpeedWindow:
    foot: str | None = None
    start_t_s: float | None = None
    end_t_s: float | None = None
    distance_m: float = 0.0


def open_window(foot: str | None, t_s: float) -> SpeedWindow:
    return SpeedWindow(foot=foot, start_t_s=t_s, end_t_s=t_s, distance_m=0.0)


def is_open(window: SpeedWindow) -> bool:
    return window.start_t_s is not None


def add(window: SpeedWindow, t_s: float, moved_m: float) -> SpeedWindow:
    return replace(window, end_t_s=t_s, distance_m=window.distance_m + moved_m)


def due(window: SpeedWindow, t_s: float, window_s: float) -> bool:
    return is_open(window) and t_s - window.start_t_s >= window_s


def event(window: SpeedWindow, reported_t_s: float) -> Event | None:
    """A speed event (value in m/s, stamped at the window start), or None if no time has passed."""
    if window.start_t_s is None or window.end_t_s is None:
        return None
    elapsed = window.end_t_s - window.start_t_s
    if elapsed <= 0:
        return None
    return Event("speed", window.start_t_s, reported_t_s, foot=window.foot, value=window.distance_m / elapsed)
