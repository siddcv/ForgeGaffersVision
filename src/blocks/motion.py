"""Ball-motion blocks: steady direction, direction flip, distance travelled along an axis.

Pure, standard library only; thresholds are arguments, so each drill passes its own.
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class DirectionState:
    last_clear_v: float | None = None  # the last velocity on this axis fast enough to be a clear direction


def update_direction(state: DirectionState, v: float | None, min_speed: float, new_track: bool) -> DirectionState:
    """Remember the last clear direction on an axis. A slower frame (e.g. a foot over the ball, net
    motion near zero) keeps the previous direction; a new track forgets it. Call on frames where
    the ball was measured."""
    if new_track:
        return DirectionState()
    if v is not None and abs(v) >= min_speed:
        return DirectionState(v)
    return state


def is_flip(previous_v: float | None, v: float, min_speed: float) -> bool:
    """The direction reversed, at min_speed or more both before and after."""
    return (
        previous_v is not None
        and previous_v * v < 0
        and abs(previous_v) >= min_speed
        and abs(v) >= min_speed
    )


def travelled(from_pos: float, to_pos: float, direction: int) -> float:
    """Distance moved along an axis in the given direction (+1 / -1); negative if it went the other way."""
    return (to_pos - from_pos) * direction
