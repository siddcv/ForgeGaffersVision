"""Sequence blocks: a minimum gap between touches, and holding a touch until the next one confirms it.

Pure, standard library only; thresholds are arguments.
"""
from dataclasses import dataclass, replace


def too_soon(last_t_s: float | None, t_s: float, min_interval_s: float) -> bool:
    """t_s comes less than min_interval_s after the last one."""
    return last_t_s is not None and t_s - last_t_s < min_interval_s


@dataclass(frozen=True)
class Pending:
    """A touch held until the next touch confirms it, with a condition the drill marks in between
    (tick-tock: the ball crossed the midpoint)."""
    foot: str | None = None
    t_s: float | None = None
    condition: bool = False


NONE = Pending()


def hold(foot: str, t_s: float) -> Pending:
    return Pending(foot, t_s, False)


def mark(pending: Pending) -> Pending:
    return replace(pending, condition=True)


def within(pending: Pending, t_s: float, max_s: float) -> bool:
    """t_s is no more than max_s after the held touch."""
    return t_s - pending.t_s <= max_s


def confirms(pending: Pending, foot: str, t_s: float, max_s: float, other_foot: bool = True) -> bool:
    """The touch (foot, t_s) confirms the held one: the held touch's condition was met, the touch
    is by the other foot (or the same, with other_foot=False) and comes within max_s."""
    if pending.foot is None or not pending.condition:
        return False
    right_foot = foot != pending.foot if other_foot else foot == pending.foot
    return right_foot and within(pending, t_s, max_s)
