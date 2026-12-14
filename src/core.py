"""The per-frame input and the event type shared by every detector and drill. Standard library only."""
from dataclasses import dataclass

FOOT_POINTS = ("left_heel", "left_toe", "right_heel", "right_toe")  # named foot points, as in Observation


@dataclass(frozen=True)
class Observation:
    t_s: float
    ball_xy: tuple | None = None
    ball_diameter_px: float | None = None
    searched_full_frame: bool = False
    left_foot: tuple = ()  # the visible (x, y) points of the foot, heel then toe
    right_foot: tuple = ()
    head_pitch_deg: float | None = None
    # The same points by name, None when not visible (pose: heel 29/30, toe = foot index 31/32).
    left_heel: tuple | None = None
    left_toe: tuple | None = None
    right_heel: tuple | None = None
    right_toe: tuple | None = None


@dataclass(frozen=True)
class Event:
    # Shared: contact, speed, lost_control, reset, head_down, head_up. Drills add their own
    # (tick-tock: touch).
    kind: str
    t_s: float  # when it happened
    reported_t_s: float  # when the system knew; the difference is detection latency
    foot: str | None = None
    value: float | None = None
    source: str | None = None  # lost_control only: "spatial" (ball away / not found) or "rhythm" (touch pace)
