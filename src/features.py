"""Per-frame measurements every drill shares: ball scale and motion, feet, and the ball relative to
the feet. Computed once per frame, before any detector or drill. Standard library only, causal.

step(state, observation, cfg) -> (state, Features). Features also carries the values from the last
frame the ball was measured on (prev_*), since contact rules compare this frame with that one.

Foot points by name (core.FOOT_POINTS: left_heel, left_toe, right_heel, right_toe), for drills whose
rules depend on how a particular part of the foot moves relative to the ball:
  foot_points        (x, y) pixels of each visible point
  foot_offsets_diam  (dx, dy) of each visible point from the ball centre, in ball diameters
                     (+x right, +y down in the image; a toe resting on top of the ball has dy near
                     -0.5); only on frames where the ball is measured
  foot_velocity_mps  (vx, vy) of each visible point since its last visible frame (within
                     touch_max_gap_s), once the ball's size is known so pixels convert to meters
"""
import math
from dataclasses import dataclass, field, replace

from .blocks.motion import is_flip as is_reversal  # noqa: F401  (older name, re-exported)
from .blocks.proximity import (  # noqa: F401  (re-exported for older imports)
    crossed_midpoint, foot_by_direction, foot_distance, mean_x, nearer_foot,
)
from .core import FOOT_POINTS, Observation


@dataclass(frozen=True)
class FeatureState:
    diameter_px: float | None = None  # smoothed ball diameter
    last_ball_t_s: float | None = None
    last_ball_xy: tuple | None = None
    last_foot_distances: tuple | None = None
    last_feet_x: tuple | None = None  # (left, right) mean foot x on the last ball frame
    last_points: dict = field(default_factory=dict)  # name -> (t_s, (x, y)) when last visible


@dataclass(frozen=True)
class Features:
    t_s: float
    ball_xy: tuple | None  # the detection as given; None when no ball was detected
    diameter_px: float | None  # smoothed over frames
    searched_full_frame: bool
    left_foot: tuple
    right_foot: tuple
    feet_x: tuple  # (left, right) mean x of each foot's points, None for a foot not seen
    head_pitch_deg: float | None
    # The ball is measured on this frame: detected, and its size known, so pixels convert to meters.
    tracked: bool = False
    meters_per_px: float | None = None
    distances: tuple = (None, None)  # ball to the nearest point of the (left, right) foot, pixels
    # First measured frame after a gap longer than touch_max_gap_s: no velocity yet.
    new_track: bool = False
    vx_mps: float | None = None  # image x velocity since the last measured frame
    vy_mps: float | None = None
    moved_m: float | None = None  # distance moved since the last measured frame
    # The last measured frame before this one.
    prev_ball_t_s: float | None = None
    prev_ball_xy: tuple | None = None
    prev_distances: tuple | None = None
    prev_feet_x: tuple | None = None
    # Named foot points (see the module docstring).
    foot_points: dict = field(default_factory=dict)
    foot_offsets_diam: dict = field(default_factory=dict)
    foot_velocity_mps: dict = field(default_factory=dict)

    @property
    def speed_mps(self) -> float | None:
        if self.vx_mps is None or self.vy_mps is None:
            return None
        return math.hypot(self.vx_mps, self.vy_mps)


def initial_state() -> FeatureState:
    return FeatureState()


def smooth_diameter(previous: float | None, measured: float | None, weight: float) -> float | None:
    if measured is None or measured <= 0:
        return previous
    if previous is None:
        return measured
    return weight * measured + (1 - weight) * previous


def foot_points(obs: Observation) -> dict:
    """The visible named foot points of an observation."""
    return {name: getattr(obs, name) for name in FOOT_POINTS if getattr(obs, name) is not None}


def foot_velocities(last_points: dict, points: dict, t_s: float, meters_per_px: float | None,
                    max_gap_s: float) -> dict:
    """(vx, vy) in m/s of each point since its last visible frame, if that was within max_gap_s."""
    if meters_per_px is None:
        return {}
    velocities = {}
    for name, (x, y) in points.items():
        last = last_points.get(name)
        if last is None:
            continue
        dt = t_s - last[0]
        if 0 < dt <= max_gap_s:
            velocities[name] = ((x - last[1][0]) * meters_per_px / dt, (y - last[1][1]) * meters_per_px / dt)
    return velocities


def foot_offsets(points: dict, ball_xy: tuple, diameter_px: float) -> dict:
    """(dx, dy) of each point from the ball centre, in ball diameters."""
    return {name: ((x - ball_xy[0]) / diameter_px, (y - ball_xy[1]) / diameter_px)
            for name, (x, y) in points.items()}


def step(state: FeatureState, obs: Observation, cfg) -> tuple:
    """Advance one frame. Returns (new_state, Features)."""
    diameter = smooth_diameter(state.diameter_px, obs.ball_diameter_px, cfg.diameter_smoothing)
    points = foot_points(obs)
    velocities = foot_velocities(
        state.last_points, points, obs.t_s,
        cfg.ball_diameter_m / diameter if diameter else None, cfg.touch_max_gap_s,
    )
    last_points = {**state.last_points, **{name: (obs.t_s, xy) for name, xy in points.items()}}
    state = replace(state, diameter_px=diameter, last_points=last_points)
    feet_x = (mean_x(obs.left_foot), mean_x(obs.right_foot))
    base = dict(
        t_s=obs.t_s, ball_xy=obs.ball_xy, diameter_px=diameter,
        searched_full_frame=obs.searched_full_frame, left_foot=obs.left_foot,
        right_foot=obs.right_foot, feet_x=feet_x, head_pitch_deg=obs.head_pitch_deg,
        foot_points=points, foot_velocity_mps=velocities,
    )
    if obs.ball_xy is None or diameter is None:
        return state, Features(**base)

    meters_per_px = cfg.ball_diameter_m / diameter
    base["foot_offsets_diam"] = foot_offsets(points, obs.ball_xy, diameter)
    distances = (foot_distance(obs.ball_xy, obs.left_foot), foot_distance(obs.ball_xy, obs.right_foot))
    previous = dict(
        prev_ball_t_s=state.last_ball_t_s, prev_ball_xy=state.last_ball_xy,
        prev_distances=state.last_foot_distances, prev_feet_x=state.last_feet_x,
    )
    updates = dict(
        last_ball_t_s=obs.t_s, last_ball_xy=obs.ball_xy,
        last_foot_distances=distances, last_feet_x=feet_x,
    )
    measured = dict(tracked=True, meters_per_px=meters_per_px, distances=distances)
    dt = None if state.last_ball_t_s is None else obs.t_s - state.last_ball_t_s
    if dt is None or dt <= 0 or dt > cfg.touch_max_gap_s:
        # New track: no velocity yet.
        return replace(state, **updates), Features(**base, **measured, new_track=True, **previous)

    vx = (obs.ball_xy[0] - state.last_ball_xy[0]) * meters_per_px / dt
    vy = (obs.ball_xy[1] - state.last_ball_xy[1]) * meters_per_px / dt
    moved_m = math.dist(obs.ball_xy, state.last_ball_xy) * meters_per_px
    features = Features(**base, **measured, vx_mps=vx, vy_mps=vy, moved_m=moved_m, **previous)
    return replace(state, **updates), features
