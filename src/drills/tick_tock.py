"""Tick-tock: the ball knocked side to side between the insides of the feet.

The tick-tock's rules, built from blocks/ and run only when the tick-tock is the selected drill.
Standard library only, causal. Each frame:

  contact    a touch on the ball: the ball's horizontal direction flips (blocks.motion) near a foot
             (blocks.proximity.near_foot), after travelling touch_min_travel_diam into the turn,
             and not within touch_min_interval_s of the last contact (blocks.sequence.too_soon).
             The turn becomes a contact once the ball has travelled touch_min_travel_diam back out,
             so detection jitter on a slow ball never counts. Stamped at the turn. Foot: the one the
             ball was heading toward (touch_foot_rule "direction"), else the nearest.
  speed      ball speed over speed_window_s after each contact (blocks.speed_window).
  touch      a tick-tock: a contact held (blocks.sequence) until the ball crosses the midpoint
             between the feet and the other foot makes the next contact within
             ticktock_max_arrival_s. Stamped at the first foot's contact and reported when the other
             foot touches the ball, so it lags about one touch gap. A same-foot contact, lost
             control or the time limit drops it.

Events each frame come in the order speed, contact, touch (ports must keep it).
"""
from dataclasses import dataclass

from ..blocks import sequence
from ..blocks import speed_window as sw
from ..blocks.motion import DirectionState, is_flip, travelled, update_direction
from ..blocks.proximity import crossed_midpoint, foot_by_direction, near_foot
from ..core import Event
from .base import DrillContext, DrillSpec


@dataclass(frozen=True)
class Turn:
    """A direction flip near a foot, waiting for the ball to travel far enough to become a contact."""
    t_s: float
    x: float
    foot: str
    direction: int  # +1 / -1, the new direction of travel in image x


@dataclass(frozen=True)
class TickTockState:
    direction: DirectionState = DirectionState()  # last clear horizontal direction
    run_start_x: float | None = None  # where the current run of motion started
    turn: Turn | None = None
    last_contact_t_s: float | None = None
    speed: sw.SpeedWindow = sw.SpeedWindow()
    pending: sequence.Pending = sequence.NONE  # the latest contact, waiting for the other foot


def initial_state() -> TickTockState:
    return TickTockState()


def _contact(state: TickTockState, f, previous_v: float | None, cfg) -> tuple:
    """Turn and contact detection on a frame with a measured ball, after the first of its track.
    Returns (run_start_x, turn, contact event or None)."""
    min_travel_px = cfg.touch_min_travel_diam * f.diameter_px
    run_start_x, turn = state.run_start_x, state.turn
    # TODO: touches that start from a still ball (first touch of the drill, restart after lost
    # control) are never contacts, since only a reversal counts (IMG_1710 0.733 s). Candidate fix:
    # a "launch from rest" contact by the foot the ball moves away from, after the ball has been
    # below touch_min_speed_mps for a set time. Score on all tune clips before keeping.
    if is_flip(previous_v, f.vx_mps, cfg.touch_min_speed_mps):
        turn_x = f.prev_ball_xy[0]
        start = run_start_x if run_start_x is not None else turn_x
        travelled_in = abs(turn_x - start)
        # A new run starts at the turn. An earlier turn that had not yet travelled far enough was
        # jitter, so it is dropped.
        run_start_x, turn = turn_x, None
        nearest = near_foot(f.prev_distances, f.distances, cfg.touch_foot_distance_diam * f.diameter_px)
        soon = sequence.too_soon(state.last_contact_t_s, f.prev_ball_t_s, cfg.touch_min_interval_s)
        if nearest is not None and not soon and travelled_in >= min_travel_px:
            foot = foot_by_direction(previous_v, f.prev_feet_x) if cfg.touch_foot_rule == "direction" else None
            turn = Turn(f.prev_ball_t_s, turn_x, foot or nearest, 1 if f.vx_mps > 0 else -1)

    if turn is not None and travelled(turn.x, f.ball_xy[0], turn.direction) >= min_travel_px:
        return run_start_x, None, Event("contact", turn.t_s, f.t_s, foot=turn.foot)
    return run_start_x, turn, None


def step(state: TickTockState, ctx: DrillContext, cfg) -> tuple:
    f = ctx.features
    events = []
    direction, run_start_x, turn = state.direction, state.run_start_x, state.turn
    last_contact_t_s, speed, pending = state.last_contact_t_s, state.speed, state.pending

    if f.tracked:
        # Tick-tock condition for the held contact: the ball is past the midpoint, toward the other foot.
        if (pending.foot is not None and not pending.condition
                and crossed_midpoint(f.ball_xy[0], f.left_foot, f.right_foot, pending.foot)):
            pending = sequence.mark(pending)
        previous_v = direction.last_clear_v
        direction = update_direction(direction, f.vx_mps, cfg.touch_min_speed_mps, f.new_track)
        if f.new_track:
            run_start_x, turn = f.ball_xy[0], None  # no direction yet; the run of motion starts here
        else:
            run_start_x, turn, contact = _contact(state, f, previous_v, cfg)
            if contact is not None:
                unfinished = sw.event(speed, f.t_s)  # the next touch came before the window ended
                if unfinished:
                    events.append(unfinished)
                # Start after the turnaround frame, whose motion partly cancels out.
                speed = sw.open_window(contact.foot, f.t_s)
                events.append(contact)
                last_contact_t_s = contact.t_s
                if sequence.confirms(pending, contact.foot, contact.t_s, cfg.ticktock_max_arrival_s):
                    events.append(Event("touch", pending.t_s, contact.reported_t_s, foot=pending.foot))
                pending = sequence.hold(contact.foot, contact.t_s)
            elif sw.is_open(speed):
                speed = sw.add(speed, f.t_s, f.moved_m)
                if sw.due(speed, f.t_s, cfg.speed_window_s):
                    events.append(sw.event(speed, f.t_s))
                    speed = sw.SpeedWindow()

    # Drop the held contact once the other foot can no longer confirm it: too much time has passed,
    # or control was lost. A turn in time that is still travelling far enough to become a contact
    # may yet answer it.
    if pending.foot is not None:
        answer_coming = turn is not None and sequence.within(pending, turn.t_s, cfg.ticktock_max_arrival_s)
        late = not sequence.within(pending, f.t_s, cfg.ticktock_max_arrival_s)
        if ctx.control.lost or (late and not answer_coming):
            pending = sequence.NONE

    new_state = TickTockState(direction, run_start_x, turn, last_contact_t_s, speed, pending)
    return new_state, events


SPEC = DrillSpec(
    name="tick_tock",
    title="tick-tock",
    rep_kind="touch",
    count_kinds=("touch", "contact"),
    rhythm_kind="contact",
    goal_field="ticktock_per_minute_goal",
    initial_state=initial_state,
    step=step,
)
