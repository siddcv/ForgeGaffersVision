"""Each building block in src/blocks/ on its own, with known answers."""
import pytest

from src.blocks import sequence
from src.blocks import speed_window as sw
from src.blocks.motion import DirectionState, is_flip, travelled, update_direction
from src.blocks.proximity import crossed_midpoint, foot_by_direction, foot_distance, near_foot, nearer_foot

MIN_SPEED = 0.2
LEFT = ((200.0, 500.0), (190.0, 500.0))
RIGHT = ((400.0, 500.0), (410.0, 500.0))


# motion

def test_direction_is_kept_through_a_slow_frame_and_forgotten_on_a_new_track():
    state = update_direction(DirectionState(), 1.0, MIN_SPEED, new_track=False)
    assert state.last_clear_v == 1.0
    state = update_direction(state, 0.05, MIN_SPEED, new_track=False)  # foot over the ball
    assert state.last_clear_v == 1.0
    state = update_direction(state, -0.8, MIN_SPEED, new_track=False)
    assert state.last_clear_v == -0.8
    assert update_direction(state, -0.8, MIN_SPEED, new_track=True) == DirectionState()


@pytest.mark.parametrize("previous, now, flipped", [
    (1.0, -1.0, True),
    (-0.5, 0.5, True),
    (1.0, 1.0, False),     # same direction
    (1.0, -0.1, False),    # too slow after
    (0.1, -1.0, False),    # too slow before
    (None, -1.0, False),   # no direction yet
])
def test_flip_needs_a_reversal_at_speed_both_ways(previous, now, flipped):
    assert is_flip(previous, now, MIN_SPEED) is flipped


def test_travelled_is_signed_by_direction():
    assert travelled(100.0, 130.0, +1) == 30.0
    assert travelled(100.0, 130.0, -1) == -30.0


# proximity

def test_foot_distance_and_nearer_foot():
    assert foot_distance((240.0, 500.0), LEFT) == pytest.approx(40.0)
    assert foot_distance((240.0, 500.0), ()) is None
    assert nearer_foot((40.0, 160.0)) == ("left", 40.0)
    assert nearer_foot((None, 30.0)) == ("right", 30.0)
    assert nearer_foot((None, None)) == (None, None)


def test_near_foot_checks_both_frames_and_prefers_the_frame_before():
    assert near_foot((40.0, 160.0), (150.0, 50.0), limit=60.0) == "left"  # before wins
    assert near_foot(None, (150.0, 50.0), limit=60.0) == "right"  # hidden before: after counts
    assert near_foot((100.0, 160.0), (150.0, 90.0), limit=60.0) is None  # neither near


@pytest.mark.parametrize("incoming_v, feet_x, foot", [
    (-1.0, (200.0, 400.0), "left"),    # moving toward smaller x, the left foot is there
    (1.0, (200.0, 400.0), "right"),
    (-1.0, (400.0, 200.0), "right"),   # mirrored video
    (0.0, (200.0, 400.0), None),
    (1.0, (None, 400.0), None),
])
def test_foot_by_direction(incoming_v, feet_x, foot):
    assert foot_by_direction(incoming_v, feet_x) == foot


def test_crossed_midpoint_toward_the_other_foot():
    # Feet centred at 195 and 405: midpoint 300.
    assert crossed_midpoint(320.0, LEFT, RIGHT, from_foot="left")
    assert not crossed_midpoint(280.0, LEFT, RIGHT, from_foot="left")
    assert crossed_midpoint(280.0, LEFT, RIGHT, from_foot="right")
    assert not crossed_midpoint(320.0, LEFT, (), from_foot="left")  # a foot not seen


# speed window

def test_speed_window_averages_distance_over_time():
    window = sw.open_window("left", 1.0)
    assert sw.event(window, 1.0) is None  # no time yet
    window = sw.add(window, 1.05, 0.05)
    window = sw.add(window, 1.10, 0.05)
    assert sw.due(window, 1.10, 0.10) and not sw.due(window, 1.09, 0.10)
    speed = sw.event(window, 1.10)
    assert (speed.kind, speed.foot, speed.t_s) == ("speed", "left", 1.0)
    assert speed.value == pytest.approx(1.0)
    assert not sw.is_open(sw.SpeedWindow())


# sequence

def test_too_soon():
    assert sequence.too_soon(1.0, 1.05, 0.08)
    assert not sequence.too_soon(1.0, 1.10, 0.08)
    assert not sequence.too_soon(None, 1.0, 0.08)


def test_held_touch_is_confirmed_only_by_the_other_foot_in_time_after_its_condition():
    held = sequence.hold("left", 1.0)
    assert not sequence.confirms(held, "right", 1.4, max_s=1.0)  # condition not met yet
    held = sequence.mark(held)
    assert sequence.confirms(held, "right", 1.4, max_s=1.0)
    assert not sequence.confirms(held, "left", 1.4, max_s=1.0)  # same foot
    assert sequence.confirms(held, "left", 1.4, max_s=1.0, other_foot=False)
    assert not sequence.confirms(held, "right", 2.1, max_s=1.0)  # too late
    assert not sequence.confirms(sequence.NONE, "right", 1.4, max_s=1.0)
    assert sequence.within(held, 2.0, 1.0) and not sequence.within(held, 2.01, 1.0)
