"""features.step: the shared per-frame measurements every drill reads."""
import pytest

from src import features
from src.config import Config
from src.core import Observation
from tests.synth import DIAMETER_PX, LEFT_FOOT, METERS_PER_PX, RIGHT_FOOT, Y

CFG = Config()


def ball(t_s, x, y=Y, diameter=DIAMETER_PX):
    return Observation(t_s=t_s, ball_xy=(x, y), ball_diameter_px=diameter,
                       left_foot=LEFT_FOOT, right_foot=RIGHT_FOOT)


def run(observations):
    state, out = features.initial_state(), []
    for obs in observations:
        state, f = features.step(state, obs, CFG)
        out.append(f)
    return out


def test_first_ball_frame_is_a_new_track_without_velocity():
    (f,) = run([ball(0.0, 300.0)])
    assert f.tracked and f.new_track
    assert f.vx_mps is None and f.prev_ball_xy is None
    assert f.meters_per_px == pytest.approx(METERS_PER_PX)


def test_velocity_and_distance_in_meters():
    _, f = run([ball(0.0, 300.0), ball(0.1, 310.0, Y - 5.0)])
    assert not f.new_track
    assert f.vx_mps == pytest.approx(10.0 * METERS_PER_PX / 0.1)
    assert f.vy_mps == pytest.approx(-5.0 * METERS_PER_PX / 0.1)
    assert f.moved_m == pytest.approx((10.0 ** 2 + 5.0 ** 2) ** 0.5 * METERS_PER_PX)
    assert f.speed_mps == pytest.approx((f.vx_mps ** 2 + f.vy_mps ** 2) ** 0.5)
    assert f.prev_ball_xy == (300.0, Y) and f.prev_ball_t_s == 0.0


def test_gap_longer_than_max_gap_starts_a_new_track():
    _, f = run([ball(0.0, 300.0), ball(CFG.touch_max_gap_s + 0.01, 320.0)])
    assert f.new_track and f.vx_mps is None
    assert f.prev_ball_xy == (300.0, Y)  # still known, for rules that want it


def test_frame_without_ball_keeps_the_last_ball():
    out = run([ball(0.0, 300.0), Observation(t_s=0.033, left_foot=LEFT_FOOT, right_foot=RIGHT_FOOT),
               ball(0.066, 306.0)])
    assert not out[1].tracked and out[1].distances == (None, None)
    assert out[2].prev_ball_t_s == 0.0 and not out[2].new_track


def test_ball_without_known_size_is_not_tracked():
    (f,) = run([Observation(t_s=0.0, ball_xy=(300.0, Y), left_foot=LEFT_FOOT, right_foot=RIGHT_FOOT)])
    assert f.ball_xy == (300.0, Y) and not f.tracked and f.meters_per_px is None


def test_distances_and_feet_positions():
    (f,) = run([ball(0.0, 240.0)])
    assert f.distances == (pytest.approx(40.0), pytest.approx(160.0))
    assert f.feet_x == (pytest.approx(195.0), pytest.approx(405.0))
    assert features.nearer_foot(f.distances)[0] == "left"


# Named foot points: position relative to the ball, and foot velocity

def with_toes(obs, left_toe=None, right_toe=None, left_heel=None):
    from dataclasses import replace
    return replace(obs, left_toe=left_toe, right_toe=right_toe, left_heel=left_heel)


def test_toe_resting_on_top_of_the_ball_is_half_a_diameter_above_its_centre():
    # Ball centre (300, Y), 40 px across: its top is at Y - 20.
    (f,) = run([with_toes(ball(0.0, 300.0), left_toe=(300.0, Y - DIAMETER_PX / 2))])
    dx, dy = f.foot_offsets_diam["left_toe"]
    assert dx == pytest.approx(0.0) and dy == pytest.approx(-0.5)


def test_offsets_are_in_ball_diameters_on_each_axis():
    (f,) = run([with_toes(ball(0.0, 300.0), right_toe=(360.0, Y + 20.0))])
    assert f.foot_offsets_diam["right_toe"] == (pytest.approx(1.5), pytest.approx(0.5))


def test_only_visible_points_are_reported():
    (f,) = run([with_toes(ball(0.0, 300.0), left_toe=(300.0, Y))])
    assert set(f.foot_points) == {"left_toe"} == set(f.foot_offsets_diam)


def test_no_offsets_without_a_ball_but_points_are_still_reported():
    obs = with_toes(Observation(t_s=0.0, left_foot=LEFT_FOOT, right_foot=RIGHT_FOOT), left_toe=(300.0, Y))
    (f,) = run([obs])
    assert f.foot_points == {"left_toe": (300.0, Y)} and f.foot_offsets_diam == {}


def test_toe_velocity_in_meters_per_second():
    out = run([
        with_toes(ball(0.0, 300.0), left_toe=(300.0, Y - 60.0)),
        with_toes(ball(0.1, 300.0), left_toe=(300.0, Y - 40.0)),  # moving down 20 px in 0.1 s
    ])
    assert out[0].foot_velocity_mps == {}  # no earlier position yet
    vx, vy = out[1].foot_velocity_mps["left_toe"]
    assert vx == pytest.approx(0.0) and vy == pytest.approx(20.0 * METERS_PER_PX / 0.1)


def test_toe_velocity_holds_through_a_frame_without_the_ball():
    # The sole hides the ball at a toe tap: the foot still has a velocity, from the known ball size.
    hidden = with_toes(Observation(t_s=0.1, left_foot=LEFT_FOOT, right_foot=RIGHT_FOOT), left_toe=(300.0, Y - 40.0))
    out = run([with_toes(ball(0.0, 300.0), left_toe=(300.0, Y - 60.0)), hidden])
    assert out[1].foot_velocity_mps["left_toe"][1] == pytest.approx(20.0 * METERS_PER_PX / 0.1)


def test_no_toe_velocity_across_a_long_gap():
    out = run([
        with_toes(ball(0.0, 300.0), left_toe=(300.0, Y)),
        with_toes(ball(CFG.touch_max_gap_s + 0.1, 300.0), left_toe=(300.0, Y)),
    ])
    assert out[1].foot_velocity_mps == {}


def test_pipeline_fills_named_points_from_the_same_smoothed_values(monkeypatch):
    import numpy as np

    from src import metrics
    from src.pipeline import FramePipeline
    from src.pose import LEFT_FOOT as LEFT_IDX, RIGHT_FOOT as RIGHT_IDX

    seen, real_step = [], metrics.step

    def recording(state, obs, cfg, drill=None):
        seen.append(obs)
        return real_step(state, obs, cfg, drill)

    monkeypatch.setattr(metrics, "step", recording)
    landmarks = np.full((33, 3), np.nan)
    for index, x in zip(LEFT_IDX + RIGHT_IDX, (300.0, 310.0, 500.0, 510.0)):
        landmarks[index] = (x, 600.0, 0.9)
    landmarks[RIGHT_IDX[1], 2] = 0.1  # right toe not visible
    FramePipeline(CFG).step(0.0, landmarks, None, [], [], None)

    (obs,) = seen
    assert obs.left_foot == (obs.left_heel, obs.left_toe)
    assert obs.right_foot == (obs.right_heel,) and obs.right_toe is None
