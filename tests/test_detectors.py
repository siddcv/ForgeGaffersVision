"""The always-on detectors in isolation (control, head, rhythm, rate), fed from features.step, with
no drill involved. The tick-tock's contact and speed rules are tested in test_metrics.py and their
building blocks in test_blocks.py."""
import pytest

from src import features
from src.config import Config
from src.core import Event
from src.detectors import control, head, rate, rhythm
from tests.synth import ball_at, head_levels, missing

CFG = Config()
UP, DOWN, _ = head_levels(CFG)


def frames(observations):
    state, out = features.initial_state(), []
    for obs in observations:
        state, f = features.step(state, obs, CFG)
        out.append(f)
    return out


def control_events(observations):
    state, events = control.initial_state(), []
    for f in frames(observations):
        state, new = control.step(state, f, CFG)
        events += new
    return events


def test_control_ignores_crop_misses_and_reports_full_frame_misses():
    assert control_events(missing(120, searched=False)) == []
    lost = control_events(missing(60, searched=True))
    assert [(e.kind, e.source) for e in lost] == [("lost_control", "spatial")]


def test_control_reports_reset_when_the_ball_returns():
    events = control_events(ball_at(1000.0, 30) + ball_at(240.0, 3, start=1.0))
    assert [e.kind for e in events] == ["lost_control", "reset"]


def test_head_down_after_one_second_then_up():
    state, events = head.initial_state(), []
    pitches = [UP] * 10 + [DOWN] * 40 + [UP]
    for i, pitch in enumerate(pitches):
        state, new = head.step(state, i / 30, pitch, CFG)
        events += new
    assert [e.kind for e in events] == ["head_down", "head_up"]
    assert events[0].t_s == pytest.approx(10 / 30)


def test_head_ignores_frames_without_pitch():
    state, new = head.step(head.initial_state(), 0.0, None, CFG)
    assert new == [] and state == head.initial_state()


def test_rhythm_reads_only_the_given_kind_and_none_disables_it():
    times = [0.4 * k for k in range(16)]
    times += [times[-1] + 0.9 + 0.4 * k for k in range(6)]

    def losses(kind_fed, kind_read):
        state, out = rhythm.initial_state(), []
        for t in times:
            state, new = rhythm.step(state, [Event(kind_fed, t, t)], kind_read, CFG)
            out += new
        return out

    assert [e.source for e in losses("contact", "contact")] == ["rhythm"]
    assert losses("contact", "switch") == []
    assert losses("contact", None) == []


def test_rate_counts_whatever_is_recorded():
    state = rate.initial_state()
    for t in [i * 0.4 for i in range(20)]:
        state = rate.record(state, t, CFG)
    r = rate.rate(state, 8.0, CFG)
    assert r.last_minute == 20 and not r.minute_complete
    assert r.pace_per_min == pytest.approx(20 / 8.0 * 60)
