"""Every drill module meets the same contract, and a new drill plugs into every tool unchanged.

FLIP below is a toy drill that exists only here, built from the same blocks as the tick-tock: its rep
is any direction flip of the ball near a foot. It goes through the pipeline, overlay, report, scoring
and labelling tools with no change outside its own definition and a registry entry, which is what
adding a real drill should take (docs/ADDING_A_DRILL.md). It also shows that the tick-tock's rules
(contact, speed, touch) run only when the tick-tock is selected.
"""
import dataclasses
from dataclasses import dataclass

import numpy as np
import pytest

from src import drills, metrics
from src.config import Config
from src.core import Event
from src.blocks.motion import DirectionState, is_flip, update_direction
from src.blocks.proximity import near_foot
from src.blocks.sequence import too_soon
from src.drills import DrillContext, DrillSpec
from tests.synth import ball_at, head, head_levels, missing, synth_tick_tock

CFG = Config()
UP, DOWN, _ = head_levels(CFG)


@dataclass(frozen=True)
class FlipState:
    direction: DirectionState = DirectionState()
    last_flip_t_s: float | None = None


def _flip_step(state: FlipState, ctx: DrillContext, cfg) -> tuple:
    """A flip: the ball's horizontal direction reverses near a foot (blocks only, no tick-tock code)."""
    f = ctx.features
    if not f.tracked:
        return state, []
    previous = state.direction.last_clear_v
    direction = update_direction(state.direction, f.vx_mps, cfg.touch_min_speed_mps, f.new_track)
    events, last = [], state.last_flip_t_s
    if not f.new_track and is_flip(previous, f.vx_mps, cfg.touch_min_speed_mps):
        foot = near_foot(f.prev_distances, f.distances, cfg.touch_foot_distance_diam * f.diameter_px)
        if foot and not too_soon(last, f.prev_ball_t_s, cfg.touch_min_interval_s):
            events.append(Event("flip", f.prev_ball_t_s, f.t_s, foot=foot))
            last = f.prev_ball_t_s
    return FlipState(direction, last), events


FLIP = DrillSpec(
    name="flip_test", title="flip", rep_kind="flip", count_kinds=("flip",),
    rhythm_kind="flip", goal_field="ticktock_per_minute_goal",
    initial_state=FlipState, step=_flip_step,
)
ALL_SPECS = list(drills.DRILLS.values()) + [FLIP]


@pytest.fixture
def registered(monkeypatch):
    monkeypatch.setitem(drills.DRILLS, FLIP.name, FLIP)
    return FLIP


def run(observations, spec):
    state, events = metrics.initial_state(spec), []
    for obs in observations:
        state, new = metrics.step(state, obs, CFG, spec)
        events += new
    return state, events


# The contract, for every registered drill (and the toy one) --------------------------------------

@pytest.mark.parametrize("spec", ALL_SPECS, ids=lambda s: s.name)
def test_spec_is_consistent(spec):
    assert drills.DRILLS.get(spec.name, FLIP) is spec
    assert spec.count_kinds[0] == spec.rep_kind  # the headline count comes first
    assert hasattr(CFG, spec.goal_field) and hasattr(CFG, spec.rep_label_tolerance_field)
    state = spec.initial_state()
    assert dataclasses.is_dataclass(state) and type(state).__dataclass_params__.frozen


@pytest.mark.parametrize("spec", ALL_SPECS, ids=lambda s: s.name)
def test_still_ball_gives_no_reps(spec):
    _, events = run(ball_at(300.0, 90), spec)
    assert not [e for e in events if e.kind == spec.rep_kind]


@pytest.mark.parametrize("spec", ALL_SPECS, ids=lambda s: s.name)
def test_crop_miss_alone_is_never_lost_control(spec):
    _, events = run(missing(120, searched=False), spec)
    assert not [e for e in events if e.kind == "lost_control"]


@pytest.mark.parametrize("spec", ALL_SPECS, ids=lambda s: s.name)
def test_head_events_are_shared(spec):
    _, events = run(head([UP] * 30 + [DOWN] * 40), spec)
    assert [e.kind for e in events if e.kind.startswith("head")] == ["head_down"]


@pytest.mark.parametrize("spec", ALL_SPECS, ids=lambda s: s.name)
def test_reps_drive_the_rate(spec):
    state, events = run(synth_tick_tock(20, 60.0), spec)
    reps = [e for e in events if e.kind == spec.rep_kind]
    assert reps, "a clean tick-tock should give every drill here some reps"
    assert metrics.rep_rate(state, reps[-1].t_s, CFG).last_minute == len(reps)


@pytest.mark.parametrize("spec", ALL_SPECS, ids=lambda s: s.name)
def test_streaming_is_deterministic_and_never_mutates_state(spec):
    observations = synth_tick_tock(10, 30.0)
    _, first = run(observations, spec)
    _, again = run(observations, spec)
    assert first == again
    state = metrics.initial_state(spec)
    before = metrics.initial_state(spec)
    metrics.step(state, observations[0], CFG, spec)
    assert state == before


@pytest.mark.parametrize("spec", ALL_SPECS, ids=lambda s: s.name)
def test_a_prefix_gives_the_same_events(spec):
    """Causal: the events up to frame k do not depend on what comes after frame k."""
    observations = synth_tick_tock(10, 30.0)
    _, full = run(observations, spec)
    for k in (len(observations) // 3, len(observations) // 2):
        _, prefix = run(observations[:k], spec)
        assert prefix == [e for e in full if e.reported_t_s <= observations[k - 1].t_s]


# The toy drill through every tool -------------------------------------------------------------

def test_toy_drill_counts_its_own_reps(registered):
    _, events = run(synth_tick_tock(8), drills.get("flip_test"))
    assert [e.foot for e in events if e.kind == "flip"] == ["left", "right"] * 4


@pytest.mark.parametrize("spec", [s for s in ALL_SPECS if s.name != "tick_tock"], ids=lambda s: s.name)
def test_tick_tock_rules_run_only_for_the_tick_tock(spec):
    """Another drill on tick-tock motion: no contact, speed or touch events, the tick-tock's own."""
    _, events = run(synth_tick_tock(8), spec)
    assert not [e for e in events if e.kind in ("contact", "speed", "touch")]


def test_toy_drill_through_pipeline_and_overlay(registered):
    from src.overlay import Hud, draw
    from src.pipeline import FramePipeline

    pipeline, hud = FramePipeline(CFG, "flip_test"), Hud("flip_test")
    landmarks = np.full((33, 3), np.nan)
    record = pipeline.step(0.0, landmarks, None, [], [], None)
    hud.update([Event("flip", 0.0, 0.0, foot="left")], 0.0)
    assert hud.counts[("flip", "left")] == 1 and ("touch", "left") not in hud.counts
    draw(np.zeros((720, 1280, 3), np.uint8), record, landmarks, hud, CFG, 0.0)


def test_toy_drill_through_report_scoring_and_labels(registered):
    from src import evaluate, label_clip, run_clip
    from tests.test_run_clip import _cache_with_person_missing_first

    cache = _cache_with_person_missing_first(n_frames=40, missing=10)
    summary = run_clip.summarize(run_clip.replay(cache, CFG, drill="flip_test"), cache, CFG, "flip_test")
    assert {"flips", "flips_per_minute", "mean_flip_latency_ms"} <= summary.keys()
    assert "touches" not in summary and "contacts" not in summary

    assert evaluate.scored_kinds("flip_test") == ("flip", "lost_control", "reset", "head_down")
    labels = [evaluate.Mark("flip", 1.0, "left")]
    detections = [evaluate.Mark("flip", 1.1, "left", 1.2)]
    results = evaluate.evaluate(labels, detections, CFG, "flip_test")
    assert results["flip"]["hits"] == 1 and results["flip"]["tolerance_s"] == CFG.eval_touch_tolerance_s

    passes = label_clip.passes("flip")
    assert passes["flips"][0] == {"flip"}
    session = label_clip.LabelSession()
    session.rep(1.0, "left", "flip")
    assert label_clip.summarize(session.labels, "flip")["flips_left"] == 1


def test_unknown_drill_names_the_known_ones():
    with pytest.raises(KeyError, match="tick_tock"):
        drills.get("toe_taps")


def test_drill_names_accept_the_manifest_spelling():
    assert drills.get("tick-tock") is drills.get("tick_tock") is drills.get(None)
