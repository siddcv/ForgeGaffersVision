# Adding a drill

Every drill uses the same inputs (head pitch, the ball's position, speed and direction, and the feet
relative to the ball). A drill is **its own rules**, written in `src/drills/<name>.py` by combining the
**building blocks** in `src/blocks/`. Only the selected drill's rules run. Adding a drill should not
need changes to perception, the pipeline, the overlay, or the report, scoring or labelling tools.
`tests/test_drills.py` shows this with a toy drill that exists only in the test.

## How a frame is processed

```
models (pose, ball detector + search + tracker, face)       -> Observation   src/core.py
features.step   ball scale and velocity, feet, ball vs feet,
                named toe/heel: offsets from the ball, velocity -> Features   src/features.py   (always on)
control.step    ball away / not found; back at a foot        -> lost_control, reset   src/detectors/control.py  (always on)
drill.step      THE SELECTED DRILL'S RULES, built from blocks -> its events  src/drills/<name>.py
rhythm.step     a broken rhythm of spec.rhythm_kind events   -> lost_control (rhythm)  src/detectors/rhythm.py  (always on)
head.step       head down >= 1 s / back up                   -> head_down, head_up     src/detectors/head.py    (always on)
rate            reps per minute of spec.rep_kind                                       src/detectors/rate.py    (always on)
```
`src/engine.py` runs these in this order on every frame. Events are listed in the order drill, control,
rhythm, head. Control runs before the drill so a drill can react to lost control on the same frame.

## Building blocks (`src/blocks/`)
They are pure functions or small frozen state records. Thresholds are passed in, so each drill uses its own.

| Block | Module | What it does |
|---|---|---|
| `DirectionState`, `update_direction` | `motion` | last clear direction on an axis, kept through a slow or hidden frame |
| `is_flip` | `motion` | the direction reversed, at speed both before and after |
| `travelled` | `motion` | distance moved along an axis in a given direction |
| `foot_distance`, `nearer_foot` | `proximity` | ball to a foot; the closer foot |
| `near_foot` | `proximity` | the foot the ball was near around a moment (frame before or after) |
| `foot_by_direction` | `proximity` | the foot the ball was travelling toward |
| `crossed_midpoint` | `proximity` | ball past the midpoint between the feet, toward a given foot |
| `SpeedWindow` (`open_window`, `add`, `due`, `event`) | `speed_window` | ball speed over a window after a moment |
| `too_soon` | `sequence` | a minimum gap between touches |
| `Pending` (`hold`, `mark`, `confirms`, `within`) | `sequence` | hold a touch until the next one confirms it |

**Add a block** when a drill needs logic that another drill could plausibly use. Keep anything specific to one
drill in that drill's file. `src/drills/tick_tock.py` is the reference for composing blocks.

## What the drill's step sees

`step(state, ctx, cfg) -> (state, events)`, where `ctx` is a `DrillContext`:
- `ctx.features`: this frame's `Features`. It has:
  - ball: `ball_xy`, `tracked`, `new_track`, `vx_mps`, `vy_mps`, `speed_mps`, `moved_m`, `meters_per_px`;
  - feet: `left_foot`, `right_foot`, `feet_x`, and `distances` (ball to each foot);
  - named points: `foot_points`, `foot_offsets_diam` (each toe/heel's (dx, dy) from the ball centre in
    ball diameters; a toe on top of the ball has dy ≈ -0.5) and `foot_velocity_mps`;
  - `head_pitch_deg`, and the last measured frame's values (`prev_*`).
- `ctx.events`: this frame's always-on events so far (spatial lost_control / reset).
- `ctx.control`: lost-control state after this frame (`ctx.control.lost`).

The drill's state is a frozen dataclass and holds its blocks' states (tick-tock: a `DirectionState`, a
`SpeedWindow`, a `Pending`, …). The same rules apply as in the rest of `src/`: **standard library only, never
read future frames, and every threshold comes from `cfg`**. The module will be ported to Swift.

## Checklist

1. **Thresholds**: add the drill's fields to `config.Config`, named `<drill>_*` (tick-tock:
   `ticktock_max_arrival_s`). Put them at the end of their section, since the field order is the order of the config in
   `tests/vectors`. Every drill has its own per-minute goal field, `<drill>_per_minute_goal`
   (tick-tock: `ticktock_per_minute_goal`, 150), named in `goal_field`.
2. **Module**: write `src/drills/<name>.py` with a state dataclass, `initial_state()`, `step()` and a `SPEC`:
   ```python
   SPEC = DrillSpec(
       name="toe_taps",            # registry key, --drill-type value, manifest `drill` column
       title="toe taps",           # overlay heading
       rep_kind="tap",             # the headline event: counted per foot, scored, per minute
       count_kinds=("tap",),       # counted per foot on the overlay and in reports, rep first
       rhythm_kind="tap",          # events timed by the rhythm lost-control check, or None
       goal_field="toetaps_per_minute_goal",
       initial_state=initial_state,
       step=step,
   )
   ```
3. **Register** it in `src/drills/__init__.py` (`DRILLS`).
4. **Tests**:
   - Add a generator for the drill's synthetic motion to `tests/synth.py`, and write `tests/test_<name>.py`
     with known answers (the cases in `tests/test_metrics.py` are the tick-tock's).
   - The contract tests in `tests/test_drills.py` run for it automatically. They also check that it emits no
     tick-tock events. `test_reps_drive_the_rate` feeds a tick-tock, so give the drill its own motion there
     if a tick-tock gives it no reps.
5. **Tools**: no code changes are needed.
   - `run_clip`, `live` and `label_clip` take `--drill-type <name>`. `run_clip`, `label_clip` and the
     evaluators otherwise read the clip's `drill` column in `data/manifest.csv` (add that column once clips
     of more than one drill exist; a blank value means tick_tock).
   - Hand labels use the rep kind as `kind` (label_clip: `--focus <reps>` marks them with l / r).
   - `evaluate.py` scores the rep kind with `eval_touch_tolerance_s` (or the field named in
     `rep_label_tolerance_field`), plus lost_control, reset and head_down.
6. **Swift**: once the drill works on real clips, export test vectors for it (extend
   `scripts/export_test_vectors.py`) and port the module to `swift/GaffersVisionCore/Sources/GaffersVisionCore/Drills/<Name>.swift`
   (a `DrillState` with its rules, its `EventKind`s and a `DrillSpec`, registered in `Drills.all`), plus any
   new blocks under `Blocks/`. `Drills/TickTock.swift` mirrors `drills/tick_tock.py` line by line. The app
   picks a drill with `FramePipeline(cfg, drill: Drills.get(name)!)`.

## What to check before trusting a new drill
Record and label clips as in `data/README.md`, tune its thresholds on the tune split only, and score the
held-out clips once with `python -m src.evaluate`. Every threshold is a placeholder until then.
