# GaffersVisionCore

The per-frame drill logic for the phone app, ported from the Python reference in `src/`, with the
same structure: shared features, always-on detectors, reusable building blocks, and one module per
drill whose rules run only when that drill is selected (so far only the tick-tock).
Plain Swift and Foundation only: no camera, models or UI, so it builds and tests on macOS, Linux
and Windows, and the iPhone app (Xcode) adds it as a local Swift package.

| Swift | Python reference | What it does |
|---|---|---|
| `Config.swift` | `src/config.py` | every threshold, in seconds |
| `Metrics.swift` | `src/engine.py`, `src/metrics.py` | the engine: features, control, the selected drill, rhythm, head, rate, in that order |
| `Core.swift` | `src/core.py` | `Observation` (with named toe/heel points), `Event`, `EventKind` |
| `Features.swift` | `src/features.py` | ball scale and velocity, feet, ball vs feet, toe/heel offsets from the ball and velocity |
| `Detectors/` | `src/detectors/` | always on: `Control` (spatial lost control/reset), `Rhythm` (lost control from a broken rhythm), `Head`, `Rate` (reps per minute) |
| `BallLoss.swift` | `src/ball_loss.py` | the rhythm detector: one unusually long gap between the drill's `rhythmKind` beats, then the normal pace |
| `Blocks/` | `src/blocks/` | building blocks: `Motion`, `Proximity`, `SpeedWindow`, `Sequence` |
| `Drills/` | `src/drills/` | `Drill.swift` (`DrillState`, `DrillSpec`, `Drills.get`), `TickTock.swift` (contacts, speed, tick-tocks) |
| `Filters.swift` | `src/filters.py` | One Euro (keypoints), Kalman (ball) |
| `Ball.swift` | `src/ball.py` (plain-code parts) | foot crop, crop-to-frame mapping, search switch, ball tracker |
| `Pose.swift` | `src/pose.py` (geometry) | landmark indices, visible points, pose-only head pitch |
| `Pipeline.swift` | `src/pipeline.py` | `FramePipeline.step`: everything after the models, once per frame |
| `Geometry.swift` | (Python tuples) | `Point`, `Detection`, `CropBox` |

## Run the tests
```bash
cd swift/GaffersVisionCore
swift test
```
The tests replay every portable test vector in `../../tests/vectors` (written by the Python code)
and pass when the Swift output matches: strings, booleans, integers and counts exactly, numbers
within `1e-6 + 1e-9 * |expected|`. See `tests/vectors/README.md` for the format.

## Changing a rule
Python stays the reference. Change the rule or threshold in `src/` first, then:
1. `python -m scripts.export_test_vectors` (from the repository root) and `python -m pytest`
2. update the matching Swift file until `swift test` passes again
3. commit the Python change, the regenerated vectors and the Swift change together

## Using it in the app
Per camera frame, after running the models:
```swift
let pipeline = FramePipeline(Config())  // tick-tock; or FramePipeline(cfg, drill: Drills.get("tick_tock")!)
// landmarks: 33 MediaPipe Pose landmarks in full-frame pixels (Landmark.missing when no person)
let crop = pipeline.footCrop(landmarks, frameWidth: width, frameHeight: height)
// run the Core ML detector on the crop, map its boxes to full-frame pixels (toFullFrame)
let record = pipeline.step(
    tS: frameTimestamp, landmarks: landmarks, crop: crop,
    cropCandidates: cropBoxes,
    fullCandidates: { runFullFrameDetector() },  // called only when the search switch needs it
    headPitch: .face(faceLandmarkerPitch)
)
// record.events: contact, touch (tick-tock), speed, lost_control, reset, head_down, head_up
// lost_control has event.source LossSource.spatial or LossSource.rhythm; a rhythm loss is reported
// when the normal pace returns, with tS at the start of the long gap and value its length
// record.touchRate: tick-tocks in the last minute and the live pace
```
`EventKind` is a string-backed struct, not an enum, so each drill declares its own kinds in its file
(tick-tock: `.contact`, `.touch`, `.speed`); a `switch` on it needs a `default:` case.

Image preparation for the models must follow `docs/PREPROCESSING.md` exactly.
