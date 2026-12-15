// Port of src/engine.py (entry point: src/metrics.py): the streaming metrics engine, the always-on parts
// plus the selected drill. Never reads future frames.
//
// Call Metrics.step(state, observation, config) once per frame, starting from
// Metrics.initialState(drill) (default: the tick-tock). State is a value type, so each step returns a
// new state, as Python's dataclasses.replace does. Each frame, in this order:
//   1. features  ball scale and motion, feet, ball relative to the feet   (Features.swift, always on)
//   2. control   spatial lost control and reset                          (Detectors/Control.swift, always on)
//   3. drill     the selected drill's rules only                          (Drills/, e.g. TickTock.swift)
//   4. rhythm    lost control from a broken rhythm of the drill's rhythmKind events (Detectors/Rhythm.swift, always on)
//   5. head      head down / up                                          (Detectors/Head.swift, always on)
//   6. rate      reps per minute, from the drill's repKind events         (Detectors/Rate.swift, always on)
// Events come back as: drill, control, rhythm, head. Control runs before the drill (a drill may react to lost
// control on the same frame) but its events are listed after the drill's. Keep this order: the test
// vectors compare event lists.
import Foundation

public struct EngineState: Sendable {
    public let drillSpec: DrillSpec
    public var features = FeatureState()
    public var control = ControlState()
    public var rhythm = RhythmState()
    public var head = HeadState()
    public var rate = RateState()
    public var drill: any DrillState

    public init(_ drillSpec: DrillSpec) {
        self.drillSpec = drillSpec
        drill = drillSpec.initialState
    }
}

/// The engine state was called MetricsState before drills were split out.
public typealias MetricsState = EngineState

public enum Metrics {
    public static func initialState(_ drill: DrillSpec = Drills.defaultDrill) -> EngineState {
        EngineState(drill)
    }

    /// Advance one frame. Returns (new state, events).
    public static func step(_ stateIn: EngineState, _ obs: Observation, _ cfg: Config) -> (EngineState, [Event]) {
        var state = stateIn
        let (featureState, f) = Features.step(state.features, obs, cfg)
        state.features = featureState
        let (controlState, controlEvents) = ControlDetector.step(state.control, f, cfg)
        state.control = controlState

        let ctx = DrillContext(features: f, events: controlEvents, control: controlState)
        let (drillState, drillEvents) = state.drill.step(ctx, cfg)
        state.drill = drillState

        let (rhythmState, rhythmEvents) = RhythmDetector.step(
            state.rhythm, drillEvents + controlEvents, state.drillSpec.rhythmKind, cfg)
        state.rhythm = rhythmState

        let (headState, headEvents) = HeadDetector.step(state.head, obs.tS, obs.headPitchDeg, cfg)
        state.head = headState

        for event in drillEvents where event.kind == state.drillSpec.repKind {
            state.rate = RateCounter.record(state.rate, event.tS, cfg)
        }
        return (state, drillEvents + controlEvents + rhythmEvents + headEvents)
    }

    /// Reps per minute of the drill's repKind as of tS, for a live readout. Call on any frame.
    public static func repRate(_ state: EngineState, _ tS: Double, _ cfg: Config) -> RepRate {
        RateCounter.rate(state.rate, tS, cfg)
    }

    /// The same as repRate (the name from before drills were split out).
    public static func touchRate(_ state: EngineState, _ tS: Double, _ cfg: Config) -> TouchRate {
        repRate(state, tS, cfg)
    }

    // Kept for existing callers; the blocks are the home of these now.
    public static func footByDirection(_ incomingVx: Double?, _ feetX: FeetX?) -> Foot? {
        ProximityBlock.footByDirection(incomingVx, feetX)
    }

    public static func crossedMidpoint(_ ballX: Double, _ leftFoot: [Point], _ rightFoot: [Point], _ fromFoot: Foot) -> Bool {
        ProximityBlock.crossedMidpoint(ballX, leftFoot, rightFoot, fromFoot)
    }
}
