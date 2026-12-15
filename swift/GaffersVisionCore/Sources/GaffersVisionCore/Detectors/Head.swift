// Port of src/detectors/head.py, always on: head down = pitch below headDownPitchDeg continuously for
// headDownMinS. head_down is stamped when the head went low and reported once it has stayed low long
// enough; head_up ends it, with the time spent down as its value.
import Foundation

public struct HeadState: Equatable, Sendable {
    public var lowSinceS: Double? = nil
    public var downSinceS: Double? = nil

    public init() {}
}

public enum HeadDetector {
    /// pitch is nil when no head pitch is known this frame.
    public static func step(_ stateIn: HeadState, _ tS: Double, _ pitch: Double?, _ cfg: Config) -> (HeadState, [Event]) {
        var state = stateIn
        guard let pitch else { return (state, []) }

        if let downSince = state.downSinceS {
            if pitch >= cfg.headDownPitchDeg {
                return (HeadState(), [Event(.headUp, tS, tS, value: tS - downSince)])
            }
            return (state, [])
        }

        if pitch >= cfg.headDownPitchDeg {
            state.lowSinceS = nil
            return (state, [])
        }
        let since = state.lowSinceS ?? tS
        state.lowSinceS = since
        if tS - since >= cfg.headDownMinS {
            state.downSinceS = since
            return (state, [Event(.headDown, since, tS)])
        }
        return (state, [])
    }
}
