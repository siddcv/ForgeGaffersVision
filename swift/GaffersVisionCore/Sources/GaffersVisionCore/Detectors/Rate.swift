// Port of src/detectors/rate.py, always on: reps per minute, a rolling count of the drill's headline
// events (DrillSpec.repKind), for the per-minute goal and a live pace readout. The thresholds keep their
// touch* names; they apply to whatever the drill counts as a rep.
import Foundation

public struct RateState: Equatable, Sendable {
    public var firstTS: Double? = nil
    public var recentTS: [Double] = []  // rep times within the last touchMinuteS, oldest first

    public init() {}
}

/// Reps per minute as of a moment. Named for the tick-tock, the first drill; RepRate is the same type.
public struct TouchRate: Equatable, Sendable {
    public var lastMinute: Int  // reps in the last touchMinuteS, the number the goal is set on
    public var minuteComplete: Bool  // a full minute has passed since the first rep
    public var pacePerMin: Double?  // reps in the last touchPaceWindowS, scaled to a minute

    public init(lastMinute: Int, minuteComplete: Bool, pacePerMin: Double?) {
        self.lastMinute = lastMinute
        self.minuteComplete = minuteComplete
        self.pacePerMin = pacePerMin
    }
}

public typealias RepRate = TouchRate

public enum RateCounter {
    /// Add a rep to the rolling window, dropping reps older than a minute.
    public static func record(_ state: RateState, _ tS: Double, _ cfg: Config) -> RateState {
        var next = state
        next.recentTS = state.recentTS.filter { tS - $0 < cfg.touchMinuteS } + [tS]
        next.firstTS = state.firstTS ?? tS
        return next
    }

    /// Reps per minute as of tS, for a live readout. Call on any frame.
    public static func rate(_ state: RateState, _ tS: Double, _ cfg: Config) -> RepRate {
        guard let first = state.firstTS else {
            return RepRate(lastMinute: 0, minuteComplete: false, pacePerMin: nil)
        }
        let elapsed = tS - first
        let lastMinute = state.recentTS.filter { 0 <= tS - $0 && tS - $0 < cfg.touchMinuteS }.count
        let window = min(cfg.touchPaceWindowS, elapsed)
        var pace: Double? = nil
        if window >= cfg.touchPaceMinS {
            let inWindow = state.recentTS.filter { 0 <= tS - $0 && tS - $0 <= window }.count
            pace = Double(inWindow) / window * 60
        }
        return RepRate(lastMinute: lastMinute, minuteComplete: elapsed >= cfg.touchMinuteS, pacePerMin: pace)
    }
}
