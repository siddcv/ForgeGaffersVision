// Port of src/ball_loss.py: the frequency-disruption ball-loss detector. Standalone and causal:
// call BallLoss.step(state, touchTS, reportedTS, cfg) once per beat (a drill's rhythm event).
//
// A ball loss is a single unusually long gap between beats, of any length, that is then followed by a
// return to the baseline pace. When late gaps come in a row, the newest one is judged;
// ballLossPaceChangeGaps of them in a row is a sustained slowdown (pace change), not a loss. Faster play
// is never a loss.
//
// The baseline is the median of recent intervals, so one long gap cannot move it, a sustained slowdown
// raises it, and faster play brings it back down. Late gaps join that history only once their run is
// resolved (so the baseline never shifts while a loss is pending), and a gap confirmed as a loss never
// joins it. Keep the arithmetic in the same order as the Python: the test vectors compare the state.

public struct BallLossEvent: Equatable, Sendable {
    public var tS: Double  // when the long gap started (the previous beat's time)
    public var reportedTS: Double  // when recovery confirmed the loss
    public var value: Double  // long-gap duration in seconds
}

public struct BallLossState: Equatable, Sendable {
    public var lastTouchTS: Double? = nil
    public var startTS: Double? = nil
    public var intervals: [Double] = []
    public var baselineIntervalS: Double? = nil
    // After a late gap, wait for the next interval to confirm recovery.
    public var pendingLossTS: Double? = nil
    public var pendingGapS: Double? = nil
    public var lateGaps: [Double] = []  // current run of consecutive late gaps; the last one is pending

    public init() {}
}

public enum BallLoss {
    /// Forget the last beat and any pending loss; keep the learned baseline.
    ///
    /// Called when another detector has already reported this incident, so the gap spanning it is
    /// never judged and the incident is not reported twice.
    public static func interrupt(_ stateIn: BallLossState) -> BallLossState {
        var state = stateIn
        state.lastTouchTS = nil
        state.pendingLossTS = nil
        state.pendingGapS = nil
        state.lateGaps = []
        return state
    }

    static func lateThresholdS(_ baselineIntervalS: Double, _ cfg: Config) -> Double {
        max(cfg.ballLossDipMinS, baselineIntervalS / (1.0 - cfg.ballLossDropFrac))
    }

    /// Python's statistics.median: the middle value, or the mean of the two middle values.
    static func median(_ values: [Double]) -> Double {
        let sorted = values.sorted()
        let n = sorted.count
        return n % 2 == 1 ? sorted[n / 2] : (sorted[n / 2 - 1] + sorted[n / 2]) / 2.0
    }

    /// Python's values[-n:]: the last n values (all of them when there are fewer).
    static func lastN(_ values: [Double], _ n: Int) -> [Double] {
        Array(values.suffix(max(0, n)))
    }

    /// Advance one beat. Returns (new state, events).
    ///
    /// touchTS is when the beat happened (an Event's tS) and drives all gap timing. reportedTS is when
    /// it was detected (its reportedTS); it only stamps when a loss is confirmed, so detection latency
    /// stays measurable.
    public static func step(_ state: BallLossState, _ touchTS: Double, _ reportedTS: Double,
                            _ cfg: Config) -> (BallLossState, [BallLossEvent]) {
        var events: [BallLossEvent] = []
        let startTS = state.startTS ?? touchTS
        var intervals = state.intervals
        var baselineIntervalS = state.baselineIntervalS
        var pendingLossTS = state.pendingLossTS
        var pendingGapS = state.pendingGapS
        var lateGaps = state.lateGaps

        if let lastTouchTS = state.lastTouchTS {
            let gap = touchTS - lastTouchTS
            if gap > 0 {
                if baselineIntervalS == nil {
                    intervals = lastN(intervals + [gap], cfg.ballLossHistoryIntervals)
                    // Lock the baseline after enough intervals in the warm-up window.
                    if touchTS - startTS >= cfg.ballLossBaselineS
                        && intervals.count >= cfg.ballLossMinBaselineIntervals {
                        baselineIntervalS = median(intervals)
                    }
                } else {
                    let lateS = lateThresholdS(baselineIntervalS!, cfg)
                    if gap > lateS {
                        lateGaps = lateGaps + [gap]
                        if lateGaps.count >= cfg.ballLossPaceChangeGaps {
                            // Sustained slowdown: a pace change, not a loss.
                            intervals = intervals + lateGaps
                            lateGaps = []
                            pendingLossTS = nil
                            pendingGapS = nil
                        } else {
                            // Judge the newest late gap; held out of the history until resolved.
                            pendingLossTS = lastTouchTS
                            pendingGapS = gap
                        }
                    } else {
                        if let lossTS = pendingLossTS {
                            // Back near the baseline pace: the pending late gap was a loss.
                            events.append(BallLossEvent(tS: lossTS, reportedTS: reportedTS, value: pendingGapS!))
                            // Earlier late gaps of the run were not losses; they count as play.
                            intervals = intervals + lateGaps.dropLast()
                        }
                        intervals = intervals + [gap]
                        lateGaps = []
                        pendingLossTS = nil
                        pendingGapS = nil
                    }
                    intervals = lastN(intervals, cfg.ballLossHistoryIntervals)
                    baselineIntervalS = median(intervals)
                }
            }
        }

        var next = state
        next.lastTouchTS = touchTS
        next.startTS = startTS
        next.intervals = intervals
        next.baselineIntervalS = baselineIntervalS
        next.pendingLossTS = pendingLossTS
        next.pendingGapS = pendingGapS
        next.lateGaps = lateGaps
        return (next, events)
    }
}
