// Port of src/detectors/rhythm.py, always on: lost control from the rhythm, one unusually long gap
// between beats, then the normal pace again (the detector itself is BallLoss.swift). Reported as
// lostControl with source LossSource.rhythm.
//
// The drill chooses which event kind is the beat (DrillSpec.rhythmKind; nil: no rhythm check). For the
// tick-tock it is contacts, not tick-tocks: a tick-tock needs the ball seen past the midpoint, so on
// clips with patchy detection tick-tocks drop out and the gaps reflect detection, not the player.
// Contacts are also reported at once.

public typealias RhythmState = BallLossState

public enum RhythmDetector {
    /// Feed this frame's events (the drill's, then control's); report losses as lostControl events.
    ///
    /// A spatial lostControl or reset among them interrupts the rhythm first, so the gap across a
    /// spatial incident is never judged and one incident is reported once.
    public static func step(_ stateIn: RhythmState, _ events: [Event], _ kind: EventKind?,
                            _ cfg: Config) -> (RhythmState, [Event]) {
        guard let kind else { return (stateIn, []) }
        var state = stateIn
        if events.contains(where: { $0.kind == .lostControl || $0.kind == .reset }) {
            state = BallLoss.interrupt(state)
        }
        var newEvents: [Event] = []
        for beat in events where beat.kind == kind {
            let (next, losses) = BallLoss.step(state, beat.tS, beat.reportedTS, cfg)
            state = next
            newEvents += losses.map {
                Event(.lostControl, $0.tS, $0.reportedTS, value: $0.value, source: LossSource.rhythm)
            }
        }
        return (state, newEvents)
    }
}
