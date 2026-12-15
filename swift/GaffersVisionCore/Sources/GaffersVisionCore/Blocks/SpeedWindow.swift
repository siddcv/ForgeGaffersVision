// Port of src/blocks/speed_window.py: the in-plane distance the ball covers in the time after a moment
// (e.g. a touch), as average speed. open() at the moment, adding() on each later frame, and event()
// when the window is due or the next touch comes first.
import Foundation

public struct SpeedWindow: Equatable, Sendable {
    public var foot: Foot? = nil
    public var startTS: Double? = nil
    public var endTS: Double? = nil
    public var distanceM: Double = 0.0

    public init() {}

    public static func open(foot: Foot?, _ tS: Double) -> SpeedWindow {
        var window = SpeedWindow()
        window.foot = foot
        window.startTS = tS
        window.endTS = tS
        return window
    }

    public var isOpen: Bool { startTS != nil }

    public func adding(_ tS: Double, movedM: Double) -> SpeedWindow {
        var window = self
        window.endTS = tS
        window.distanceM = distanceM + movedM
        return window
    }

    public func due(_ tS: Double, windowS: Double) -> Bool {
        guard let startTS else { return false }
        return tS - startTS >= windowS
    }

    /// A speed event (value in m/s, stamped at the window start), or nil if no time has passed.
    public func event(_ kind: EventKind, reportedTS: Double) -> Event? {
        guard let start = startTS, let end = endTS else { return nil }
        let elapsed = end - start
        if elapsed <= 0 {
            return nil
        }
        return Event(kind, start, reportedTS, foot: foot, value: distanceM / elapsed)
    }
}
