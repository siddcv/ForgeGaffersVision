// Port of src/blocks/sequence.py: a minimum gap between touches, and holding a touch until the next one
// confirms it.
import Foundation

public enum SequenceBlock {
    /// tS comes less than minIntervalS after the last one.
    public static func tooSoon(_ lastTS: Double?, _ tS: Double, minIntervalS: Double) -> Bool {
        guard let lastTS else { return false }
        return tS - lastTS < minIntervalS
    }
}

/// A touch held until the next touch confirms it, with a condition the drill marks in between
/// (tick-tock: the ball crossed the midpoint).
public struct Pending: Equatable, Sendable {
    public var foot: Foot? = nil
    public var tS: Double? = nil
    public var condition: Bool = false

    public init() {}

    public static let none = Pending()

    public static func hold(_ foot: Foot?, _ tS: Double) -> Pending {
        var pending = Pending()
        pending.foot = foot
        pending.tS = tS
        return pending
    }

    public var isHeld: Bool { foot != nil }

    public func marked() -> Pending {
        var pending = self
        pending.condition = true
        return pending
    }

    /// tS is no more than maxS after the held touch.
    public func within(_ tS: Double, maxS: Double) -> Bool {
        guard let heldTS = self.tS else { return false }
        return tS - heldTS <= maxS
    }

    /// The touch (foot, tS) confirms the held one: the held touch's condition was met, the touch is by
    /// the other foot (or the same, with otherFoot false) and comes within maxS.
    public func confirms(_ foot: Foot?, _ tS: Double, maxS: Double, otherFoot: Bool = true) -> Bool {
        guard self.foot != nil, condition else { return false }
        let footMatches = otherFoot ? foot != self.foot : foot == self.foot
        return footMatches && within(tS, maxS: maxS)
    }
}
