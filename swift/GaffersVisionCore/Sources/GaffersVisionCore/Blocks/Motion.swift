// Port of src/blocks/motion.py: steady direction, direction flip, distance travelled along an axis.
// Building blocks for drill rules; thresholds are arguments, so each drill passes its own.
import Foundation

public struct DirectionState: Equatable, Sendable {
    /// The last velocity on this axis fast enough to be a clear direction.
    public var lastClearV: Double?

    public init(lastClearV: Double? = nil) {
        self.lastClearV = lastClearV
    }
}

public enum MotionBlock {
    /// Remember the last clear direction on an axis. A slower frame (e.g. a foot over the ball) keeps
    /// the previous direction; a new track forgets it. Call on frames where the ball was measured.
    public static func updateDirection(_ state: DirectionState, _ v: Double?, minSpeed: Double,
                                       newTrack: Bool) -> DirectionState {
        if newTrack {
            return DirectionState()
        }
        if let v, abs(v) >= minSpeed {
            return DirectionState(lastClearV: v)
        }
        return state
    }

    /// The direction reversed, at minSpeed or more both before and after.
    public static func isFlip(_ previousV: Double?, _ v: Double, minSpeed: Double) -> Bool {
        guard let previousV else { return false }
        return previousV * v < 0 && abs(previousV) >= minSpeed && abs(v) >= minSpeed
    }

    /// Distance moved along an axis in the given direction (+1 / -1); negative if it went the other way.
    public static func travelled(from: Double, to: Double, direction: Int) -> Double {
        (to - from) * Double(direction)
    }
}
