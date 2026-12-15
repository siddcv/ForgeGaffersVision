// Port of src/core.py: the per-frame input and the event type shared by the features, the always-on
// detectors and every drill. Plain Swift.
import Foundation

public enum Foot: String, Codable, Sendable {
    case left
    case right
}

/// What an event is. A string-backed struct rather than an enum, so a drill declares its own kinds
/// in its own file (Python uses plain strings); switch on it with a default case.
public struct EventKind: RawRepresentable, Hashable, Codable, Sendable, CustomStringConvertible {
    public let rawValue: String

    public init(rawValue: String) {
        self.rawValue = rawValue
    }

    public var description: String { rawValue }

    // Always-on kinds, reported for every drill.
    public static let lostControl = EventKind(rawValue: "lost_control")
    public static let reset = EventKind(rawValue: "reset")
    public static let headDown = EventKind(rawValue: "head_down")
    public static let headUp = EventKind(rawValue: "head_up")
}

/// The named foot points, as in Observation (pose: heel 29/30, toe = foot index 31/32).
public enum FootPoint: String, CaseIterable, Codable, Sendable {
    case leftHeel = "left_heel"
    case leftToe = "left_toe"
    case rightHeel = "right_heel"
    case rightToe = "right_toe"
}

/// A 2-D vector on the image axes (+x right, +y down): an offset or a velocity.
public struct Vector2: Equatable, Sendable {
    public var x: Double
    public var y: Double

    public init(x: Double, y: Double) {
        self.x = x
        self.y = y
    }
}

public struct Observation: Equatable, Sendable {
    public var tS: Double
    public var ballXY: Point? = nil
    public var ballDiameterPx: Double? = nil
    public var searchedFullFrame: Bool = false
    public var leftFoot: [Point] = []  // heel, toe (visible ones only)
    public var rightFoot: [Point] = []
    public var headPitchDeg: Double? = nil
    // The same points by name, nil when not visible.
    public var leftHeel: Point? = nil
    public var leftToe: Point? = nil
    public var rightHeel: Point? = nil
    public var rightToe: Point? = nil

    public init(tS: Double, ballXY: Point? = nil, ballDiameterPx: Double? = nil, searchedFullFrame: Bool = false,
                leftFoot: [Point] = [], rightFoot: [Point] = [], headPitchDeg: Double? = nil,
                leftHeel: Point? = nil, leftToe: Point? = nil, rightHeel: Point? = nil, rightToe: Point? = nil) {
        self.tS = tS
        self.ballXY = ballXY
        self.ballDiameterPx = ballDiameterPx
        self.searchedFullFrame = searchedFullFrame
        self.leftFoot = leftFoot
        self.rightFoot = rightFoot
        self.headPitchDeg = headPitchDeg
        self.leftHeel = leftHeel
        self.leftToe = leftToe
        self.rightHeel = rightHeel
        self.rightToe = rightToe
    }

    public func point(_ name: FootPoint) -> Point? {
        switch name {
        case .leftHeel: return leftHeel
        case .leftToe: return leftToe
        case .rightHeel: return rightHeel
        case .rightToe: return rightToe
        }
    }
}

public struct Event: Equatable, Sendable {
    public var kind: EventKind
    public var tS: Double  // when it happened
    public var reportedTS: Double  // when the system knew; the difference is detection latency
    public var foot: Foot? = nil
    public var value: Double? = nil
    /// lostControl only: how it was detected, LossSource.spatial or LossSource.rhythm.
    public var source: String? = nil

    public init(_ kind: EventKind, _ tS: Double, _ reportedTS: Double, foot: Foot? = nil, value: Double? = nil,
                source: String? = nil) {
        self.kind = kind
        self.tS = tS
        self.reportedTS = reportedTS
        self.foot = foot
        self.value = value
        self.source = source
    }
}

/// Values of Event.source on lostControl events (Python: Event.source).
public enum LossSource {
    /// The ball got away from the feet, or a full-frame search could not find it (Detectors/Control.swift).
    public static let spatial = "spatial"
    /// One unusually long gap in the drill's rhythm, then the normal pace again (Detectors/Rhythm.swift).
    public static let rhythm = "rhythm"
}

/// Distance from the ball to each foot (nil: foot not visible).
public struct FootDistances: Equatable, Sendable {
    public var left: Double?
    public var right: Double?

    public init(left: Double?, right: Double?) {
        self.left = left
        self.right = right
    }

    public static let none = FootDistances(left: nil, right: nil)
}

/// Mean x of each foot (nil: foot not visible).
public struct FeetX: Equatable, Sendable {
    public var left: Double?
    public var right: Double?

    public init(left: Double?, right: Double?) {
        self.left = left
        self.right = right
    }
}
