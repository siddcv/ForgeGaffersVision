// Port of src/features.py: per-frame measurements every drill shares (ball scale and motion, feet,
// the ball relative to the feet), computed once per frame before any detector or drill. Never reads
// future frames.
//
// Features also carries the values from the last frame the ball was measured on (prev*), since contact
// rules compare this frame with that one. Named foot points, for drills whose rules depend on how a
// particular part of the foot moves relative to the ball:
//   footPoints       pixels of each visible point
//   footOffsetsDiam  (dx, dy) of each visible point from the ball centre, in ball diameters (+x right,
//                    +y down; a toe resting on top of the ball has dy near -0.5); only on frames where
//                    the ball is measured
//   footVelocityMps  (vx, vy) of each visible point since its last visible frame (within
//                    touchMaxGapS), once the ball's size is known so pixels convert to meters
import Foundation

public struct TimedPoint: Equatable, Sendable {
    public var tS: Double
    public var point: Point
}

public struct FeatureState: Equatable, Sendable {
    public var diameterPx: Double? = nil  // smoothed ball diameter
    public var lastBallTS: Double? = nil
    public var lastBallXY: Point? = nil
    public var lastFootDistances: FootDistances? = nil
    public var lastFeetX: FeetX? = nil  // mean foot x on the last ball frame
    public var lastPoints: [FootPoint: TimedPoint] = [:]  // each named point when last visible

    public init() {}
}

public struct Features: Sendable {
    public var tS: Double
    public var ballXY: Point?  // the detection as given; nil when no ball was detected
    public var diameterPx: Double?  // smoothed over frames
    public var searchedFullFrame: Bool
    public var leftFoot: [Point]
    public var rightFoot: [Point]
    public var feetX: FeetX
    public var headPitchDeg: Double?
    // The ball is measured on this frame: detected, and its size known, so pixels convert to meters.
    public var tracked = false
    public var metersPerPx: Double? = nil
    public var distances = FootDistances.none  // ball to the nearest point of each foot, pixels
    // First measured frame after a gap longer than touchMaxGapS: no velocity yet.
    public var newTrack = false
    public var vxMps: Double? = nil  // image x velocity since the last measured frame
    public var vyMps: Double? = nil
    public var movedM: Double? = nil  // distance moved since the last measured frame
    // The last measured frame before this one.
    public var prevBallTS: Double? = nil
    public var prevBallXY: Point? = nil
    public var prevDistances: FootDistances? = nil
    public var prevFeetX: FeetX? = nil
    // Named foot points (see the top of this file).
    public var footPoints: [FootPoint: Point] = [:]
    public var footOffsetsDiam: [FootPoint: Vector2] = [:]
    public var footVelocityMps: [FootPoint: Vector2] = [:]

    public var speedMps: Double? {
        guard let vxMps, let vyMps else { return nil }
        return hypot(vxMps, vyMps)
    }

    public static func initialState() -> FeatureState {
        FeatureState()
    }

    static func smoothDiameter(_ previous: Double?, _ measured: Double?, _ weight: Double) -> Double? {
        guard let measured, measured > 0 else { return previous }
        guard let previous else { return measured }
        return weight * measured + (1 - weight) * previous
    }

    /// The visible named foot points of an observation.
    public static func footPoints(_ obs: Observation) -> [FootPoint: Point] {
        var points: [FootPoint: Point] = [:]
        for name in FootPoint.allCases {
            if let point = obs.point(name) {
                points[name] = point
            }
        }
        return points
    }

    /// (vx, vy) in m/s of each point since its last visible frame, if that was within maxGapS.
    public static func footVelocities(_ lastPoints: [FootPoint: TimedPoint], _ points: [FootPoint: Point],
                                      _ tS: Double, metersPerPx: Double?, maxGapS: Double) -> [FootPoint: Vector2] {
        guard let metersPerPx else { return [:] }
        var velocities: [FootPoint: Vector2] = [:]
        for (name, point) in points {
            guard let last = lastPoints[name] else { continue }
            let dt = tS - last.tS
            if dt > 0 && dt <= maxGapS {
                velocities[name] = Vector2(x: (point.x - last.point.x) * metersPerPx / dt,
                                           y: (point.y - last.point.y) * metersPerPx / dt)
            }
        }
        return velocities
    }

    /// (dx, dy) of each point from the ball centre, in ball diameters.
    public static func footOffsets(_ points: [FootPoint: Point], _ ball: Point,
                                   _ diameterPx: Double) -> [FootPoint: Vector2] {
        points.mapValues { Vector2(x: ($0.x - ball.x) / diameterPx, y: ($0.y - ball.y) / diameterPx) }
    }

    /// Advance one frame. Returns (new state, this frame's features).
    public static func step(_ stateIn: FeatureState, _ obs: Observation, _ cfg: Config) -> (FeatureState, Features) {
        var state = stateIn
        let diameter = smoothDiameter(state.diameterPx, obs.ballDiameterPx, cfg.diameterSmoothing)
        let points = footPoints(obs)
        let velocities = footVelocities(state.lastPoints, points, obs.tS,
                                        metersPerPx: diameter.map { cfg.ballDiameterM / $0 }, maxGapS: cfg.touchMaxGapS)
        for (name, point) in points {
            state.lastPoints[name] = TimedPoint(tS: obs.tS, point: point)
        }
        state.diameterPx = diameter
        let feetX = FeetX(left: ProximityBlock.meanX(obs.leftFoot), right: ProximityBlock.meanX(obs.rightFoot))
        var f = Features(tS: obs.tS, ballXY: obs.ballXY, diameterPx: diameter, searchedFullFrame: obs.searchedFullFrame,
                         leftFoot: obs.leftFoot, rightFoot: obs.rightFoot, feetX: feetX, headPitchDeg: obs.headPitchDeg)
        f.footPoints = points
        f.footVelocityMps = velocities
        guard let ball = obs.ballXY, let diameter else {
            return (state, f)
        }

        let metersPerPx = cfg.ballDiameterM / diameter
        let distances = FootDistances(left: ProximityBlock.footDistance(ball, obs.leftFoot),
                                      right: ProximityBlock.footDistance(ball, obs.rightFoot))
        f.footOffsetsDiam = footOffsets(points, ball, diameter)
        f.tracked = true
        f.metersPerPx = metersPerPx
        f.distances = distances
        f.prevBallTS = state.lastBallTS
        f.prevBallXY = state.lastBallXY
        f.prevDistances = state.lastFootDistances
        f.prevFeetX = state.lastFeetX
        let last = (tS: state.lastBallTS, xy: state.lastBallXY)
        state.lastBallTS = obs.tS
        state.lastBallXY = ball
        state.lastFootDistances = distances
        state.lastFeetX = feetX

        guard let lastTS = last.tS, let lastXY = last.xy, obs.tS - lastTS > 0, obs.tS - lastTS <= cfg.touchMaxGapS else {
            f.newTrack = true  // no velocity yet
            return (state, f)
        }
        let dt = obs.tS - lastTS
        f.vxMps = (ball.x - lastXY.x) * metersPerPx / dt
        f.vyMps = (ball.y - lastXY.y) * metersPerPx / dt
        f.movedM = distance(ball, lastXY) * metersPerPx
        return (state, f)
    }
}
