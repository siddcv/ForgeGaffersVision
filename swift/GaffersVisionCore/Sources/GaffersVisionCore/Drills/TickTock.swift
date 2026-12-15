// Port of src/drills/tick_tock.py: the ball knocked side to side between the insides of the feet. The
// tick-tock's rules, built from Blocks/ and run only when the tick-tock is the selected drill.
//
//   contact  a touch on the ball: the ball's horizontal direction flips (MotionBlock) near a foot
//            (ProximityBlock.nearFoot), after travelling touchMinTravelDiam into the turn, and not
//            within touchMinIntervalS of the last contact (SequenceBlock.tooSoon). The turn becomes a
//            contact once the ball has travelled touchMinTravelDiam back out. Stamped at the turn.
//            Foot: the one the ball was heading toward (touchFootRule .direction), else the nearest.
//   speed    ball speed over speedWindowS after each contact (SpeedWindow).
//   touch    a tick-tock: a contact held (Pending) until the ball crosses the midpoint between the
//            feet and the other foot makes the next contact within ticktockMaxArrivalS. Stamped at
//            the first foot's contact and reported when the other foot touches the ball. A same-foot
//            contact, lost control or the time limit drops it.
//
// Events each frame come in the order speed, contact, touch. Python stays the reference: change it
// first, regenerate the test vectors, then update this file until they pass.
import Foundation

extension EventKind {
    public static let contact = EventKind(rawValue: "contact")  // any touch on the ball
    public static let touch = EventKind(rawValue: "touch")  // a tick-tock
    public static let speed = EventKind(rawValue: "speed")  // ball speed after a contact, m/s
}

public enum TickTock {
    public static let spec = DrillSpec(
        name: "tick_tock", title: "tick-tock", repKind: .touch, countKinds: [.touch, .contact],
        rhythmKind: .contact, perMinuteGoal: { $0.ticktockPerMinuteGoal }, initialState: TickTockState()
    )
}

/// A direction flip near a foot, waiting for the ball to travel far enough to become a contact.
public struct Turn: Equatable, Sendable {
    public var tS: Double
    public var x: Double
    public var foot: Foot?
    public var direction: Int  // +1 / -1, the new direction of travel in image x
}

public struct TickTockState: DrillState, Equatable {
    public var direction = DirectionState()  // last clear horizontal direction
    public var runStartX: Double? = nil  // where the current run of motion started
    public var turn: Turn? = nil
    public var lastContactTS: Double? = nil
    public var speed = SpeedWindow()
    public var pending = Pending.none  // the latest contact, waiting for the other foot

    public init() {}

    /// Turn and contact detection on a frame with a measured ball, after the first of its track.
    /// Returns (runStartX, turn, contact event or nil).
    func contact(_ f: Features, _ previousV: Double?, _ cfg: Config) -> (Double?, Turn?, Event?) {
        let diameter = f.diameterPx!, prevBall = f.prevBallXY!, vx = f.vxMps!
        let minTravelPx = cfg.touchMinTravelDiam * diameter
        var runStartX = self.runStartX, turn = self.turn
        if MotionBlock.isFlip(previousV, vx, minSpeed: cfg.touchMinSpeedMps) {
            let turnX = prevBall.x
            let travelledIn = abs(turnX - (runStartX ?? turnX))
            // A new run starts at the turn. An earlier turn that had not yet travelled far enough was
            // jitter, so it is dropped.
            runStartX = turnX
            turn = nil
            let nearest = ProximityBlock.nearFoot(before: f.prevDistances, after: f.distances,
                                                  limit: cfg.touchFootDistanceDiam * diameter)
            let soon = SequenceBlock.tooSoon(lastContactTS, f.prevBallTS!, minIntervalS: cfg.touchMinIntervalS)
            if let nearest, !soon, travelledIn >= minTravelPx {
                let byDirection = cfg.touchFootRule == .direction
                    ? ProximityBlock.footByDirection(previousV, f.prevFeetX) : nil
                turn = Turn(tS: f.prevBallTS!, x: turnX, foot: byDirection ?? nearest, direction: vx > 0 ? 1 : -1)
            }
        }
        if let current = turn, MotionBlock.travelled(from: current.x, to: f.ballXY!.x,
                                                     direction: current.direction) >= minTravelPx {
            return (runStartX, nil, Event(.contact, current.tS, f.tS, foot: current.foot))
        }
        return (runStartX, turn, nil)
    }

    public func step(_ ctx: DrillContext, _ cfg: Config) -> (any DrillState, [Event]) {
        let f = ctx.features
        var events: [Event] = []
        var next = self

        if f.tracked {
            // Tick-tock condition for the held contact: the ball is past the midpoint, toward the other foot.
            if let heldFoot = pending.foot, !pending.condition,
               ProximityBlock.crossedMidpoint(f.ballXY!.x, f.leftFoot, f.rightFoot, heldFoot) {
                next.pending = pending.marked()
            }
            let previousV = direction.lastClearV
            next.direction = MotionBlock.updateDirection(direction, f.vxMps, minSpeed: cfg.touchMinSpeedMps,
                                                         newTrack: f.newTrack)
            if f.newTrack {
                next.runStartX = f.ballXY!.x  // no direction yet; the run of motion starts here
                next.turn = nil
            } else {
                let (runStartX, turn, contact) = self.contact(f, previousV, cfg)
                next.runStartX = runStartX
                next.turn = turn
                if let contact {
                    if let unfinished = speed.event(.speed, reportedTS: f.tS) {  // the next touch came first
                        events.append(unfinished)
                    }
                    // Start after the turnaround frame, whose motion partly cancels out.
                    next.speed = SpeedWindow.open(foot: contact.foot, f.tS)
                    events.append(contact)
                    next.lastContactTS = contact.tS
                    if next.pending.confirms(contact.foot, contact.tS, maxS: cfg.ticktockMaxArrivalS) {
                        events.append(Event(.touch, next.pending.tS!, contact.reportedTS, foot: next.pending.foot))
                    }
                    next.pending = Pending.hold(contact.foot, contact.tS)
                } else if speed.isOpen {
                    next.speed = speed.adding(f.tS, movedM: f.movedM!)
                    if next.speed.due(f.tS, windowS: cfg.speedWindowS) {
                        if let finished = next.speed.event(.speed, reportedTS: f.tS) {
                            events.append(finished)
                        }
                        next.speed = SpeedWindow()
                    }
                }
            }
        }

        // Drop the held contact once the other foot can no longer confirm it: too much time has passed,
        // or control was lost. A turn in time that is still travelling far enough may yet answer it.
        if next.pending.isHeld {
            let answerComing = next.turn.map { next.pending.within($0.tS, maxS: cfg.ticktockMaxArrivalS) } ?? false
            let late = !next.pending.within(f.tS, maxS: cfg.ticktockMaxArrivalS)
            if ctx.control.lost || (late && !answerComing) {
                next.pending = .none
            }
        }
        return (next, events)
    }
}
