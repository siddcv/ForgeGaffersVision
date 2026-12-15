// Tests for the blocks / features / drills split (the Swift side of tests/test_blocks.py,
// tests/test_features.py and tests/test_drills.py), and a compile-and-run check of the core API exactly
// as the iPhone app (ios/GaffersVision/LiveEngine.swift) uses it.
import Foundation
import XCTest
@testable import GaffersVisionCore

/// The observations of a tick-tock vector, as tick-tock motion for the tests below.
func tickTockObservations() throws -> (Config, [Observation]) {
    let url = vectorsDir.appendingPathComponent("metrics").appendingPathComponent("tick_tock_8_at_30fps.json")
    let vector = try load(MetricsVector.self, url)
    return (vector.config, vector.observations.map(\.observation))
}

func runDrill(_ drill: DrillSpec, _ observations: [Observation], _ cfg: Config) -> (EngineState, [Event]) {
    var state = Metrics.initialState(drill)
    var events: [Event] = []
    for observation in observations {
        let (next, new) = Metrics.step(state, observation, cfg)
        state = next
        events += new
    }
    return (state, events)
}

// A toy drill built only from blocks, as in tests/test_drills.py: a "flip" is a horizontal direction
// flip near a foot. It declares its own event kind, as a new drill would.
extension EventKind {
    static let flip = EventKind(rawValue: "flip")
}

struct FlipState: DrillState {
    var direction = DirectionState()
    var lastFlipTS: Double? = nil

    func step(_ ctx: DrillContext, _ cfg: Config) -> (any DrillState, [Event]) {
        let f = ctx.features
        guard f.tracked else { return (self, []) }
        var next = self
        next.direction = MotionBlock.updateDirection(direction, f.vxMps, minSpeed: cfg.touchMinSpeedMps, newTrack: f.newTrack)
        guard !f.newTrack, let vx = f.vxMps,
              MotionBlock.isFlip(direction.lastClearV, vx, minSpeed: cfg.touchMinSpeedMps),
              let foot = ProximityBlock.nearFoot(before: f.prevDistances, after: f.distances,
                                                 limit: cfg.touchFootDistanceDiam * f.diameterPx!),
              !SequenceBlock.tooSoon(lastFlipTS, f.prevBallTS!, minIntervalS: cfg.touchMinIntervalS) else {
            return (next, [])
        }
        next.lastFlipTS = f.prevBallTS!
        return (next, [Event(.flip, f.prevBallTS!, f.tS, foot: foot)])
    }
}

let flipDrill = DrillSpec(name: "flip_test", title: "flip test", repKind: .flip, countKinds: [.flip],
                          rhythmKind: nil, perMinuteGoal: { _ in 100 }, initialState: FlipState())

final class DrillTests: XCTestCase {
    // Blocks ---------------------------------------------------------------------------------------

    func testDirectionIsKeptThroughASlowFrameAndForgottenOnANewTrack() {
        var state = MotionBlock.updateDirection(DirectionState(), 1.0, minSpeed: 0.2, newTrack: false)
        state = MotionBlock.updateDirection(state, 0.05, minSpeed: 0.2, newTrack: false)
        XCTAssertEqual(state.lastClearV, 1.0)
        XCTAssertNil(MotionBlock.updateDirection(state, -1.0, minSpeed: 0.2, newTrack: true).lastClearV)
    }

    func testFlipNeedsSpeedBothWays() {
        XCTAssertTrue(MotionBlock.isFlip(1.0, -1.0, minSpeed: 0.2))
        XCTAssertFalse(MotionBlock.isFlip(0.1, -1.0, minSpeed: 0.2))
        XCTAssertFalse(MotionBlock.isFlip(1.0, -0.1, minSpeed: 0.2))
        XCTAssertFalse(MotionBlock.isFlip(nil, -1.0, minSpeed: 0.2))
        XCTAssertEqual(MotionBlock.travelled(from: 10, to: 4, direction: -1), 6)
    }

    func testNearFootPrefersTheFrameBefore() {
        let before = FootDistances(left: 30, right: 90)
        let after = FootDistances(left: 80, right: 10)
        XCTAssertEqual(ProximityBlock.nearFoot(before: before, after: after, limit: 40), .left)
        XCTAssertEqual(ProximityBlock.nearFoot(before: nil, after: after, limit: 40), .right)
        XCTAssertNil(ProximityBlock.nearFoot(before: before, after: after, limit: 5))
    }

    func testFootByDirectionWorksMirrored() {
        XCTAssertEqual(ProximityBlock.footByDirection(1.0, FeetX(left: 500, right: 300)), .left)
        XCTAssertEqual(ProximityBlock.footByDirection(1.0, FeetX(left: 300, right: 500)), .right)
        XCTAssertNil(ProximityBlock.footByDirection(0, FeetX(left: 300, right: 500)))
    }

    func testSpeedWindowAndPending() {
        let window = SpeedWindow.open(foot: .left, 1.0).adding(1.1, movedM: 0.2)
        XCTAssertTrue(window.due(1.1, windowS: 0.1))
        XCTAssertEqual(window.event(.speed, reportedTS: 1.1)!.value!, 2.0, accuracy: 1e-9)
        XCTAssertNil(SpeedWindow.open(foot: .left, 1.0).event(.speed, reportedTS: 1.0))

        let held = Pending.hold(.left, 1.0)
        XCTAssertFalse(held.confirms(.right, 1.5, maxS: 1.0))  // condition not met yet
        XCTAssertTrue(held.marked().confirms(.right, 1.5, maxS: 1.0))
        XCTAssertFalse(held.marked().confirms(.left, 1.5, maxS: 1.0))
        XCTAssertFalse(held.marked().confirms(.right, 2.5, maxS: 1.0))
        XCTAssertTrue(held.marked().confirms(.left, 1.5, maxS: 1.0, otherFoot: false))
    }

    // Features -------------------------------------------------------------------------------------

    func testToeOnTopOfTheBallAndFootVelocity() {
        let cfg = Config()
        let ball = Point(x: 300, y: 600)
        let first = Observation(tS: 0.0, ballXY: ball, ballDiameterPx: 40, leftToe: Point(x: 300, y: 560))
        let second = Observation(tS: 0.1, ballXY: ball, ballDiameterPx: 40, leftToe: Point(x: 300, y: 580))
        let (state, f1) = Features.step(FeatureState(), first, cfg)
        XCTAssertEqual(f1.footOffsetsDiam[.leftToe], Vector2(x: 0, y: -1.0))
        XCTAssertTrue(f1.footVelocityMps.isEmpty)
        let (_, f2) = Features.step(state, second, cfg)
        XCTAssertEqual(f2.footOffsetsDiam[.leftToe], Vector2(x: 0, y: -0.5))  // resting on the ball's top
        XCTAssertEqual(f2.footVelocityMps[.leftToe]!.y, 20 * cfg.ballDiameterM / 40 / 0.1, accuracy: 1e-9)
        XCTAssertEqual(Set(f2.footPoints.keys), [.leftToe])
    }

    func testNoOffsetsWithoutABall() {
        let (_, f) = Features.step(FeatureState(), Observation(tS: 0, leftHeel: Point(x: 1, y: 2)), Config())
        XCTAssertEqual(f.footPoints, [.leftHeel: Point(x: 1, y: 2)])
        XCTAssertTrue(f.footOffsetsDiam.isEmpty)
    }

    func testPipelineFillsNamedPointsFromTheSameSmoothedValues() {
        var landmarks = Array(repeating: Landmark.missing, count: 33)
        for (index, x) in zip(PoseIndex.leftFoot + PoseIndex.rightFoot, [300.0, 310, 500, 510]) {
            landmarks[index] = Landmark(x: x, y: 600, visibility: 0.9)
        }
        landmarks[PoseIndex.rightToe].visibility = 0.1
        let pipeline = FramePipeline(Config())
        _ = pipeline.step(tS: 0, landmarks: landmarks, crop: nil, cropCandidates: [], fullCandidates: { [] })
        let points = pipeline.metricsState.features.lastPoints
        XCTAssertEqual(Set(points.keys), [.leftHeel, .leftToe, .rightHeel])
        XCTAssertEqual(points[.leftHeel]!.point, Point(x: 300, y: 600))
    }

    // Drills ---------------------------------------------------------------------------------------

    func testRegistry() {
        XCTAssertEqual(Drills.get("tick-tock")?.name, "tick_tock")
        XCTAssertEqual(Drills.get("Tick Tock")?.name, "tick_tock")
        XCTAssertNil(Drills.get("toe_taps"))
        XCTAssertEqual(Drills.defaultDrill.repKind, .touch)
        XCTAssertEqual(FramePipeline(Config()).drill.name, "tick_tock")
    }

    func testEachDrillHasItsOwnPerMinuteGoal() {
        var cfg = Config()
        XCTAssertEqual(Drills.tickTock.perMinuteGoal(cfg), 150)
        cfg.ticktockPerMinuteGoal = 120
        XCTAssertEqual(Drills.tickTock.perMinuteGoal(cfg), 120)
        XCTAssertEqual(FramePipeline(cfg).drill.perMinuteGoal(cfg), 120)  // as LiveEngine reads it at START
        XCTAssertEqual(flipDrill.perMinuteGoal(cfg), 100)  // its own goal, not the tick-tock's
    }

    func testTickTockRulesRunOnlyForTheTickTock() throws {
        let (cfg, observations) = try tickTockObservations()
        let (_, tickTock) = runDrill(Drills.tickTock, observations, cfg)
        XCTAssertTrue(tickTock.contains { $0.kind == .touch })

        let (state, flips) = runDrill(flipDrill, observations, cfg)
        let tickTockKinds: Set<EventKind> = [.contact, .speed, .touch]
        XCTAssertFalse(flips.contains { tickTockKinds.contains($0.kind) })
        // The toy drill finds its own reps on the same motion, one per contact, and they drive the rate.
        let contacts = tickTock.filter { $0.kind == .contact }
        XCTAssertEqual(flips.filter { $0.kind == .flip }.map(\.foot), contacts.map(\.foot))
        XCTAssertEqual(Metrics.repRate(state, observations.last!.tS, cfg).lastMinute, contacts.count)
    }

    // The iPhone app ---------------------------------------------------------------------------------

    /// Every core call in ios/GaffersVision/LiveEngine.swift, in the same form, so a change that would
    /// break the app's build breaks this test first. Keep in step with the app.
    func testTheAppUsageStillCompilesAndCounts() throws {
        struct Counts { var tickTocksLeft = 0, tickTocksRight = 0, contactsLeft = 0, contactsRight = 0
                        var lostControl = 0, headDown = 0 }
        var counts = Counts()
        var headDown = false
        func count(_ record: FrameRecord) {
            for event in record.events {
                switch (event.kind, event.foot) {  // exactly as LiveEngine.Processor.count
                case (.touch, .left?): counts.tickTocksLeft += 1
                case (.touch, .right?): counts.tickTocksRight += 1
                case (.contact, .left?): counts.contactsLeft += 1
                case (.contact, .right?): counts.contactsRight += 1
                case (.lostControl, _): counts.lostControl += 1
                case (.headDown, _): counts.headDown += 1; headDown = true
                case (.headUp, _): headDown = false
                default: break
                }
            }
        }
        let url = vectorsDir.appendingPathComponent("pipeline").appendingPathComponent("IMG_1710.json")
        let vector = try load(PipelineVector.self, url)
        let cfg = vector.config
        let pipeline = FramePipeline(cfg)
        var touches = 0, contacts = 0
        for frame in vector.frames {
            let given = frame.input
            let crop = given.crop.map(cropBox)
            let record = pipeline.step(tS: given.tS, landmarks: given.landmarkValues, crop: crop,
                                       cropCandidates: given.cropCandidates.map(detection),
                                       fullCandidates: { given.fullCandidates.map(detection) },
                                       headPitch: given.headPitch)
            count(record)
            _ = (record.ball, record.ranFullFrame, record.headPitchDeg, cfg.touchPaceMinS, cfg.poseMinVisibility)
            touches += frame.expected.events.filter { $0.kind == "touch" }.count
            contacts += frame.expected.events.filter { $0.kind == "contact" }.count
        }
        _ = pipeline.footCrop(given(), frameWidth: 1080, frameHeight: 1920)
        XCTAssertEqual(counts.tickTocksLeft + counts.tickTocksRight, touches)
        XCTAssertEqual(counts.contactsLeft + counts.contactsRight, contacts)
        XCTAssertGreaterThan(touches, 0)
        _ = headDown
    }
}

private func given() -> [Landmark] {
    Array(repeating: Landmark.missing, count: 33)
}
