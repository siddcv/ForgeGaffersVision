// Port of src/detectors/control.py, always on: spatial lost control and reset.
//
// Lost control: the ball is farther than lostDistanceDiam from both feet, or not found by a full-frame
// search, for lostControlMinS. A miss in the foot crop alone never counts.
// Reset: after lost control, the ball is back within touchFootDistanceDiam of a foot.
import Foundation

public struct ControlState: Equatable, Sendable {
    public var lost: Bool = false
    public var farSinceS: Double? = nil
    public var notFoundSinceS: Double? = nil

    public init() {}
}

public enum ControlDetector {
    public static func step(_ stateIn: ControlState, _ f: Features, _ cfg: Config) -> (ControlState, [Event]) {
        var state = stateIn
        if f.ballXY == nil {
            // A miss in the foot crop proves nothing; only a full-frame search counts.
            if !f.searchedFullFrame {
                return (state, [])
            }
            let since = state.notFoundSinceS ?? f.tS
            state.notFoundSinceS = since
            state.farSinceS = nil
            if !state.lost && f.tS - since >= cfg.lostControlMinS {
                state.lost = true
                return (state, [Event(.lostControl, since, f.tS, source: LossSource.spatial)])
            }
            return (state, [])
        }

        state.notFoundSinceS = nil
        let (_, nearest) = ProximityBlock.nearerFoot(f.distances)
        guard let nearest, let diameter = f.diameterPx else {
            state.farSinceS = nil
            return (state, [])
        }

        if state.lost {
            if nearest <= cfg.touchFootDistanceDiam * diameter {
                state.lost = false
                state.farSinceS = nil
                return (state, [Event(.reset, f.tS, f.tS)])
            }
            return (state, [])
        }

        if nearest <= cfg.lostDistanceDiam * diameter {
            state.farSinceS = nil
            return (state, [])
        }
        let since = state.farSinceS ?? f.tS
        state.farSinceS = since
        if f.tS - since >= cfg.lostControlMinS {
            state.lost = true
            return (state, [Event(.lostControl, since, f.tS, source: LossSource.spatial)])
        }
        return (state, [])
    }
}
