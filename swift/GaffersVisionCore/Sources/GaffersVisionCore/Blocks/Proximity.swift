// Port of src/blocks/proximity.py: distance to a foot, which foot, near a foot at a moment, crossing
// the midpoint between the feet. All comparisons use the feet's own image positions, so they work for
// mirrored video too.
import Foundation

public enum ProximityBlock {
    /// Distance from the ball to the nearest point of a foot, or nil if the foot is not seen.
    public static func footDistance(_ ball: Point, _ foot: [Point]) -> Double? {
        foot.map { distance(ball, $0) }.min()
    }

    /// (foot, distance) for the closer foot, or (nil, nil).
    public static func nearerFoot(_ distances: FootDistances) -> (Foot?, Double?) {
        let left = distances.left, right = distances.right
        if left == nil && right == nil {
            return (nil, nil)
        }
        if let left, right == nil || left <= right! {
            return (.left, left)
        }
        return (.right, right)
    }

    /// The foot the ball was near around a moment, checking the frame before and the frame after (a
    /// foot often hides the ball right at a touch), or nil if neither was within limit. When both
    /// frames have a near foot, the frame before wins.
    public static func nearFoot(before: FootDistances?, after: FootDistances?, limit: Double) -> Foot? {
        let (beforeFoot, beforeDistance) = nearerFoot(before ?? .none)
        let (afterFoot, afterDistance) = nearerFoot(after ?? .none)
        let candidates: [(Double, Foot)] = [(beforeDistance, beforeFoot), (afterDistance, afterFoot)]
            .compactMap { pair in pair.1.map { (pair.0!, $0) } }
        guard let closest = candidates.min(by: { $0.0 < $1.0 }), closest.0 <= limit else {
            return nil
        }
        return beforeFoot ?? closest.1
    }

    public static func meanX(_ points: [Point]) -> Double? {
        points.isEmpty ? nil : points.reduce(0.0) { $0 + $1.x } / Double(points.count)
    }

    /// The foot the ball was travelling toward (incomingV: its velocity in image x), or nil if unclear.
    public static func footByDirection(_ incomingV: Double?, _ feetX: FeetX?) -> Foot? {
        guard let incomingV, incomingV != 0, let feetX,
              let leftX = feetX.left, let rightX = feetX.right, leftX != rightX else {
            return nil
        }
        let aheadIsLargerX = incomingV > 0
        return (leftX > rightX) == aheadIsLargerX ? .left : .right
    }

    /// Whether the ball is past the midpoint between the feet, on the side away from fromFoot.
    public static func crossedMidpoint(_ ballX: Double, _ leftFoot: [Point], _ rightFoot: [Point],
                                       _ fromFoot: Foot) -> Bool {
        guard let leftX = meanX(leftFoot), let rightX = meanX(rightFoot), leftX != rightX else {
            return false
        }
        let midpoint = (leftX + rightX) / 2
        let targetX = fromFoot == .left ? rightX : leftX
        return (ballX - midpoint) * (targetX - midpoint) > 0
    }
}
