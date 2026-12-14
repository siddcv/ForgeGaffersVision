"""Foot-and-ball blocks: distance to a foot, which foot, near a foot at a moment, crossing the
midpoint between the feet.

Pure, standard library only; thresholds are arguments. Feet are tuples of (x, y) image points; all
comparisons use the feet's own image positions, so they work for mirrored video too.
"""
import math


def foot_distance(ball_xy: tuple, foot: tuple) -> float | None:
    """Distance from the ball to the nearest point of a foot, or None if the foot is not seen."""
    if not foot:
        return None
    return min(math.dist(ball_xy, point) for point in foot)


def nearer_foot(distances: tuple) -> tuple:
    """(foot name, distance) for the closer of (left, right) distances, or (None, None)."""
    left, right = distances
    if left is None and right is None:
        return None, None
    if right is None or (left is not None and left <= right):
        return "left", left
    return "right", right


def near_foot(before: tuple, after: tuple, limit: float) -> str | None:
    """The foot the ball was near around a moment, checking the frame before and the frame after
    (a foot often hides the ball right at a touch), or None if neither was within limit.

    When both frames have a near foot, the frame before wins: the frame after can come well after
    the touch when the ball was hidden, by which time the ball is heading for the other foot.
    """
    before_foot, before_distance = nearer_foot(before or (None, None))
    after_foot, after_distance = nearer_foot(after or (None, None))
    candidates = [c for c in ((before_distance, before_foot), (after_distance, after_foot)) if c[1]]
    if not candidates or min(c[0] for c in candidates) > limit:
        return None
    return before_foot or min(candidates, key=lambda c: c[0])[1]


def mean_x(points: tuple) -> float | None:
    return sum(p[0] for p in points) / len(points) if points else None


def foot_by_direction(incoming_v: float | None, feet_x: tuple | None) -> str | None:
    """The foot the ball was travelling toward (incoming_v: its velocity in image x), or None if unclear.

    When the ball travels to a foot and comes back, the foot ahead of it made the touch. Unlike the
    nearest foot, this needs no ball detection at the moment of contact, when the foot often hides
    the ball.
    """
    if incoming_v is None or incoming_v == 0 or feet_x is None:
        return None
    left_x, right_x = feet_x
    if left_x is None or right_x is None or left_x == right_x:
        return None
    ahead_is_larger_x = incoming_v > 0
    return "left" if (left_x > right_x) == ahead_is_larger_x else "right"


def crossed_midpoint(ball_x: float, left_foot: tuple, right_foot: tuple, from_foot: str) -> bool:
    """Whether the ball is past the midpoint between the feet, on the side away from from_foot.

    The midpoint is halfway between the two feet, each foot being the mean x of its points on this
    frame, so it moves with the player. False when either foot is not visible.
    """
    left_x, right_x = mean_x(left_foot), mean_x(right_foot)
    if left_x is None or right_x is None or left_x == right_x:
        return False
    midpoint = (left_x + right_x) / 2
    target_x = right_x if from_foot == "left" else left_x
    return (ball_x - midpoint) * (target_x - midpoint) > 0
