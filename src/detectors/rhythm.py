"""Lost control from the touch rhythm: one unusually long gap between touches, then the normal pace
again (the detector itself is ball_loss.py). Reported as lost_control with source "rhythm".

The drill chooses which event kind is the rhythm (DrillSpec.rhythm_kind). For the tick-tock it is
contacts, not tick-tocks: a tick-tock needs the ball seen past the midpoint, so on clips with patchy
detection tick-tocks drop out and the gaps reflect detection, not the player. Contacts are also
reported at once. Standard library only, causal.
"""
from .. import ball_loss
from ..core import Event

RhythmState = ball_loss.BallLossState
initial_state = ball_loss.initial_state


def step(state: RhythmState, events: list, kind: str | None, cfg) -> tuple:
    """Feed this frame's events of the given kind; report losses as lost_control events.

    A spatial lost_control or reset among events interrupts it first, so the gap across a spatial
    incident is never judged and one incident is reported once.
    """
    if kind is None:
        return state, []
    if any(e.kind in ("lost_control", "reset") for e in events):
        state = ball_loss.interrupt(state)
    new_events = []
    for beat in (e for e in events if e.kind == kind):
        state, losses = ball_loss.step(state, beat.t_s, beat.reported_t_s, cfg)
        new_events += [
            Event("lost_control", loss.t_s, loss.reported_t_s, value=loss.value, source="rhythm")
            for loss in losses
        ]
    return state, new_events
