"""Render a debug video: skeleton, ball box, search mode and live counts."""
import cv2
import numpy as np

from . import drills
from .drills import DrillSpec
from .metrics import count_lost_control
from .pose import SKELETON, head_box
from .video_io import iter_frames

RED = (0, 0, 255)
WHITE = (255, 255, 255)
GRAY = (180, 180, 180)
GREEN = (0, 255, 0)
LOST_BANNER_S = 1.0  # how long the debug video shows a lost-control banner; display only


def update_head_down(head_down: bool, events) -> bool:
    """Follow the head_down and head_up events reported on this frame (live: as they arrive)."""
    for event in events:
        if event.kind == "head_down":
            head_down = True
        elif event.kind == "head_up":
            head_down = False
    return head_down


def latest_lost_control(previous, events):
    """The most recently reported lost_control event, given this frame's events."""
    for event in events:
        if event.kind == "lost_control":
            previous = event
    return previous


def lost_banner(event, t_s: float) -> str | None:
    """Banner text from the moment a loss was reported, for LOST_BANNER_S."""
    if event is None or not 0.0 <= t_s - event.reported_t_s < LOST_BANNER_S:
        return None
    return f"LOST CONTROL ({event.source})"


def get_head_down_intervals(records):
    """Reconstruct head-down intervals using original event timestamps."""
    events = []

    for record in records:
        for event in record["events"]:
            if event.kind in ("head_down", "head_up"):
                events.append((event.t_s, event.kind))

    events.sort(key=lambda item: item[0])

    intervals = []
    start = None

    for t_s, kind in events:
        if kind == "head_down":
            if start is None:
                start = t_s
        elif kind == "head_up" and start is not None:
            intervals.append((start, t_s))
            start = None

    if start is not None and records:
        intervals.append((start, records[-1]["t_s"]))

    return intervals


def _draw_lost(image, lost: dict, last_lost, t_s: float) -> None:
    """Lost-control counts by source, and a banner just after each report."""
    cv2.putText(
        image, f"lost sp:{lost['spatial']} rh:{lost['rhythm']}", (20, 280),
        cv2.FONT_HERSHEY_SIMPLEX, 1.0, WHITE, 2,
    )
    banner = lost_banner(last_lost, t_s)
    if banner:
        cv2.putText(image, banner, (20, 240), cv2.FONT_HERSHEY_SIMPLEX, 1.0, RED, 2)


def _draw_head(image, landmarks, head_down, cfg, pitch=None):
    box = head_box(landmarks, cfg.pose_min_visibility, cfg.head_box_padding)
    color = RED if head_down else WHITE

    if box is not None:
        x1, y1, x2, y2 = map(int, box)
        cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)

    text = "pitch: n/a" if pitch is None else f"pitch: {pitch:.0f} deg"

    if head_down:
        text = f"HEAD DOWN  {text}"

    cv2.putText(
        image, text, (20, 80),
        cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 2
    )


def _draw_skeleton(image, landmarks, min_visibility):
    for a, b in SKELETON:
        if landmarks[a, 2] >= min_visibility and landmarks[b, 2] >= min_visibility:
            cv2.line(
                image,
                tuple(map(int, landmarks[a, :2])),
                tuple(map(int, landmarks[b, :2])),
                (0, 255, 0),
                2,
            )


def touch_rate_text(rate, goal: int) -> str:
    """Display pace, last-minute count and target."""
    if rate is None:
        return f"goal {goal}/min"

    pace = (
        "pace --"
        if rate.pace_per_min is None
        else f"pace {rate.pace_per_min:.0f}/min"
    )

    minute = (
        f"last min {rate.last_minute}"
        if rate.minute_complete
        else f"{rate.last_minute} so far"
    )

    return f"{pace}  {minute}  goal {goal}"


def _draw_touch_rate(image, rate, goal: int) -> None:
    met = (
        rate is not None
        and rate.minute_complete
        and rate.last_minute >= goal
    )

    cv2.putText(
        image,
        touch_rate_text(rate, goal),
        (20, 120),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.0,
        (0, 255, 0) if met else WHITE,
        2,
    )


FLASH_S = 0.3
FOOT_ROWS_Y = (40, 160, 320, 360)  # per-foot count lines: headline (with mode and time), then the rest


def _flash_text(spec, kind: str) -> str:
    return spec.title.upper() if kind == spec.rep_kind else kind


def _draw_flashes(image, spec, last_reported: dict, t_s: float) -> None:
    """Short notifications as each counted event is reported: the drill's rep, then the others."""
    for i, kind in enumerate(spec.count_kinds):
        if t_s - last_reported[kind] <= FLASH_S:
            headline = kind == spec.rep_kind
            cv2.putText(
                image, _flash_text(spec, kind), (20 if headline else 300 + 280 * (i - 1), 200),
                cv2.FONT_HERSHEY_SIMPLEX, 1.2, GREEN if headline else GRAY, 3,
            )


class Hud:
    """What the overlay remembers between frames: running counts, flash times, head state."""

    def __init__(self, drill=None):
        self.spec = drill if isinstance(drill, DrillSpec) else drills.get(drill)
        self.counts = {(kind, foot): 0 for kind in self.spec.count_kinds for foot in ("left", "right")}
        self.last_reported = {kind: float("-inf") for kind in self.spec.count_kinds}
        self.head_down = False
        self.lost = {"spatial": 0, "rhythm": 0}
        self.last_lost = None

    def update(self, events, t_s: float) -> None:
        for event in events:
            if (event.kind, event.foot) in self.counts:
                self.counts[(event.kind, event.foot)] += 1
                self.last_reported[event.kind] = t_s
        self.head_down = update_head_down(self.head_down, events)
        for source, n in count_lost_control(events).items():
            self.lost[source] += n
        self.last_lost = latest_lost_control(self.last_lost, events)


def _draw_frame(image, record: dict, landmarks, hud: Hud, head_down: bool, cfg, t_s: float) -> None:
    spec = hud.spec
    _draw_skeleton(image, landmarks, cfg.pose_min_visibility)
    if record["crop"] is not None:
        x1, y1, x2, y2 = map(int, record["crop"])
        cv2.rectangle(image, (x1, y1), (x2, y2), (255, 255, 0), 1)
    if record["ball"] is not None:
        x1, y1, x2, y2 = map(int, record["ball"][:4])
        cv2.rectangle(image, (x1, y1), (x2, y2), (0, 165, 255), 2)
    elif record.get("predicted"):
        # Tracker prediction through a short detection gap.
        center = tuple(map(int, record["ball_xy"]))
        cv2.circle(image, center, 25, (0, 165, 255), 2)
        cv2.putText(image, "pred", (center[0] + 30, center[1]), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 165, 255), 2)
    _draw_head(image, landmarks, head_down, cfg, record.get("head_pitch_deg"))
    _draw_flashes(image, spec, hud.last_reported, t_s)
    _draw_lost(image, hud.lost, hud.last_lost, t_s)
    counts = hud.counts
    mode = "SEARCH" if record["searched_full_frame"] else "TRACK"
    for kind, y in zip(spec.count_kinds, FOOT_ROWS_Y):
        left, right = counts[kind, "left"], counts[kind, "right"]
        if kind == spec.rep_kind:
            text, color = f"{mode}  {spec.title} L:{left} R:{right}  t={t_s:.2f}s", WHITE
        else:
            text, color = f"{kind}s L:{left} R:{right}", GRAY
        cv2.putText(image, text, (20, y), cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 2)
    rate = record.get("rep_rate", record.get("touch_rate"))
    _draw_touch_rate(image, rate, getattr(cfg, spec.goal_field))


def draw(image, record: dict, landmarks, hud: Hud, cfg, t_s: float) -> None:
    """Draw one frame's overlay in place. Call hud.update(record["events"], t_s) first."""
    _draw_frame(image, record, landmarks, hud, hud.head_down, cfg, t_s)


def render(clip_path: str, out_path: str, records: list, landmarks, cfg, drill=None) -> None:
    """Write the debug video for a replayed clip. Head-down is drawn over the whole interval, from
    its start time (offline: the debug video may use event times; live feedback cannot)."""
    by_index = {record["index"]: record for record in records}
    times = np.array([record["t_s"] for record in records])
    fps = 1.0 / float(np.median(np.diff(times))) if len(times) > 1 else 30.0
    head_intervals = get_head_down_intervals(records)
    hud = Hud(drill)
    writer = None
    try:
        for frame in iter_frames(clip_path):
            record = by_index.get(frame.index)
            if record is None:
                continue
            image = frame.bgr.copy()
            if writer is None:
                height, width = image.shape[:2]
                writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
            hud.update(record["events"], frame.t_s)
            head_down = any(start <= frame.t_s <= end for start, end in head_intervals)
            _draw_frame(image, record, landmarks[frame.index], hud, head_down, cfg, frame.t_s)
            writer.write(image)
    finally:
        if writer is not None:
            writer.release()
