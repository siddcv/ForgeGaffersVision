"""Clip -> cache -> streaming replay -> report and overlay.

Usage: python -m src.run_clip path/to/clip.mp4 [--stride 2] [--refresh] [--no-overlay] [--drill-type tick_tock]

The drill comes from --drill-type, else the clip's `drill` column in data/manifest.csv, else tick_tock.
"""
import argparse
import json
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np

from . import ball as ball_module
from . import drills
from .drills import DrillSpec
from .manifest import drill_for_clip, plural
from .config import Config
from .face_pose import open_head_pitch_sampler
from .metrics import count_lost_control
from .pipeline import POSE_PITCH, FramePipeline
from .pose import LEFT_FOOT, RIGHT_FOOT, PoseEstimator, visible_points
from .video_io import iter_frames, read_timestamps


def _to_rows(detections, k: int) -> list:
    """Fixed-size (k, 5) block of candidates, NaN-padded."""
    rows = [list(d) for d in detections[:k]]
    return rows + [[np.nan] * 5] * (k - len(rows))


def _from_rows(rows) -> list:
    return [tuple(float(v) for v in row) for row in rows if not np.isnan(row[0])]


def build_cache(clip_path: str, cache_path: Path, cfg: Config) -> None:
    """Run the models once, saving crop and full-frame candidates for every frame.

    The crop is sized from the previous frame's ball (crop first, else full frame). Live, the
    tracker's diameter plays that role; changing crop settings needs --refresh.
    """
    pose = PoseEstimator()
    head_sampler, face_pose = open_head_pitch_sampler(cfg)
    detector = ball_module.YoloBallDetector(cfg)
    k = cfg.ball_candidates
    times, landmarks, head_pitch, crops, crop_balls, full_balls = [], [], [], [], [], []
    last_ms = -1
    diameter = None
    try:
        for frame in iter_frames(clip_path):
            height, width = frame.bgr.shape[:2]
            t_ms = max(int(frame.t_s * 1000), last_ms + 1)  # MediaPipe needs strictly increasing
            last_ms = t_ms
            rgb = cv2.cvtColor(frame.bgr, cv2.COLOR_BGR2RGB)
            points = pose.detect(rgb, t_ms)
            pitch = head_sampler.update(frame.bgr, points, frame.t_s, t_ms) if head_sampler else None
            head_pitch.append(np.nan if pitch is None else pitch)
            feet = visible_points(points, LEFT_FOOT + RIGHT_FOOT, cfg.pose_min_visibility)
            crop = ball_module.foot_crop(feet, width, height, cfg, diameter)
            crop_dets = []
            if crop is not None:
                image = ball_module.crop_image(frame.bgr, crop, cfg.crop_pad_value)
                crop_dets = [
                    ball_module.to_full_frame(d, crop) for d in detector.detect(image, cfg.crop_imgsz)
                ]
            full_dets = detector.detect(frame.bgr, cfg.full_imgsz)
            seen = crop_dets or full_dets
            if seen:
                diameter = ball_module.box_diameter_px(seen[0])
            times.append(frame.t_s)
            landmarks.append(points)
            crops.append(list(crop) if crop else [np.nan] * 4)
            crop_balls.append(_to_rows(crop_dets, k))
            full_balls.append(_to_rows(full_dets, k))
            if frame.index % 100 == 0:
                print(f"  processed {frame.index} frames")
    finally:
        pose.close()
        if face_pose is not None:
            face_pose.close()
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        cache_path, t_s=np.array(times), landmarks=np.array(landmarks),
        head_pitch_deg=np.array(head_pitch, dtype=float), crops=np.array(crops),
        crop_balls=np.array(crop_balls), full_balls=np.array(full_balls),
    )


def face_pitch(value) -> float | None:
    """A cached Face Landmarker sample: NaN (no face found) means no pitch this frame."""
    return float(value) if np.isfinite(value) else None


def replay(cache, cfg: Config, stride: int = 1, drill: DrillSpec | str | None = None) -> list:
    """Feed cached model outputs through the same per-frame logic the phone will run."""
    pipeline = FramePipeline(cfg, drill)
    crop_balls, full_balls = cache["crop_balls"], cache["full_balls"]
    if crop_balls.ndim == 2:  # caches written before candidates were kept
        crop_balls, full_balls = crop_balls[:, None, :], full_balls[:, None, :]
    records = []
    # If Face Landmarker produced any valid samples, do not silently mix its
    # measurements with the incompatible rough Pose estimate on missed frames.
    has_face_pitch = (
        "head_pitch_deg" in cache and np.isfinite(cache["head_pitch_deg"]).any()
    )
    for i in range(0, len(cache["t_s"]), stride):
        crop_row = cache["crops"][i]
        record = pipeline.step(
            t_s=float(cache["t_s"][i]),
            landmarks=cache["landmarks"][i],
            crop=None if np.isnan(crop_row[0]) else tuple(crop_row),
            crop_candidates=_from_rows(crop_balls[i]),
            full_candidates=_from_rows(full_balls[i]),
            head_pitch_deg=face_pitch(cache["head_pitch_deg"][i]) if has_face_pitch else POSE_PITCH,
        )
        records.append({"index": i, **record})
    return records


def reps_per_minute_summary(records: list, reps: list, goal: int) -> dict:
    """Average rate over the drill, best full minute, and the goal.

    The drill is taken as first to last rep, since warm-up and walking to the phone
    have none. best_minute stays None on a drill shorter than a minute.
    """
    times = sorted(e.t_s for e in reps)
    span_s = times[-1] - times[0] if len(times) > 1 else 0.0
    rates = [r["rep_rate"] for r in records if r.get("rep_rate")]
    full = [r.last_minute for r in rates if r.minute_complete]
    paces = [r.pace_per_min for r in rates if r.pace_per_min is not None]
    best = max(full) if full else None
    return {
        "goal": goal,
        "touches": len(times),
        "drill_s": round(span_s, 2),
        "average": round((len(times) - 1) / span_s * 60, 1) if span_s else None,
        "best_minute": best,
        "peak_pace": round(max(paces), 1) if paces else None,
        "goal_met": None if best is None else best >= goal,
    }


def summarize(records: list, cache, cfg: Config, drill: DrillSpec | str | None = None) -> dict:
    spec = drill if isinstance(drill, DrillSpec) else drills.get(drill)
    events = [event for record in records for event in record["events"]]
    reps = [e for e in events if e.kind == spec.rep_kind]
    speeds = {
        foot: [e.value for e in events if e.kind == "speed" and e.foot == foot]
        for foot in ("left", "right")
    }
    indices = [record["index"] for record in records]
    visibility = cache["landmarks"][indices][:, LEFT_FOOT + RIGHT_FOOT, 2]
    gaps = np.diff([record["t_s"] for record in records])
    latencies = [e.reported_t_s - e.t_s for e in reps]
    # Per foot, each kind the drill counts; the headline (rep) kind first.
    counts = {
        plural(kind): {foot: sum(e.kind == kind and e.foot == foot for e in events) for foot in ("left", "right")}
        for kind in spec.count_kinds
    }
    return {
        "frames": len(records),
        "duration_s": records[-1]["t_s"] if records else 0.0,
        "frame_gap_ms": {
            "median": float(np.median(gaps) * 1000),
            "max": float(gaps.max() * 1000),
        } if len(gaps) else None,
        "timestamps_strictly_increasing": bool((gaps > 0).all()),
        "low_foot_visibility_pct": float(100 * np.mean(~(visibility >= cfg.pose_min_visibility))),
        "ball_found_pct": 100 * float(np.mean([r["ball"] is not None for r in records])),
        "ball_tracked_pct": 100 * float(np.mean([r["ball_xy"] is not None for r in records])),
        "searching_pct": 100 * float(np.mean([r["searched_full_frame"] for r in records])),
        # Tick-tock: touches (contacts that sent the ball across to the other foot), then contacts
        # (every touch on the ball, including setup and recovery taps and same-foot repeats).
        **counts,
        f"{plural(spec.rep_kind)}_per_minute": reps_per_minute_summary(records, reps, getattr(cfg, spec.goal_field)),
        "mean_speed_mps": {
            foot: float(np.mean(values)) if values else None for foot, values in speeds.items()
        },
        "lost_control": sum(e.kind == "lost_control" for e in events),
        "lost_control_by_source": count_lost_control(events),
        "resets": sum(e.kind == "reset" for e in events),
        "head_down": sum(e.kind == "head_down" for e in events),
        "head_pose_valid_pct": (
            round(100 * float(np.isfinite(cache["head_pitch_deg"]).mean()), 1)
            if "head_pitch_deg" in cache else None
        ),
        "head_pitch_deg_stats": (
            {
                "min": round(float(np.nanmin(cache["head_pitch_deg"])), 2),
                "median": round(float(np.nanmedian(cache["head_pitch_deg"])), 2),
                "max": round(float(np.nanmax(cache["head_pitch_deg"])), 2),
            }
            if "head_pitch_deg" in cache and np.isfinite(cache["head_pitch_deg"]).any()
            else None
        ),
        f"mean_{spec.rep_kind}_latency_ms": float(np.mean(latencies) * 1000) if latencies else None,
    }


def save_foot_plot(records: list, cache, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    indices = [record["index"] for record in records]
    times = [record["t_s"] for record in records]
    points = cache["landmarks"][indices]
    figure, axis = plt.subplots(figsize=(12, 4))
    axis.plot(times, points[:, LEFT_FOOT[1], 0], label="left toe x")
    axis.plot(times, points[:, RIGHT_FOOT[1], 0], label="right toe x")
    for predicted, label in ((False, "ball x (detected)"), (True, "ball x (predicted)")):
        ball_x = [
            r["ball_xy"][0] if r["ball_xy"] and r["predicted"] == predicted else np.nan for r in records
        ]
        axis.plot(times, ball_x, ".", markersize=3, label=label)
    axis.set(xlabel="time (s)", ylabel="x (pixels)")
    axis.legend()
    figure.tight_layout()
    figure.savefig(path)
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("clip")
    parser.add_argument("--stride", type=int, default=1, help="2 turns a 60 fps clip into 30 fps")
    parser.add_argument("--refresh", action="store_true", help="re-run the models")
    parser.add_argument("--no-overlay", action="store_true")
    parser.add_argument("--drill-type", choices=sorted(drills.DRILLS),
                        help="default: the clip's drill column in the manifest, else tick_tock")
    args = parser.parse_args()

    cfg = Config()
    stem = Path(args.clip).stem
    spec = drills.get(args.drill_type) if args.drill_type else drill_for_clip(stem)
    cache_path = Path("cache") / f"{stem}.npz"
    rebuild = args.refresh or not cache_path.exists()
    if not rebuild:
        with np.load(cache_path) as existing_cache:
            if "head_pitch_deg" not in existing_cache.files:
                print("Cache predates Face Landmarker; rebuilding it.")
                rebuild = True
    if rebuild:
        print(f"Running models on {args.clip}")
        build_cache(args.clip, cache_path, cfg)
    cache = dict(np.load(cache_path))

    expected = len(read_timestamps(args.clip))
    if len(cache["t_s"]) != expected:
        print(f"WARNING: decoded {len(cache['t_s'])} frames but ffprobe reports {expected}")

    print(f"Drill: {spec.name}")
    records = replay(cache, cfg, args.stride, spec)
    summary = summarize(records, cache, cfg, spec)

    out_dir = Path("output") / f"{stem}_stride{args.stride}"
    out_dir.mkdir(parents=True, exist_ok=True)
    events = [asdict(event) for record in records for event in record["events"]]
    (out_dir / "report.json").write_text(json.dumps({"drill_type": spec.name, "summary": summary, "events": events}, indent=2))
    save_foot_plot(records, cache, out_dir / "feet_and_ball.png")
    if not args.no_overlay:
        from .overlay import render

        render(args.clip, str(out_dir / "overlay.mp4"), records, cache["landmarks"], cfg, spec)

    print(json.dumps(summary, indent=2))
    print(f"Saved results to {out_dir}")


if __name__ == "__main__":
    main()
