"""Read data/manifest.csv (one row per clip; see data/README.md)."""
import csv
from pathlib import Path

from . import drills

MANIFEST = Path("data/manifest.csv")


def clip_row(clip: str, manifest_path: Path = MANIFEST) -> dict | None:
    """The manifest row for this clip, or None."""
    if not manifest_path.exists():
        return None
    with open(manifest_path, newline="") as file:
        return next((row for row in csv.DictReader(file) if row.get("clip") == clip), None)


def drill_for_clip(clip: str, manifest_path: Path = MANIFEST) -> drills.DrillSpec:
    """The clip's drill from the manifest's optional `drill` column; the default drill when the
    column or the value is missing (every clip recorded so far is a tick-tock)."""
    row = clip_row(clip, manifest_path) or {}
    return drills.get((row.get("drill") or "").strip() or None)


def plural(kind: str) -> str:
    """Event kind -> report key: touch -> touches, contact -> contacts."""
    return kind + ("es" if kind.endswith(("ch", "sh", "s", "x")) else "s")
