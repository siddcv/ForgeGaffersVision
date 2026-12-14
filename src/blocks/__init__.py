"""Reusable building blocks for drill rules. Pure, standard library only, causal; thresholds are
passed as arguments so each drill uses its own.

  motion        steady direction on an axis, direction flip, distance travelled
  proximity     ball-to-foot distance, nearer foot, near a foot at a moment, foot by direction,
                crossed the midpoint between the feet
  speed_window  ball speed over a window after a moment
  sequence      minimum gap between touches; hold a touch until the next one confirms it

Add a block when a drill needs one; keep drill-specific rules in drills/<name>.py.
"""
