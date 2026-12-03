"""Navigation goal spec: the shapes both halves derive from it (navigation_design.md §2.3, §4.3).

Stdlib only. The compiler (task_plan: deploy rows, curriculum validation) and the training runtime (task_navigate:
observation width, curriculum ramps) import these from here, so the payload carries them without the compile-only
task_plan.
"""
from __future__ import annotations

#: The goal curriculum's near start, as the contract adapter derives it.
NAV_DISTANCE_START_SHARE = 0.25
NAV_DISTANCE_START_MIN_M = 1.0


def nav_goal_width(spec):
    """Values in a Navigation goal observation: (dir x, dir y, log(d+1)) for the goal, then heading cos / sin (point
    with heading), the next waypoint's three (path) or the target velocity (moving)."""
    sub = spec['subtype']
    return 3 + (2 if sub == 'point' and spec.get('heading') else 0) + (3 if sub == 'path' else 0) + (2 if sub == 'moving' else 0)


def nav_curricula(spec):
    """The item's curriculum rows (resolved_plan@1 ``curricula``); the runtime reads its ramps from these metres."""
    lo, hi = (float(v) for v in spec['distance_m'])
    near = min(hi, lo + max(NAV_DISTANCE_START_MIN_M, NAV_DISTANCE_START_SHARE * (hi - lo)))
    return [dict(dim='goal_distance', unit='m', start=[lo, round(near, 4)], end=[lo, hi]),
            dict(dim='reach_tolerance', unit='m', start=spec['reach_loose_m'], end=spec['reach_m'])]
