# -*- coding: utf-8 -*-
"""One observation term after its builder: clip, scale, then the history ring (local review, sim_review.py).

Isaac Lab's ObservationManager processes a term as noise -> clip -> scale -> history; with ``history_length = H``
the policy reads the last H processed frames, oldest first, flattened, and the first frame after a reset fills
every slot (``CircularBuffer``). The browser twin is js/sim/obs_history.mjs; both are tested against
protocol/sensors/obs_history_cases.json (codegen/gen_obs_history_cases.py).
"""
from __future__ import annotations

import math


def term_history_length(term: dict) -> int:
    h = term.get('history_length')
    if h is None:
        return 1
    if type(h) is not int or h < 1:
        raise ValueError('sim: observation %s has history_length %r' % (term.get('name'), h))
    return h


def term_width(term: dict) -> int:
    return int(term['dim']) * term_history_length(term)


class TermPost:
    """clip -> scale -> ring for one term, in float32 like the trainer."""

    def __init__(self, term: dict):
        import numpy as np
        self.name = str(term.get('name'))
        dim = term.get('dim')
        if type(dim) is not int or dim < 1:
            raise ValueError('sim: observation %s has no positive dim' % self.name)
        self.dim, self.length = dim, term_history_length(term)
        self.width = self.dim * self.length
        finite = lambda v: isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)
        sc, cl = term.get('scale'), term.get('clip')
        if not (sc is None or finite(sc) or (isinstance(sc, list) and len(sc) == dim and all(finite(v) for v in sc))):
            raise ValueError('sim: observation %s has an invalid scale' % self.name)
        if not (cl is None or (isinstance(cl, list) and len(cl) == 2 and all(finite(v) for v in cl) and cl[0] <= cl[1])):
            raise ValueError('sim: observation %s has an invalid clip' % self.name)
        self._scale = None if sc is None else np.asarray(sc, dtype=np.float32)
        self._clip = None if cl is None else (np.float32(cl[0]), np.float32(cl[1]))
        self._ring = np.zeros((self.length, dim), dtype=np.float32)
        self._pointer, self._pushes = -1, 0

    def reset(self) -> None:
        self._pushes = 0

    def step(self, raw):
        import numpy as np
        frame = np.asarray(raw, dtype=np.float32).reshape(-1)
        if frame.shape[0] != self.dim:
            raise ValueError('sim: observation %s built %d values, expected %d' % (self.name, frame.shape[0], self.dim))
        if self._clip is not None:
            frame = np.clip(frame, self._clip[0], self._clip[1])
        if self._scale is not None:
            frame = (frame * self._scale).astype(np.float32)
        self._pointer = (self._pointer + 1) % self.length
        if self._pushes == 0:
            self._ring[:] = frame
        else:
            self._ring[self._pointer] = frame
        self._pushes += 1
        return np.roll(self._ring, self.length - self._pointer - 1, axis=0).reshape(-1)
