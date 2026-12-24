"""Which part of a big array a frame actually needs: the arithmetic, without any OpenGL.

Two questions, asked by the scatter and polyline renderers once a layer holds more points
than a screen has pixels:

* **Which stretches of the array are in view?** (:func:`chunk_bounds`, :func:`visible_runs`)
  The shaders clip every vertex outside the world window, so a stretch whose bounding box
  lies wholly outside it contributes no pixel and need not be submitted. What is left is
  drawn in the original order, so the picture is the same one, bit for bit. Data with an
  order to it -- a time series, a trajectory -- gains the most; a shuffled cloud has every
  stretch in view and simply draws whole.

* **Which points of a line decide its shape at this zoom?** (:class:`LineEnvelope`)
  A path that stays inside a strip a fraction of a pixel wide paints the segment from its
  lowest to its highest point and nothing else, however many points it takes to do it.
  Keeping those extremes keeps every spike; taking every k-th point instead, the usual
  shortcut, loses whichever spikes fall between the samples.
"""

from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

import numpy as np

#: Points per stretch when looking for the visible part of an array. Small enough that the
#: two partly visible stretches at the ends of a zoomed-in window are cheap to draw whole,
#: large enough that testing them all stays under 0.1 ms at 10M points.
CHUNK = 8192

#: More separate stretches than this are drawn as one, from the first to the last: past it
#: the draw calls cost more than the points they skip.
MAX_RUNS = 64


def chunk_bounds(pts: np.ndarray, *, joined: bool = False, size: int = CHUNK) -> np.ndarray:
    """``(K, 4)`` array of ``xmin, xmax, ymin, ymax``, one row per ``size`` points.

    ``joined`` is for a path: the segment leaving a stretch belongs to it, so its bounds take
    in the first point of the next one. NaN points are ignored; a stretch with nothing else
    comes out NaN, which :func:`visible_runs` treats as visible.
    """
    starts = np.arange(0, len(pts), size)
    lo = np.fmin.reduceat(pts, starts, axis=0)
    hi = np.fmax.reduceat(pts, starts, axis=0)
    if joined and len(starts) > 1:
        following = pts[starts[1:]]
        lo[:-1] = np.fmin(lo[:-1], following)
        hi[:-1] = np.fmax(hi[:-1], following)
    return np.column_stack([lo[:, 0], hi[:, 0], lo[:, 1], hi[:, 1]]).astype(np.float64)


def visible_runs(
    bounds: np.ndarray,
    count: int,
    window: Sequence[float],
    offset: Sequence[float] = (0.0, 0.0),
    *,
    size: int = CHUNK,
) -> Optional[List[Tuple[int, int]]]:
    """``(first, count)`` of each stretch reaching into ``window``; None for "all of it".

    ``window`` is ``(xmin, xmax, ymin, ymax)`` and ``offset`` the layer's translation. The
    test errs on the side of drawing: the shader compares in single precision, so the window
    is widened by several of its rounding steps before anything is called out of view.
    """
    left, right, bottom, top = (float(v) for v in window)
    dx, dy = float(offset[0]), float(offset[1])
    eps = 1e-6
    pad_x = eps * (abs(left) + abs(right) + abs(dx)) + eps * abs(right - left)
    pad_y = eps * (abs(bottom) + abs(top) + abs(dy)) + eps * abs(top - bottom)
    outside = (
        (bounds[:, 1] + dx < left - pad_x)
        | (bounds[:, 0] + dx > right + pad_x)
        | (bounds[:, 3] + dy < bottom - pad_y)
        | (bounds[:, 2] + dy > top + pad_y)
    )
    if not outside.any():
        return None
    edges = np.flatnonzero(np.diff(np.concatenate([[True], outside, [True]]).astype(np.int8)))
    firsts, ends = edges[0::2] * size, np.minimum(edges[1::2] * size, count)
    if len(firsts) > MAX_RUNS:
        firsts, ends = firsts[:1], ends[-1:]
    return [(int(a), int(b - a)) for a, b in zip(firsts, ends)]


class LineEnvelope:
    """The points of a path that decide what it looks like, at any zoom.

    The path is cut into blocks of :attr:`BASE` points, and those are paired up into blocks
    twice as long, and so on; each remembers its bounding box and which of its points touch
    the four sides. For a given zoom, :meth:`indices` walks down from the longest blocks and
    stops at the first ones that fit inside a strip narrower than ``strip`` pixels. Such a
    block is one straight stroke on screen, and its first and last points plus the two
    extremes along the strip draw it. Blocks that never get that narrow -- the few points of
    a sparse stretch, or anything next to a NaN gap -- keep every point they have.

    Indices are into the original array, in order, so the reduced line is made of real data
    points and follows the same path.
    """

    BASE = 32

    def __init__(self, pts: np.ndarray) -> None:
        self.count = len(pts)
        blocks = self.count // self.BASE
        used = blocks * self.BASE
        #: Per level: (K, 4) values ``xmin, xmax, ymin, ymax`` and the (K, 4) indices of the
        #: points holding them. NaN wherever a block has a NaN in it.
        self.levels: List[Tuple[np.ndarray, np.ndarray]] = []
        if blocks == 0:
            return
        starts = np.arange(blocks) * self.BASE
        values = np.empty((blocks, 4), dtype=np.float64)
        where = np.empty((blocks, 4), dtype=np.int64)
        for axis in (0, 1):
            column = np.ascontiguousarray(pts[:used, axis]).reshape(blocks, self.BASE)
            for side, pick in ((2 * axis, np.argmin), (2 * axis + 1, np.argmax)):
                # argmin/argmax return a NaN's position when there is one.
                at = pick(column, axis=1)
                where[:, side] = starts + at
                values[:, side] = column[np.arange(blocks), at]
        # A gap in either coordinate disqualifies the block: its extremes are the gap's, not
        # those of the points beside it. Infinities the same.
        values[~np.isfinite(values).all(axis=1)] = np.nan
        self.levels.append((values, where))
        while len(values) > 1:
            if len(values) % 2:
                values = np.concatenate([values, np.full((1, 4), np.nan)])
                where = np.concatenate([where, np.zeros((1, 4), dtype=np.int64)])
            left, right = values[0::2], values[1::2]
            take_right = np.empty(left.shape, dtype=bool)
            take_right[:, 0::2] = right[:, 0::2] < left[:, 0::2]
            take_right[:, 1::2] = right[:, 1::2] > left[:, 1::2]
            merged = np.where(take_right, right, left)
            merged[np.isnan(left).any(axis=1) | np.isnan(right).any(axis=1)] = np.nan
            values, where = merged, np.where(take_right, where[1::2], where[0::2])
            self.levels.append((values, where))

    @classmethod
    def can_help(cls, pts: np.ndarray, px_per_x: float, px_per_y: float, strip: float) -> bool:
        """Whether :meth:`indices` is likely to leave out half the points, from a sample.

        Building the envelope reads every point, which is wasted on a path that already moves
        by more than ``strip`` from each point to the next (a random walk filling the screen).
        """
        blocks = len(pts) // cls.BASE
        if blocks == 0:
            return False
        chosen = np.unique(np.linspace(0, blocks - 1, 512).astype(np.int64))
        sample = pts[chosen[:, None] * cls.BASE + np.arange(cls.BASE)]
        with np.errstate(invalid="ignore"):
            box = (sample.max(axis=1) - sample.min(axis=1)) * np.array([px_per_x, px_per_y])
            return bool((box.min(axis=1) <= strip).mean() > 0.45)

    def indices(self, px_per_x: float, px_per_y: float, strip: float) -> Optional[np.ndarray]:
        """Sorted indices of the points to draw when a world unit spans that many pixels.

        None when there is little to leave out (more than half of the points would stay):
        drawing the array as it is costs no more, and is found out before any are gathered.
        """
        if not self.levels:
            return None
        kept = []
        active = np.arange(len(self.levels[-1][0]))
        for level in range(len(self.levels) - 1, -1, -1):
            values, where = self.levels[level]
            active = active[active < len(values)]
            with np.errstate(invalid="ignore"):
                box = values[active]
                narrow_x = (box[:, 1] - box[:, 0]) * px_per_x <= strip
                narrow_y = (box[:, 3] - box[:, 2]) * px_per_y <= strip
            size = self.BASE << level
            for narrow, sides in ((narrow_x, (2, 3)), (narrow_y & ~narrow_x, (0, 1))):
                blocks = active[narrow]
                if len(blocks):
                    kept += [blocks * size, blocks * size + size - 1]
                    kept += [where[blocks, side] for side in sides]
            active = active[~(narrow_x | narrow_y)]
            if level:
                active = np.concatenate([2 * active, 2 * active + 1])
        if sum(map(len, kept)) + len(active) * self.BASE > self.count // 2:
            return None
        if len(active):
            kept.append((active[:, None] * self.BASE + np.arange(self.BASE)).ravel())
        # Ticked off in a mask rather than sorted: each point once, in order, in time that does
        # not depend on how many there are.
        chosen = np.zeros(self.count, dtype=bool)
        chosen[(self.count // self.BASE) * self.BASE :] = True
        for some in kept:
            chosen[some] = True
        return np.flatnonzero(chosen)
