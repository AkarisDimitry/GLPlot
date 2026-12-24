"""Leave out of a scatter export the markers that end up under other ones, whole.

matplotlib paints a scatter whose points have their own colours one marker at a time, at
about 4 us each, in order. In a plot of millions of points most of them are then painted
over: the image has only so many pixels. This module finds the ones that leave no trace and
does not send them, so the time an export takes follows the size of the image rather than the
number of points.

The result is the same image, not a similar one. A marker is skipped only when **every pixel
it could touch** is later covered **completely, by an opaque marker**, which overwrites
whatever was there. Both halves are taken on the safe side: "could touch" allows for the
outline, for antialiasing and for matplotlib shifting a marker to the pixel grid, and
"completely" asks for the whole pixel to lie inside the marker's fill wherever in its own
pixel the marker is centred. Anything the reasoning does not cover -- a translucent colour, a
clip path, several marker shapes in one collection, a backend that is not Agg -- is drawn as
it always was.

It follows that very small markers (``s`` under about 4 at the export's 120 dpi) gain nothing:
none of them covers a whole pixel, so none can be shown to hide another.
"""

from __future__ import annotations

from typing import Any, List, Optional, Tuple

import numpy as np
from matplotlib import collections as mcollections
from matplotlib.backends.backend_agg import RendererAgg
from matplotlib.path import Path
from matplotlib.transforms import Affine2D
from mpl_toolkits.mplot3d import art3d

#: Below this many markers there is nothing worth saving.
MIN_MARKERS = 20_000

#: How far the painted outline may be from the computed one, in pixels. A straight-sided
#: marker (a square) is snapped to the pixel grid, which moves a corner by up to one pixel; a
#: curved one is not, and only the flattening of its curves and Agg's 1/256 px grid are left.
_SNAPPED, _CURVED = 1.1, 0.1


#: Rough costs, only ever compared with one another: painting one marker, looking one up, and
#: spreading the grids over one pixel per pixel of marker radius.
_SECONDS_PER_MARKER, _SECONDS_PER_LOOKUP, _SECONDS_PER_PIXEL = 4e-6, 0.2e-6, 5e-9


def _reached(at: Tuple[int, int], parts: int, touch: float) -> List[Tuple[int, int, int]]:
    """Pixels a marker may touch, as ``(dy, dx start, dx stop)`` runs around its own pixel.

    Its centre is anywhere in sub-cell ``at`` of a pixel split into ``parts`` by ``parts``.
    """
    d, (near_x, _), (near_y, _) = _distances(at, parts, touch)
    return _runs(d, np.hypot(near_x[None, :], near_y[:, None]) <= touch)


def _painted_over(at: Tuple[int, int], parts: int, fill: float) -> List[Tuple[int, int, int]]:
    """Pixels wholly inside a disc of radius ``fill`` wherever its centre is, as above."""
    d, (_, far_x), (_, far_y) = _distances(at, parts, max(fill, 0.0))
    return _runs(d, np.hypot(far_x[None, :], far_y[:, None]) <= fill)


def _distances(at: Tuple[int, int], parts: int, reach: float) -> tuple:
    """Pixel offsets, and per axis the least and greatest distance from centre to pixel."""
    span = int(np.ceil(reach)) + 1
    d = np.arange(-span, span + 1)
    axes = []
    for k in at:
        low, high = k / parts, (k + 1) / parts
        nearest = np.maximum(np.maximum(d - high, low - (d + 1)), 0.0)
        axes.append((nearest, np.maximum(np.abs(d - high), np.abs(d + 1 - low))))
    return d, axes[0], axes[1]


def _runs(d: np.ndarray, inside: np.ndarray) -> List[Tuple[int, int, int]]:
    rows = []
    for dy, row in zip(d, inside):
        edges = np.flatnonzero(np.diff(np.concatenate([[False], row, [False]]).astype(np.int8)))
        rows += [(int(dy), int(d[0] + p), int(d[0] + q)) for p, q in zip(edges[::2], edges[1::2])]
    return rows


def _spread(grid: np.ndarray, rows: list, pick: Any, empty: int, out: np.ndarray) -> None:
    """``out = pick(out, grid shifted by every offset in rows)``.

    The rows of a disc are nested intervals, so each is the next narrower one plus its ends:
    the work grows with the radius of the disc rather than with its area.
    """
    height, width = grid.shape
    by_width: dict = {}
    for dy, start, stop in rows:
        by_width.setdefault((start, stop), []).append(dy)
    run = np.full_like(grid, empty)
    have = None
    for start, stop in sorted(by_width, key=lambda ends: ends[1] - ends[0]):
        if have is None or start > have[0] or stop < have[1]:
            run.fill(empty)
            have = (start, start)
        for dx in (*range(start, have[0]), *range(have[1], stop)):
            a, b = max(0, -dx), min(width, width - dx)
            pick(run[:, a:b], grid[:, a + dx : b + dx], out=run[:, a:b])  # run[x] <- grid[x+dx]
        have = (start, stop)
        for dy in by_width[(start, stop)]:
            a, b = max(0, -dy), min(height, height - dy)
            pick(out[a:b], run[a + dy : b + dy], out=out[a:b])


def hidden_markers(
    centers: np.ndarray,
    opaque: Any,
    fill_radius: float,
    touch_radius: float,
    size: Tuple[int, int],
    *,
    parts: int = 2,
) -> np.ndarray:
    """Boolean mask of the markers that leave no trace in a ``size = (width, height)`` image.

    ``centers`` are ``(N, 2)`` pixel coordinates in drawing order, ``opaque`` a flag or one
    per marker, ``fill_radius`` the radius of a disc wholly inside every marker's fill and
    ``touch_radius`` that of one no marker reaches out of.
    """
    count = len(centers)
    margin = int(np.ceil(touch_radius)) + 2
    centers = np.asarray(centers, dtype=np.float64)
    with np.errstate(invalid="ignore"):
        near = (
            (centers[:, 0] >= -margin)
            & (centers[:, 1] >= -margin)
            & (centers[:, 0] < size[0] + margin)
            & (centers[:, 1] < size[1] + margin)
        )
    index = np.flatnonzero(near)
    # Beyond the margin a marker cannot reach the image at all. (NaN lands here too, and
    # matplotlib does not draw those.)
    hidden = ~near
    if len(index) == 0:
        return hidden
    # Work on the part of the image the markers are in, with room for them all round.
    centers = centers[index]
    corner = np.floor(centers.min(axis=0)).astype(np.int64) - margin
    shifted = centers - corner
    width, height = (int(v) for v in shifted.max(axis=0).astype(np.int64) + 1 + margin)
    x, y = shifted[:, 0], shifted[:, 1]
    column, row = x.astype(np.int64), y.astype(np.int64)
    cell = row * width + column
    part = (y * parts).astype(np.int64) % parts * parts + (x * parts).astype(np.int64) % parts
    covers = np.broadcast_to(np.asarray(opaque, dtype=bool), (count,))[index]

    # cover[p]: the last marker whose fill takes in the whole of pixel p; -1 for none.
    cover = np.full((height, width), -1, dtype=np.int32)
    for q in range(parts * parts):
        rows = _painted_over((q % parts, q // parts), parts, fill_radius)
        chosen = covers & (part == q)
        if not rows or not chosen.any():
            continue
        last = np.full(height * width, -1, dtype=np.int32)
        # Assigned in order, so where several markers share a cell the last one stays.
        last[cell[chosen]] = index[chosen]
        # A marker in cell c covers c + offset: pixel p is covered from cell p - offset.
        back = [(-dy, 1 - stop, 1 - start) for dy, start, stop in rows]
        _spread(last.reshape(height, width), back, np.maximum, -1, cover)
    if cover.max() < 0:
        return hidden

    # Outside the image nothing shows, so nothing there needs covering.
    never = np.iinfo(np.int32).max
    left, bottom = (max(0, int(-v)) for v in corner)
    right, top = max(0, int(size[0] - corner[0])), max(0, int(size[1] - corner[1]))
    cover[:bottom] = cover[top:] = never
    cover[:, :left] = cover[:, right:] = never
    for q in range(parts * parts):
        chosen = part == q
        if not chosen.any():
            continue
        # The first moment after which every pixel a marker in this cell touches is final.
        settled = np.full((height, width), never, dtype=np.int32)
        rows = _reached((q % parts, q // parts), parts, touch_radius)
        _spread(cover, rows, np.minimum, never, settled)
        hidden[index[chosen]] = settled.ravel()[cell[chosen]] > index[chosen]
    return hidden


def _marker_reach(path: Any, transform: Any) -> Optional[Tuple[float, float]]:
    """``(radius of a disc inside the shape, radius of one around it)``, in pixels."""
    polygons = path.transformed(transform).to_polygons(closed_only=True)
    if len(polygons) != 1 or len(polygons[0]) < 4:
        return None
    corners = np.asarray(polygons[0], dtype=np.float64)
    start, step = corners[:-1], np.diff(corners, axis=0)
    length2 = (step**2).sum(axis=1)
    keep = length2 > 0
    start, step, length2 = start[keep], step[keep], length2[keep]
    # Distance from the marker's centre (the origin) to each side, and whether the shape
    # goes round it exactly once.
    along = np.clip(-(start * step).sum(axis=1) / length2, 0.0, 1.0)
    inner = float(np.hypot(*(start + along[:, None] * step).T).min())
    angles = np.unwrap(np.arctan2(corners[:, 1], corners[:, 0]))
    if inner <= 0 or abs(abs(angles[-1] - angles[0]) - 2 * np.pi) > 1e-6:
        return None
    return inner, float(np.hypot(corners[:, 0], corners[:, 1]).max())


def _worth_it(
    centers: np.ndarray, opaque: np.ndarray, fill: float, touch: float, size: Tuple[int, int]
) -> bool:
    """Whether finding the hidden markers can be expected to cost less than painting them."""
    if fill <= 1.0 or not opaque.any():
        return False
    sample = centers[:: max(1, len(centers) // 10_000)]
    sample = sample[np.isfinite(sample).all(axis=1)]
    if len(sample) == 0:
        return False
    # The area most of them are in: the outlying tenth says nothing about how they pile up.
    low, high = np.percentile(sample, [5, 95], axis=0)
    crowd = np.prod(np.minimum(high, size) - np.maximum(low, 0.0) + 2.0 * touch)
    if len(centers) * float(opaque.mean()) * np.pi * fill**2 < 2.0 * crowd:
        return False  # not even two deep
    low, high = sample.min(axis=0), sample.max(axis=0)
    area = np.prod(np.clip(np.minimum(high, size) - np.maximum(low, 0.0), 0.0, None) + 4.0 * touch)
    seconds = area * (fill + touch) * _SECONDS_PER_PIXEL + len(centers) * _SECONDS_PER_LOOKUP
    return seconds < 0.5 * len(centers) * _SECONDS_PER_MARKER


def _filter_call(renderer: Any, draw: Any) -> Any:
    """``renderer.draw_path_collection`` that leaves out the hidden markers of a big call."""

    def draw_path_collection(*args: Any, **kwargs: Any) -> Any:
        try:
            slim = _without_hidden(renderer, args)
        except Exception:  # an argument shape this matplotlib version does differently
            slim = None
        return draw(*(args if slim is None else slim), **kwargs)

    return draw_path_collection


def _without_hidden(renderer: Any, args: tuple) -> Optional[tuple]:
    """The arguments of ``draw_path_collection`` minus the hidden markers, or None for as is."""
    gc, master, paths, transforms, offsets, offset_trans, faces, edges, widths = args[:9]
    count = len(offsets)
    if count < MIN_MARKERS or len(paths) != 1 or len(transforms) > 1 or len(widths) != 1:
        return None
    faces, edges = np.asarray(faces), np.asarray(edges)
    if faces.ndim != 2 or len(faces) not in (1, count) or len(edges) not in (0, 1, count):
        return None
    if gc.get_alpha() not in (None, 1, 1.0) or gc.get_hatch() is not None:
        return None
    if gc.get_clip_path()[0] is not None or gc.get_sketch_params() is not None:
        return None
    if not np.all(np.asarray(args[10])):  # antialiaseds
        return None
    shape = Affine2D(np.asarray(transforms[0])) if len(transforms) else Affine2D()
    reach = _marker_reach(paths[0], shape + master)
    if reach is None:
        return None
    codes = paths[0].codes
    curved = codes is not None and np.isin(codes, (Path.CURVE3, Path.CURVE4)).any()
    slack = _CURVED if curved and gc.get_snap() is None else _SNAPPED
    stroke = float(np.max(widths)) * renderer.dpi / 72.0 if len(edges) else 0.0
    centers = np.asarray(offset_trans.transform(np.ma.filled(offsets, np.nan)), dtype=np.float64)
    opaque = faces[:, 3] >= 1.0
    size = (int(renderer.width), int(renderer.height))
    fill_radius = reach[0] - slack
    # A mitred corner reaches further out than half the stroke; twice it is ample for the
    # angles markers have.
    touch_radius = reach[1] + 2.0 * stroke + slack
    if not _worth_it(centers, opaque, fill_radius, touch_radius, size):
        return None
    hidden = hidden_markers(centers, opaque, fill_radius, touch_radius, size)
    shown = ~hidden
    if not hidden.any():
        return None
    if not shown.any():
        shown[-1] = True
    faces = faces[shown] if len(faces) == count else faces
    edges = edges[shown] if len(edges) == count else edges
    return args[:4] + (offsets[shown], offset_trans, faces, edges) + args[8:]


def _draw_without_hidden(renderer: Any, plain_draw: Any) -> Any:
    """Run ``plain_draw(renderer)`` with the renderer's path-collection call filtered.

    At the last step, that is, where matplotlib hands over the finished positions and colours:
    2D and 3D scatters are the same case there, depth sorting having already happened.
    """
    if not isinstance(renderer, RendererAgg):
        return plain_draw(renderer)
    own = "draw_path_collection" in vars(renderer)
    original = renderer.draw_path_collection
    renderer.draw_path_collection = _filter_call(renderer, original)
    try:
        return plain_draw(renderer)
    finally:
        if own:
            renderer.draw_path_collection = original
        else:
            del renderer.draw_path_collection


# Named like the classes they stand in for because matplotlib writes the class name into SVG
# files, as the id of the group.


class PathCollection(mcollections.PathCollection):
    def draw(self, renderer: Any) -> Any:
        return _draw_without_hidden(renderer, super().draw)


class Path3DCollection(art3d.Path3DCollection):
    def draw(self, renderer: Any) -> Any:
        return _draw_without_hidden(renderer, super().draw)


def skip_hidden_markers(collection: Any) -> Any:
    """Make ``collection``, fresh from ``Axes.scatter``, leave out its hidden markers."""
    for ours in (PathCollection, Path3DCollection):
        if type(collection) is ours.__mro__[1]:
            collection.__class__ = ours
    return collection
