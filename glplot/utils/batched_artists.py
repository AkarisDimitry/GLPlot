"""matplotlib artists that stand for many small ones, for the headless export.

An error bar, a stem or a bar chart is one GLPlot layer per element. Rebuilt as one
matplotlib artist per element, a 20,000-bar figure spent five of its six seconds creating,
transforming and configuring artists, and one drawing. The artists here hold a run of
consecutive elements and hand them to the renderer together: the same shapes, in the same
order, with the same strokes -- so the same pixels, which ``tests/test_other_plots.py`` checks.
"""

from __future__ import annotations

import functools
from typing import Any, Callable, Iterable, Iterator, List, Optional, Sequence, Tuple

import numpy as np

#: Fewer consecutive elements than this are drawn as the separate artists they always were.
MIN_BATCH = 8

#: matplotlib simplifies an open path from 128 points up, but only when it is drawn on its own.
MAX_LINE_POINTS = 100


@functools.lru_cache(maxsize=1)
def line_runs_class() -> type:
    """``Line2D`` for many separate lines, each with its own colour and width.

    A ``Line2D`` because that is what each line was: it sits at the same place in the drawing
    order, and the axes measure and style it as a line.
    """
    from matplotlib.lines import Line2D
    from matplotlib.path import Path
    from matplotlib.transforms import IdentityTransform

    class LineRuns(Line2D):
        def __init__(
            self, runs: Sequence[np.ndarray], colors: Sequence[Any], widths: Sequence[float]
        ) -> None:
            lengths = np.fromiter((len(run) for run in runs), dtype=np.int64, count=len(runs))
            points = np.concatenate(runs).astype(float)
            super().__init__(points[:, 0], points[:, 1], linewidth=float(max(widths)))
            self._ends = np.cumsum(lengths)
            self._points = points
            self._run_colors = np.asarray(colors, dtype=float)
            self._run_widths = [float(width) for width in widths]

        def _on_page(self) -> Tuple[np.ndarray, Any]:
            """The points before the affine part of the data transform, and that part."""
            points = self._points
            if points.shape[1] == 3:
                from mpl_toolkits.mplot3d import proj3d

                xs, ys, _ = proj3d.proj_transform(*points.T, self.axes.M)
                points = np.column_stack([xs, ys])
            transform = self.get_transform()
            return transform.transform_non_affine(points), transform.get_affine().frozen()

        def draw(self, renderer: Any) -> None:
            if not self.get_visible():
                return
            points, affine = self._on_page()
            template = Path(points[:1])
            build = getattr(Path, "_fast_from_codes_and_verts", None)
            make: Callable = (lambda p: build(p, None, template)) if build else Path
            starts = np.concatenate(([0], self._ends[:-1]))
            paths = [make(points[a:b]) for a, b in zip(starts, self._ends)]

            renderer.open_group("line2d", self.get_gid())
            gc = renderer.new_gc()
            self._set_gc_clip(gc)
            gc.set_antialiased(self._antialiased)
            gc.set_joinstyle(self._solidjoinstyle)
            gc.set_capstyle(self._solidcapstyle)
            gc.set_snap(self.get_snap())
            sketch = self.get_sketch_params()
            many = len(paths) > 1
            if sketch is None and many:
                one_color = (self._run_colors == self._run_colors[0]).all()
                one_width = len(set(self._run_widths)) == 1
                renderer.draw_path_collection(
                    gc,
                    affine,
                    paths,
                    np.zeros((0, 3, 3)),
                    np.zeros((1, 2)),
                    IdentityTransform(),
                    np.zeros((0, 4)),
                    self._run_colors[:1] if one_color else self._run_colors,
                    self._run_widths[:1] if one_width else self._run_widths,
                    [(0, None)],
                    [self._antialiased],
                    [None],
                    "screen",
                )
            else:  # a hand-drawn stroke starts its wobble afresh on every path
                if sketch is not None:
                    gc.set_sketch_params(*sketch)
                for path, color, width in zip(paths, self._run_colors, self._run_widths):
                    gc.set_foreground(tuple(color), isRGBA=True)
                    gc.set_linewidth(width)
                    renderer.draw_path(gc, path, affine)
            gc.restore()
            renderer.close_group("line2d")
            self.stale = False

    return LineRuns


@functools.lru_cache(maxsize=1)
def polygon_runs_class() -> type:
    """``PolyCollection`` that draws its polygons exactly as separate ``Polygon`` patches."""
    from matplotlib.collections import PolyCollection

    class PolygonRuns(PolyCollection):
        def draw(self, renderer: Any) -> None:
            sketch = self.get_sketch_params()
            if sketch is None or not self.get_visible():
                super().draw(renderer)
                return
            transform, _, _, paths = self._prepare_points()
            affine = transform.frozen()
            gc = renderer.new_gc()
            self._set_gc_clip(gc)
            gc.set_snap(self.get_snap())
            gc.set_joinstyle(self.get_joinstyle())
            gc.set_capstyle(self.get_capstyle())
            gc.set_sketch_params(*sketch)
            faces, edges, widths = self.get_facecolor(), self.get_edgecolor(), self.get_linewidth()
            for i, path in enumerate(paths):
                gc.set_foreground(tuple(edges[i % len(edges)]), isRGBA=True)
                gc.set_linewidth(widths[i % len(widths)])
                renderer.draw_path(gc, path, affine, tuple(faces[i % len(faces)]))
            gc.restore()
            self.stale = False

    return PolygonRuns


def grouped(
    layers: Iterable[Any], kind_of: Callable[[Any], Optional[str]]
) -> Iterator[Tuple[Optional[str], List[Any]]]:
    """Split ``layers`` into runs of consecutive ones of the same kind.

    Yields ``(kind, [layers])`` for a run worth drawing as one, and ``(None, [layer])`` for
    everything else, in order. Invisible layers draw nothing and are left out.
    """
    pending: List[Any] = []
    pending_kind: Optional[str] = None

    def flush() -> Iterator[Tuple[Optional[str], List[Any]]]:
        if pending_kind is not None and len(pending) >= MIN_BATCH:
            yield pending_kind, list(pending)
        else:
            for layer in pending:
                yield None, [layer]

    for layer in layers:
        if not layer.style.visible:
            continue
        kind = kind_of(layer)
        if kind != pending_kind:
            yield from flush()
            pending, pending_kind = [], kind
        pending.append(layer)
    yield from flush()


def cell_grid(layer: Any) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """The mesh behind a ``pcolormesh`` layer: ``(corners (ny+1, nx+1, 2), colours (ny*nx, 4))``.

    The layer holds four vertices per cell, which is what the GPU wants; put back on the grid
    they came from, matplotlib can draw the cells as the one mesh they are. None when the
    layer's vertices are no longer such a grid. Cells without a value come out transparent.
    """
    shape = layer.metadata.get("grid")
    values = layer.metadata.get("cvalues")
    vertices, colors = layer.vertices, layer.colors
    if shape is None or values is None or vertices is None or colors is None:
        return None
    ny, nx = shape
    values = np.asarray(values, dtype=float).ravel()
    if values.size != ny * nx:
        return None
    rows, columns = np.divmod(np.flatnonzero(np.isfinite(values)), nx)
    count = len(rows)
    if count == 0 or len(vertices) != 4 * count or len(colors) != 4 * count:
        return None
    quads = np.asarray(vertices).reshape(count, 4, 2)
    if not np.isfinite(quads).all():
        return None
    # Around the cell from its first corner, as ``_pcolor_impl`` lays the four vertices out.
    around = ((0, 0), (0, 1), (1, 1), (1, 0))
    corners = np.zeros((ny + 1, nx + 1, 2))
    corners[...] = quads[0, 0]  # a corner no drawn cell touches still needs a place
    for k, (down, right) in enumerate(around):
        corners[rows + down, columns + right] = quads[:, k]
    for k, (down, right) in enumerate(around):
        if not np.array_equal(corners[rows + down, columns + right], quads[:, k]):
            return None  # neighbours no longer share their corners: not a grid any more
    faces = np.zeros((ny * nx, 4))
    faces[rows * nx + columns] = np.asarray(colors)[::4]
    return corners, faces


def band_pieces(
    vertices: np.ndarray, indices: np.ndarray
) -> Optional[List[Tuple[np.ndarray, np.ndarray]]]:
    """``[(top, bottom), ...]`` of each separate piece of a ``fill_between`` band, else None.

    A band is stored as two triangles per segment over interleaved top and bottom points, so
    its outline is known without searching for it. None for any other set of triangles.
    """
    index = np.asarray(indices)
    if index.size == 0 or index.size % 6:
        return None
    segments = index.reshape(-1, 6).astype(np.int64)
    first = segments[:, 0]
    if not np.array_equal(segments, first[:, None] + np.array([0, 1, 3, 0, 3, 2])):
        return None
    step = np.diff(first)
    if (step <= 0).any():
        return None
    points = np.asarray(vertices, dtype=float)
    if not np.isfinite(points).all():
        return None
    breaks = np.flatnonzero(step != 2) + 1
    pieces = []
    for start, stop in zip(np.r_[0, breaks], np.r_[breaks, len(first)]):
        a, b = int(first[start]), int(first[stop - 1]) + 4
        pieces.append((points[a:b:2], points[a + 1 : b : 2]))
    return pieces


def _around(top: np.ndarray, bottom: np.ndarray) -> np.ndarray:
    return np.concatenate([top, bottom[::-1]])


def band_edges(pieces: Sequence[Tuple[np.ndarray, np.ndarray]]) -> np.ndarray:
    """The outline of a band as ``(M, 2, 2)`` segments."""
    rings = [_around(top, bottom) for top, bottom in pieces]
    return np.concatenate([np.stack([r, np.roll(r, -1, axis=0)], axis=1) for r in rings])


#: Agg keeps every pixel cell an outline goes through until it fills it, and refuses beyond a
#: limit. A band crossing more than this many is filled in vertical slices.
MAX_BAND_CELLS = 4_000_000


@functools.lru_cache(maxsize=1)
def band_class() -> type:
    """A ``fill_between`` band as the one shape it is, however many points it has."""
    from matplotlib.patches import PathPatch
    from matplotlib.path import Path
    from matplotlib.transforms import IdentityTransform

    def closed(outlines: Sequence[np.ndarray]) -> Path:
        points, codes = [], []
        for outline in outlines:
            points += [outline, outline[:1]]
            code = np.full(len(outline) + 1, Path.LINETO, dtype=Path.code_type)
            code[0], code[-1] = Path.MOVETO, Path.CLOSEPOLY
            codes.append(code)
        return Path(np.concatenate(points), np.concatenate(codes))

    class Band(PathPatch):
        def __init__(self, pieces: Sequence[Tuple[np.ndarray, np.ndarray]], **style: Any) -> None:
            super().__init__(closed([_around(*piece) for piece in pieces]), **style)
            self._pieces = pieces
            self.vertex_count = sum(len(top) + len(bottom) for top, bottom in pieces)

        def _slices(self) -> Optional[List[np.ndarray]]:
            """The band in device pixels, cut along pixel columns; None to draw it whole.

            A cut between two columns shares no pixel with the one next to it, so the slices
            join without a seam.
            """
            transform = self.get_transform()
            slices: List[np.ndarray] = []
            cells = 0.0
            for piece in self._pieces:
                top, bottom = (transform.transform(side) for side in piece)
                if top[0, 0] > top[-1, 0]:
                    top, bottom = top[::-1], bottom[::-1]
                x = top[:, 0]
                if not (np.isfinite(top).all() and np.isfinite(bottom).all()):
                    return None
                if (np.diff(x) < 0).any() or not np.allclose(x, bottom[:, 0], rtol=0, atol=1e-6):
                    return None
                crossed = 2.0 * np.diff(x)
                crossed += np.abs(np.diff(top[:, 1])) + np.abs(np.diff(bottom[:, 1]))
                so_far = np.concatenate(([0.0], np.cumsum(crossed)))
                cells += so_far[-1]
                wanted = np.arange(1, int(so_far[-1] // MAX_BAND_CELLS) + 1) * MAX_BAND_CELLS
                at = np.floor(x[np.searchsorted(so_far, wanted).clip(max=len(x) - 1)])
                cuts = np.unique(at[(at > x[0]) & (at < x[-1])])
                bounds = np.concatenate((x[:1], cuts, x[-1:]))
                for left, right in zip(bounds[:-1], bounds[1:]):
                    a, b = np.searchsorted(x, left, "left"), np.searchsorted(x, right, "right")
                    sides = []
                    for side in (top, bottom):
                        part = [side[a:b]]
                        for edge, where in ((left, 0), (right, 1)):
                            if a == b or x[(a, b - 1)[where]] != edge:
                                y = np.interp(edge, x, side[:, 1])
                                part.insert(len(part) * where, np.array([[edge, y]]))
                        sides.append(np.concatenate(part))
                    slices.append(_around(*sides))
            return slices if cells > MAX_BAND_CELLS else None

        def draw(self, renderer: Any) -> None:
            fill = getattr(self, "_draw_paths_with_artist_properties", None)
            plain = self.get_sketch_params() is None and not self.get_path_effects()
            slices = self._slices() if plain and fill and self.get_visible() else None
            if slices is None:
                super().draw(renderer)
                return
            face = self.get_facecolor()
            snap = self.get_snap()
            self.set_snap(False)  # a slice of a flat band is not to be nudged onto the grid
            try:
                fill(renderer, [(closed([s]), IdentityTransform(), face) for s in slices])
            finally:
                self.set_snap(snap)
                self.stale = False

    return Band
