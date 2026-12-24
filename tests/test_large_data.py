"""Layers of millions of points: what is left out of a frame or an export, and why it is safe.

Every shortcut here skips work that cannot show, so each test compares it with the answer
worked out the long way. No clocks and no GL context.
"""

import pickle
import tracemalloc
from types import SimpleNamespace

import numpy as np
import pytest

import glplot.renderers.polyline as polyline_mod
import glplot.renderers.scatter as scatter_mod
from glplot.core.context import RenderContext
from glplot.core.layers import PolylineLayer, ScatterLayer
from glplot.options import BlendMode, EngineOptions, RenderMode
from glplot.renderers.base import GLScatterBuffers
from glplot.renderers.polyline import GLWideSegmentBuffers, PolylineRenderer
from glplot.renderers.scatter import ScatterRenderer, _shared_row
from glplot.renderers.visible import MAX_RUNS, LineEnvelope, chunk_bounds, visible_runs
from glplot.utils import hidden_markers


def rng(seed=0):
    return np.random.default_rng(seed)


def series(n, seed=0):
    t = np.linspace(0.0, 100.0, n)
    return np.column_stack([t, np.sin(t) + rng(seed).normal(0, 0.1, n)]).astype(np.float32)


def context(window=(0.0, 100.0, -2.0, 2.0), **kwargs):
    params = dict(
        mvp=np.eye(4, dtype=np.float32),
        window_world=window,
        width_px=600,
        height_px=400,
        fb_width=1200,
        fb_height=800,
        mode=RenderMode.EXACT,
    )
    params.update(kwargs)
    return RenderContext(**params)


class TestVisibleRuns:
    def drawn(self, runs, count):
        mask = np.zeros(count, dtype=bool)
        if runs is None:
            mask[:] = True
            return mask
        for first, size in runs:
            assert size > 0 and not mask[first : first + size].any()
            mask[first : first + size] = True
        return mask

    @pytest.mark.parametrize("seed", range(6))
    def test_every_point_in_the_window_is_drawn(self, seed):
        r = rng(seed)
        pts = np.cumsum(r.normal(size=(5000, 2)), axis=0).astype(np.float32)
        pts[r.integers(0, 5000, 20)] = np.nan
        offset = tuple(r.normal(size=2))
        bounds = chunk_bounds(pts, size=64)
        for _ in range(20):
            cx, cy = pts[r.integers(0, 5000)]
            w = float(np.exp(r.uniform(-2, 4)))
            if not np.isfinite(cx):
                continue
            window = (cx - w, cx + w, cy - w, cy + w)
            drawn = self.drawn(visible_runs(bounds, 5000, window, offset, size=64), 5000)
            x, y = (pts + np.asarray(offset, dtype=np.float32)).T
            inside = (x >= window[0]) & (x <= window[1]) & (y >= window[2]) & (y <= window[3])
            assert drawn[inside].all()

    def test_a_series_is_cut_down_to_what_is_in_view(self):
        pts = series(100_000)
        runs = visible_runs(chunk_bounds(pts, size=1000), 100_000, (50.0, 51.0, -9, 9), size=1000)
        assert len(runs) == 1 and runs[0][1] <= 3000

    def test_the_segment_between_two_stretches_belongs_to_the_first(self):
        # Points 0-3 lie left of the window and 4-7 right of it: only the segment 3 -> 4 is seen.
        pts = np.array([[0, 0]] * 4 + [[10, 0]] * 4, dtype=np.float32)
        window = (4.0, 6.0, -1.0, 1.0)
        assert visible_runs(chunk_bounds(pts, size=4), 7, window, size=4) == []
        joined = chunk_bounds(pts, joined=True, size=4)
        assert visible_runs(joined, 7, window, size=4) == [(0, 4)]

    def test_all_and_nothing(self):
        bounds = chunk_bounds(series(1000), size=100)
        assert visible_runs(bounds, 1000, (-1, 101, -9, 9), size=100) is None
        assert visible_runs(bounds, 1000, (200, 201, -9, 9), size=100) == []

    def test_many_pieces_become_one(self):
        x = np.tile([0.0, 0.0, 10.0, 10.0], 4 * MAX_RUNS).astype(np.float32)
        bounds = chunk_bounds(np.column_stack([x, x]), size=2)
        runs = visible_runs(bounds, len(x), (-1, 1, -1, 1), size=2)
        assert runs == [(0, len(x) - 2)]


class TestLineEnvelope:
    def test_keeps_the_extremes_that_every_kth_point_loses(self):
        pts = series(200_000)
        spikes = rng(3).integers(0, len(pts), 25)
        pts[spikes, 1] += 5.0
        keep = LineEnvelope(pts).indices(1.0, 200.0, 0.125)
        assert len(keep) < len(pts) / 2
        assert np.all(np.diff(keep) > 0) and keep[0] == 0 and keep[-1] == len(pts) - 1
        assert np.isin(spikes, keep).all()
        step = len(pts) // len(keep)
        assert not np.isin(spikes, np.arange(0, len(pts), step)).all()

    @pytest.mark.parametrize("seed", range(4))
    def test_what_is_left_out_lies_under_a_stroke_that_stays(self, seed):
        pts = series(60_000, seed)
        scale, strip = 1.0, 0.25
        keep = LineEnvelope(pts).indices(scale, 100.0, strip)
        starts = np.searchsorted(keep, np.arange(len(pts)), side="right") - 1
        # Between two kept points the path never leaves their neighbourhood in x...
        a, b = keep[starts], keep[np.minimum(starts + 1, len(keep) - 1)]
        assert np.all((pts[b, 0] - pts[a, 0]) * scale <= strip + 1e-4)
        # ...and nothing dropped is higher or lower than what is kept within one strip of it.
        for i in rng(seed).integers(0, len(pts), 200):
            near = np.abs(pts[keep, 0] - pts[i, 0]) * scale <= strip
            assert pts[keep, 1][near].min() <= pts[i, 1] <= pts[keep, 1][near].max()

    def test_a_gap_keeps_its_neighbours(self):
        pts = series(100_000)
        pts[40_000:41_000, 1] = np.nan
        pts[70_001] = np.nan
        keep = LineEnvelope(pts).indices(1.0, 100.0, 0.25)
        assert {39_999, 40_000, 40_999, 41_000, 70_000, 70_001, 70_002} <= set(keep.tolist())
        assert len(keep) < 5_000

    def test_a_steep_line_is_reduced_along_y(self):
        pts = series(100_000)[:, ::-1].copy()
        keep = LineEnvelope(pts).indices(200.0, 1.0, 0.25)
        assert len(keep) < 20_000

    def test_says_so_when_there_is_little_to_leave_out(self):
        pts = np.cumsum(rng().normal(size=(10_000, 2)), axis=0).astype(np.float32)
        assert LineEnvelope(pts).indices(100.0, 100.0, 0.125) is None
        assert not LineEnvelope.can_help(pts, 100.0, 100.0, 0.125)
        assert LineEnvelope.can_help(pts, 1e-4, 1e-4, 0.125)
        assert LineEnvelope(series(10)).indices(0.001, 0.001, 0.125) is None


class FakeGL:
    """Stands in for the GL calls of a renderer module and notes uploads and draws."""

    def __init__(self, monkeypatch, module, clipping=True):
        self.uploads, self.draws, self.constants, self._buffer, self._next = [], [], {}, 0, 100
        noop = lambda *a, **k: None  # noqa: E731
        for name in dir(module):
            if name.startswith("gl") and callable(getattr(module, name)):
                monkeypatch.setattr(module, name, noop)
        put = lambda name, fn: monkeypatch.setattr(module, name, fn, raising=False)  # noqa: E731
        put("glBindBuffer", lambda target, buffer: setattr(self, "_buffer", buffer))
        put("glBufferData", self._data)
        put("glBufferSubData", lambda target, at, size, data: self._data(target, size, data, 0))
        put("glGenBuffers", self._gen)
        put("glIsEnabled", lambda cap: clipping)
        put("glDrawArrays", lambda mode, first, count: self.draws.append((first, count)))
        put("glDrawElementsInstanced", lambda m, c, t, i, count: self.draws.append(count))
        put("glVertexAttrib4f", lambda at, *v: self.constants.__setitem__(at, v))
        put("glVertexAttrib1f", lambda at, *v: self.constants.__setitem__(at, v))

    def _gen(self, n):
        self._next += 1
        return self._next

    def _data(self, target, size, data, usage):
        if data is not None:
            self.uploads.append((self._buffer, np.array(data)))


def line(n=600_000, **kwargs):
    layer = PolylineLayer(pts=series(n), color=(0.1, 0.2, 0.8, 1.0), **kwargs)
    layer._gl = GLWideSegmentBuffers(vao=1, vbo_quad=2, vbo_inst=3, ebo=4)
    layer.dirty.gpu_dirty = True
    return layer


class TestLinePlan:
    @pytest.fixture
    def gl(self, monkeypatch):
        return FakeGL(monkeypatch, polyline_mod)

    def plan(self, layer, renderer=None, **kwargs):
        renderer = renderer or PolylineRenderer(EngineOptions())
        ctx = context(**kwargs)
        return renderer._plan(layer, ctx, solid=renderer._is_solid(layer, ctx))

    def test_each_point_is_uploaded_once(self, gl):
        layer = line(1000)
        self.plan(layer)
        assert [u[1].shape for u in gl.uploads] == [(1000, 2)]
        assert layer._gl.instance_count == 999

    def test_reduced_only_while_moving(self, gl):
        layer, renderer = line(), PolylineRenderer(EngineOptions())
        whole = (False, [(0, 599_999)])
        assert self.plan(layer, renderer, moving=True) == whole  # first draw of the data
        reduced, runs = self.plan(layer, renderer, moving=True)
        assert reduced and runs[0][1] < 300_000 and renderer.drew_reduced
        assert self.plan(layer, renderer) == whole  # at rest, and in any export
        assert RenderContext.__dataclass_fields__["moving"].default is False

    def test_panning_uploads_nothing(self, gl):
        layer, renderer = line(), PolylineRenderer(EngineOptions())
        for _ in range(2):
            self.plan(layer, renderer, moving=True)
        gl.uploads.clear()
        for dx in np.linspace(0, 5, 7):
            assert self.plan(layer, renderer, moving=True, window=(dx, 100 + dx, -2, 2))[0]
        assert self.plan(layer, renderer) == (False, [(0, 599_999)])  # nor does coming to rest
        assert gl.uploads == []

    def test_new_data_is_followed(self, gl):
        layer, renderer = line(), PolylineRenderer(EngineOptions())
        for _ in range(2):
            self.plan(layer, renderer, moving=True)
        layer.pts = series(600_000, seed=9) + 1.0
        layer.dirty.gpu_dirty = True
        gl.uploads.clear()
        for _ in range(2):
            self.plan(layer, renderer, moving=True)
        assert np.array_equal(gl.uploads[0][1], layer.pts)
        assert np.isin(gl.uploads[1][1][:, 1], layer.pts[:, 1]).all()

    @pytest.mark.parametrize("why", ["translucent", "coloured", "additive", "lod off"])
    def test_a_line_whose_overlaps_show_is_never_reduced_to_its_outline(self, gl, why):
        layer, renderer = line(), PolylineRenderer(EngineOptions())
        if why == "translucent":
            layer.style.alpha = 0.5
        elif why == "coloured":
            layer.colors = np.ones((600_000, 4), dtype=np.float32)
        elif why == "additive":
            renderer.options.blend_mode = BlendMode.ADDITIVE
        else:
            renderer.options.lod_enabled = False
        for _ in range(3):
            assert self.plan(layer, renderer, moving=True) == (False, [(0, 599_999)])

    def test_only_the_stretch_in_view_is_drawn(self, gl):
        layer, renderer = line(), PolylineRenderer(EngineOptions())
        window = (50.0, 50.1, -2.0, 2.0)
        self.plan(layer, renderer, window=window)
        _, runs = self.plan(layer, renderer, window=window)
        assert len(runs) == 1 and runs[0][1] < 20_000
        first, count = runs[0]
        assert layer.pts[first, 0] <= 50.0 and layer.pts[first + count, 0] >= 50.1

    def test_nothing_is_skipped_without_the_clip_planes(self, monkeypatch):
        FakeGL(monkeypatch, polyline_mod, clipping=False)
        layer, renderer = line(), PolylineRenderer(EngineOptions())
        for _ in range(3):
            assert self.plan(layer, renderer, window=(50.0, 50.1, -2.0, 2.0))[1] == [(0, 599_999)]


class TestScatterUpload:
    @pytest.fixture
    def gl(self, monkeypatch):
        return FakeGL(monkeypatch, scatter_mod)

    def layer(self, colors, n=100_000, **kwargs):
        layer = ScatterLayer(pts=series(n), colors=colors, size=4.0, **kwargs)
        layer._gl = GLScatterBuffers(vao=1, vbo_pts=2, vbo_col=3, vbo_size=4)
        layer.dirty.gpu_dirty = True
        return layer

    def test_one_colour_is_sent_once(self, gl):
        row = np.array([0.1, 0.2, 0.3, 0.4], dtype=np.float32)
        layer, renderer = self.layer(np.tile(row, (100_000, 1))), ScatterRenderer(EngineOptions())
        renderer.update_gpu_data(layer, layer._gl)
        assert [buffer for buffer, _ in gl.uploads] == [2]  # the points and nothing else
        renderer._draw_points(layer, layer._gl, context())
        assert gl.constants == {1: tuple(float(v) for v in row), 2: (1.0,)}

    def test_colours_and_sizes_of_their_own_are_still_uploaded(self, gl):
        colors = rng().random((100_000, 4)).astype(np.float32)
        layer = self.layer(colors, sizes=np.linspace(1, 9, 100_000))
        renderer = ScatterRenderer(EngineOptions())
        renderer.update_gpu_data(layer, layer._gl)
        assert [buffer for buffer, _ in gl.uploads] == [2, 3, 4]
        assert np.array_equal(gl.uploads[1][1], colors)
        renderer._draw_points(layer, layer._gl, context())
        assert gl.constants == {}

    def test_shared_row(self):
        rows = np.tile(np.float32([0.5, 0.25, 0, 1]), (100, 1))
        assert _shared_row(rows) == (0.5, 0.25, 0.0, 1.0)
        assert _shared_row(rows[0]) == (0.5, 0.25, 0.0, 1.0)
        for at in (0, 50, 99):
            other = rows.copy()
            other[at, 2] = 1e-6
            assert _shared_row(other) is None
        long = np.tile(rows[0], (200_000, 1))
        assert _shared_row(long) == (0.5, 0.25, 0.0, 1.0)
        long[131_072, 3] = 0.5  # the first row of the third stretch
        assert _shared_row(long) is None
        assert _shared_row(rows[:0]) is None

    def test_only_the_stretch_in_view_is_drawn(self, gl):
        layer = self.layer(np.ones((400_000, 4), dtype=np.float32), n=400_000)
        renderer = ScatterRenderer(EngineOptions())
        renderer.update_gpu_data(layer, layer._gl)
        ctx = context((50.0, 51.0, -2.0, 2.0))
        renderer._draw_points(layer, layer._gl, ctx)
        renderer._draw_points(layer, layer._gl, ctx)
        assert gl.draws[0] == (0, 400_000)
        first, count = gl.draws[1]
        assert count < 30_000
        inside = np.flatnonzero((layer.pts[:, 0] >= 50.0) & (layer.pts[:, 0] <= 51.0))
        assert first <= inside[0] and inside[-1] < first + count

    def test_extent_follows_the_data(self):
        layer = self.layer(None)
        layer.dirty.gpu_dirty = False
        x, y = layer.pts.T
        assert ScatterRenderer._extent(layer) == (x.min(), x.max(), y.min(), y.max())
        layer.pts[0] = (-500, -500)  # an in-place edit is announced by the flag
        layer.dirty.gpu_dirty = True
        assert ScatterRenderer._extent(layer)[0] == -500
        layer.dirty.gpu_dirty = False
        layer.pts = layer.pts + 1
        assert ScatterRenderer._extent(layer)[0] == -499


class TestTrackMotion:
    def engine(self, **renderer):
        from glplot.engine import GPULinePlot

        plot = SimpleNamespace(
            frame=SimpleNamespace(dirty_scene=False),
            interaction=SimpleNamespace(drag_active=False, right_drag_active=False),
            cache=SimpleNamespace(active=False),
            renderer_manager=SimpleNamespace(renderers={"polyline": SimpleNamespace(**renderer)}),
            _scene_moving=False,
            _settle_at=0.0,
            _SETTLE_DELAY=GPULinePlot._SETTLE_DELAY,
        )

        def step(now, dirty=False):
            plot.frame.dirty_scene = dirty
            GPULinePlot._track_motion(plot, now)
            return plot._scene_moving, plot.frame.dirty_scene

        return plot, step

    def test_one_whole_frame_once_things_are_still(self):
        _, step = self.engine(drew_reduced=True)
        assert step(0.0, dirty=True) == (True, True)
        assert step(0.1) == (True, False)
        assert step(0.2, dirty=True) == (True, True)  # still moving: the wait starts over
        assert step(0.4) == (True, False)
        assert step(0.5) == (False, True)
        assert step(0.6, dirty=False) == (False, False)

    def test_no_extra_frame_when_nothing_was_reduced(self):
        _, step = self.engine(drew_reduced=False)
        step(0.0, dirty=True)
        assert step(1.0) == (False, False)

    def test_a_held_drag_is_movement(self):
        plot, step = self.engine(drew_reduced=True)
        plot.interaction.drag_active = True
        assert step(0.0) == (True, False)
        assert step(9.0) == (True, False)


def test_the_colour_chip_does_not_convert_the_whole_layer():
    from glplot.gui.panels.scene import _effective_color

    colors = np.tile(np.float32([0.25, 0.5, 0.75, 1.0]), (200_000, 1))
    layer = SimpleNamespace(layer_type="scatter", style=SimpleNamespace(color=None), colors=colors)
    tracemalloc.start()
    try:
        assert _effective_color(layer) == (0.25, 0.5, 0.75, 1.0)
        assert tracemalloc.get_traced_memory()[1] < colors.nbytes / 100
    finally:
        tracemalloc.stop()


class TestHiddenMarkers:
    def by_hand(self, centers, opaque, fill, touch, size):
        """Paint discs on a pixel grid one by one, noting which marker last touched each pixel."""
        gx, gy = np.meshgrid(np.arange(size[0]), np.arange(size[1]))
        trace = [np.zeros(0, dtype=int)] * len(centers)
        for i, (cx, cy) in enumerate(centers):
            fx = np.maximum(np.maximum(gx - cx, cx - (gx + 1)), 0)
            fy = np.maximum(np.maximum(gy - cy, cy - (gy + 1)), 0)
            trace[i] = np.flatnonzero(np.hypot(fx, fy) <= touch)
            whole = np.hypot(np.maximum(abs(gx - cx), abs(gx + 1 - cx)), 0)
            whole = np.hypot(whole, np.maximum(abs(gy - cy), abs(gy + 1 - cy))) <= fill
            if opaque[i]:
                over = np.flatnonzero(whole)
                for j in range(i):
                    trace[j] = np.setdiff1d(trace[j], over, assume_unique=True)
        return np.array([len(t) == 0 for t in trace])

    @pytest.mark.parametrize("seed", range(4))
    def test_never_hides_a_marker_that_leaves_a_trace(self, seed):
        r = rng(seed)
        centers = r.uniform(-6, 46, (260, 2))
        opaque = r.random(260) < 0.9
        fill, touch = r.uniform(3.0, 5.0), 6.0
        truth = self.by_hand(centers, opaque, fill, touch, (40, 40))
        found = [
            hidden_markers.hidden_markers(centers, opaque, fill, touch, (40, 40), parts=p)
            for p in (1, 2, 4)
        ]
        for mask in found:
            assert not np.any(mask & ~truth)
        assert found[2].sum() >= found[0].sum()
        assert found[2].sum() > 0.4 * truth.sum() > 0

    def test_nan_and_far_away_markers(self):
        centers = np.array([[np.nan, 5.0], [500.0, 5.0], [5.0, 5.0]])
        mask = hidden_markers.hidden_markers(centers, True, 3.0, 4.0, (20, 20))
        assert mask.tolist() == [True, True, False]

    def figure(self, skip, three=False, n=6000, **kwargs):
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.figure import Figure

        fig = Figure(figsize=(3, 2), dpi=100)
        FigureCanvasAgg(fig)
        ax = fig.add_subplot(projection="3d" if three else None)
        xyz = rng(5).normal(0, 0.4, (n, 3))
        params = dict(c=rng(6).random((n, 3)), s=150, **({"depthshade": False} if three else {}))
        params.update(kwargs)
        markers = ax.scatter(*(xyz.T if three else xyz.T[:2]), **params)
        if skip:
            hidden_markers.skip_hidden_markers(markers)
        return fig, markers

    def pixels(self, fig):
        fig.canvas.draw()
        return np.asarray(fig.canvas.buffer_rgba()).copy()

    @pytest.mark.parametrize("three", [False, True])
    @pytest.mark.parametrize(
        "style",
        [{}, {"marker": "s"}, {"marker": "D", "edgecolors": "k", "linewidths": 2}, {"alpha": 0.5}],
    )
    def test_same_image(self, monkeypatch, three, style):
        monkeypatch.setattr(hidden_markers, "MIN_MARKERS", 100)
        sent = []
        original = hidden_markers._without_hidden

        def spy(renderer, args):
            slim = original(renderer, args)
            sent.append(len(args[4]) if slim is None else len(slim[4]))
            return slim

        monkeypatch.setattr(hidden_markers, "_without_hidden", spy)
        plain = self.pixels(self.figure(False, three, **style)[0])
        assert np.array_equal(plain, self.pixels(self.figure(True, three, **style)[0]))
        if "alpha" in style:
            assert sent[-1] == 6000
        else:
            assert sent[-1] < 4000

    def test_leaves_the_renderer_and_the_figure_as_they_were(self):
        fig, markers = self.figure(True)
        self.pixels(fig)
        renderer = fig.canvas.get_renderer()
        assert "hidden_markers" not in repr(renderer.draw_path_collection)
        assert type(markers).__name__ == "PathCollection"
        assert len(pickle.loads(pickle.dumps(fig)).axes[0].collections[0].get_offsets()) == 6000

    def test_only_when_it_pays(self):
        size, spread = (3000, 2000), np.array([300.0, 200.0])
        centers = rng().normal(size=(1_000_000, 2)) * spread + 1000.0
        solid = np.ones(1, dtype=bool)
        assert hidden_markers._worth_it(centers, solid, 8.0, 12.0, size)
        assert not hidden_markers._worth_it(centers[:20_000], solid, 8.0, 12.0, size)  # few
        assert not hidden_markers._worth_it(centers * 50, solid, 8.0, 12.0, size)  # sparse
        assert not hidden_markers._worth_it(centers, solid, 0.8, 4.0, size)  # tiny
        assert not hidden_markers._worth_it(centers, ~solid, 8.0, 12.0, size)  # translucent

    def test_exports_use_it(self, monkeypatch):
        import glplot.pyplot as gplt
        from glplot.utils.preview import render_preview_array

        monkeypatch.setattr(hidden_markers, "_worth_it", lambda *a: True)
        calls = []
        real = hidden_markers.hidden_markers
        monkeypatch.setattr(
            hidden_markers,
            "hidden_markers",
            lambda *a, **k: calls.append(real(*a, **k)) or calls[-1],
        )
        images = []
        for limit in (20_000, 10**9):
            monkeypatch.setattr(hidden_markers, "MIN_MARKERS", limit)
            gplt.close("all")
            x, y = rng(1).normal(size=(2, 60_000))
            gplt.scatter(x, y, c=x)
            images.append(np.asarray(render_preview_array(gplt.gcf())))
        gplt.close("all")
        assert np.array_equal(*images)
        assert len(calls) == 1 and calls[0].mean() > 0.5
