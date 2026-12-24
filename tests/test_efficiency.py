"""The shortcuts taken for speed give the answer the long way round would.

Each optimised path is checked against the plain implementation it replaced -- matplotlib's
own, NumPy's, or the definition written out -- and the ones that fixed a quadratic cost are
held to an operation *count*. Nothing here reads a clock, so nothing here fails on a busy CI
machine. ``tools/benchmark.py`` is what measures time.
"""

import copy
import io
import pickle

import matplotlib
import numpy as np
import pytest

matplotlib.use("Agg")

import matplotlib.pyplot as mpl  # noqa: E402

import glplot.core.legacy as legacy  # noqa: E402
import glplot.pyplot as gplt  # noqa: E402
from glplot.core.context import RenderContext  # noqa: E402
from glplot.core.layers import PolylineLayer, _xy_bounds  # noqa: E402
from glplot.core.legacy import LayerList, SceneData  # noqa: E402
from glplot.managers import renderer_manager  # noqa: E402
from glplot.options import EngineOptions, RenderMode  # noqa: E402
from glplot.renderers.polyline import PolylineRenderer  # noqa: E402
from glplot.utils import anim_export, preview  # noqa: E402


@pytest.fixture(autouse=True)
def clean_state():
    gplt._cleanup_pyplot_state()
    yield
    gplt._cleanup_pyplot_state()
    mpl.close("all")


class _Layer:
    def __init__(self, layer_type):
        self.layer_type = layer_type


FLAT, SOLID = _Layer("polyline"), _Layer("mesh3d")


class TestLayerList:
    """``has_3d`` is a kept count; it must never disagree with a scan."""

    @pytest.mark.parametrize(
        "edit",
        [
            lambda s: s.append(SOLID),
            lambda s: s.append(FLAT),
            lambda s: s.insert(0, SOLID),
            lambda s: s.extend([FLAT, SOLID]),
            lambda s: s.remove(SOLID),
            lambda s: s.pop(),
            lambda s: s.clear(),
            lambda s: s.reverse(),
            lambda s: s.sort(key=lambda layer: layer.layer_type),
            lambda s: s.__setitem__(slice(None), [FLAT]),
            lambda s: s.__setitem__(1, FLAT),
            lambda s: s.__delitem__(1),
            lambda s: s.__iadd__([SOLID]),
            lambda s: s.__imul__(0),
        ],
    )
    @pytest.mark.parametrize("asked_before", [True, False])
    def test_every_edit_keeps_the_answer_right(self, edit, asked_before):
        layers = LayerList([FLAT, SOLID])
        if asked_before:
            assert layers.has_3d()
        edit(layers)
        assert layers.has_3d() == any(layer is SOLID for layer in layers)

    @pytest.mark.parametrize(
        "duplicate", [copy.copy, copy.deepcopy, lambda s: pickle.loads(pickle.dumps(s))]
    )
    def test_a_copy_counts_its_own_layers(self, duplicate):
        layers = LayerList([FLAT, SOLID])
        assert layers.has_3d()
        twin = duplicate(layers)
        assert isinstance(twin, LayerList) and len(twin) == 2
        twin.pop()
        assert not twin.has_3d() and layers.has_3d()

    def test_a_plain_list_assigned_to_a_scene_is_adopted(self):
        scene = SceneData()
        scene.layers = [SOLID]
        assert scene.layers.has_3d() and scene.layers == [SOLID]
        held = scene.layers
        scene.layers = held
        assert scene.layers is held

    def test_adding_layers_does_not_rescan_the_scene(self, monkeypatch):
        """errorbar() of 5,000 points took nine seconds: every plot() scanned every layer."""
        looked_at = []
        real = legacy._is_3d_layer
        monkeypatch.setattr(legacy, "_is_3d_layer", lambda la: looked_at.append(1) or real(la))
        gplt.errorbar(np.arange(100), np.arange(100), yerr=1.0, capsize=2)
        n = len(gplt.gcf().scene.layers)
        assert n > 200
        assert len(looked_at) <= 3 * n


class TestBounds:
    @pytest.mark.parametrize("n", [1, 4, 99, 100, 101, 5000])
    @pytest.mark.parametrize("gap", [False, True])
    def test_same_as_min_and_max(self, n, gap):
        pts = np.random.default_rng(n).normal(size=(n, 2)).astype(np.float32)
        if gap:
            pts[n // 2, 1] = np.nan
        x, y = pts[:, 0], pts[:, 1]
        np.testing.assert_array_equal(_xy_bounds(pts), (x.min(), x.max(), y.min(), y.max()))

    def test_both_ends_of_a_span_come_from_one_fit(self, monkeypatch):
        gplt.plot([0, 1], [2, 5])
        fits = []
        plot = gplt.gcf()
        real = plot.renderer_manager.get_bounds
        monkeypatch.setattr(
            plot.renderer_manager, "get_bounds", lambda layers: fits.append(1) or real(layers)
        )
        gplt.axvspan(0.2, 0.4)
        assert len(fits) == 1


class TestFrameLoop:
    def test_signatures_are_read_once_per_renderer(self, monkeypatch):
        def with_place(layer, ctx, id_norm=0.0): ...
        def without(layer, ctx): ...

        assert renderer_manager._takes_id_norm(with_place)
        assert not renderer_manager._takes_id_norm(without)
        monkeypatch.setattr(renderer_manager.inspect, "signature", None)
        assert renderer_manager._takes_id_norm(with_place)
        assert not renderer_manager._takes_id_norm(without)

    def _engine(self, monkeypatch, since_last_frame):
        from glplot import engine

        plot = gplt.gcf()
        plot._refresh_period, plot._frame_started = 1 / 60, 100.0
        plot.frame.dirty_scene = plot.frame.dirty_ui = False
        monkeypatch.setattr(engine.time, "perf_counter", lambda: 100.0 + since_last_frame)
        return plot

    def test_a_still_figure_sleeps(self, monkeypatch):
        plot = self._engine(monkeypatch, 0.0)
        assert plot._idle_timeout() == plot._IDLE_WAIT

    def test_an_animated_one_is_not_held_back(self, monkeypatch):
        plot = self._engine(monkeypatch, 1 / 60)  # the swap already waited for the refresh
        plot.add_frame_callback(lambda now: None)
        plot.frame.dirty_scene = False
        assert plot._idle_timeout() == 0.0

    def test_nor_does_it_spin_when_the_swap_does_not_block(self, monkeypatch):
        plot = self._engine(monkeypatch, 0.001)
        plot.add_frame_callback(lambda now: None)
        assert 0.005 < plot._idle_timeout() < 1 / 60


def _stride_by_definition(pts, ctx, budget=8):
    """The decimation stride, from the on-screen length and nothing else."""
    n = len(pts)
    step = max(1, (n - 1) // 4096)
    l, r, b, t = ctx.window_world
    scale = np.array([ctx.fb_width / (r - l), ctx.fb_height / (t - b)])
    lengths = np.linalg.norm(np.diff(pts[::step].astype(np.float64), axis=0) * scale, axis=1)
    length = float(np.nansum(lengths) * step)
    if not np.isfinite(length):
        return 1
    k, stride = n // max(2, int(length * budget)), 1
    while stride < k:
        stride *= 2
    return stride


class TestPolylineDetail:
    @pytest.mark.parametrize("seed", range(6))
    def test_the_shortcut_never_changes_the_stride(self, seed):
        rng = np.random.default_rng(seed)
        renderer = PolylineRenderer(EngineOptions())
        seen = set()
        for n in (8, 200, 5000, 20000):
            pts = np.cumsum(rng.normal(size=(n, 2)), axis=0).astype(np.float32)
            if seed % 2:
                pts[rng.integers(0, n, 3)] = np.nan
            if seed == 4:
                pts[n // 2] = np.inf
            layer = PolylineLayer(pts=pts)
            for zoom in 10.0 ** np.arange(-2, 7):
                layer.dirty.gpu_dirty = bool(rng.integers(0, 2))
                ctx = RenderContext(
                    mvp=np.eye(4),
                    window_world=(-50 * zoom, 50 * zoom, -30 * zoom, 30 * zoom),
                    ndc_scale=(1, 1),
                    ndc_offset=(0, 0),
                    width_px=800,
                    height_px=500,
                    fb_width=800,
                    fb_height=500,
                    mode=RenderMode.EXACT,
                )
                stride = renderer._lod_stride(layer, ctx)
                assert stride == _stride_by_definition(pts, ctx)
                seen.add(stride)
        assert seed == 4 or len(seen) > 3  # both sides of the shortcut were exercised

    def test_an_edit_in_place_is_measured_again(self):
        renderer = PolylineRenderer(EngineOptions())
        layer = PolylineLayer(pts=np.zeros((10, 2), dtype=np.float32))
        assert renderer._travel(layer) == (0.0, 0.0)
        layer.dirty.gpu_dirty = False
        layer.pts[:, 0] = np.arange(10)
        layer.dirty.gpu_dirty = True
        assert renderer._travel(layer) == (9.0, 0.0)


def _pixels(fig):
    fig.canvas.draw()
    return np.asarray(fig.canvas.buffer_rgba()).copy()


class TestExportShortcuts:
    def test_polygons_are_the_ones_set_verts_builds(self):
        from matplotlib.collections import PolyCollection

        triangles = np.random.default_rng(0).normal(size=(50, 3, 2)).astype(np.float32)
        ours, theirs = PolyCollection([]), PolyCollection(triangles)
        preview._set_polygons(ours, triangles)
        assert len(ours.get_paths()) == 50
        for a, b in zip(ours.get_paths(), theirs.get_paths()):
            np.testing.assert_array_equal(a.vertices, b.vertices)
            np.testing.assert_array_equal(a.codes, b.codes)
            assert a.should_simplify == b.should_simplify

    @pytest.mark.parametrize("top", [3.0, np.nan])
    def test_a_bar_is_measured_and_drawn_as_add_patch_does(self, top):
        from matplotlib.patches import Polygon

        corners = np.array([[0, 0], [1, 0], [1, top], [0, top]], dtype=float)
        results = []
        for add in (
            lambda ax, p: ax.add_patch(p),
            lambda ax, p: preview._add_polygon(ax, p, corners),
        ):
            fig, ax = mpl.subplots()
            add(ax, Polygon(corners, closed=True, facecolor="r", edgecolor="k"))
            ax.autoscale()
            results.append((_pixels(fig), ax.dataLim.get_points()))
        np.testing.assert_array_equal(results[0][0], results[1][0])
        np.testing.assert_array_equal(results[0][1], results[1][1])

    @pytest.mark.parametrize("ties", [False, True])
    @pytest.mark.parametrize("edges", [None, [(0, 0, 0, 0)]])
    def test_a_mesh_is_projected_and_ordered_as_matplotlib_does(self, ties, edges):
        from mpl_toolkits.mplot3d.art3d import Poly3DCollection

        rng = np.random.default_rng(3)
        corners = rng.normal(size=(200, 3))
        if ties:
            corners = np.round(corners)  # many faces at exactly the same depth
        triangles = corners[rng.integers(0, 200, size=(500, 3))]
        ax = mpl.figure().add_subplot(projection="3d")
        ax.view_init(20, 35)
        ax.M = ax.get_proj()
        found = []
        for cls in (Poly3DCollection, preview._triangle_mesh_class()):
            mesh = Poly3DCollection(triangles, facecolors=np.linspace(0, 1, 2000).reshape(500, 4))
            if edges is not None:
                mesh.set_edgecolor(edges)
            mesh.__class__ = cls
            ax.add_collection3d(mesh)
            nearest = mesh.do_3d_projection()
            outlines = np.array([path.vertices for path in mesh.get_paths()])
            found.append((nearest, outlines, mesh.get_facecolor(), mesh.get_edgecolor()))
        for ours, theirs in zip(*found):
            np.testing.assert_array_equal(ours, theirs)

    @pytest.mark.parametrize("solid", [False, True])
    def test_placing_a_long_title_does_not_change_the_picture(self, solid, monkeypatch):
        a = np.linspace(-2, 2, 12)
        x, y = np.meshgrid(a, a)
        if solid:
            gplt.plot_surface(x, y, np.sin(x) * y)
        else:
            gplt.bar([1, 2, 3], [4, 5, 6])
            gplt.quiver(x, y, y, -x)
        gplt.title("A descriptive title much too long to fit across the figure at full size")
        quick = preview.render_preview_array(gplt.gcf())
        monkeypatch.setattr(preview, "_layout_pass", lambda fig: fig.canvas.draw())
        real = preview._build_preview_figure
        monkeypatch.setattr(
            preview, "_build_preview_figure", lambda engine, scale, settle: real(engine, scale)
        )
        np.testing.assert_array_equal(quick, preview.render_preview_array(gplt.gcf()))

    def test_the_layout_pass_leaves_visibility_alone(self):
        fig, ax = mpl.subplots()
        shown, hidden = ax.plot([0, 1])[0], ax.scatter([0], [1])
        hidden.set_visible(False)
        preview._layout_pass(fig)
        assert shown.get_visible() and not hidden.get_visible()


class TestGifPalettes:
    def test_frames_come_back_in_order_and_are_not_all_drawn_up_front(self):
        drawn = []

        def frames():
            for i in range(200):
                drawn.append(i)
                yield i

        results = anim_export.map_frames(lambda i: i * 2, frames())
        assert next(results) == 0
        assert len(drawn) < 200
        assert list(results) == [2 * i for i in range(1, 200)]

    @pytest.mark.parametrize("count", [1, 5])
    def test_the_file_is_the_one_pillow_writes(self, count, tmp_path):
        from PIL import Image

        rng = np.random.default_rng(0)
        frames = [rng.integers(0, 256, (40, 60, 3), dtype=np.uint8) for _ in range(count)]
        if count > 2:
            frames[2] = frames[1]  # a frame that repeats is folded into the one before it
        ours = anim_export.write_gif(frames, tmp_path / "a.gif", fps=20)
        images = [Image.fromarray(frame) for frame in frames]
        theirs = io.BytesIO()
        images[0].save(
            theirs,
            format="GIF",
            save_all=True,
            append_images=images[1:],
            duration=50,
            loop=0,
            optimize=False,
        )
        with open(ours, "rb") as handle:
            assert handle.read() == theirs.getvalue()


def test_a_stream_sample_is_the_bilinear_value():
    gx, gy = np.array([0.0, 1.0, 3.0, 4.0]), np.array([-1.0, 0.0, 2.0])  # unevenly spaced
    field = np.random.default_rng(0).normal(size=(2, 3, 4))
    grid = (gx.tolist(), gy.tolist(), field[0].tolist(), field[1].tolist())
    for px, py in [(0.0, -1.0), (4.0, 2.0), (1.0, 0.0), (2.2, 1.3), (0.4, -0.7)]:
        i = int(np.clip(np.searchsorted(gx, px) - 1, 0, 2))
        j = int(np.clip(np.searchsorted(gy, py) - 1, 0, 1))
        tx, ty = (px - gx[i]) / (gx[i + 1] - gx[i]), (py - gy[j]) / (gy[j + 1] - gy[j])
        expected = tuple(
            f[j, i] * (1 - tx) * (1 - ty)
            + f[j, i + 1] * tx * (1 - ty)
            + f[j + 1, i] * (1 - tx) * ty
            + f[j + 1, i + 1] * tx * ty
            for f in field
        )
        assert gplt._stream_sample(*grid, px, py) == expected
    assert gplt._stream_sample(*grid, 4.1, 0.0) is None
