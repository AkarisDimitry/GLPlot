"""Figures made of many small pieces: what is joined, and that joining it does not show.

Bars, stems and error bars are one layer per element; fills and meshes one triangle after
another. The shortcuts that draw them together are compared with the long way. No clocks and
no GL context.
"""

from types import SimpleNamespace

import matplotlib
import numpy as np
import pytest

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import glplot.pyplot as gplt  # noqa: E402
import glplot.renderers.batch as batch_mod  # noqa: E402
import glplot.utils.batched_artists as artists_mod  # noqa: E402
from glplot.core.layers import PatchLayer, PolylineLayer  # noqa: E402
from glplot.gui.datasets import DataSet, DataStore, StoreIndex  # noqa: E402
from glplot.renderers.batch import (  # noqa: E402
    MIN_RUN,
    LayerBatcher,
    _Run,
    outlined,
    patch_corners,
)
from glplot.utils.batched_artists import (  # noqa: E402
    band_class,
    band_edges,
    band_pieces,
    cell_grid,
)
from glplot.utils.preview import render_preview  # noqa: E402


@pytest.fixture(autouse=True)
def clean_state():
    gplt._cleanup_pyplot_state()
    yield
    gplt._cleanup_pyplot_state()
    plt.close("all")


def rng(seed=0):
    return np.random.default_rng(seed)


def layers():
    return gplt.gcf().scene.layers


def exported(tmp_path, name="a.png"):
    path = tmp_path / name
    render_preview(gplt.gcf(), str(path))
    return np.round(plt.imread(path)[..., :3] * 255).astype(int)


# -- export ------------------------------------------------------------------------------


def bars():
    x = np.arange(40)
    gplt.bar(x, rng().random(40), color="tab:blue", edgecolor="k", alpha=0.6)
    gplt.barh(x, rng(1).random(40) * 9, color="r")


def error_bars():
    x = np.linspace(0, 9, 30)
    gplt.errorbar(x, np.sin(x), yerr=0.2, xerr=0.1, capsize=0.05, fmt="o", label="e")


def stems():
    x = np.linspace(0, 9, 50)
    gplt.stem(x, np.sin(x), label="s")


def mixed_lines():
    for i in range(40):
        gplt.plot([0, 1, 2], [i, i % 7, 40 - i], color=f"C{i % 9}", linewidth=1 + i % 4, alpha=0.5)


def on_a_log_axis():
    x = np.arange(1, 40)
    gplt.bar(x, 10.0 ** (rng().random(39) * 3))
    gplt.vlines(x, 1, 500)
    gplt.yscale("log")


def edges_of_3d_bars():
    x, y = (v.ravel().astype(float) for v in np.meshgrid(np.arange(4), np.arange(4)))
    gplt.bar3d(x, y, np.zeros(16), 1, 1, rng().random(16))


def with_a_legend_placed_by_overlap():
    stems()
    gplt.legend(loc="best")


@pytest.mark.parametrize(
    "draw",
    [
        bars,
        error_bars,
        stems,
        mixed_lines,
        on_a_log_axis,
        edges_of_3d_bars,
        with_a_legend_placed_by_overlap,
    ],
)
def test_joined_export_is_the_same_picture(draw, tmp_path, monkeypatch):
    draw()
    joined = exported(tmp_path)
    monkeypatch.setattr(artists_mod, "MIN_BATCH", 10**9)
    assert np.array_equal(joined, exported(tmp_path, "b.png"))


def test_a_hand_drawn_stroke_wobbles_alike():
    runs = [np.array([[0.0, i], [5.0, i + 1.0]]) for i in range(10)]
    colors, widths = [(0, 0, i / 10, 1) for i in range(10)], [1 + i % 3 for i in range(10)]
    for sketch in (None, (4, 60, 4)):
        pictures = []
        for joined in (True, False):
            fig, ax = plt.subplots()
            if joined:
                lines = [artists_mod.line_runs_class()(runs, colors, widths)]
            else:
                pieces = zip(runs, colors, widths)
                lines = [plt.Line2D(*r.T, color=c, linewidth=w) for r, c, w in pieces]
            for line in lines:
                ax.add_line(line)
                line.set_sketch_params(*(sketch or (None,)))
            ax.set(xlim=(0, 5), ylim=(0, 11))
            fig.canvas.draw()
            pictures.append(np.asarray(fig.canvas.buffer_rgba()).copy())
        assert np.array_equal(*pictures)


def test_layers_that_need_their_own_artist_break_the_run():
    kinds = {1: "a", 2: "a", 3: None}
    order = [1] * 9 + [3, 2, 4, 1]  # 4 is hidden
    made = [SimpleNamespace(style=SimpleNamespace(visible=v != 4), v=v) for v in order]
    out = list(artists_mod.grouped(made, lambda layer: kinds.get(layer.v)))
    assert [(kind, len(group)) for kind, group in out] == [("a", 9)] + [(None, 1)] * 3


class TestBand:
    x = np.linspace(0.0, 10.0, 300)

    def band(self, **kwargs):
        gplt.fill_between(self.x, np.sin(self.x), 0, **kwargs)
        return layers()[-1]

    def test_the_pieces_are_the_band(self):
        layer = self.band(where=np.sin(self.x) > 0, interpolate=True)
        pieces = band_pieces(layer.vertices, layer.indices)
        assert len(pieces) == 2

        def area(ring):
            a, b = ring, np.roll(ring, -1, axis=0)
            return abs((a[:, 0] * b[:, 1] - b[:, 0] * a[:, 1]).sum()) / 2

        corners = layer.vertices[layer.indices].astype(float).reshape(-1, 3, 2)
        triangles = sum(area(t) for t in corners)
        rings = sum(area(np.concatenate([t, b[::-1]])) for t, b in pieces)
        assert rings == pytest.approx(triangles, rel=1e-5)
        assert len(band_edges(pieces)) == sum(2 * len(t) for t, _ in pieces)

    def test_other_triangles_are_not_a_band(self):
        quad = np.array([[0, 0], [1, 0], [1, 1], [0, 1.0]])
        assert band_pieces(quad, np.array([0, 1, 2, 0, 2, 3])) is None
        assert band_pieces(quad, np.array([0, 1, 2])) is None
        layer = self.band()
        layer.vertices[5] = np.nan
        assert band_pieces(layer.vertices, layer.indices) is None

    def test_a_translucent_band_has_the_colour_asked_for(self, tmp_path):
        """Every inner side used to be antialiased twice, which drew it as stripes."""
        x = np.linspace(0, 10, 5000)
        gplt.fill_between(x, 0, 1 + 0.01 * rng().random(5000), color="#1f77b4", alpha=0.5)
        image = exported(tmp_path)
        h, w = image.shape[:2]
        middle = image[h // 2 - 40 : h // 2 + 40, w // 3 : 2 * w // 3]
        expected = (np.array([0x1F, 0x77, 0xB4]) + 255) / 2
        assert np.abs(middle - expected).max() <= 1

    @pytest.mark.parametrize("alpha", [0.4, 1.0])
    def test_slices_join_without_a_seam(self, monkeypatch, alpha):
        t = np.linspace(0.0, 10.0, 4000)
        noise = rng().normal(0, 0.2, t.size)
        pieces = [(np.column_stack([t, np.sin(t) + noise]), np.column_stack([t, noise - 2]))]

        def draw():
            fig, ax = plt.subplots(figsize=(6, 4), dpi=100)
            ax.add_patch(band_class()(pieces, facecolor="C0", edgecolor="none", alpha=alpha))
            ax.set(xlim=(1, 9.5), ylim=(-3, 2))
            fig.canvas.draw()
            return np.asarray(fig.canvas.buffer_rgba()).astype(int)[..., :3]

        whole = draw()
        monkeypatch.setattr(artists_mod, "MAX_BAND_CELLS", 5000)
        used = []
        slices = band_class()._slices
        monkeypatch.setattr(
            band_class(), "_slices", lambda self: used.append(slices(self)) or used[-1]
        )
        # A cut is placed on a grid of 1/256 px like every other corner: one level, at an edge.
        difference = np.abs(whole - draw())
        assert len(used[-1]) > 10
        assert difference.max() <= 2 and (difference > 0).mean() < 0.02


class TestMesh:
    def mesh(self, z, **kwargs):
        ny, nx = z.shape
        gplt.pcolormesh(np.linspace(0, 1, nx + 1) ** 2, np.linspace(2, 3, ny + 1), z, **kwargs)
        return layers()[-1]

    def test_the_grid_is_the_one_given(self):
        z = rng().random((5, 7))
        z[2, 3:5] = np.nan
        layer = self.mesh(z)
        corners, faces = cell_grid(layer)
        x, y = np.meshgrid(np.linspace(0, 1, 8) ** 2, np.linspace(2, 3, 6))
        assert np.allclose(corners, np.stack([x, y], axis=-1), atol=1e-6)
        faces = faces.reshape(5, 7, 4)
        assert (faces[2, 3:5] == 0).all() and (faces[..., 3] > 0).sum() == 33
        assert np.allclose(faces[0, 1], layer.colors[4])

    def test_vertices_that_moved_apart_are_not_a_grid(self):
        layer = self.mesh(rng().random((4, 4)))
        layer.vertices = layer.vertices.copy()
        layer.vertices[2] += 0.1  # shared by four cells
        assert cell_grid(layer) is None

    def test_every_pixel_is_the_colour_of_its_cell(self, tmp_path):
        """No stroke over the neighbours, and no diagonal through a translucent cell."""
        z = np.arange(12.0).reshape(3, 4)
        self.mesh(z, alpha=0.5)
        colors = {tuple(np.round(c[:3] * 127.5 + 127.5).astype(int)) for c in layers()[-1].colors}
        image = exported(tmp_path)
        h, w = image.shape[:2]
        seen = np.unique(image[h // 4 : 3 * h // 4, w // 4 : 3 * w // 4].reshape(-1, 3), axis=0)
        assert len(seen) <= 12
        assert all(min(np.abs(np.array(c) - s).max() for c in colors) <= 2 for s in seen)

    def test_a_label_reaches_the_legend(self, monkeypatch):
        import glplot.utils.preview as preview

        self.mesh(rng().random((3, 3)), label="field")
        fig, ax = plt.subplots()
        preview._draw_layers(ax, layers(), False, gplt.gcf())
        assert ax.get_legend_handles_labels()[1] == ["field"]


def test_a_spectrogram_is_exported_as_an_image():
    """It went out as a cloud of dots, one per bin."""
    import glplot.utils.preview as preview

    gplt.specgram(np.sin(np.arange(5000.0)), NFFT=256, Fs=100)
    fig, ax = plt.subplots()
    preview._draw_layers(ax, layers(), False, gplt.gcf())
    assert len(ax.images) == 1 and not ax.collections


# -- building ----------------------------------------------------------------------------


@pytest.mark.parametrize("maxlags", [None, 1, 9])
def test_correlation_at_the_lags_asked_for(maxlags):
    a, b = rng().normal(size=(2, 40))
    lags, c, _, _ = gplt.xcorr(a, b, maxlags=maxlags, normed=False)
    everything = np.correlate(np.float64(np.float32(a)), np.float64(np.float32(b)), "full")
    assert np.allclose(c, everything[lags + 39], rtol=0, atol=1e-5)


def test_error_bars_come_in_drawing_order():
    low = np.array([False, True, False])
    made = gplt.errorbar(
        [0, 1, 2], [5, 6, 7], yerr=1, lolims=low, capsize=0.25, elinewidth=2, capthick=3, fmt="none"
    )
    lines = [a for a in made if a.layer_type == "polyline"]
    assert [a.metadata["artist"] for a in lines] == [
        *("vline", "hline", "hline"),
        *("vline", "hline"),
        *("vline", "hline", "hline"),
    ]
    assert [a.style.line_width for a in lines] == [2, 3, 3, 2, 3, 2, 3, 3]
    assert lines[1].pts.tolist() == [[-0.25, 4], [0.25, 4]]
    assert lines[3].pts.tolist() == [[1, 6], [1, 7]]
    assert lines[4].pts.tolist() == [[0.75, 7], [1.25, 7]]


def test_segments_are_layers_of_their_own():
    made = gplt.vlines([1, 2], 0, [3, 4], label="v")
    assert [m.label for m in made] == ["v", "Polyline 1"]
    made[0].pts[0, 1] = -1
    assert made[1].pts.tolist() == [[2, 0], [2, 4]]
    assert "auto_label" not in made[0].metadata and made[1].metadata["auto_label"]


# -- live --------------------------------------------------------------------------------


def bar(i, **style):
    corners = np.array([[i, 0], [i, 1], [i + 1, 1], [i + 1, 0]], dtype=np.float32)
    layer = PatchLayer(vertices=corners, indices=QUAD, mode="triangles")
    layer.style.face_color = (i / 100, 0.0, 0.0, 1.0)
    for name, value in style.items():
        setattr(layer.style, name, value)
    layer.dirty.gpu_dirty = False
    return layer


QUAD = np.array([0, 1, 2, 0, 2, 3], dtype=np.uint32)


def line(i, color=(0.0, 0.0, 0.0, 1.0)):
    layer = PolylineLayer(pts=np.array([[i, 0], [i, 1]], dtype=np.float32), color=color)
    layer.dirty.gpu_dirty = False
    return layer


class TestBatcher:
    def batcher(self, **options):
        return LayerBatcher(SimpleNamespace(line_colormap_enabled=False, **options), {})

    @staticmethod
    def shape(parts):
        return [len(p.layers) if isinstance(p, _Run) else p.layer_type for p in parts]

    def flat(self, parts):
        return [m for p in parts for m in (p.layers if isinstance(p, _Run) else [p])]

    def test_joins_neighbours_and_keeps_the_order(self):
        made = [bar(i) for i in range(20)] + [line(0)] + [bar(i) for i in range(5)]
        made += [line(i) for i in range(20)] + [line(i, (1.0, 0, 0, 1.0)) for i in range(20)]
        parts = self.batcher().parts(made)
        assert self.shape(parts) == [20, "polyline", *["patch"] * 5, 20, 20]
        assert self.flat(parts) == made

    @pytest.mark.parametrize(
        "change",
        [
            lambda layer: setattr(layer.style, "alpha", 0.5),
            lambda layer: setattr(layer, "translation", (1.0, 0.0)),
            lambda layer: setattr(layer.style, "outline_enabled", True),
            lambda layer: setattr(layer, "colors", np.ones((4, 4), dtype=np.float32)),
            lambda layer: setattr(layer.style, "face_color", None),
        ],
    )
    def test_what_a_draw_call_carries_splits_a_run(self, change):
        made = [bar(i) for i in range(40)]
        batcher = self.batcher()
        assert self.shape(batcher.parts(made)) == [40]
        run = batcher.parts(made)[0]
        run.states = batch_mod._patch_states(run.layers)
        change(made[20])
        assert self.shape(batcher.parts(made)) == [20, "patch", 19]

    @pytest.mark.parametrize(
        "change",
        [
            lambda layer: setattr(layer.style, "face_color", (0, 1.0, 0, 1.0)),
            lambda layer: setattr(layer, "vertices", layer.vertices + 1),
            lambda layer: setattr(layer, "vertices", layer.vertices.copy()),
            lambda layer: setattr(layer.dirty, "gpu_dirty", True),
        ],
    )
    def test_new_contents_are_noticed(self, change):
        made = [bar(i) for i in range(40)]
        batcher = self.batcher()
        run = batcher.parts(made)[0]
        run.states = batch_mod._patch_states(run.layers)
        assert batcher.parts(made)[0] is run and run.states is not None
        change(made[7])
        assert batcher.parts(made)[0] is run and run.states is None

    def test_lines_coloured_by_rank_or_too_long_stay_alone(self):
        ranked = LayerBatcher(SimpleNamespace(line_colormap_enabled=True), {})
        assert self.shape(ranked.parts([line(i) for i in range(30)])) == ["polyline"] * 30
        long = [PolylineLayer(pts=np.zeros((8, 2), dtype=np.float32)) for _ in range(30)]
        assert self.shape(self.batcher().parts(long)) == ["polyline"] * 30

    def test_few_layers_are_left_alone(self):
        made = [bar(i) for i in range(MIN_RUN - 1)]
        assert self.batcher().parts(made) is made

    def test_a_scene_that_changed_is_planned_again(self):
        made = [bar(i) for i in range(40)]
        batcher = self.batcher()
        batcher.parts(made)
        assert self.shape(batcher.parts(made[:-1])) == [39]
        assert len(batcher._plans) == 1

    def test_corners_follow_the_triangles(self):
        strip = PatchLayer(vertices=np.arange(10, dtype=np.float32).reshape(5, 2), mode="strip")
        strip.style.face_color = (0, 0, 1.0, 1.0)
        quads = [bar(0), bar(1)]
        at, colors, counts = patch_corners([*quads, strip])
        assert counts.tolist() == [6, 6, 9]
        assert np.array_equal(at[6:12], quads[1].vertices[QUAD])
        assert np.array_equal(at[12:], strip.vertices[[0, 1, 2, 1, 2, 3, 2, 3, 4]])
        assert (colors[12:] == (0, 0, 1, 1)).all()
        alike = patch_corners(quads)
        assert np.array_equal(alike[0], at[:12]) and np.array_equal(alike[1], colors[:12])

    def test_each_silhouette_goes_down_just_before_its_fill(self):
        at, colors, counts = patch_corners([bar(0), bar(1)])
        offsets = np.array([[1, 0], [0, 2]], dtype=np.float32)
        position, color, push = outlined(at, colors, counts, offsets)
        assert push[::6].tolist() == [[1, 0, 1], [0, 2, 1], [0, 0, 0]] * 2
        assert np.array_equal(position, np.concatenate([at[:6]] * 3 + [at[6:]] * 3))
        assert np.array_equal(color, np.concatenate([colors[:6]] * 3 + [colors[6:]] * 3))


# -- panels ------------------------------------------------------------------------------


class TestStoreIndex:
    def test_names_are_the_ones_the_store_would_give(self):
        made = [line(i) for i in range(12)]
        for layer, label in zip(made, ["a", "a", "b", "a (2)", "a", "b"] * 2):
            layer.label = label
        one, many = DataStore(), DataStore()
        for layer in made:
            one.add(DataSet.from_layer(layer))
        index = StoreIndex(many.datasets)
        for layer in made + made:
            many.from_layer(layer, index)
        assert many.names() == one.names()
        assert many.from_layer(made[3]) is many.datasets[3]


class TestLayerList:
    HEIGHT = 300.0

    @pytest.fixture
    def harness(self):
        imgui = pytest.importorskip("imgui_bundle").imgui
        from glplot.gui.panels.scene import ScenePanel
        from glplot.gui.workspace import Workspace

        imgui.create_context()
        io = imgui.get_io()
        io.display_size = (900.0, 700.0)
        io.backend_flags |= imgui.BackendFlags_.renderer_has_textures
        gplt.vlines(np.arange(500), 0, 1)
        panel = ScenePanel(Workspace(gplt.gcf()))
        drawn = []
        row = panel._draw_layer_row
        panel._draw_layer_row = lambda layer, i, *rest: drawn.append(i) or row(layer, i, *rest)

        def frame(scroll=None):
            drawn.clear()
            imgui.new_frame()
            imgui.set_next_window_size((400.0, self.HEIGHT))
            imgui.begin("list")
            if scroll is not None:
                imgui.set_scroll_y(scroll)
            top = imgui.get_cursor_pos_y()
            ranges = panel._rows_in_view(list(layers()), panel._row_pitch())
            following = 0
            for start, stop in ranges:
                panel._skip_rows(start - following, panel._row_pitch())
                for i in range(start, stop):
                    panel._draw_layer_row(layers()[i], i, layers(), True, False)
                following = stop
            panel._skip_rows(len(layers()) - following, panel._row_pitch())
            height = imgui.get_cursor_pos_y() - top
            imgui.end()
            imgui.render()
            return list(drawn), height

        return panel, frame

    def test_rows_in_view_are_drawn_and_the_rest_keep_their_room(self, harness, monkeypatch):
        panel, frame = harness
        frame()
        few, short = frame()
        assert few[0] == 0 and 10 < len(few) < 40
        monkeypatch.setattr("glplot.gui.panels.scene._LIST_ALL_ROWS", 10**9)
        every, tall = frame()
        assert every == list(range(500))
        assert short == pytest.approx(tall)

    def test_scrolling_moves_the_window(self, harness):
        panel, frame = harness
        frame()
        pitch = panel._row_pitch()
        frame(scroll=200 * pitch)
        rows, _ = frame()
        assert rows == list(range(rows[0], rows[-1] + 1))
        assert rows[0] <= 200 and rows[-1] >= 200 + int(self.HEIGHT / pitch) - 3
        frame(scroll=1e9)
        assert frame()[0][-1] == 499

    def test_the_row_being_renamed_stays(self, harness):
        panel, frame = harness
        frame()
        panel._rename_id = layers()[450].layer_id
        rows, _ = frame()
        assert rows[-1] == 450 and rows[-2] < 60
