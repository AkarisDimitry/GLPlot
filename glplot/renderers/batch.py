"""Drawing many small layers with a few calls.

A bar chart is one layer per bar and an error bar is several per point, so that each can be
restyled, picked and listed on its own. Drawn on its own, though, each costs a dozen GL calls
from Python: 20,000 bars took 200 ms a frame for 40,000 triangles.

:class:`LayerBatcher` finds the runs of consecutive small layers that differ in nothing the
shader reads per draw call and submits each run as one buffer. The primitives reach the GPU in
the same order, with the same coordinates and colours, so the picture is the same one. The
layers stay what they are; touching any of them rebuilds its run.
"""

from __future__ import annotations

import ctypes as C
from operator import attrgetter
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from OpenGL.GL import *

from ..core.layers import PolylineLayer
from .geometry3d import _outline_offsets

if TYPE_CHECKING:
    from ..core.context import RenderContext
    from ..core.layers import BaseLayer
    from ..options import EngineOptions

#: Shorter runs are drawn layer by layer.
MIN_RUN = 16

#: A line this short is never decimated (``PolylineRenderer._lod_stride``), so drawing it as
#: part of a longer one cannot change which of its points are drawn.
MAX_LINE_POINTS = 7

MAX_PATCH_VERTICES = 64

#: A run nobody has drawn for this many scene passes gives its buffers back.
_KEEP_FOR = 240

# What a run is made of, read in one C call per layer: it is compared on every frame.
_LINE_STATE = attrgetter(
    "pts",
    "colors",
    "translation",
    "style.color",
    "style.line_width",
    "style.alpha",
    "style.outline_enabled",
    "dirty.gpu_dirty",
)
_PATCH_STATE = attrgetter(
    "vertices",
    "indices",
    "colors",
    "mode",
    "translation",
    "style.face_color",
    "style.alpha",
    "style.outline_enabled",
    "style.outline_width",
    "style.outline_color",
    "style.outline_alpha",
    "dirty.gpu_dirty",
)


def _line_states(layers: Sequence["BaseLayer"]) -> List[tuple]:
    # The colormap is a metadata key; everything else a line is drawn with is an attribute.
    return [(*_LINE_STATE(layer), layer.metadata.get("use_colormap")) for layer in layers]


def _patch_states(layers: Sequence["BaseLayer"]) -> List[tuple]:
    return list(map(_PATCH_STATE, layers))


_STATES = {"polyline": _line_states, "patch": _patch_states}


def _same(now: List[tuple], before: List[tuple]) -> bool:
    """Whether every layer still holds the very objects it held.

    Tuples compare their items by identity first. Two different arrays then answer with an
    array, which has no truth value -- and different arrays are a change, whatever they hold.
    """
    try:
        return now == before
    except ValueError:
        return False


def _line_key(layer: "BaseLayer") -> Optional[tuple]:
    """What must agree for two lines to share a draw call; None for a line that cannot."""
    if layer.pts is None or not 2 <= len(layer.pts) <= MAX_LINE_POINTS:
        return None
    if layer.colors is not None or layer.style.outline_enabled:
        return None
    if layer.metadata.get("use_colormap"):
        return None
    style = layer.style
    color = None if style.color is None else tuple(style.color)
    return ("polyline", color, style.line_width, style.alpha, tuple(layer.translation))


def _patch_key(layer: "BaseLayer") -> Optional[tuple]:
    """As :func:`_line_key`. Fill colours may differ: they travel with the vertices."""
    vertices, style = layer.vertices, layer.style
    if vertices is None or not 3 <= len(vertices) <= MAX_PATCH_VERTICES:
        return None
    if layer.colors is not None or style.face_color is None:
        return None
    if layer.indices is None if layer.mode == "triangles" else layer.indices is not None:
        return None
    outline = None
    if style.outline_enabled:
        outline = (style.outline_width, tuple(style.outline_color), style.outline_alpha)
    return ("patch", style.alpha, tuple(layer.translation), outline)


_KEYS = {"polyline": _line_key, "patch": _patch_key}


def _corner_indices(layer: "BaseLayer") -> np.ndarray:
    """The layer's triangles as plain corner indices, in the order the GPU assembles them."""
    if layer.mode == "triangles":
        return np.asarray(layer.indices, dtype=np.int64)
    first = np.arange(len(layer.vertices) - 2, dtype=np.int64)
    return (first[:, None] + np.array([0, 1, 2])).ravel()


def patch_corners(layers: Sequence["BaseLayer"]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(positions, colours, corners per layer)`` of the layers' triangles, one after another."""
    faces = np.array([layer.style.face_color for layer in layers], dtype=np.float32)
    first = layers[0]
    shape, indices, mode = first.vertices.shape, first.indices, first.mode
    if all(
        layer.indices is indices and layer.mode == mode and layer.vertices.shape == shape
        for layer in layers
    ):
        order = _corner_indices(first)
        corners = np.stack([layer.vertices for layer in layers])[:, order]
        counts = np.full(len(layers), len(order))
        positions = corners.reshape(-1, 2)
    else:
        parts = [np.asarray(layer.vertices)[_corner_indices(layer)] for layer in layers]
        counts = np.array([len(part) for part in parts])
        positions = np.concatenate(parts)
    positions = np.ascontiguousarray(positions, dtype=np.float32)
    return positions, np.repeat(faces, counts, axis=0), counts


def outlined(
    positions: np.ndarray, colors: np.ndarray, counts: np.ndarray, offsets: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(positions, colours, push)`` with each layer's silhouette ahead of its fill.

    One displaced copy per row of ``offsets`` and then the fill, layer by layer: the order the
    layers go down in on their own. ``push`` is ``(dx px, dy px, is outline)``.
    """
    copies = len(offsets) + 1
    ends = np.cumsum(counts)
    starts = ends - counts
    # corner i of the output -> (layer, copy, corner within the layer)
    total = counts * copies
    owner = np.repeat(np.arange(len(counts)), total)
    within = np.arange(int(total.sum())) - np.repeat(np.cumsum(total) - total, total)
    copy, corner = np.divmod(within, counts[owner])
    source = starts[owner] + corner
    shifts = np.zeros((copies, 3), dtype=np.float32)
    shifts[:-1, :2] = offsets
    shifts[:-1, 2] = 1.0
    return positions[source], colors[source], shifts[copy]


class _Run:
    """Consecutive layers drawn as one, and what they looked like when they were joined."""

    def __init__(self, kind: str, layers: List["BaseLayer"]) -> None:
        self.kind = kind
        self.layers = layers
        self.states: Optional[List[tuple]] = None
        self.built_for: Any = None
        self.joined: Any = None  # the stand-in PolylineLayer, for lines
        self.vao = 0
        self.buffers: List[int] = []
        self.count = 0
        self.outlined = False

    def release(self) -> None:
        line = getattr(self.joined, "_gl", None)
        buffers = list(self.buffers)
        vaos = [self.vao] if self.vao else []
        if line is not None:
            vaos.append(line.vao)
            buffers += [b for b in (line.vbo_inst, line.vbo_colors, line.vbo_lod) if b]
        if buffers:
            glDeleteBuffers(len(buffers), np.array(buffers, dtype=np.uint32))
        if vaos:
            glDeleteVertexArrays(len(vaos), np.array(vaos, dtype=np.uint32))
        self.buffers, self.vao, self.joined = [], 0, None


class _Plan:
    def __init__(self, layers: List["BaseLayer"], parts: List[Union["BaseLayer", _Run]]) -> None:
        self.layers = layers
        self.parts = parts
        self.runs = [part for part in parts if isinstance(part, _Run)]
        self.last_used = 0


class LayerBatcher:
    """Splits an ordered list of layers into runs to draw as one and layers to draw alone."""

    def __init__(self, options: "EngineOptions", renderers: Dict[str, Any]) -> None:
        self.options = options
        self.renderers = renderers
        self._plans: Dict[int, _Plan] = {}
        self._passes = 0

    # -- planning ----------------------------------------------------------------------

    def parts(self, layers: List["BaseLayer"]) -> List[Union["BaseLayer", _Run]]:
        """``layers`` in order, with each run of joinable ones replaced by a :class:`_Run`."""
        self._passes += 1
        if len(layers) < MIN_RUN:
            return layers  # type: ignore[return-value]
        name = layers[0].layer_id
        plan = self._plans.get(name)
        if plan is None or plan.layers != layers or not self._still_holds(plan):
            if plan is not None:
                self._forget(name)
            plan = self._plans[name] = _Plan(layers, self._split(layers))
        plan.last_used = self._passes
        if self._passes % _KEEP_FOR == 0:
            for old in [
                k for k, p in self._plans.items() if p.last_used + _KEEP_FOR < self._passes
            ]:
                self._forget(old)
        return plan.parts

    def _forget(self, name: int) -> None:
        for run in self._plans.pop(name).runs:
            run.release()

    def _still_holds(self, plan: _Plan) -> bool:
        """Whether every run can still be drawn as one, refreshing those whose data moved on."""
        for run in plan.runs:
            states = _STATES[run.kind](run.layers)
            if run.states is not None and _same(states, run.states):
                continue
            key_of = _KEYS[run.kind]
            key = key_of(run.layers[0])
            if key is None or any(key_of(layer) != key for layer in run.layers):
                return False
            run.states = None  # same run, new contents
        return True

    def _split(self, layers: List["BaseLayer"]) -> List[Union["BaseLayer", _Run]]:
        parts: List[Union["BaseLayer", _Run]] = []
        members: List["BaseLayer"] = []
        shared: Optional[tuple] = None

        def close() -> None:
            if shared is not None and len(members) >= MIN_RUN:
                parts.append(_Run(shared[0], list(members)))
            else:
                parts.extend(members)
            members.clear()

        # A line that takes its colour from its place among the layers needs its own call.
        by_rank = bool(getattr(self.options, "line_colormap_enabled", False))
        for layer in layers:
            key_of = _KEYS.get(layer.layer_type)
            key = None if key_of is None else key_of(layer)
            if by_rank and layer.layer_type == "polyline":
                key = None
            if key is None or key != shared:
                close()
                shared = key
            members.append(layer)
        close()
        return parts

    # -- drawing -----------------------------------------------------------------------

    def draw(self, run: _Run, ctx: "RenderContext") -> None:
        if run.kind == "polyline":
            self._draw_lines(run, ctx)
        else:
            self._draw_patches(run, ctx)

    def _take_over(self, run: _Run) -> None:
        """Note the layers as uploaded, and what they held when they were."""
        renderer = self.renderers[run.kind]
        for layer in run.layers:
            if layer.dirty.gpu_dirty:
                if getattr(layer, "_gl", None) is not None:
                    renderer.update_gpu_data(layer, layer._gl)
                layer.dirty.gpu_dirty = False
        run.states = _STATES[run.kind](run.layers)

    def _axis_scales(self) -> tuple:
        options = self.options
        return (
            getattr(options, "axis_scale_x", "linear"),
            getattr(options, "axis_scale_y", "linear"),
            repr(getattr(options, "axis_scale_params_x", None)),
            repr(getattr(options, "axis_scale_params_y", None)),
        )

    def _draw_lines(self, run: _Run, ctx: "RenderContext") -> None:
        scales = self._axis_scales()
        if run.states is None or run.built_for != scales:
            gap = np.full((1, 2), np.nan, dtype=np.float32)
            pieces: List[np.ndarray] = []
            for layer in run.layers:
                pieces += [layer.pts, gap]
            points = np.concatenate(pieces[:-1]).astype(np.float32, copy=False)
            if run.joined is None:
                run.joined = PolylineLayer()
                run.joined.never_reduced = True
            run.joined.pts = points
            run.joined.dirty.gpu_dirty = True
            run.built_for = scales
            self._take_over(run)
        first = run.layers[0]
        run.joined.style = first.style
        run.joined.translation = first.translation
        self.renderers["polyline"].draw(run.joined, ctx)

    def _draw_patches(self, run: _Run, ctx: "RenderContext") -> None:
        renderer = self.renderers["patch"]
        style = run.layers[0].style
        offsets = np.zeros((0, 2), dtype=np.float32)
        if style.outline_enabled:
            offsets = _outline_offsets(float(style.outline_width) * ctx.dpr, solid=True)
        built_for = (self._axis_scales(), offsets.tobytes())
        if run.states is None or run.built_for != built_for:
            positions, colors, counts = patch_corners(run.layers)
            positions = renderer.on_axis_scales(positions)
            columns = [positions, colors]
            if len(offsets):
                columns = list(outlined(positions, colors, counts, offsets))
            self._upload(run, columns)
            run.count = len(columns[0])
            run.outlined = len(offsets) > 0
            run.built_for = built_for
            self._take_over(run)
        renderer.draw_joined(run.layers[0], run.vao, run.count, run.outlined, ctx)

    @staticmethod
    def _upload(run: _Run, columns: List[np.ndarray]) -> None:
        if not run.vao:
            run.vao = int(glGenVertexArrays(1))
        glBindVertexArray(run.vao)
        while len(run.buffers) < len(columns):
            run.buffers.append(int(glGenBuffers(1)))
        for slot, column in enumerate(columns):
            data = np.ascontiguousarray(column, dtype=np.float32)
            glBindBuffer(GL_ARRAY_BUFFER, run.buffers[slot])
            glBufferData(GL_ARRAY_BUFFER, data.nbytes, data, GL_STATIC_DRAW)
            glEnableVertexAttribArray(slot)
            glVertexAttribPointer(slot, data.shape[1], GL_FLOAT, GL_FALSE, 0, C.c_void_p(0))
        glBindVertexArray(0)

    # -- picking -----------------------------------------------------------------------

    def give_buffers(self, layers: Sequence["BaseLayer"]) -> None:
        """Upload every small layer on its own as well, which is how the pick pass draws them."""
        for layer in layers:
            if layer.layer_type not in _KEYS or not layer.style.visible:
                continue
            if getattr(layer, "_gl", None) is not None:
                continue
            empty = layer.pts is None if layer.layer_type == "polyline" else layer.vertices is None
            if empty:
                continue
            renderer = self.renderers[layer.layer_type]
            layer._gl = renderer._create_buffers(layer)
            renderer.update_gpu_data(layer, layer._gl)
