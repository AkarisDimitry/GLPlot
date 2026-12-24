from __future__ import annotations

import functools
import inspect
import math
from enum import Flag, auto
from typing import TYPE_CHECKING, Any, Dict, Iterable, List, Optional, Tuple

import numpy as np

if TYPE_CHECKING:
    from ..engine import GPULinePlot
    from ..core.layers import BaseLayer

from ..renderers.axis import AxisRenderer
from ..renderers.batch import LayerBatcher
from ..renderers.fractal import FractalRenderer
from ..renderers.geometry3d import Geometry3DRenderer
from ..renderers.line_family import LineFamilyRenderer
from ..renderers.patch import PatchRenderer
from ..renderers.polyline import PolylineRenderer
from ..renderers.scatter import ScatterRenderer
from ..renderers.text import TextRenderer


def _takes_id_norm(draw: Any) -> bool:
    """Whether a renderer's ``draw`` accepts ``id_norm`` (its place in the scene's colormap)."""
    return _function_takes_id_norm(getattr(draw, "__func__", draw))


@functools.lru_cache(maxsize=64)
def _function_takes_id_norm(function: Any) -> bool:
    # Reading a signature costs more than issuing the draw call it precedes, and this is asked
    # once per layer per frame. Keyed by function: there are as many answers as renderers.
    return "id_norm" in inspect.signature(function).parameters


class LayerCapability(Flag):
    """Flags defining what a layer can participate in."""

    NONE = 0
    EXACT = auto()  # Can be rendered in the main pass
    DENSITY = auto()  # Can be rendered in the density pass
    PICKING = auto()  # Can be rendered in the picking pass
    EXPORT = auto()  # Can be exported to image
    OVERLAY = auto()  # Is an overlay (HUD-like)


_UNSPECIFIED = object()


class RendererManager:
    """
    Orchestrates the rendering of layers, sorting by z-order,
    and dispatching to specialized primitive renderers.
    """

    #: Joins runs of small layers into one draw call; None until there is a GL context.
    batcher: Optional[LayerBatcher] = None

    def __init__(self, plot: GPULinePlot) -> None:
        self.plot = plot
        self.options = plot.options

        # Capability-based renderer registration
        # Map: layer_type -> renderer instance
        self.renderers: Dict[str, Any] = {}

        # Performance cache
        self._sorted_layers: List[BaseLayer] = []
        self._last_scene_hash: int = 0

    def initialize(self) -> None:
        """Initialize all registered primitive renderers."""
        self.renderers["line_family"] = LineFamilyRenderer(self.options)
        self.renderers["polyline"] = PolylineRenderer(self.options)
        self.renderers["scatter"] = ScatterRenderer(self.options)
        self.renderers["patch"] = PatchRenderer(self.options)
        self.renderers["text"] = TextRenderer(self.options)
        self.renderers["axis"] = AxisRenderer(self.options)
        geometry3d = Geometry3DRenderer(self.options)
        # ``geometry3d`` is ``Layer3D``'s own default ``layer_type``, so a layer built by
        # constructing one directly had no renderer registered and silently drew nothing.
        self.renderers["geometry3d"] = geometry3d
        self.renderers["scatter3d"] = geometry3d
        # ``surface3d`` was already accepted by ``datasets._LAYER_BINDINGS`` but never
        # routed here, which made it the one 3D layer type the editor could bind and the
        # renderer could not draw.
        self.renderers["surface3d"] = geometry3d
        self.renderers["mesh3d"] = geometry3d
        self.renderers["wireframe3d"] = geometry3d
        self.renderers["bars3d"] = geometry3d
        self.renderers["volume3d"] = geometry3d
        # The GPU escape-time field (Mandelbrot / Julia). A view-driven layer: its pixels
        # are computed per screen fragment every frame, so it re-detailes as the camera
        # zooms. See ``renderers/fractal.py``.
        self.renderers["fractal"] = FractalRenderer(self.options)
        # A new one with every context, like the renderers: its buffers live there.
        self.batcher = LayerBatcher(self.options, self.renderers)
        initialized = set()
        for renderer in self.renderers.values():
            if id(renderer) in initialized:
                continue
            initialized.add(id(renderer))
            renderer.initialize()

    def filter_layers(
        self, layers: Iterable[BaseLayer], capability: LayerCapability
    ) -> List[BaseLayer]:
        """
        Filter and sort layers based on visibility and capability.
        This fulfils the Phase 2 Capability Filtering requirement.
        """
        # 1. Filter by visibility and capability metadata
        # (In V1, we assume all layers support EXACT/EXPORT unless specified)
        # Default to EXACT | EXPORT | DENSITY if not specified. Answered once for all the layers
        # that do not say: combining and testing enum flags is slow enough to show per layer.
        by_default = capability in (
            LayerCapability.EXACT | LayerCapability.EXPORT | LayerCapability.DENSITY
        )
        eligible = []
        for layer in layers:
            if not layer.style.visible:
                continue
            caps = layer.metadata.get("capabilities", _UNSPECIFIED)
            if by_default if caps is _UNSPECIFIED else capability in caps:
                eligible.append(layer)

        # 2. Sort by zorder, maintaining stable insertion order for ties
        return sorted(eligible, key=lambda layer: layer.style.zorder)

    def draw_density(
        self,
        layers: List[BaseLayer],
        context: Any,
        target_fbo: int = 0,
        target_size: Optional[Tuple[int, int]] = None,
        target_viewport: Optional[Tuple[int, int, int, int]] = None,
    ) -> None:
        """Modular DENSITY pass render loop."""
        sorted_layers = self.filter_layers(layers, LayerCapability.DENSITY)
        tint = self.density_tint_active(sorted_layers)

        # 1. Prepare the density manager for accumulation
        target = self.plot.density_renderer.accum_target
        self.plot.density_renderer.begin_accum()

        # 2. Accumulate each layer (with context override for the density surface size)
        old_w, old_h = context.fb_width, context.fb_height
        context.fb_width, context.fb_height = target.width, target.height

        try:
            for layer in sorted_layers:
                renderer = self.renderers.get(layer.layer_type)
                if renderer and hasattr(renderer, "draw_density"):
                    renderer.draw_density(layer, context)
        finally:
            context.fb_width, context.fb_height = old_w, old_h

        # 3. Resolve to the target FBO
        self.plot.density_renderer.resolve(
            target_fbo=target_fbo,
            target_size=target_size,
            target_viewport=target_viewport,
            tint=tint,
        )

    @staticmethod
    def density_tint_active(layers: Iterable[BaseLayer]) -> bool:
        """Whether this density pass should be painted in the layers' own colours.

        On when any participating layer was given a colour *by the caller* --
        ``scatter(color=...)``, ``scatter(c=...)``, ``plot(color=...)``. That is the whole
        rule, and it is deliberately about what was asked for rather than about what colour
        came out: every layer ends up with a colour (a cycle colour, or scatter's default
        black), so "has colours" is true of everything and would tint every density plot
        ever made -- including the ones whose layers are black, which would paint the image
        in black on black.

        A layer that inherited its colour from the cycle therefore keeps the colormap, and
        so do the bulk verbs (``plot_lines`` and friends) where the heatmap *is* the point
        and the colours are usually a flat fill chosen to weigh every line the same.
        """
        return any(layer.metadata.get("explicit_color") for layer in layers)

    def draw_exact(self, layers: List[BaseLayer], context: Any) -> None:
        """Main EXACT pass render loop."""
        sorted_layers = self.filter_layers(layers, LayerCapability.EXACT)

        # Separate system overlay layers so they render in the correct order:
        #   1. floor3d  — behind all data (semi-transparent floor plane)
        #   2. data     — user geometry
        #   3. overlays — 3D layers with style.depth_test=False, drawn without depth
        #                 testing, so they must come after everything they sit on top of
        #   4. axis3d   — bounding-box wireframe always on top
        from ..core.layers import Layer3D

        floor_layers: List[BaseLayer] = []
        axis_layers: List[BaseLayer] = []
        overlay_layers: List[BaseLayer] = []
        data_layers: List[BaseLayer] = []
        # Pre-count types for colourmap normalisation (data layers only)
        type_totals: Dict[str, int] = {}
        for layer in sorted_layers:
            artist = layer.metadata.get("artist")
            if artist == "floor3d":
                floor_layers.append(layer)
            elif artist == "axis3d":
                axis_layers.append(layer)
            elif isinstance(layer, Layer3D) and not layer.style.depth_test:
                overlay_layers.append(layer)
            else:
                data_layers.append(layer)
                type_totals[layer.layer_type] = type_totals.get(layer.layer_type, 0) + 1
        data_layers = self._order_by_opacity(data_layers)

        def _draw_batch(batch: list) -> None:
            type_counters = {}
            for layer in batch if self.batcher is None else self.batcher.parts(batch):
                if not hasattr(layer, "layer_type"):  # a run of layers that draw as one
                    self.batcher.draw(layer, context)
                    counted = type_counters.get(layer.kind, 0)
                    type_counters[layer.kind] = counted + len(layer.layers)
                    continue
                total = type_totals.get(layer.layer_type, 1)
                current = type_counters.get(layer.layer_type, 0)
                id_norm = float(current) / float(max(1, total - 1)) if total > 1 else 0.5
                self._dispatch_draw(layer, context, id_norm=id_norm)
                type_counters[layer.layer_type] = current + 1

        _draw_batch(floor_layers)
        _draw_batch(data_layers)
        _draw_batch(overlay_layers)
        _draw_batch(axis_layers)

    @staticmethod
    def _order_by_opacity(layers: List[BaseLayer]) -> List[BaseLayer]:
        """Draw opaque **3D** layers before translucent ones, order-stable within each group.

        A translucent layer can only blend against what is *already in the framebuffer*, so
        declaration order decided whether transparency worked at all. The nebula gallery
        example is exactly that: ``volume3d`` is declared before its ``scatter3d`` probes, so
        the cloud went down first and the opaque probes then painted over it -- and where the
        cloud's own depth writes had claimed a pixel first (see ``renderers/geometry3d.py``),
        the probes behind it vanished instead. Opaque first means the depth buffer is already
        filled when the cloud draws: fragments genuinely behind the probes are rejected, the
        rest blend over them, and both layers read as being in the same space.

        2D layers are untouched -- for them ``zorder`` *is* the contract and there is no depth
        test to arbitrate anything -- so a batch with no 3D layer is returned unchanged and
        every 2D plot renders bit-for-bit as before.
        """
        from ..core.layers import Layer3D
        from ..renderers.geometry3d import is_translucent

        if not any(isinstance(layer, Layer3D) for layer in layers):
            return layers
        opaque = [
            layer for layer in layers if not (isinstance(layer, Layer3D) and is_translucent(layer))
        ]
        translucent = [
            layer for layer in layers if isinstance(layer, Layer3D) and is_translucent(layer)
        ]
        return opaque + translucent

    def draw_axes(self, axis_manager: Any, context: Any) -> None:
        """Draw the coordinate framework."""
        self.renderers["axis"].draw(axis_manager, context)

    def _dispatch_draw(self, layer: BaseLayer, context: Any, id_norm: float = 0.0) -> None:
        """Internal dispatcher for primitive types."""
        renderer = self.renderers.get(layer.layer_type)
        if renderer:
            if _takes_id_norm(renderer.draw):
                renderer.draw(layer, context, id_norm=id_norm)
            else:
                renderer.draw(layer, context)
        else:
            # Fallback for Phase 0-2: legacy bridge handles drawing
            pass

    def get_bounds(self, layers: List[BaseLayer]) -> Optional[Tuple[float, float, float, float]]:
        """Calculate collective bounds of all layers contributing to autoscale."""
        xmin, xmax, ymin, ymax = float("inf"), float("-inf"), float("inf"), float("-inf")
        found = False

        for layer in layers:
            # Autoscale policy: visible layers + no semantic guide lines
            if not layer.style.visible:
                continue

            # Policy check: does this layer type participate in autoscale?
            # V1 NON-GOAL: Text and guide lines (axvline) don't count by default
            is_guide = layer.layer_type in ["semantic_line", "semantic_span", "text"]
            if is_guide:
                continue

            b = layer.get_intrinsic_bounds()
            if b:
                if not all(map(math.isfinite, b)):
                    continue
                tx, ty = layer.translation
                # A layer on a twin axis is in the *other* axis' scale: a ``twinx`` layer
                # shares x but its y must not stretch the host's y range (and vice versa).
                twin = layer.metadata.get("twin_axis")
                if twin != "x":
                    xmin = min(xmin, b[0] + tx)
                    xmax = max(xmax, b[1] + tx)
                if twin != "y":
                    ymin = min(ymin, b[2] + ty)
                    ymax = max(ymax, b[3] + ty)
                found = True

        if not found:
            return None
        # A panel whose only data is on a twin has nothing of its own on the other axis.
        if xmin == float("inf"):
            xmin, xmax = 0.0, 1.0
        if ymin == float("inf"):
            ymin, ymax = 0.0, 1.0

        return (xmin, xmax, ymin, ymax)

    def get_positive_min(self, layers: List[BaseLayer], axis: int) -> Optional[float]:
        """The smallest positive coordinate along ``axis`` (0 = x, 1 = y) of the layers
        :meth:`get_bounds` counts, or None: where a log axis has to start when the data
        reach zero -- a bar's baseline -- and the raw minimum has no logarithm."""
        best = float("inf")
        for layer in layers:
            if not layer.style.visible:
                continue
            if layer.layer_type in ["semantic_line", "semantic_span", "text"]:
                continue
            if layer.metadata.get("twin_axis") == ("y" if axis == 1 else "x"):
                continue
            data = getattr(layer, "pts", None)
            if data is None:
                data = getattr(layer, "vertices", None)
            if data is None:
                continue
            values = np.asarray(data, dtype=float)
            if values.ndim != 2 or values.shape[1] <= axis or not values.size:
                continue
            column = values[:, axis] + float(layer.translation[axis])
            column = column[np.isfinite(column) & (column > 0.0)]
            if column.size:
                best = min(best, float(column.min()))
        return best if best < float("inf") else None
