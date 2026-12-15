"""The instanced backend, as a `LocalizationRenderer` the application can use.

Same contract as the other two, so it can be injected in their place and driven
by the same planner, the same controls and the same benchmark harness.

Requires VisPy's ``gl+`` GL backend. napari 0.7 and later select it
themselves, and `selection.select_renderer` does on older napari; to construct
this renderer directly there, call
`napari_storm.napari_particles._napari_compat.enable_instanced_backend()`
first, or construction fails with an explanation rather than a blank viewer.
"""

from __future__ import annotations

from ..core.renderer import Changed, LayerAppearance, LocalizationRenderer
from ._napari_compat import instancing_available
from .instanced_layer import InstancedParticles
from .trace_overlay import TraceOverlay, TracesMixin

__all__ = ["InstancedRenderer"]


class InstancedRenderer(TracesMixin, LocalizationRenderer):
    """Draws each dataset as one instanced quad, and its traces over it."""

    def __init__(self, viewer):
        if not instancing_available():
            raise RuntimeError(
                "instanced rendering needs VisPy's 'gl+' backend, which is not "
                "selected. napari 0.7 and later select it themselves; on older "
                "napari, call napari_storm.napari_particles._napari_compat."
                "enable_instanced_backend() before constructing this renderer. "
                "gl+ needs PyOpenGL."
            )
        self.viewer = viewer
        self._layers = {}
        self._focus = None
        self._closing = set()
        self.on_layer_removed_by_host = None
        viewer.layers.events.removed.connect(self._on_layer_removed)
        self._traces = TraceOverlay(viewer)
        self._pairs = TraceOverlay(viewer, field="pairs")

    # ------------------------------------------------------------------
    # Handles
    # ------------------------------------------------------------------

    def layer(self, dataset_id):
        return self._layers.get(dataset_id)

    def is_open(self, dataset_id):
        return dataset_id in self._layers

    @property
    def layers(self):
        return list(self._layers.values())

    def detach(self):
        try:
            self.viewer.layers.events.removed.disconnect(self._on_layer_removed)
        except (ValueError, TypeError, RuntimeError):
            pass
        self._traces.detach()
        self._pairs.detach()

    def _on_layer_removed(self, event):
        layer = getattr(event, "value", None)
        dataset_id = next(
            (key for key, known in self._layers.items() if known is layer), None
        )
        if dataset_id is None or dataset_id in self._closing:
            return
        self._layers.pop(dataset_id, None)
        layer.close()
        self._traces.close(dataset_id)
        self._pairs.close(dataset_id)
        if self.on_layer_removed_by_host is not None:
            self.on_layer_removed_by_host(dataset_id)

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def open(self, dataset_id, request):
        self.close(dataset_id)
        layer = InstancedParticles(
            request.coords,
            size=request.size,
            sigmas=request.sigmas,
            values=request.values,
            colormap=request.colormap,
            name=request.name,
        )
        layer.add_to_viewer(self.viewer)
        if self._focus is not None:
            layer.set_focus(self._focus)
        self._layers[dataset_id] = layer
        self._traces.open(dataset_id, request)
        self._pairs.open(dataset_id, request)
        return layer

    def update(self, dataset_id, request):
        layer = self._layers.get(dataset_id)
        if layer is None:
            raise KeyError(f"dataset {dataset_id} is not open")
        if not (request.changed & ~(Changed.TRACES | Changed.PAIRS)):
            # Only the overlay differs: the splats are as they were.
            self._traces.update(dataset_id, request)
            self._pairs.update(dataset_id, request)
            return layer
        layer.update_particle_data(
            coords=request.coords,
            size=request.size,
            sigmas=request.sigmas,
            values=request.values,
        )
        layer.visible = True
        # Setting visible makes napari recompute layer order, which re-applies
        # its own blending preset over ours.  Re-assert afterwards, or the
        # splats stop summing and the reconstruction becomes whichever Gaussian
        # was drawn last.
        layer._apply_blend_state()
        self._traces.update(dataset_id, request)
        self._pairs.update(dataset_id, request)
        self._traces.set_shown(dataset_id, True)
        self._pairs.set_shown(dataset_id, True)
        return layer

    supports_focus = True

    def set_focus(self, focus):
        self._focus = focus
        for layer in self._layers.values():
            layer.set_focus(focus)

    def set_visible(self, dataset_id, visible):
        layer = self._layers.get(dataset_id)
        if layer is not None:
            layer.visible = bool(visible)
            self._traces.set_shown(dataset_id, visible)
            self._pairs.set_shown(dataset_id, visible)

    def set_appearance(self, dataset_id, appearance):
        layer = self._layers.get(dataset_id)
        if layer is None:
            raise KeyError(f"dataset {dataset_id} is not open")
        if appearance.colormap is not None:
            layer.colormap = appearance.colormap
        if appearance.opacity is not None:
            layer.opacity = float(appearance.opacity)
        if appearance.contrast_limits is not None:
            layer.contrast_limits = list(appearance.contrast_limits)
        if appearance.summed_contrast is not None:
            layer.summed_contrast = appearance.summed_contrast
        if appearance.color_coded is not None:
            layer.color_coded = appearance.color_coded
        if appearance.visible is not None:
            layer.visible = bool(appearance.visible)
        if appearance.min_size_px is not None:
            layer.min_size_px = appearance.min_size_px
        if appearance.footprint is not None:
            layer.footprint = appearance.footprint
        self._traces.set_appearance(dataset_id, appearance)
        self._pairs.set_appearance(dataset_id, appearance)
        return layer

    def appearance(self, dataset_id):
        layer = self._layers.get(dataset_id)
        if layer is None:
            return None
        return LayerAppearance(
            colormap=layer.colormap,
            opacity=layer.opacity,
            contrast_limits=tuple(layer.contrast_limits),
            visible=layer.visible,
            footprint=layer.footprint,
            min_size_px=layer.min_size_px,
            summed_contrast=layer.summed_contrast,
            color_coded=layer.color_coded,
            **self._traces.appearance_fields(dataset_id),
            **self._pairs.appearance_fields(dataset_id),
        )

    def value_range(self, dataset_id):
        layer = self._layers.get(dataset_id)
        return None if layer is None else tuple(layer.contrast_limits_range)

    def contrast_is_summed(self, dataset_id):
        layer = self._layers.get(dataset_id)
        return layer is not None and layer.contrast_is_summed

    def close(self, dataset_id):
        self._traces.close(dataset_id)
        self._pairs.close(dataset_id)
        layer = self._layers.pop(dataset_id, None)
        if layer is None:
            return
        layer.close()
        self._closing.add(dataset_id)
        try:
            if layer in self.viewer.layers:
                self.viewer.layers.remove(layer)
        finally:
            self._closing.discard(dataset_id)

    def close_all(self):
        for dataset_id in list(self._layers):
            self.close(dataset_id)

    def host_bytes(self, dataset_id):
        layer = self._layers.get(dataset_id)
        if layer is None:
            return 0
        return (
            layer.host_bytes()
            + self._traces.host_bytes(dataset_id)
            + self._pairs.host_bytes(dataset_id)
        )
