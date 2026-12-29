"""OcTap Image3D. SPDX-License-Identifier: GPL-3.0-or-later."""

import bpy
from . import log, panel, properties, image_ops, depth_ops, contour_ops, contour_edit, ai_jobs, ai_ops, background_ops, bake_ops, clipboard_ops, ui_menus
from . import shape_ops, cutout_tool, reference_ai, background_threshold, terrain_ops, body_ops, ground_ops
from . import gpu_policy, cache_cleanup, adaptive_ops, perspective_ops, closure_ops, maintenance_ops, feedback, license_ui

VERSION = (0, 26, 0)
from . import structure_jobs, refine_jobs
from . import asset_ops, appearance_jobs, texture_history, appearance_ui, normal_binding
from . import generation_ui
from . import data_location_ui
from . import install_wizard
from . import optional_install
from . import generate_0250
CLASSES = properties.CLASSES + image_ops.CLASSES + clipboard_ops.CLASSES + depth_ops.CLASSES + contour_ops.CLASSES + contour_edit.CLASSES + ai_ops.CLASSES + background_ops.CLASSES + bake_ops.CLASSES + shape_ops.CLASSES + cutout_tool.CLASSES + reference_ai.CLASSES + background_threshold.CLASSES + ui_menus.CLASSES + panel.CLASSES
_registered = []
CLASSES += terrain_ops.CLASSES + body_ops.CLASSES + ground_ops.CLASSES
CLASSES += cache_cleanup.CLASSES + perspective_ops.CLASSES + closure_ops.CLASSES
CLASSES += maintenance_ops.CLASSES
CLASSES += asset_ops.CLASSES + appearance_jobs.CLASSES + texture_history.CLASSES + appearance_ui.CLASSES
CLASSES += license_ui.CLASSES
CLASSES += generation_ui.CLASSES
CLASSES += data_location_ui.CLASSES
CLASSES += install_wizard.CLASSES
CLASSES += optional_install.CLASSES
CLASSES += structure_jobs.CLASSES + refine_jobs.CLASSES


def register():
    if _registered:
        return
    if not (4, 5, 0) <= bpy.app.version < (5, 4, 0):
        raise RuntimeError("OcTap Image3D requires Blender 4.5–5.3")
    try:
        for cls in CLASSES:
            bpy.utils.register_class(cls)
            _registered.append(cls)
        properties.register_properties()
        generation_ui.register_properties()
        install_wizard.register()
        optional_install.register()
        asset_ops.register()
        normal_binding.register()
        body_ops.register_properties()
        license_ui.register()
        ai_jobs.register()
        adaptive_ops.register()
        cache_cleanup.register()
        clipboard_ops.register_shortcuts()
        cutout_tool.register_tool()
        reference_ai.register_shortcuts()
        gpu_policy.register()
        generate_0250.register()
    except Exception:
        unregister()
        raise
    log.logger().info("Registered version %s in Blender %s", VERSION, bpy.app.version_string)


def unregister():
    generate_0250.unregister()
    install_wizard.unregister()
    optional_install.unregister()
    data_location_ui.unregister()
    generation_ui.unregister_properties()
    normal_binding.unregister()
    asset_ops.unregister()
    license_ui.unregister()
    from .adapters.depth import clear_asset_cache
    clear_asset_cache()
    feedback.unregister()
    adaptive_ops.unregister()
    cache_cleanup.unregister()
    gpu_policy.unregister()
    reference_ai.unregister_shortcuts()
    cutout_tool.unregister_tool()
    clipboard_ops.unregister_shortcuts()
    ai_jobs.unregister()
    background_ops.close_previews()
    contour_edit.cancel_editors()
    body_ops.unregister_properties()
    properties.unregister_properties()
    while _registered:
        bpy.utils.unregister_class(_registered.pop())
    log.close()
