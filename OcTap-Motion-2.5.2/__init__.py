"""OcTap Motion Blender add-on."""

__version__ = '2.5.2'
# Capture code provenance when Blender loads the add-on, before a later install.
from . import version_guard


def register():
    import bpy
    from . import license_ui
    from . import properties, preferences, operators, library_actions, ui, jobs, video_info, binding_tools, workflow_tools, scene_actions, resource_browser, target_sync
    for cls in license_ui.CLASSES:
        bpy.utils.register_class(cls)
    license_ui.register()
    properties.register()
    from . import video_people
    video_people.register()
    from . import shot_timeline
    shot_timeline.register()
    from . import my_characters, game_export
    my_characters.register()
    game_export.register()
    from . import blockout_scene, agent_connection, agent_animation
    blockout_scene.register()
    agent_connection.register()
    agent_animation.register()
    from . import motion_bricks_ui
    motion_bricks_ui.register()
    from . import previs_replace
    previs_replace.register()
    from . import text_generation
    text_generation.register()
    from . import motion_path
    motion_path.register()
    preferences.register()
    preferences.initialize_library()
    operators.register()
    library_actions.register()
    binding_tools.register()
    workflow_tools.register()
    scene_actions.register()
    resource_browser.register()
    target_sync.register()
    ui.register()
    from . import previs_reference_view
    previs_reference_view.register()
    video_info.register()
    jobs.register()


def unregister():
    import bpy
    from . import license_ui
    from . import jobs, properties, preferences, operators, library_actions, ui, video_info, binding_tools, workflow_tools, scene_actions, resource_browser, target_sync
    license_ui.unregister()
    from . import previs_reference_view
    previs_reference_view.unregister()
    from . import previs_replace
    previs_replace.unregister()
    from . import blockout_scene, agent_connection, agent_animation
    from . import motion_bricks_ui
    motion_bricks_ui.unregister()
    agent_animation.unregister()
    agent_connection.unregister()
    blockout_scene.unregister()
    video_info.unregister()
    jobs.unregister()
    target_sync.unregister()
    ui.unregister()
    resource_browser.unregister()
    scene_actions.unregister()
    workflow_tools.unregister()
    binding_tools.unregister()
    library_actions.unregister()
    operators.unregister()
    preferences.unregister()
    from . import motion_path
    motion_path.unregister()
    from . import text_generation
    text_generation.unregister()
    from . import video_people
    video_people.unregister()
    from . import shot_timeline
    from . import my_characters, game_export
    game_export.unregister()
    my_characters.unregister()
    shot_timeline.unregister()
    properties.unregister()
    for cls in reversed(license_ui.CLASSES):
        bpy.utils.unregister_class(cls)
