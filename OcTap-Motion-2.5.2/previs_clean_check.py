"""Read-only checks shared by the live export dialog and the snapshot worker."""
import json
import os
from pathlib import Path

import bpy


_PREVIEWS = (
    'octap_previs_transaction', 'octap_previs_replacement', 'octap_blockout_transaction',
    'octap_agent_animation_preview', 'octap_agent_camera_preview', 'octap_agent_prop_preview',
    'octap_agent_actor_range_preview', 'octap_agent_cast_color_preview', 'octap_agent_seat_preview',
    'octap_agent_screen_parts_preview', 'octap_agent_recovered_person_preview', 'octap_agent_scene_restore',
)


def check_preview():
    for scene in bpy.data.scenes:
        settings = getattr(scene, 'octap_motion', None)
        shots = getattr(scene, 'octap_motion_shots', None)
        if (getattr(settings, 'preview_active', False) or getattr(shots, 'preview', '') or
                any(scene.get(key) for key in _PREVIEWS) or
                any(o.type == 'ARMATURE' and o.get('octap_preview_backup') for o in scene.objects)):
            raise ValueError(f'请先采用或取消「{scene.name}」中的预览，再导出纯净工程')


def _record(value):
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except ValueError:
            return {}
    return value if hasattr(value, 'get') else {}


def _absolute(value, owner, original_dir=None):
    if isinstance(value, str) and value.strip():
        # Blender remaps FILE_PATH fields when taking a snapshot. Paths inside
        # JSON and custom properties are still relative to the author's file.
        start = str(original_dir) if original_dir is not None else None
        return Path(bpy.path.abspath(value, start=start, library=owner.library)).resolve()


def source_paths(original_dir=None):
    paths = set()
    manifests = set()
    for scene in bpy.data.scenes:
        settings = getattr(scene, 'octap_motion', None)
        shots = getattr(scene, 'octap_motion_shots', None)
        for field in ('video_path', 'reference_video_path', 'render_reference_original', 'render_reference_override'):
            value = getattr(settings, field, '')
            paths.add(_absolute(value, scene))
            if original_dir and value.startswith('//'):
                paths.add(_absolute(value, scene, original_dir))
        for key in ('last_video_reference_json', 'generated_metadata_json', 'preview_reference_json'):
            data = _record(getattr(settings, key, ''))
            paths.add(_absolute(data.get('reference_video_path'), scene, original_dir))
        embedded = _record(scene.get('octap_previs_project'))
        paths.add(_absolute(embedded.get('source'), scene, original_dir))
        # Older projects may only hold a path to their result manifest.
        for value in (scene.get('octap_previs_result', ''), getattr(shots, 'previs_result', '')):
            if not isinstance(value, str) or not value:
                continue
            path = _absolute(value, scene, original_dir)
            if path and path.suffix.lower() == '.json' and path not in manifests:
                manifests.add(path)
                try:
                    data = _record(path.read_text(encoding='utf-8-sig'))
                except (OSError, UnicodeError):
                    continue
                paths.add(_absolute(data.get('source'), scene, original_dir))
    paths.discard(None)
    return paths


def source_uses(original_dir=None):
    """Report intentional native uses, including retained but unplaced media."""
    paths = source_paths(original_dir)
    if not paths:
        return []
    uses = set()
    for scene in bpy.data.scenes:
        if scene.sequence_editor:
            for strip in scene.sequence_editor.strips_all:
                if strip.type == 'MOVIE' and _absolute(strip.filepath, scene) in paths:
                    uses.add('视频剪辑')
                elif strip.type == 'IMAGE':
                    if any(_absolute(os.path.join(strip.directory, e.filename), scene) in paths for e in strip.elements):
                        uses.add('图像剪辑')
                elif strip.type == 'SOUND' and strip.sound and _absolute(strip.sound.filepath, strip.sound) in paths:
                    uses.add('声音')
    for collection, label in ((bpy.data.movieclips, '影片剪辑'), (bpy.data.images, '图像'),
                              (bpy.data.sounds, '声音')):
        for data in collection:
            if not (data.users or data.use_fake_user or data.asset_data):
                continue
            if _absolute(data.filepath, data) not in paths:
                continue
            categories = set()
            for owner in bpy.data.user_map(subset={data}).get(data, ()):
                if isinstance(owner, bpy.types.Scene) or getattr(owner, 'bl_idname', '') == 'CompositorNodeTree':
                    tree = getattr(owner, 'compositing_node_group', None) or getattr(owner, 'node_tree', None) or owner
                    if any(getattr(node, 'image', None) == data or getattr(node, 'clip', None) == data
                           for node in getattr(tree, 'nodes', ())):
                        categories.add('合成')
                elif isinstance(owner, (bpy.types.Material, bpy.types.Texture, bpy.types.World)) or \
                        getattr(owner, 'bl_idname', '') == 'ShaderNodeTree':
                    categories.add('贴图')
            uses.update(categories or {label})
    return sorted(uses)
