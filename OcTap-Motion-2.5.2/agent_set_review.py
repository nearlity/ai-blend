"""Expose the visible source landmarks and the actual editable set to the shot reviewer."""
import hashlib
import json

import numpy as np

from . import set_parts


_ALIASES = {
    'bookshelf': 'furniture.shelf', 'bookshelves': 'furniture.shelf', 'shelves': 'furniture.shelf',
    'shelving': 'furniture.shelf', 'display rack': 'furniture.shelf', 'video shelf': 'furniture.shelf',
    'glass door': 'furniture.door', 'doorway': 'furniture.door', 'windows': 'furniture.window',
    'office desk': 'furniture.desk', 'writing desk': 'furniture.desk',
    'car': 'vehicle', 'cars': 'vehicle', 'parked car': 'vehicle', 'automobile': 'vehicle',
}


def _candidate_ids(landmark):
    query = _ALIASES.get(landmark.casefold(), landmark)
    return [part['id'] for part in set_parts.search(query)] if 0 < len(query) <= 128 else []


def _assigned_shots(obj):
    raw = obj.get('octap_set_views')
    if raw:
        try:
            views = json.loads(raw) if isinstance(raw, str) else list(raw)
            if isinstance(views, list):
                return [str(v) for v in views]
        except (TypeError, ValueError):
            pass
    owner = obj.get('octap_blockout_shot') or obj.get('octap_previs_shot_id')
    return [str(owner)] if owner else []


def inspect(scene, continuity, shot_id):
    """Assignment and geometry indicate where to look. They cannot prove what's visible on camera."""
    from .agent_scene_mesh import _geometry_revision
    plan = continuity or {}
    shot_id = str(shot_id)
    views = plan.get('views') or ()
    place = next((v.get('place') for v in views if str(v.get('shot')) == shot_id), None)
    observations = (plan.get('performance_candidates') or {}).get('shots') or ()
    observed = next((v for v in observations if str(v.get('shot')) == shot_id), {})
    labels = [v.strip() for v in ((observed.get('layout') or {}).get('landmarks') or ())
              if isinstance(v, str) and v.strip()]
    assigned, available = [], []
    primitive_count = 0
    fingerprints = []
    mesh_ids = {}
    for obj in scene.objects:
        if obj.type != 'MESH':
            continue
        asset = obj.get('octap_set_asset') or ''
        part = obj.get('octap_scene_part_kind') or ''
        fallback = obj.get('octap_scene_part_fallback') or ''
        if not (asset or part or fallback or obj.get('octap_blockout_id')):
            continue
        shots = _assigned_shots(obj)
        if shot_id not in shots and not (place and obj.get('octap_scene_place') == place):
            continue
        if obj.users_collection and all(c.hide_render for c in obj.users_collection):
            continue
        if obj.data.get('octap_restored_box'):
            fallback, part = part or fallback, ''
        if shot_id in shots:
            mesh = obj.data
            if mesh not in mesh_ids:
                indices = np.empty(len(mesh.polygons), dtype=np.int32)
                mesh.polygons.foreach_get('material_index', indices)
                mesh_ids[mesh] = (_geometry_revision(mesh), hashlib.sha256(indices.tobytes()).hexdigest())
            colors = [list(slot.material.diffuse_color) if slot.material else None for slot in obj.material_slots]
            fingerprints.append([asset, part, fallback, obj.get('octap_blockout_id',''), *mesh_ids[mesh], colors])
        if not (asset or part or fallback):
            primitive_count += int(shot_id in shots)
            continue
        row = dict(object=obj.name, physical_asset=asset, library_part=part, fallback_part=fallback,
                   mesh=obj.data.name, assigned_shots=shots, faces=len(obj.data.polygons))
        (assigned if shot_id in shots else available).append(row)
    installed = {r['library_part'] for r in assigned if r['library_part']}
    suggested = []
    for label in dict.fromkeys(labels):
        candidates = _candidate_ids(label)
        present = [i for i in candidates if i in installed]
        suggested.append(dict(label=label, candidate_ids=candidates, matching_installed_parts=present,
                              next_step=('verify_shape_and_missing_details' if present else
                                         'reuse_or_place_library_part' if candidates else
                                         'inspect_reference_then_model_if_visible')))
    encoded = sorted(json.dumps(row,ensure_ascii=False,separators=(',',':')) for row in fingerprints)
    return dict(place=place, source_observation_frames=list(observed.get('frames') or ()),
                source_landmarks=suggested, assigned_assets=assigned, same_place_assets=available,
                other_assigned_proxies=primitive_count, image_verification='required',
                mesh_material_sha256=hashlib.sha256(json.dumps(encoded).encode()).hexdigest() if encoded else None,
                fingerprint_scope='assigned set meshes, face material indices and viewport material colors; verify placement, visibility and appearance in camera',
                fallback_model_tool='motion_build_scene_meshes', reuse_tool='motion_register_scene_views',
                place_library_tool='motion_place_set_part')
