"""Retarget a copied, edited shot to a saved local FK character."""
import json

import numpy as np

from .base_bodies import MODEL_TO_BODY as M, NAMES
from . import previs_cast_fit, previs_deck_contact as deck, previs_height, previs_rigify


def resolve(model, asset_id):
    """Verify the selected asset before copying anything into the scene."""
    from . import my_characters, storage
    catalog = my_characters._index()
    key = catalog.get('default') if model == 'DEFAULT' else asset_id
    if not key:
        raise ValueError('请先在「我的角色」中选择并保存角色')
    item = catalog['items'].get(key)
    path = my_characters._asset_path(key)
    if not item or not path.is_file() or storage.file_hash(path) != item.get('sha256'):
        raise ValueError('本机角色文件缺失或已变更，请重新保存角色')
    if item.get('id') != key or not item.get('collection'):
        raise ValueError('角色记录不完整，请重新保存角色')
    return item, path


def _names(rig):
    if not previs_rigify.generated(rig):
        return NAMES
    mapping = previs_rigify.mapping(rig)
    for side in ('left', 'right'):
        mapping[side+'_palm'] = mapping.get(side+'_middle_1', mapping[side+'_hand'])
    return [mapping.get(name, '') for name in NAMES]


def validate(scene, selected):
    """A prop IK chain needs its original hand and pole. Never sever it in a swap."""
    owned = set()
    pairs = set()
    for rig in selected:
        if rig.library or rig.override_library or rig.get('octap_manual_lock') or rig.get('octap_agent_locked'):
            raise ValueError('人物已锁定或链接到外部文件，无法换角')
        if not all(name in rig.data.bones for name in _names(rig)):
            raise ValueError('预演骨骼不完整，无法重定向动作')
        if any(key.startswith('octap_prop_') for key in rig.keys()) or (
                rig.parent and rig.parent.get('octap_prop_role')):
            raise ValueError('人物已绑定道具，请保留原握持或在生成前指定角色')
        if rig.parent and not rig.parent.get('octap_previs_root'):
            raise ValueError('人物带有外部父级，请先将父级动作烘焙到骨骼')
        parts = list(rig.children_recursive)
        if not parts or any(o.type != 'MESH' or o.find_armature() != rig or o.parent_type == 'BONE'
                            or o.get('octap_prop_role') for o in parts):
            raise ValueError('人物带有独立挂件或缺少蒙皮，无法安全换角')
        owned.update([rig, *parts])
        pairs.add((str(rig.get('octap_previs_shot_id', '')), str(rig['octap_previs_actor'])))
    for obj in scene.objects:
        if obj in owned:
            continue
        sid = str(obj.get('octap_previs_shot_id', ''))
        carriers = {str(obj.get('octap_prop_actor', ''))}
        if 'octap_prop_carriers' in obj:
            try:
                carriers.update(map(str, json.loads(obj['octap_prop_carriers'])))
            except (TypeError, ValueError):
                raise ValueError('无法核实道具握持关系，请保留原角色') from None
        if any((not sid or not shot or sid == shot) and actor in carriers for shot, actor in pairs):
            raise ValueError('人物已绑定道具，请保留原握持或在生成前指定角色')
        constraints = list(obj.constraints)
        if obj.type == 'ARMATURE':
            constraints.extend(c for bone in obj.pose.bones for c in bone.constraints)
        if (any(getattr(c, 'target', None) in owned or getattr(c, 'pole_target', None) in owned
                for c in constraints)
                or any(getattr(mod, 'object', None) in owned for mod in obj.modifiers)):
            raise ValueError('其他物件依赖该人物，无法安全换角')


def exposure(rig, frames):
    """Read the native cut schedule without visiting other shots in the depsgraph."""
    from .compat import action_curves
    ad = rig.animation_data
    if not ad or not ad.action or ad.nla_tracks or ad.drivers or ad.action_influence != 1.:
        return None
    curves = {curve.data_path: curve for curve in action_curves(ad.action, ad.action_slot)
              if not curve.mute and curve.data_path in {'hide_viewport', 'hide_render'}}
    if len(curves) != 2:
        return None
    return [(curves['hide_viewport'].evaluate(f) >= .5, curves['hide_render'].evaluate(f) >= .5)
            for f in frames]


def create(context, item, template, source):
    """Use one shared template in the FULL_COPY, with separate rigs and actions per shot."""
    from . import base_bodies, previs_cast, previs_widgets
    made = previs_cast.make(context, template['armature'], context.scene, pose_chain=True)
    rig = made['armature']
    if not rig.get('octap_custom_character') or not all(name in rig.data.bones for name in NAMES):
        raise ValueError('本机角色骨架不完整，请重新保存角色')
    height = source.get('octap_previs_cast_height', source.get(previs_height.HEIGHT_SCALE))
    if height is None and source.get('octap_custom_character'):
        # Older custom takes predate the height tag. Recover their bind-pose
        # stature in metres, with the same documented limits as generated takes.
        zs = [previs_cast_fit._vertices(obj)[:, 2] for obj in source.children
              if obj.type == 'MESH' and obj.data.vertices and obj.find_armature() == source]
        if zs:
            height = float(np.ptp(np.concatenate(zs))) / base_bodies.starter_height()
    previs_cast_fit.normalize_for_previs(made, height_scale=height or 1.)
    if not rig.get('octap_previs_cast_scale'):
        raise ValueError('本机角色不是独立的静态角色，请重新保存角色')
    rig['octap_local_character'] = item['id']
    rig['octap_generated_custom_cast'] = True
    rig['octap_custom_character'] = item['title']
    previs_widgets.attach(rig)
    return made


def retarget(src, rig, rotations, roots, floor):
    """Match joint axes and preserve the trajectory of the actual shoes or detail anchor."""
    from .previs_block_motion import match_rest_directions
    source = np.array([src.data.bones[n].head_local[:] for n in _names(src)])
    bones = [rig.data.bones[n] for n in NAMES]
    target = np.array([b.head_local[:] for b in bones])
    adapted = match_rest_directions(rotations, target, source, available=[b.use_deform for b in bones])
    source, target = source @ M, target @ M
    adjusted = roots.copy()
    anchor = src.get('octap_previs_detail_anchor')
    if anchor in (12, 20, 21):
        before = deck._positions(rotations, roots, source)
        after = deck._positions(adapted, roots, target)
        adjusted += before[:, anchor] - after[:, anchor]
        rig['octap_previs_detail_anchor'] = anchor
        if 'octap_previs_detail_role' in src:
            rig['octap_previs_detail_role'] = src['octap_previs_detail_role']
    else:
        # Follow the source sole even during jumps. Rigify has no canonical
        # skin-group names, so use anatomical foot anchors in that case.
        old = previs_cast_fit._shoe_probes(src, source)
        new = previs_cast_fit._shoe_probes(rig, target)
        if old and new:
            offset = (previs_cast_fit._low(rotations, source, old)
                      - previs_cast_fit._low(adapted, target, new))
        else:
            offset = floor - deck._positions(adapted, roots, target)[:, [7, 8, 10, 11], 2].min(1)
        if not np.isfinite(offset).all():
            raise ValueError('人物脚底坐标无效，无法换角')
        adjusted[:, 2] += offset
    return adapted, adjusted


def refresh_cameras(scene):
    """FULL_COPY renames camera objects. Keep embedded shot navigation on the new cameras."""
    from . import previs_project
    data = previs_project.load(scene)
    if not data:
        return
    cameras = {marker.frame: marker.camera for marker in scene.timeline_markers if marker.camera}
    for row in data.get('shots', ()):
        camera = cameras.get(scene.frame_start + row['first'])
        if camera:
            row['camera'] = camera.name
    scene[previs_project.KEY] = json.dumps(data, ensure_ascii=False)
