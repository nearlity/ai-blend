"""Build one native Action asset request in an isolated background Blender."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys
import traceback


def _cancelled(folder):
    if any((folder / name).exists() for name in ('cancel', 'cancel.request', 'cancel.flag')):
        raise InterruptedError('已暂停入库')


def _source_kind(request, frame_count):
    kind = request['metadata'].get('source', 'file')
    return 'pose' if kind == 'video' and frame_count == 1 else kind


def has_motion(arrays):
    """Reject FBX placeholder takes whose key times only repeat a static pose."""
    import numpy as np
    quaternions = arrays['delta_world_quat']
    difference = np.minimum(np.linalg.norm(quaternions-quaternions[0],axis=-1),
                            np.linalg.norm(quaternions+quaternions[0],axis=-1))
    return bool(np.max(difference) > 1e-6 or
                np.max(np.abs(arrays['root_position_m']-arrays['root_position_m'][0])) > 1e-6)


def static_pose(metadata, arrays):
    """Admit a proven constant source take as one pose, never fake animation.

    This is only used by explicit asset_kind=pose import requests. Existing
    short assets and all ordinary/video imports keep their original samples.
    """
    import copy
    if has_motion(arrays):
        raise ValueError('此来源包含运动，不能作为静态姿势折帧')
    reference = {'reference_positions_m', 'reference_world_quat', 'reference_valid'}
    pose = {key: value.copy() if key in reference else value[:1].copy()
            for key, value in arrays.items()}
    pose['timestamps_s'][0] = 0
    meta = copy.deepcopy(metadata)
    timing = meta['timing']
    timing.update(sampling='single', fps_num=None, fps_den=None)
    if 'source_frames' in timing:
        timing['source_frames'] = timing['source_frames'][:1]
    meta.setdefault('processing', {})['static_pose'] = {
        'source_frame_count': len(arrays['timestamps_s']), 'acceptance': 'constant_take_1e-6'}
    return meta, pose


def canonical_rig(arrays):
    """A lightweight Mixamo-named reference, using Motion v1 reference frames."""
    import bpy
    from mathutils import Quaternion, Vector
    from .motion_asset import JOINTS, PARENTS
    names = {'hips':'Hips','spine':'Spine','chest':'Spine1','upper_chest':'Spine2','neck':'Neck','head':'Head'}
    for side in ('left','right'):
        prefix = side.title()
        for semantic, name in {'shoulder':'Shoulder','upper_arm':'Arm','forearm':'ForeArm','hand':'Hand',
                               'thigh':'UpLeg','shin':'Leg','foot':'Foot','toe':'ToeBase'}.items():
            names[side+'_'+semantic] = prefix+name
        for finger in ('thumb','index','middle','ring','pinky'):
            for segment in range(1,4):
                names[f'{side}_{finger}_{segment}'] = f'{prefix}Hand{finger.title()}{segment}'
    data = bpy.data.armatures.new('OcTap Reference')
    rig = bpy.data.objects.new('OcTap Reference', data)
    bpy.context.scene.collection.objects.link(rig)
    bpy.context.view_layer.objects.active = rig
    rig.select_set(True)
    bpy.ops.object.mode_set(mode='EDIT')
    for index, key in enumerate(JOINTS):
        if not arrays['reference_valid'][index]:
            continue
        bone = data.edit_bones.new('mixamorig:'+names[key])
        head = Vector(arrays['reference_positions_m'][index])
        orientation = Quaternion(arrays['reference_world_quat'][index].tolist())
        children = [j for j, p in enumerate(PARENTS) if p == index and arrays['reference_valid'][j]]
        length = (Vector(arrays['reference_positions_m'][children[0]])-head).length if children else .05
        bone.head = head
        bone.tail = head + orientation @ Vector((0, max(.01, length), 0))
        bone.matrix = orientation.to_matrix().to_4x4()
        bone.head = head
        bone.tail = head + orientation @ Vector((0, max(.01, length), 0))
        if PARENTS[index] >= 0:
            parent_name = 'mixamorig:'+names[JOINTS[PARENTS[index]]]
            bone.parent = data.edit_bones.get(parent_name)
            bone.use_connect = False
    bpy.ops.object.mode_set(mode='OBJECT')
    return rig


def _normalize_mixamo(rig, actions):
    import bpy
    from .motion_asset_blender import action_curves
    bare = _mixamo_source(rig)
    renames = {b.name: 'mixamorig:'+b.name.split(':')[-1].removeprefix('mixamorig')
               for b in rig.data.bones if bare or b.name.lower().startswith('mixamorig')}
    if len(set(renames.values())) != len(renames):
        raise ValueError('骨骼名称冲突，请先整理副本')
    paths = []
    for action in actions:
        for slot in action.slots:
            for curve in action_curves(action, slot):
                paths.append((curve, curve.data_path))
    for old, new in renames.items():
        rig.data.bones[old].name = new
    for curve, path in paths:
        for old, new in renames.items():
            path = path.replace('pose.bones["'+bpy.utils.escape_identifier(old)+'"]',
                                'pose.bones["'+bpy.utils.escape_identifier(new)+'"]')
        curve.data_path = path
    return renames


def _mixamo_source(rig):
    """Accept standard older exports without requiring a namespace prefix."""
    names = {b.name.split(':')[-1].lower().removeprefix('mixamorig') for b in rig.data.bones}
    return {'hips','spine','head','leftarm','rightarm','leftforearm','rightforearm',
            'lefthand','righthand','leftupleg','rightupleg','leftleg','rightleg',
            'leftfoot','rightfoot'}.issubset(names)


def _takes(result, mixamo_only=False, *, allow_static=False):
    import re
    from . import characters
    from .motion_asset_blender import action_curves
    candidates = []
    for rig in result['armatures']:
        if mixamo_only and not _mixamo_source(rig):
            continue
        try:
            mapping = characters.validate_mapping(rig, characters.auto_mapping(rig))
        except ValueError:
            continue
        for action in result['actions']:
            for slot in action.slots:
                curves = list(action_curves(action, slot))
                bone_names = set()
                key_times = []
                for curve in curves:
                    match = re.match(r'pose\.bones\["((?:\\.|[^"\\])*)"\]', curve.data_path)
                    if match:
                        # Blender identifiers use JSON-style escaping.
                        try:
                            bone_names.add(json.loads('"'+match.group(1)+'"'))
                        except ValueError:
                            continue
                        key_times.extend(p.co.x for p in curve.keyframe_points)
                if bone_names and bone_names.issubset(rig.pose.bones.keys()) and key_times:
                    if mixamo_only and not allow_static and len(set(key_times)) < 2:
                        continue
                    candidates.append((rig, action, slot, mapping))
    return candidates


def _embed_thumbnail(action, destination):
    import bpy
    import numpy as np
    image = bpy.data.images.load(str(destination), check_existing=False)
    try:
        preview = action.preview_ensure()
        preview.image_size = image.size[:]
        pixels = np.empty(len(image.pixels), dtype=np.float32)
        image.pixels.foreach_get(pixels)
        preview.image_pixels_float = pixels
    finally:
        bpy.data.images.remove(image)


def _thumbnail(rig, action, slot, mapping, arrays, metadata, destination, character_snapshot=None,
               *, thumbnail_character=None, registry_path=None):
    import bpy
    import numpy as np
    from mathutils import Vector
    from . import motion
    from . import character_thumbnail
    choice = character_thumbnail.character_choice(thumbnail_character or ('CURRENT' if character_snapshot else 'X_BOT'))
    resolved = {'choice':choice, 'resolved':choice, 'fallback_reason':''}
    if choice in {'X_BOT', 'Y_BOT'}:
        info, resolved = character_thumbnail.render_motion(metadata, arrays, destination,
            character=choice, registry_path=registry_path)
        if info:
            _embed_thumbnail(action, destination)
            return info
    if character_snapshot and choice == 'CURRENT':
        info = (character_thumbnail.render_model(character_snapshot,metadata,arrays,destination)
                if character_snapshot.get('kind')=='animated_character' else
                character_thumbnail.render(character_snapshot, destination))
        info.update(character='CURRENT', fallback_reason='')
        _embed_thumbnail(action, destination)
        return info
    scene = bpy.context.scene
    rig.animation_data_create().action = action
    rig.animation_data.action_slot = slot
    rig.animation_data.use_nla = False
    best = character_thumbnail.best_sample(arrays)
    frames = metadata.get('timing', {}).get('source_frames')
    frame = float(frames[best]) if frames and not action.get('octap_reference_baked') else float(action.frame_range[0] + arrays['timestamps_s'][best]*30)
    scene.frame_set(math.floor(frame), subframe=frame % 1)
    bpy.context.view_layer.update()
    # An imported FBX can already carry its character. Newly saved current-scene
    # actions supply a portable snapshot instead; both use actual model geometry.
    import uuid
    snapshot = (character_thumbnail.capture(bpy.context, rig,
        destination.parent/('c-'+uuid.uuid4().hex[:12])) if choice == 'CURRENT' else None)
    if snapshot:
        info = character_thumbnail.render(snapshot, destination)
        _embed_thumbnail(action, destination)
        return info
    axes = motion._rig_axes(rig, mapping).inverted()
    points = {key: axes @ (rig.matrix_world @ rig.pose.bones[name].matrix.translation) for key, name in mapping.items()}
    for obj in scene.objects:
        if obj.type == 'MESH':
            obj.hide_render = True
    created = []
    scale = max((points['head']-(points['left_foot']+points['right_foot'])*.5).length, .1)
    radius = scale*.025

    def ball(point, size):
        bpy.ops.mesh.primitive_uv_sphere_add(segments=12, ring_count=8, radius=size, location=point)
        obj = bpy.context.object
        obj.color = (.55,.55,.55,1)
        created.append(obj)
        for face in obj.data.polygons:
            face.use_smooth = True

    def capsule(a,b,size):
        direction = b-a
        if direction.length < 1e-6:
            return
        bpy.ops.mesh.primitive_cylinder_add(vertices=12, radius=size, depth=direction.length, location=(a+b)*.5)
        obj = bpy.context.object
        obj.rotation_euler = direction.to_track_quat('Z','Y').to_euler()
        obj.color = (.55,.55,.55,1)
        created.append(obj)
        ball(a,size)
        ball(b,size)

    chains = [('hips','spine','chest','upper_chest','neck','head'),
              ('upper_chest','left_shoulder','left_upper_arm','left_forearm','left_hand'),
              ('upper_chest','right_shoulder','right_upper_arm','right_forearm','right_hand'),
              ('hips','left_thigh','left_shin','left_foot','left_toe'),
              ('hips','right_thigh','right_shin','right_foot','right_toe')]
    for chain in chains:
        available = [name for name in chain if name in points]
        for a,b in zip(available,available[1:]):
            capsule(points[a],points[b],radius*(1.7 if a in ('hips','spine','chest') and b not in ('left_thigh','right_thigh') else 1))
    ball(points['head'] + Vector((0,0,scale*.035)), scale*.07)
    center = sum((points[key] for key in ('hips','head','left_foot','right_foot')), Vector())/4
    bounds = [point for key,point in points.items() if key in mapping and not any(f in key for f in ('thumb','index','middle','ring','pinky'))]
    low = Vector([min(p[i] for p in bounds) for i in range(3)])
    high = Vector([max(p[i] for p in bounds) for i in range(3)])
    center = (low+high)*.5
    bpy.ops.object.camera_add(location=center+Vector((scale*.5,-scale*2.8,scale*.25)))
    camera = bpy.context.object
    created.append(camera)
    camera.rotation_euler = (center-camera.location).to_track_quat('-Z','Y').to_euler()
    camera.data.type = 'ORTHO'
    camera.data.ortho_scale = max(high.x-low.x,high.z-low.z,scale*.6)*1.35
    scene.camera = camera
    scene.render.resolution_x = scene.render.resolution_y = 256
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = 'PNG'
    scene.render.film_transparent = False
    scene.render.filepath = str(destination)
    scene.render.engine = 'BLENDER_WORKBENCH'
    scene.display.shading.light = 'STUDIO'
    scene.display.shading.color_type = 'OBJECT'
    scene.display.shading.background_type = 'WORLD'
    scene.display.shading.show_shadows = True
    scene.display.shading.show_cavity = True
    scene.world.color = (.08,.08,.08)
    scene.view_settings.view_transform = 'Standard'
    try:
        bpy.ops.render.render(write_still=True)
    except RuntimeError:
        scene.render.engine = 'CYCLES'
        scene.cycles.device = 'CPU'
        scene.cycles.samples = 8
        scene.world.use_nodes = True
        background = next(node for node in scene.world.node_tree.nodes if node.type == 'BACKGROUND')
        background.inputs['Color'].default_value = (.5,.5,.5,1)
        bpy.ops.render.render(write_still=True)
    _embed_thumbnail(action, destination)
    for obj in created:
        bpy.data.objects.remove(obj, do_unlink=True)
    return {'frame': frame, 'sample':best, 'size': [256,256], 'renderer': scene.render.engine,
            'source':'reference_skeleton', 'character':'MANNEQUIN',
            'requested_character':choice,
            'fallback_reason':resolved.get('fallback_reason') or
                ('当前角色没有可见网格' if choice == 'CURRENT' else '')}


def _write_one(base, request, rig, action, slot, mapping, metadata, arrays, take_key, take_count, stage, folder):
    import bpy
    from . import asset_library, motion_asset
    from .storage import file_hash
    _cancelled(folder)
    rebuilding = request['metadata'].get('rebuild_asset_id')
    identity = rebuilding or asset_library.asset_identity(request['id'], take_key, take_count)
    try:
        existing = asset_library.get_asset(identity, base)
        if existing['available'] and not rebuilding:
            return existing
    except KeyError:
        pass
    # Private work paths must not repeat the 64-byte identity at every level:
    # Windows can otherwise fail before an otherwise valid portable root saves.
    # mkdtemp allocates a collision-free folder for each take; public IDs stay full.
    import tempfile
    entry = Path(tempfile.mkdtemp(prefix='a-', dir=stage))
    motion_dir = motion_asset.write_asset(entry / 'motion', metadata, arrays)
    stored_meta, _ = motion_asset.read_asset(motion_dir)
    motion_hash = hashlib.sha256((file_hash(motion_dir/'motion.json')+stored_meta['npz_sha256']).encode()).hexdigest()
    count = len(arrays['timestamps_s'])
    kind = _source_kind(request, count)
    asset_kind = str(request['metadata'].get('asset_kind') or ('pose' if kind == 'pose' or count == 1 else 'motion'))
    title = request['title'] if take_count == 1 or request['metadata'].get('rebuild_asset_id') else request['title']+' · '+take_key
    if kind in ('video', 'pose') and not rebuilding:
        title = asset_library._unique_title(title, identity, asset_library.list_assets(root=base))
    action.name = title
    stored_action_name = action.name  # Blender limits ID names by UTF-8 bytes.
    action.asset_mark()
    action.asset_data.author = 'OcTap'
    action.asset_data.description = f'{count} 帧 · {kind}'
    action.asset_data.catalog_id = asset_library.catalog(kind)['id']
    in_place = bool(max((float(arrays['root_position_m'][:,i].max()-arrays['root_position_m'][:,i].min()) for i in (0,1))) < .02)
    classification = None
    if not rebuilding and (kind == 'mixamo' or request['metadata'].get('source_category') or request['metadata'].get('provider')):
        from .bulk_import import classify_motion
        classification = classify_motion(title, metadata, arrays, source_metadata=request['metadata'])
        action.asset_data.catalog_id = asset_library.ensure_motion_catalog(classification['category'], base)
        classified_in_place = classification['metadata']['classification'].get('in_place')
        if classified_in_place is not None:
            in_place = bool(classified_in_place)
    if asset_kind == 'pose' and asset_library.native_root(base) != base and not request['metadata'].get('save_catalog'):
        action.asset_data.catalog_id = asset_library.ensure_resource_catalog('Poses', base, display_path='姿势')
    if request['metadata'].get('save_catalog'):
        action.asset_data.catalog_id = asset_library.resolve_save_catalog(
            request['metadata']['save_catalog'], base, create=True)['id']
    tags = list(dict.fromkeys(['OcTap Motion', kind, '原地' if in_place else '位移',
                              '姿势' if count == 1 else '短动作' if count <= 150 else '长动作']+request['metadata'].get('tags', [])))
    if classification:
        tags = list(dict.fromkeys(tags+classification['tags']))
    if request['metadata'].get('has_fingers') and '手指' not in tags:
        tags.append('手指')
    for tag in tags:
        action.asset_data.tags.new(tag, skip_if_exists=True)
    action['octap_asset_id'] = identity
    action['octap_source_sha256'] = request['source_sha256']
    action['octap_source_type'] = kind
    action['octap_asset_kind'] = asset_kind
    action['octap_motion_path'] = '.octap/motion/'+motion_hash
    action['octap_motion_sha256'] = motion_hash
    action['octap_motion_npz_sha256'] = stored_meta['npz_sha256']
    action['octap_motion_json_sha256'] = file_hash(motion_dir/'motion.json')
    action['octap_frame_count'] = count
    action['octap_source_fps'] = float(metadata['timing'].get('source_fps') or
                                       (metadata['timing'].get('fps_num') or 30)/(metadata['timing'].get('fps_den') or 1))
    action['octap_in_place'] = in_place
    action['octap_writer_version'] = bpy.app.version_string
    action['octap_take_key'] = take_key
    action.use_fake_user = True
    thumbnail = entry / 'preview.png'
    thumb_info = _thumbnail(rig,action,slot,mapping,arrays,metadata,thumbnail,
                            request['metadata'].get('character_thumbnail'),
                            thumbnail_character=request['metadata'].get('thumbnail_character','X_BOT'),
                            registry_path=request['metadata'].get('thumbnail_registry_path'))
    _cancelled(folder)
    rig.data.show_bone_custom_shapes = False
    for bone in rig.pose.bones:
        bone.custom_shape = None
    rig.animation_data_create().action = action
    rig.animation_data.action_slot = slot
    rig.animation_data.use_nla = False
    for track in list(rig.animation_data.nla_tracks):
        rig.animation_data.nla_tracks.remove(track)
    # Reference armature only: meshes, materials and other imported takes are not roots.
    pending = entry / 'asset.blend'
    from .native_blend import write_library
    write_library(pending, {rig,action})
    with bpy.data.libraries.load(str(pending), link=False) as (source,target):
        if stored_action_name not in source.actions:
            raise ValueError('资产写入后缺少动作')
        target.actions = [stored_action_name]
    check = target.actions[0]
    if check is None or check.get('octap_asset_id') != identity or not check.asset_data:
        raise ValueError('资产回读校验失败')
    if tuple(check.preview_ensure().image_size) != (256,256):
        raise ValueError('资产缩略图未保存')
    bpy.data.actions.remove(check)
    _cancelled(folder)
    public_metadata = dict(request['metadata'])
    public_metadata['title'] = title
    public_metadata['asset_kind'] = asset_kind
    public_metadata.pop('motion_asset',None)
    public_metadata.pop('rebuild_asset_id',None)
    public_metadata.pop('rebuild',None)
    # A thumbnail is embedded and published; private job geometry is not an
    # ongoing dependency of the portable asset or its public metadata.
    public_metadata.pop('character_thumbnail',None)
    public_metadata.pop('thumbnail_registry_path',None)
    if classification:
        public_metadata.update(classification['metadata'])
    if kind == 'mixamo':
        public_metadata.setdefault('mixamo_web_settings', 'unknown')
    record = {'id':identity,'title':title,'source':kind,'asset_kind':asset_kind,'source_sha256':request['source_sha256'],
              'source_file':request.get('source_file',''),'tags':tags,'favorite':bool(request['metadata'].get('favorite',False)),
              'metadata':public_metadata,'take_key':take_key,'take_count':take_count,
              'fps':30.0 if action.get('octap_reference_baked') else action['octap_source_fps'],'duration':float(arrays['timestamps_s'][-1]),
              'frame_start':float(action.frame_range[0]),'frame_end':float(action.frame_range[1]),
              'frame_count':count,'in_place':bool(action['octap_in_place']),
              'writer_version':bpy.app.version_string,'action_name':stored_action_name,'reference_name':rig.name,
              'thumbnail_info':thumb_info,'validation':'native_action_and_motion_v1'}
    if classification:
        record['category'] = classification['category']
    return asset_library.publish(pending,record,motion_dir,thumbnail,base,replace_existing=bool(rebuilding))


def _rename_one(base, request, stage, folder):
    """Change only native Action identity text; keep curves, rig and preview."""
    import bpy
    from . import asset_library
    from .storage import file_hash
    entry = asset_library.get_asset(request['asset_id'], root=base)
    title = asset_library.clean_title(request['title'])
    if entry['title'] == title and entry.get('action_name') == title:
        return entry  # Recovery after a committed rename whose queue result was lost.
    if not entry['available'] or entry['blend_sha256'] != request['expected_blend_sha256']:
        raise ValueError('资产已变化，请刷新后重试')
    with bpy.data.libraries.load(entry['cache_path'], link=False) as (source, destination):
        destination.objects = source.objects
        destination.actions = source.actions
    objects = [obj for obj in destination.objects if obj]
    actions = [action for action in destination.actions if action]
    matches = [action for action in actions if action.get('octap_asset_id') == entry['id'] and action.asset_data]
    if len(matches) != 1:
        raise ValueError('资产动作标识不唯一，未重命名')
    action = matches[0]
    original_preview = tuple(action.preview_ensure().image_size)
    action.name = title
    if action.name != title:
        raise ValueError('动作名称发生截断或冲突，未重命名')
    pending = stage/'rename.blend'
    from .native_blend import write_library
    write_library(pending, set(objects+actions))
    _cancelled(folder)
    with bpy.data.libraries.load(str(pending), link=False) as (source, destination):
        if title not in source.actions:
            raise ValueError('重命名回读校验失败')
        destination.actions = [title]
    check = destination.actions[0]
    if (check is None or check.get('octap_asset_id') != entry['id'] or not check.asset_data
            or tuple(check.preview_ensure().image_size) != original_preview):
        raise ValueError('重命名回读丢失资产信息')
    bpy.data.actions.remove(check)
    _cancelled(folder)
    if file_hash(entry['cache_path']) != request['expected_blend_sha256']:
        raise ValueError('资产已变化，请刷新后重试')
    return asset_library.commit_rename(entry['id'],title,pending,request['expected_blend_sha256'],
                                      action_name=title,root=base)


def _stage_reference(value, base, stage):
    """Find saved absolute/portable references before deleting private work."""
    if isinstance(value, dict):
        return any(_stage_reference(item, base, stage) for item in value.values())
    if isinstance(value, (list, tuple)):
        return any(_stage_reference(item, base, stage) for item in value)
    if not isinstance(value, str):
        return False
    normalized = value.replace('\\', '/').casefold().rstrip('/')
    for prefix in (stage.as_posix().casefold(), stage.relative_to(base).as_posix().casefold()):
        if normalized == prefix or normalized.startswith(prefix+'/'):
            return True
    return False


def _cleanup_stage(base, stage, published):
    """Delete only this successful worker's direct staging child after QA.

    Legacy roots and failed workers are retained. Recovery journals and saved
    queue/index references must not depend on the directory being removed.
    """
    import shutil
    from . import asset_library
    from .storage import read_json
    base = Path(base).resolve()
    candidate = Path(stage)
    boundary = asset_library._inside(base, '.octap/staging')
    if candidate.is_symlink() or candidate.resolve().parent != boundary:
        raise ValueError('暂存清理路径越界')
    stage = candidate.resolve()
    if asset_library.native_root(base) == base:
        return False  # Do not clean staging in the old/former active library.
    if not published:
        return False
    with asset_library._lock(base):
        doc = asset_library._index(base)
        for result in published:
            record = doc['assets'].get(result['id'])
            if record is None or not asset_library._public(record, base, verify=True)['available']:
                raise ValueError('已发布资产未通过校验，保留暂存')
        references = [doc, read_json(base/'.octap/queue.json', {})]
        references.extend(item for _p, _s, item, _d, _ds in asset_library._transactions(base))
        if any(_stage_reference(value, base, stage) for value in references):
            raise ValueError('暂存仍有恢复引用，已保留')
        shutil.rmtree(stage)
    return True


def run(job_path):
    from . import asset_library
    from .storage import read_json
    job_path = Path(job_path)
    folder = job_path.parent
    job = read_json(job_path, {})
    base = asset_library.root(job['library_root'])
    _cancelled(folder)
    boundary = asset_library._inside(base, '.octap/staging')
    boundary.mkdir(parents=True, exist_ok=True)
    stage = boundary/folder.name
    stage.mkdir(parents=False, exist_ok=False)  # This invocation alone owns it.
    result = _run(job, folder, base, stage)
    if result.get('ok') and result.get('state') == 'completed':
        try:
            result['staging_removed'] = _cleanup_stage(base, stage, result.get('assets', []))
        except (OSError, ValueError, KeyError) as exc:
            # A committed asset is still successful; retain work for diagnosis.
            result.update(staging_removed=False, staging_retained_reason=str(exc))
    return result


def _run(job, folder, base, stage):
    import bpy
    import addon_utils
    from . import asset_library, motion, motion_asset, motion_asset_blender, characters
    from .storage import atomic_json, file_hash
    request = job['request']
    _cancelled(folder)
    if request.get('operation') == 'rename':
        entry = _rename_one(base, request, stage, folder)
        return {'ok':True,'state':'completed','request_id':request['id'],'assets':[entry],
                'operation':'rename','message':'动作已重命名'}
    asset_library.ensure_catalogs(base)
    atomic_json(folder/'progress.json', {'stage':'import','message':'整理动作资产','progress':.1})
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj,do_unlink=True)
    scene = bpy.context.scene
    scene.render.fps, scene.render.fps_base = 30,1
    assets = []
    if request['metadata'].get('rebuild_asset_id'):
        entry = asset_library.get_asset(request['metadata']['rebuild_asset_id'],base)
        if not entry['available']:
            raise ValueError('资产已损坏，请从原文件重新入库')
        with bpy.data.libraries.load(entry['cache_path'],link=False) as (source,target):
            target.objects = source.objects
        rig = next((obj for obj in target.objects if obj and obj.type == 'ARMATURE'),None)
        if rig is None or not rig.animation_data or not rig.animation_data.action:
            raise ValueError('资产缺少参考骨架')
        for obj in target.objects:
            if obj:
                bpy.context.scene.collection.objects.link(obj)
        action = rig.animation_data.action
        slot = rig.animation_data.action_slot
        metadata, arrays = motion_asset.read_asset(entry['metadata']['motion_asset'])
        mapping = characters.auto_mapping(rig)
        request['title'] = entry['title']
        assets.append(_write_one(base,request,rig,action,slot,mapping,metadata,arrays,
                                 entry.get('take_key','rebuild'),entry.get('take_count',1),stage,folder))
    elif request.get('motion_path'):
        metadata, arrays = motion_asset.read_asset(base/request['motion_path'])
        rig = canonical_rig(arrays)
        mapping = characters.auto_mapping(rig)
        action = motion_asset_blender.apply_asset(bpy.context,rig,metadata,arrays,mapping=mapping,
                    name=request['title'],root_policy='PRESERVE',target_fps=30,settings={'smooth':0,'foot_lock':False})
        action['octap_reference_baked'] = True
        slot = action.slots[0]
        assets.append(_write_one(base,request,rig,action,slot,mapping,metadata,arrays,
                                 'generated',1,stage,folder))
    else:
        source_path = base/request['source_file']
        if file_hash(source_path) != request['source_sha256']:
            raise ValueError('源文件校验失败')
        if source_path.suffix.lower() == '.blend':
            bpy.ops.wm.open_mainfile(filepath=str(source_path),load_ui=False)
            rig = bpy.data.objects.get(request['metadata'].get('target',''))
            action = bpy.data.actions.get(request['metadata'].get('action_name',''))
            if not rig or not action:
                raise ValueError('动作快照缺少角色或动作')
            result = {'armatures':[rig],'actions':[action]}
        else:
            if source_path.suffix.lower() == '.fbx':
                addon_utils.enable('io_scene_fbx',default_set=False)
            if request['metadata'].get('rig_return_id'):
                from .rig_assistant import validate_return
                returned = validate_return(source_path, folder, request['metadata']['rig_return_id'])
                if returned:
                    return dict(returned, request_id=request['id'])
                # A normal animation download may arrive while binding is pending.
                for obj in list(bpy.data.objects):
                    bpy.data.objects.remove(obj, do_unlink=True)
            result = motion.import_character(bpy.context,str(source_path), image_search=False)
        mixamo_only = request['metadata'].get('source') == 'mixamo' and request['metadata'].get('require_mixamo', True)
        pose_request = request['metadata'].get('asset_kind') == 'pose'
        candidates = _takes(result,mixamo_only,allow_static=pose_request)
        if not candidates:
            return {'ok':False,'state':'skipped','request_id':request['id'],'assets':[],
                    'message':'未找到可用的 Mixamo 动作' if request['metadata'].get('source') == 'mixamo' else '文件没有可用动作'}
        mixamo_rigs = {item[0] for item in candidates if _mixamo_source(item[0])}
        if mixamo_rigs:
            renames = {}
            for rig in mixamo_rigs:
                renames[rig.name] = {a:b for a,b in _normalize_mixamo(rig,result['actions']).items() if a != b}
            request['metadata']['namespace_renames'] = renames
            candidates = _takes(result,mixamo_only,allow_static=pose_request)
        # Stable keys are taken before assigning human-readable asset titles.
        tasks = [(rig,action,slot,mapping,rig.name+'/'+action.name+'/'+slot.identifier)
                 for rig,action,slot,mapping in candidates]
        for index,(rig,action,slot,mapping,key) in enumerate(tasks):
            _cancelled(folder)
            atomic_json(folder/'progress.json', {'stage':'asset','message':f'入库 {index+1}/{len(tasks)}',
                        'progress':.2+.7*index/len(tasks)})
            tolerance = motion_asset_blender.TRANSLATION_NOISE_M
            try:
                # Older Mixamo FBX exports contain a few micrometers of conversion
                # noise on non-root translation channels. Preserve the original
                # Action, while allowing at most 0.01 mm in its rigid v1 adapter.
                if _mixamo_source(rig):
                    motion_asset_blender.TRANSLATION_NOISE_M = 1e-5
                metadata, arrays = motion_asset_blender.export_action_asset(bpy.context,rig,action,mapping,
                            slot_identifier=slot.identifier,source={'sha256':request['source_sha256'],'type':request['metadata'].get('source','file')})
            finally:
                motion_asset_blender.TRANSLATION_NOISE_M = tolerance
            if pose_request:
                metadata, arrays = static_pose(metadata, arrays)
            elif request['metadata'].get('source') not in ('pose','custom','video') and not has_motion(arrays):
                continue
            if pose_request or request['metadata'].get('source') == 'custom':
                rig = canonical_rig(arrays)
                mapping = characters.auto_mapping(rig)
                action = motion_asset_blender.apply_asset(bpy.context,rig,metadata,arrays,mapping=mapping,
                            name=request['title'],root_policy='PRESERVE',target_fps=30,settings={'smooth':0,'foot_lock':False})
                action['octap_reference_baked'] = True
                slot = action.slots[0]
            assets.append(_write_one(base,request,rig,action,slot,mapping,metadata,arrays,key,len(tasks),stage,folder))
    if not assets:
        return {'ok':False,'state':'skipped','request_id':request['id'],'assets':[],
                'message':'只有静态姿势，未包含动作'}
    return {'ok':True,'state':'completed','request_id':request['id'],'assets':assets,
            'message':f'已入库 {len(assets)} 个动作'}


def main(argv=None):
    import faulthandler
    faulthandler.enable()
    faulthandler.dump_traceback_later(60, repeat=True)
    from .storage import atomic_json, read_json
    parser = argparse.ArgumentParser()
    parser.add_argument('--job',required=True)
    args = parser.parse_args(argv)
    try:
        from .version_guard import validate
        validate(read_json(args.job, {}))
        from .runtime import wait_runtime
        with wait_runtime('asset_library', Path(args.job).parent):
            result = run(args.job)
        code = 0
    except InterruptedError as exc:
        result = {'ok':False,'state':'cancelled','message':str(exc),'assets':[]}
        code = 0
    except Exception as exc:
        traceback.print_exc()
        result = {'ok':False,'state':'failed','message':str(exc),'assets':[]}
        code = 1
    atomic_json(Path(args.job).parent/'result.json',result)
    faulthandler.cancel_dump_traceback_later()
    if code:
        raise RuntimeError(result['message'])


if __name__ == '__main__':
    sys.dont_write_bytecode = True
    sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
    __package__ = Path(__file__).resolve().parent.name
    main(sys.argv[sys.argv.index('--')+1:] if '--' in sys.argv else None)
