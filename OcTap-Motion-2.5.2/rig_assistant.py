"""Manual web binding with local, non-destructive return-file reception."""
from pathlib import Path
from array import array
import hashlib
import json
import math
import os
import time

from .storage import data_root, read_json, atomic_json, file_hash


def pending_path():
    return data_root()/'rig-return.json'


def source_fingerprint(objects):
    """Read only mesh/rest placement, so later edits defer automatic return import."""
    digest = hashlib.sha256()
    for obj in sorted(objects,key=lambda item:item.name):
        if obj.type != 'MESH':
            raise ValueError('原对象已不再是网格')
        digest.update(json.dumps([obj.name, [list(row) for row in obj.matrix_world]],
                                 ensure_ascii=False,separators=(',',':')).encode('utf-8'))
        coordinates=array('f',[0.])* (len(obj.data.vertices)*3)
        obj.data.vertices.foreach_get('co',coordinates)
        digest.update(coordinates.tobytes())
        indices=array('i',[0])*len(obj.data.loops)
        obj.data.loops.foreach_get('vertex_index',indices)
        digest.update(indices.tobytes())
    return digest.hexdigest()


def cancel(round_trip_id=None):
    pending = read_json(pending_path(), {}) or {}
    if (pending.get('state') not in ('waiting','ready') or
            (round_trip_id is not None and pending.get('id') != round_trip_id)):
        return False
    pending.update(state='cancelled',cancelled_at=time.time())
    atomic_json(pending_path(),pending)
    return True


def begin(context, folder, exported):
    from .licensing import require_authorized
    require_authorized()
    from . import preferences
    selected = [o for o in context.selected_objects if o.type == 'MESH']
    target = context.scene.octap_motion.target
    if not selected and target:
        selected = [o for o in context.scene.objects if o.type == 'MESH' and o.find_armature() == target]
    pending = {'id': Path(folder).name, 'state': 'waiting', 'created_at': time.time(),
               'owner_pid': os.getpid(),
               'scene': context.scene.name, 'scene_file': context.blend_data.filepath,
               'source_names': [o.name for o in selected],
               'source_vertices': sum(len(o.data.vertices) for o in selected),
               'source_fingerprint': source_fingerprint(selected),
               'source_sha256': file_hash(exported), 'exported': str(exported),
               'folder': str(Path(preferences.settings(context).download_folder).resolve())}
    atomic_json(pending_path(), pending)
    return pending


def download_metadata(path, folder):
    """A pending round trip accepts only newly downloaded FBX in its chosen folder."""
    pending = read_json(pending_path(), {}) or {}
    path = Path(path)
    chosen = Path(folder).resolve()
    current = (read_json(data_root()/'settings.json',{}) or {}).get('download_folder')
    created = pending.get('created_at')
    if (not path.is_file() or path.resolve().parent != chosen or
            not isinstance(created,(int,float)) or not math.isfinite(created) or
            (current and Path(current).resolve() != chosen)):
        return {}
    if (pending.get('state') != 'waiting' or path.suffix.lower() != '.fbx' or
            str(chosen).casefold() != str(pending.get('folder', '')).casefold() or
            path.stat().st_mtime < created):
        return {}
    return {'rig_return_id': pending['id'], 'source': 'mixamo', 'title': path.stem}


def validate_return(source, folder, round_trip_id):
    """Run in the serial library worker. No animation required for a bound character."""
    import bpy
    from . import motion, characters
    result = motion.import_character(bpy.context, str(source), image_search=False)
    rigs = [o for o in result['armatures'] if characters.rig_kind(o) == 'MIXAMO']
    if len(rigs) != 1:
        return None
    rig = rigs[0]
    characters.validate_mapping(rig, characters.auto_mapping(rig))
    meshes = [o for o in bpy.context.scene.objects if o.type == 'MESH' and o.find_armature() == rig]
    if not meshes:
        return None
    weighted = 0
    for mesh in meshes:
        groups = {g.index for g in mesh.vertex_groups if g.name in rig.data.bones}
        for vertex in mesh.data.vertices:
            if not all(math.isfinite(v) for v in vertex.co):
                raise ValueError('回导模型包含无效坐标')
            if any(g.group in groups and math.isfinite(g.weight) and g.weight > 0 for g in vertex.groups):
                weighted += 1
    total = sum(len(o.data.vertices) for o in meshes)
    if not total or weighted/total < .95:
        raise ValueError('回导模型权重不完整，请检查下载选项')
    destination = Path(folder)/'bound-character.blend'
    bpy.data.libraries.write(str(destination), set([rig]+meshes), path_remap='ABSOLUTE', fake_user=True)
    return {'ok': True, 'state': 'completed', 'kind': 'rig_return', 'rig_return_id': round_trip_id,
            'character_file': str(destination), 'character_sha256': file_hash(destination),
            'meshes': len(meshes), 'vertices': total, 'weighted_vertices': weighted,
            'source_sha256': file_hash(source), 'assets': [],
            'message': '绑定角色已收到', 'identity_confirmed': False}


def received(result, context):
    """Keep a durable result even if the original scene has since changed."""
    if result.get('kind') != 'rig_return' or not result.get('ok'):
        return False
    pending = read_json(pending_path(), {}) or {}
    if pending.get('id') != result.get('rig_return_id') or pending.get('state') != 'waiting':
        return True
    pending.update(state='ready', result=result)
    atomic_json(pending_path(), pending)
    scene = context.scene
    names = pending.get('source_names', [])
    present = bool(names) and all(name in scene.objects for name in names)
    try:
        unchanged = present and pending.get('source_fingerprint') == source_fingerprint([scene.objects[name] for name in names])
    except (ValueError,ReferenceError):
        unchanged = False
    from . import preferences
    current_folder = str(Path(preferences.settings(context).download_folder).resolve()).casefold()
    same_folder = current_folder == str(pending.get('folder','')).casefold()
    from .licensing import is_authorized
    if not is_authorized():
        scene.octap_motion.status = '绑定角色已收到，激活后可回导'
    elif (scene.name == pending['scene'] and context.blend_data.filepath == pending['scene_file'] and
            pending.get('owner_pid') == os.getpid() and unchanged and same_folder):
        import_ready(context)
    else:
        scene.octap_motion.status = '绑定角色已收到，请点回导角色'
    return True


def import_ready(context):
    from .licensing import require_authorized
    require_authorized()
    import bpy
    pending = read_json(pending_path(), {}) or {}
    result = pending.get('result', {})
    if pending.get('state') != 'ready' or not result:
        raise ValueError('尚未收到绑定角色')
    path = Path(result['character_file'])
    if not path.is_file() or file_hash(path) != result['character_sha256']:
        raise ValueError('回导文件损坏，请重新导出绑定副本')
    with bpy.data.libraries.load(str(path), link=False) as (source, destination):
        destination.objects = source.objects
    objects = [o for o in destination.objects if o]
    rig = next((o for o in objects if o.type == 'ARMATURE'), None)
    if rig is None:
        raise ValueError('回导文件缺少骨架')
    collection = bpy.data.collections.new('OcTap · 绑定回导')
    context.scene.collection.children.link(collection)
    for obj in objects:
        collection.objects.link(obj)
        obj.select_set(False)
    # Do not change the current target, action, selection, or source visibility.
    collection['octap_round_trip_id'] = pending['id']
    collection['octap_source_sha256'] = pending['source_sha256']
    collection['octap_return_sha256'] = result['source_sha256']
    collection['octap_identity_confirmed'] = False
    pending.update(state='imported', collection=collection.name, rig=rig.name)
    atomic_json(pending_path(), pending)
    context.scene.octap_motion.status = '角色已回导；核对模型后测试变形'
    return rig
