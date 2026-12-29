"""Portable, evaluated character geometry for a saved Action's thumbnail.

Capture only reads the current evaluated pose. It never changes the scene frame,
selection, Action, or original mesh/material datablocks. A small NPZ snapshot
lets the Blender 4.5 asset writer render a character saved from newer Blender.
"""
from pathlib import Path


CHARACTER_CHOICES = ('X_BOT', 'Y_BOT', 'CURRENT', 'MANNEQUIN')
_worker_characters = {}


def character_choice(value='X_BOT'):
    value = str(value or 'X_BOT').upper()
    if value not in CHARACTER_CHOICES:
        raise ValueError('未知缩略图角色')
    return value


def best_sample(arrays):
    """Select the greatest mean body rotation, without changing source data."""
    import numpy as np
    quat = np.asarray(arrays['delta_world_quat'])
    if quat.ndim != 3 or quat.shape[0] < 1 or quat.shape[-1] != 4:
        raise ValueError('缩略图动作采样无效')
    valid = np.asarray(arrays.get('rotation_valid', np.ones(quat.shape[:2], dtype=bool)))[:, :22]
    angles = 2*np.arccos(np.clip(np.abs(quat[:, :22, 0]), 0, 1))
    score = np.sum(angles*valid, axis=1)/np.maximum(np.sum(valid, axis=1), 1)
    return int(np.argmax(score))


def resolve_character(value='X_BOT', *, registry_path=None):
    """Pure preflight: missing external resources produce an explicit fallback."""
    value = character_choice(value)
    if value not in {'X_BOT', 'Y_BOT'}:
        return {'choice':value, 'resolved':value, 'fallback_reason':''}
    from . import default_characters
    try:
        record = default_characters.resolve(value, registry_path=registry_path)
        return dict(record, choice=value, resolved=value, fallback_reason='')
    except (OSError, ValueError) as exc:
        return {'choice':value, 'resolved':'MANNEQUIN', 'fallback_reason':str(exc)}


def render_motion(metadata, arrays, destination, *, character='X_BOT', registry_path=None):
    """Adapt Motion onto a worker-only starter character and render its best pose.

    Returns None plus a reason for an explicit mannequin fallback. No source
    Action is assigned or edited. A cached worker character avoids FBX imports
    for every member of a thumbnail batch; it is never written to the asset.
    """
    import bpy
    import math
    from . import characters, motion, motion_asset_blender
    resolved = resolve_character(character, registry_path=registry_path)
    if resolved['resolved'] not in {'X_BOT', 'Y_BOT'}:
        return None, resolved
    key = resolved['path'], resolved['sha256']
    loaded = _worker_characters.get(key)
    try:
        alive = loaded and bpy.data.objects.get(loaded['armature'].name) is loaded['armature']
    except ReferenceError:
        alive = False
    if not alive:
        loaded = motion.import_character(bpy.context, resolved['path'], image_search=False)
        if loaded.get('armature') is None:
            return None, dict(resolved, resolved='MANNEQUIN', fallback_reason='默认角色缺少骨架')
        _worker_characters[key] = loaded
    rig = loaded['armature']
    scene = bpy.context.scene
    old_frame = scene.frame_current, scene.frame_subframe
    original = motion.capture_animation(rig)
    action = None
    try:
        mapping = characters.validate_mapping(rig, characters.auto_mapping(rig))
        action = motion_asset_blender.apply_asset(bpy.context, rig, metadata, arrays,
            mapping=mapping, name='OcTap Thumbnail Temporary', root_policy='PRESERVE',
            start_frame=1., target_fps=30., settings={'smooth':0., 'foot_lock':False})
        rig.animation_data_create().action = action
        rig.animation_data.action_slot = action.slots[0]
        rig.animation_data.use_nla = False
        row = best_sample(arrays)
        frame = 1.+float(arrays['timestamps_s'][row])*30.
        scene.frame_set(math.floor(frame), subframe=frame % 1.)
        bpy.context.view_layer.update()
        import uuid
        snapshot = capture(bpy.context, rig, Path(destination).parent/('c-'+uuid.uuid4().hex[:12]))
        if not snapshot:
            return None, dict(resolved, resolved='MANNEQUIN', fallback_reason='默认角色没有可见网格')
        info = render(snapshot, destination)
        info.update(source='motion_character', character=resolved['choice'], sample=row,
                    frame=frame, fallback_reason='')
        return info, resolved
    finally:
        motion.restore_animation(rig, original)
        scene.frame_set(old_frame[0], subframe=old_frame[1])
        if action is not None:
            bpy.data.actions.remove(action)


def capture_motion(context, target, metadata, arrays, directory):
    """Freeze CURRENT at the best Motion pose, restoring all foreground state."""
    import bpy
    import math
    from . import characters, motion, motion_asset_blender
    scene = context.scene
    state = motion.capture_animation(target)
    frame = scene.frame_current, scene.frame_subframe
    selection = list(context.selected_objects)
    active = context.view_layer.objects.active
    action = None
    try:
        action = motion_asset_blender.apply_asset(context, target, metadata, arrays,
            mapping=characters.auto_mapping(target), name='OcTap Thumbnail Temporary',
            root_policy='PRESERVE', start_frame=1., target_fps=30.,
            settings={'smooth':0., 'foot_lock':False})
        target.animation_data_create().action = action
        target.animation_data.action_slot = action.slots[0]
        target.animation_data.use_nla = False
        best = best_sample(arrays)
        sample_frame = 1.+float(arrays['timestamps_s'][best])*30.
        scene.frame_set(math.floor(sample_frame), subframe=sample_frame % 1.)
        context.view_layer.update()
        descriptor = capture(context, target, directory)
        if descriptor:
            descriptor['sample'] = best
        return descriptor
    finally:
        motion.restore_animation(target, state)
        scene.frame_set(frame[0], subframe=frame[1])
        for obj in context.selected_objects:
            obj.select_set(False)
        for obj in selection:
            obj.select_set(True)
        context.view_layer.objects.active = active
        if action is not None:
            bpy.data.actions.remove(action)


def capture_model(context, target, directory):
    """Private animated thumbnail template for later file/batch import."""
    import bpy
    from .render_template import character_meshes
    from . import characters
    from .storage import file_hash
    meshes=[obj for obj in character_meshes(context.scene,target) if not obj.hide_render]
    if not meshes:return None
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    path=directory/'character.blend'
    bpy.data.libraries.write(str(path),set([target]+meshes),fake_user=True,compress=False)
    s=getattr(context.scene,'octap_motion',None)
    mapping=({row.canonical:row.bone for row in s.mappings if row.bone}
             if s and s.target==target else characters.auto_mapping(target))
    return {'kind':'animated_character','path':str(path),'sha256':file_hash(path),
            'target':target.name,'mapping':mapping}


def render_model(descriptor, metadata, arrays, destination):
    import bpy
    import uuid
    from . import motion_asset_blender
    from .storage import file_hash
    path=Path(descriptor['path'])
    if file_hash(path)!=descriptor['sha256']:raise ValueError('当前缩略图角色快照校验失败')
    with bpy.data.libraries.load(str(path),link=False) as (source,target):target.objects=source.objects
    objects=[obj for obj in target.objects if obj]
    rigs=[obj for obj in objects if obj.type=='ARMATURE']
    rig=next((obj for obj in rigs if obj.name.startswith(descriptor['target'])),None)
    # Appending may renumber Blender ID suffixes when the original is still
    # loaded; a template with one armature has unambiguous ownership.
    if rig is None and len(rigs)==1:rig=rigs[0]
    if rig is None:raise ValueError('缩略图角色快照缺少骨架')
    previous=bpy.context.scene.frame_current;subframe=bpy.context.scene.frame_subframe
    action=None
    try:
        for obj in objects:
            if obj.name not in bpy.context.scene.objects:bpy.context.scene.collection.objects.link(obj)
            obj.hide_render=False;obj.hide_set(False)
        action=motion_asset_blender.apply_asset(bpy.context,rig,metadata,arrays,mapping=descriptor['mapping'],
            name='OcTap thumbnail current',root_policy='RECENTER',settings={'smooth':0,'foot_lock':False})
        sample=best_sample(arrays)
        frame=float(action.frame_range[0])+float(arrays['timestamps_s'][sample])*bpy.context.scene.render.fps
        bpy.context.scene.frame_set(int(frame),subframe=frame%1);bpy.context.view_layer.update()
        snapshot=capture(bpy.context,rig,Path(destination).parent/('m-'+uuid.uuid4().hex[:8]))
        info=render(snapshot,destination)
        info.update(source='motion_character',character='CURRENT',sample=sample,fallback_reason='')
        return info
    finally:
        bpy.context.scene.frame_set(previous,subframe=subframe)
        for obj in objects:
            if obj.name in bpy.data.objects:bpy.data.objects.remove(obj,do_unlink=True)
        if action and action.users==0:bpy.data.actions.remove(action)


def framing(vertices):
    """Fit all vertices in a square, three-quarter orthographic view."""
    import numpy as np
    points = np.asarray(vertices, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3 or not len(points) or not np.isfinite(points).all():
        raise ValueError('角色缩略图几何无效')
    low, high = points.min(axis=0), points.max(axis=0)
    span = float(np.max(high-low))
    if span < 1e-8:
        raise ValueError('角色缩略图范围为空')
    direction = np.array([.3, -1., .16])
    direction /= np.linalg.norm(direction)
    right = np.cross(-direction, [0., 0., 1.])
    right /= np.linalg.norm(right)
    up = np.cross(right, -direction)
    center = (low+high)*.5
    x, y = (points-center) @ right, (points-center) @ up
    center += right*(x.min()+x.max())*.5 + up*(y.min()+y.max())*.5
    return {'center':center.tolist(), 'direction':direction.tolist(),
            'distance':span*3., 'ortho_scale':max(float(np.ptp(x)),float(np.ptp(y)),1e-4)*1.18}


def _material_color(material, fallback):
    color = list(material.diffuse_color) if material else list(fallback)
    limited = False
    if material and material.use_nodes and material.node_tree:
        nodes = material.node_tree.nodes
        principled = next((node for node in nodes if node.type == 'BSDF_PRINCIPLED'), None)
        if principled:
            color = list(principled.inputs['Base Color'].default_value)
            limited = bool(principled.inputs['Base Color'].is_linked)
        else:
            limited = True
    # Workbench renders the readable, opaque model silhouette at icon size.
    return [max(0., min(1., float(value))) for value in color[:3]]+[1.], limited


def capture(context, target, directory):
    """Return a checked snapshot descriptor, or {} for a bone-only target.

    A target with meshes must succeed or raise; it must not quietly become a
    stick figure if snapshotting fails. Only task-local files are written.
    """
    import numpy as np
    from . import characters, motion
    from .render_template import character_meshes
    from .storage import atomic_json, file_hash
    meshes = [obj for obj in character_meshes(context.scene, target)
              if obj.visible_get(view_layer=context.view_layer)]
    if not meshes:
        return {}
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    mapping = characters.auto_mapping(target)
    basis = np.array(motion._rig_axes(target, mapping).inverted().to_matrix(), dtype=np.float64)
    origin = np.array(target.matrix_world.translation, dtype=np.float64)
    depsgraph = context.evaluated_depsgraph_get()
    arrays, records = {}, []
    limitations = set()
    for index, obj in enumerate(meshes):
        evaluated = obj.evaluated_get(depsgraph)
        mesh = evaluated.to_mesh(preserve_all_data_layers=False, depsgraph=depsgraph)
        try:
            if not mesh or not mesh.vertices or not mesh.polygons:
                continue
            mesh.calc_loop_triangles()
            vertices = np.empty(len(mesh.vertices)*3, dtype=np.float32)
            mesh.vertices.foreach_get('co', vertices)
            vertices = vertices.reshape(-1,3).astype(np.float64)
            transform = np.array(evaluated.matrix_world, dtype=np.float64)
            vertices = vertices @ transform[:3,:3].T + transform[:3,3]
            vertices = (vertices-origin) @ basis.T
            faces = np.empty(len(mesh.loop_triangles)*3,dtype=np.int32)
            mesh.loop_triangles.foreach_get('vertices',faces)
            face_materials = np.empty(len(mesh.loop_triangles),dtype=np.int32)
            mesh.loop_triangles.foreach_get('material_index',face_materials)
            materials = []
            for material in list(mesh.materials) or [None]:
                rgba, limited = _material_color(material, obj.color)
                materials.append(rgba)
                if limited:
                    limitations.add('贴图与复杂着色器以材质基础色显示')
            face_materials = np.clip(face_materials,0,len(materials)-1)
            prefix = 'mesh_'+str(index)
            arrays[prefix+'_vertices'] = vertices.astype(np.float32)
            arrays[prefix+'_faces'] = faces.reshape(-1,3)
            arrays[prefix+'_materials'] = face_materials
            records.append({'prefix':prefix, 'name':obj.name, 'colors':materials})
        finally:
            evaluated.to_mesh_clear()
    if not records:
        raise ValueError('角色没有可用于缩略图的表面')
    framing(np.concatenate([arrays[row['prefix']+'_vertices'] for row in records]))
    npz_path = directory/'geometry.npz'
    np.savez_compressed(npz_path, **arrays)
    document = {'schema':1, 'target':target.name, 'frame':float(context.scene.frame_current)+context.scene.frame_subframe,
                'source':'character_snapshot', 'material_mode':'base_color', 'meshes':records,
                'limitations':sorted(limitations), 'npz_sha256':file_hash(npz_path)}
    atomic_json(directory/'thumbnail.json',document)
    return {'path':str(directory.resolve()), 'json_sha256':file_hash(directory/'thumbnail.json'),
            'npz_sha256':document['npz_sha256'], 'frame':document['frame'],
            'target':target.name, 'mesh_count':len(records), 'source':'character_snapshot'}


def read(descriptor):
    """Validate the immutable task snapshot before creating any Blender IDs."""
    import numpy as np
    from .storage import file_hash, read_json
    directory = Path(descriptor['path'])
    document_path, npz_path = directory/'thumbnail.json', directory/'geometry.npz'
    if (file_hash(document_path) != descriptor.get('json_sha256') or
            file_hash(npz_path) != descriptor.get('npz_sha256')):
        raise ValueError('角色缩略图快照校验失败')
    document = read_json(document_path, {})
    if document.get('schema') != 1 or document.get('npz_sha256') != descriptor['npz_sha256']:
        raise ValueError('角色缩略图快照格式无效')
    with np.load(npz_path,allow_pickle=False) as archive:
        arrays = {key:archive[key] for key in archive.files}
    if not document.get('meshes'):
        raise ValueError('角色缩略图快照没有网格')
    for row in document['meshes']:
        prefix = row['prefix']
        vertices, faces, indices = (arrays[prefix+suffix] for suffix in ('_vertices','_faces','_materials'))
        framing(vertices)
        if (faces.ndim != 2 or faces.shape[1] != 3 or not len(faces) or
                not np.issubdtype(faces.dtype,np.integer) or faces.min() < 0 or faces.max() >= len(vertices) or
                indices.shape != (len(faces),) or not np.issubdtype(indices.dtype,np.integer) or
                not row.get('colors') or indices.min() < 0 or indices.max() >= len(row['colors'])):
            raise ValueError('角色缩略图表面索引无效')
        colors = np.asarray(row['colors'], dtype=float)
        if colors.shape != (len(row['colors']),4) or not np.isfinite(colors).all():
            raise ValueError('角色缩略图材质无效')
    return document, arrays


def render(descriptor, destination):
    """Render only in the independent asset worker; never in a user window."""
    import bpy
    import numpy as np
    from mathutils import Vector
    document, arrays = read(descriptor)
    scene = bpy.context.scene
    hidden = [(obj,obj.hide_render) for obj in scene.objects if obj.type == 'MESH']
    old_camera = scene.camera
    objects, meshes, materials = [], [], []
    camera_data = None
    try:
        for obj,_ in hidden:
            obj.hide_render = True
        for row in document['meshes']:
            prefix = row['prefix']
            mesh = bpy.data.meshes.new('OcTap Thumbnail Geometry')
            meshes.append(mesh)
            mesh.from_pydata(arrays[prefix+'_vertices'].tolist(), [], arrays[prefix+'_faces'].tolist())
            mesh.update()
            for color in row['colors']:
                material = bpy.data.materials.new('OcTap Thumbnail Material')
                materials.append(material)
                material.diffuse_color = color
                material.use_nodes = True
                shader = next(node for node in material.node_tree.nodes if node.type == 'BSDF_PRINCIPLED')
                shader.inputs['Base Color'].default_value = color
                mesh.materials.append(material)
            mesh.polygons.foreach_set('material_index', arrays[prefix+'_materials'])
            for face in mesh.polygons:
                face.use_smooth = True
            obj = bpy.data.objects.new(row['name']+' Thumbnail',mesh)
            objects.append(obj)
            scene.collection.objects.link(obj)
        points = np.concatenate([arrays[row['prefix']+'_vertices'] for row in document['meshes']])
        fit = framing(points)
        center = Vector(fit['center'])
        camera_data = bpy.data.cameras.new('OcTap Thumbnail Camera')
        camera = bpy.data.objects.new('OcTap Thumbnail Camera',camera_data)
        objects.append(camera)
        scene.collection.objects.link(camera)
        camera.location = center+Vector(fit['direction'])*fit['distance']
        camera.rotation_euler = (center-camera.location).to_track_quat('-Z','Y').to_euler()
        camera.data.type = 'ORTHO'
        camera.data.ortho_scale = fit['ortho_scale']
        camera.data.clip_start = max(fit['distance']/10000,1e-5)
        camera.data.clip_end = max(fit['distance']*10,100.)
        scene.camera = camera
        scene.render.resolution_x = scene.render.resolution_y = 256
        scene.render.resolution_percentage = 100
        scene.render.image_settings.file_format = 'PNG'
        scene.render.film_transparent = False
        scene.render.filepath = str(destination)
        scene.render.engine = 'BLENDER_WORKBENCH'
        scene.display.shading.light = 'STUDIO'
        scene.display.shading.color_type = 'MATERIAL'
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
            background.inputs['Color'].default_value = (.7,.7,.7,1)
            bpy.ops.render.render(write_still=True)
        return {'source':'character_snapshot', 'target':document['target'], 'frame':document['frame'],
                'mesh_count':len(document['meshes']), 'size':[256,256], 'renderer':scene.render.engine,
                'material_mode':document['material_mode'], 'limitations':document['limitations']}
    finally:
        scene.camera = old_camera
        for obj in objects:
            bpy.data.objects.remove(obj,do_unlink=True)
        for mesh in meshes:
            bpy.data.meshes.remove(mesh)
        for material in materials:
            bpy.data.materials.remove(material)
        if camera_data:
            bpy.data.cameras.remove(camera_data)
        for obj,hidden_before in hidden:
            obj.hide_render = hidden_before
