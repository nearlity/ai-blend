"""Scene-owned, lightweight pose guides. They never edit a character's animation."""
import json
import math
import uuid
import bpy
import numpy as np
from mathutils import Vector
from . import text_controls as controls, text_adapter, text_pose_math

_cache = {}
_drawing = None
_enabled = False
TAG = 'octap_pose_guide'


def _collection(scene):
    settings = scene.octap_motion_text
    col = settings.pose_marker_collection
    if col and col.get(TAG) and col.name in scene.collection.children:
        # A copied scene may share the same helpers. Give each scene its own guides.
        shared = any(s != scene and col.name in s.collection.children for s in bpy.data.scenes)
        if not shared:
            return col
        scene.collection.children.unlink(col)
    col = bpy.data.collections.new('OcTap · 关键姿态')
    col[TAG] = True
    col.hide_render = True
    scene.collection.children.link(col)
    settings.pose_marker_collection = col
    return col


def _remove(obj):
    data = obj.data
    bpy.data.objects.remove(obj, do_unlink=True)
    if data and data.users == 0:
        bpy.data.meshes.remove(data)


def capture_shape(context):
    """Freeze the actual posed character; never copy its rig, drivers or Actions."""
    target,_mapping,_q,_rotations,point=controls.space(context)
    transform=np.linalg.inv(text_pose_math.source_to_world(point))
    graph=context.evaluated_depsgraph_get()
    vertices,faces,smooth=[],[],[]
    for obj in context.scene.objects:
        if obj.type!='MESH' or obj.get(TAG) or not obj.visible_get():continue
        if obj.parent!=target and obj.find_armature()!=target:continue
        evaluated=obj.evaluated_get(graph);mesh=evaluated.to_mesh()
        try:
            if len(vertices)+len(mesh.vertices)>2_000_000:
                raise ValueError('角色网格过大，请先降低预览细分级别')
            coords=np.empty(len(mesh.vertices)*3,dtype=np.float32);mesh.vertices.foreach_get('co',coords)
            matrix=transform@np.asarray(evaluated.matrix_world)
            coords=coords.reshape(-1,3)@matrix[:3,:3].T+matrix[:3,3]
            offset=len(vertices);vertices.extend(coords.tolist())
            faces.extend(tuple(v+offset for v in p.vertices) for p in mesh.polygons)
            smooth.extend(p.use_smooth for p in mesh.polygons)
        finally:evaluated.to_mesh_clear()
    if not vertices:return None
    shape=bpy.data.meshes.new('OcTap · 姿态角色快照')
    shape.from_pydata(vertices,[],faces);shape.update();shape[TAG]=True
    for polygon,use_smooth in zip(shape.polygons,smooth):polygon.use_smooth=use_smooth
    return shape


def character_shape(pose,raw,transform,center):
    """Move the frozen character by exactly the same root/yaw as its condition."""
    source=text_pose_math.pose_array(json.loads(pose.payload));raw=np.asarray(raw)
    angle=math.atan2(raw[4],raw[3])-math.atan2(source[4],source[3])
    c,s=math.cos(angle),math.sin(angle);rotation=np.array(((c,0,s),(0,1,0),(-s,0,c)))
    mesh=pose.shape.copy();mesh.name='OcTap Pose Character'
    coords=np.empty(len(mesh.vertices)*3,dtype=np.float32);mesh.vertices.foreach_get('co',coords)
    coords=(coords.reshape(-1,3)-source[:3])@rotation.T+raw[:3]
    matrix=np.asarray(transform).reshape(4,4)
    coords=coords@matrix[:3,:3].T+matrix[:3,3]-center
    mesh.vertices.foreach_set('co',coords.astype(np.float32).ravel());mesh.update()
    return mesh


def _geometry(points, names, parents, mode):
    vertices, faces = [], []
    height = max(.01, float(np.ptp(points[:, 2])))
    scale = height / 1.7
    def sphere(center, radius):
        base = len(vertices)
        for lat in range(7):
            a = math.pi * lat / 6
            for lon in range(10):
                b = math.tau * lon / 10
                vertices.append(center + radius * np.array((math.sin(a)*math.cos(b), math.sin(a)*math.sin(b), math.cos(a))))
        for lat in range(6):
            for lon in range(10):
                a = base + lat*10 + lon
                b = base + lat*10 + (lon+1)%10
                faces.append((a, b, b+10, a+10))
    def limb(a, b, radius):
        direction = Vector(b-a)
        if direction.length < 1.e-7:
            return
        axis = direction.normalized()
        u = axis.orthogonal().normalized()
        v = axis.cross(u)
        base = len(vertices)
        for center in (a, b):
            for i in range(8):
                vertices.append(center + np.array(u)*math.cos(math.tau*i/8)*radius + np.array(v)*math.sin(math.tau*i/8)*radius)
        for i in range(8):
            j = (i+1)%8
            faces.append((base+i, base+j, base+8+j, base+8+i))
        faces.extend((tuple(base+i for i in reversed(range(8))), tuple(base+8+i for i in range(8))))
    body = {names.index(n) for n in text_adapter.SOMA_BODY}
    for index in body:
        parent = parents[index]
        while parent >= 0 and parent not in body:
            parent = parents[parent]
        radius = .018 if mode == 'BONES' else (.08 if names[index] in ('Spine1','Spine2','Chest','LeftLeg','RightLeg') else .045)
        if parent >= 0:
            limb(points[parent], points[index], radius*scale)
        sphere(points[index], (.025 if mode == 'BONES' else .052)*scale)
    sphere(points[names.index('Head')], (.055 if mode == 'BONES' else .115)*scale)
    return [tuple(v) for v in vertices], faces


def sync(context, force=False):
    scene = context.scene
    value = getattr(scene, 'octap_motion_text', None)
    if value is None:
        return
    active = context.view_layer.objects.active
    col = value.pose_marker_collection
    if active and active.select_get() and col and active.name in col.objects and active.get(TAG):
        found = next((i for i,p in enumerate(value.poses) if p.identity == active.get('pose_identity')), None)
        if found is not None:
            value.pose_index = found
    if not value.poses:
        if col and col.get(TAG) and col.name in scene.collection.children:
            col = _collection(scene)
            for obj in list(col.objects):
                if obj.get(TAG):
                    _remove(obj)
        value.pose_marker_error = ''
        return
    matrix = None
    try:
        matrix = text_pose_math.source_to_world(controls.space(context)[-1])
    except (ValueError, ReferenceError, RuntimeError):
        pass
    signature = (controls.input_key(value), value.pose_display, value.pose_index,
                 tuple((p.title,p.identity,p.reference_space,p.shape.as_pointer() if p.shape else 0) for p in value.poses),
                 str(matrix), col.as_pointer() if col else 0)
    key = scene.as_pointer()
    if not force and _cache.get(key) == signature and col and len(col.objects) == len(value.poses):
        return
    col = _collection(scene)
    existing = {o.get('pose_identity'):o for o in col.objects if o.get(TAG)}
    live = set()
    errors = []
    skeleton, _offsets, _rest, _hash = text_adapter._load_skeleton()
    xy = None
    if value.path_mode == 'CURVE' and any(p.follow_path for p in value.poses):
        try:
            xy = controls.path_samples(context)
        except (ValueError, ReferenceError, RuntimeError) as exc:
            errors.append(str(exc))
    for index, pose in enumerate(value.poses):
        if not pose.identity:
            pose.identity = uuid.uuid4().hex
        live.add(pose.identity)
        obj = existing.get(pose.identity)
        try:
            raw = controls.resolved_pose(context, pose, xy)
            transform = matrix if matrix is not None else json.loads(pose.reference_space)
            points = text_pose_math.world_positions(raw, transform)
        except (ValueError, TypeError, ReferenceError, RuntimeError) as exc:
            errors.append(f'{index+1}: {exc}')
            if obj:
                obj.hide_viewport = True
            continue
        center = points[0].copy()
        if pose.shape and value.pose_display!='BONES':
            mesh=character_shape(pose,raw,transform,center)
        else:
            vertices, faces = _geometry(points-center, skeleton['names'], skeleton['parents'], 'BONES')
            mesh = bpy.data.meshes.new('OcTap Pose Guide')
            mesh.from_pydata(vertices, [], faces)
            mesh.update()
            for polygon in mesh.polygons:polygon.use_smooth = True
        if obj is None:
            obj = bpy.data.objects.new('OcTap Pose', mesh)
            col.objects.link(obj)
            obj[TAG] = True
            obj['pose_identity'] = pose.identity
        else:
            old = obj.data
            obj.data = mesh
            if old.users == 0:
                bpy.data.meshes.remove(old)
        obj.name = f'{index+1:02d} · {pose.title} · {pose.time:g}s'
        obj.location = center
        obj.rotation_euler = (0,0,0)
        obj.scale = (1,1,1)
        obj.lock_location = obj.lock_rotation = obj.lock_scale = (True,True,True)
        obj.hide_render = True
        obj.hide_viewport = value.pose_display == 'HIDDEN'
        obj.show_in_front = True
        obj.show_wire = value.pose_display == 'BONES'
        color = (.95,.42,.08,1) if index == value.pose_index else (.12,.48,.72,1)
        obj.color = color
        mat_name = 'OcTap Pose Selected' if index == value.pose_index else 'OcTap Pose Guide'
        material = next((m for m in bpy.data.materials if m.get(TAG) and m.get('guide_style') == mat_name), None)
        if material is None:
            material = bpy.data.materials.new(mat_name)
            material[TAG] = True
            material['guide_style'] = mat_name
        material.diffuse_color = color
        mesh.materials.append(material)
        obj['label_position'] = [float(center[0]),float(center[1]),float(points[:,2].max()+.18)]
    for identity, obj in existing.items():
        if identity not in live:
            _remove(obj)
    value.pose_marker_error = errors[0][:150] if errors else ''
    _cache[key] = signature
    for area in context.screen.areas if context.screen else ():
        if area.type == 'VIEW_3D':
            area.tag_redraw()


def focus(context, index):
    value = context.scene.octap_motion_text
    if not 0 <= index < len(value.poses):
        raise ValueError('请先选择姿态')
    if value.pose_display == 'HIDDEN':
        value.pose_display = 'HUMAN'
    # Clear previous helper selection before synchronizing the requested row.
    for obj in context.selected_objects:
        obj.select_set(False)
    value.pose_index = index
    sync(context, force=True)
    col = value.pose_marker_collection
    marker = next((o for o in col.objects if o.get('pose_identity') == value.poses[index].identity), None)
    if marker is None or marker.hide_viewport:
        raise ValueError(value.pose_marker_error or '无法显示当前姿态')
    marker.select_set(True)
    context.view_layer.objects.active = marker
    for area in context.screen.areas if context.screen else ():
        if area.type == 'VIEW_3D':
            region = next((r for r in area.regions if r.type == 'WINDOW'),None)
            if region:
                with context.temp_override(area=area, region=region):
                    bpy.ops.view3d.view_selected(use_all_regions=False)
                break


def _draw_labels():
    import blf
    from bpy_extras.view3d_utils import location_3d_to_region_2d
    context = bpy.context
    value = getattr(context.scene,'octap_motion_text',None)
    col = value.pose_marker_collection if value else None
    if not col or value.pose_display == 'HIDDEN' or context.region_data is None:
        return
    for obj in col.objects:
        if obj.hide_viewport or not obj.get(TAG):
            continue
        position = location_3d_to_region_2d(context.region,context.region_data,Vector(obj.get('label_position',obj.location)))
        if position:
            blf.size(0,13)
            blf.color(0,.95,.75,.45,1)
            blf.position(0,position.x,position.y,0)
            blf.draw(0,obj.name)


def _tick():
    if not _enabled:
        return None
    for window in bpy.context.window_manager.windows:
        try:
            with bpy.context.temp_override(window=window):
                sync(bpy.context)
        except (ReferenceError, RuntimeError, ValueError, AttributeError):
            # Loading/undo can replace RNA between timer ticks.
            _cache.clear()
    return .35


def register():
    global _enabled, _drawing
    _enabled = True
    _cache.clear()
    if not bpy.app.background:
        if _drawing is None:
            _drawing = bpy.types.SpaceView3D.draw_handler_add(_draw_labels,(), 'WINDOW','POST_PIXEL')
        if not bpy.app.timers.is_registered(_tick):
            bpy.app.timers.register(_tick,first_interval=.35,persistent=True)


def unregister():
    global _enabled, _drawing
    _enabled = False
    if bpy.app.timers.is_registered(_tick):
        bpy.app.timers.unregister(_tick)
    if _drawing is not None:
        bpy.types.SpaceView3D.draw_handler_remove(_drawing,'WINDOW')
        _drawing = None
    _cache.clear()
