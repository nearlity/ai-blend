"""Cast source detail observations onto the same characters used by the sequence."""
import numpy as np


def _cut_pair(neighbor, at_start, fps):
    """Use the two visible neighbors at the cut, ordered by screen position."""
    candidates = []
    frame_count = neighbor['end'] - neighbor['first']
    with np.load(neighbor['camera'], allow_pickle=False) as camera:
        for actor in neighbor['actors']:
            with np.load(actor['data'], allow_pickle=False) as pose:
                indices = pose['indices']
                start, end = actor.get('presence', {}).get('visible_range', (indices[0], indices[-1]+1))
                cut = 0 if at_start else frame_count-1
                if not start <= cut < end:
                    continue
                near = (abs(indices-cut) <= max(1, round(fps*.25))) & (indices >= start) & (indices < end)
                if not near.any():
                    continue
                frames = indices[near]
                matrices = camera['camera_to_world'][frames]
                offsets = pose['root_positions'][near] - matrices[:, :3, 3]
                local = np.einsum('ti,tij->tj', offsets, matrices[:, :3, :3])
                valid = -local[:, 2] > .01
                if not valid.any():
                    continue
                x = np.median(local[valid, 0] / -local[valid, 2])
                candidates.append((float(x), actor))
    if len(candidates) != 2:
        return None
    left, right = sorted(candidates, key=lambda item: item[0])
    if right[0]-left[0] < .025:
        return None
    return left[1], right[1]


def add_characters(context, shots, index, camera, family, model, fps):
    from . import previs_characters, previs_detail_back, previs_detail_hand, previs_project
    from .previs_scene import bake, _visibility

    shot = shots[index]
    with np.load(shot['detail_proxy'], allow_pickle=False) as archive:
        if 'schema' not in archive and 'vertices' in archive:
            return add_to_scene(context.scene, shot)
        if str(archive.get('schema', '')) != 'octap.contact_anatomy.v1':
            raise ValueError('近景人物数据版本无效')
        data = {key: archive[key] for key in archive.files}
    indices, names = data['indices'], data['names'].tolist()
    shape = (len(indices), len(names))
    if (indices.ndim != 1 or not len(indices) or indices.dtype.kind not in 'iu'
            or np.any(np.diff(indices.astype(int)) != 1) or indices[0] < 0
            or indices[-1] >= shot['end']-shot['first']
            or data['world'].shape != (*shape, 3) or data['uv'].shape != (*shape, 2)
            or data['confidence'].shape != shape or not np.isfinite(data['confidence']).all()
            or not np.isfinite(data['world'][data['confidence'] > 0]).all()):
        raise ValueError('近景人物观测无效')
    pair = None
    if index+1 < len(shots):
        pair = _cut_pair(shots[index+1], True, fps)
    if pair is None and index:
        pair = _cut_pair(shots[index-1], False, fps)
    owner = {}
    if pair:
        forearm, back = names.index('upper_forearm'), names.index('back_center')
        seen = np.minimum(data['confidence'][:,forearm], data['confidence'][:,back]) > 0
        if seen.any():
            delta = np.median(data['uv'][seen,forearm,0] - data['uv'][seen,back,0])
            owner['hands'], owner['back'] = pair if delta < 0 else pair[::-1]
    ks = (camera['intrinsics_frames'][indices] if 'intrinsics_frames' in camera
          else np.broadcast_to(camera['intrinsics'], (len(indices),3,3)))
    matrices = camera['camera_to_world'][indices]
    frames = shot['first']+1+indices
    for role, solver in [('back', previs_detail_back), ('hands', previs_detail_hand)]:
        actor = owner.get(role, {})
        identity = str(actor.get('color_id', actor.get('id','0')))
        kind = actor.get('kind', 'BASE_1')
        if model and family != 'BLOCK':
            kind = 'BASE_2' if model in {'X_BOT','BASE_2'} else 'BASE_1'
        made = previs_characters.create(context, family, kind, identity)
        rig = made['armature']
        label = actor.get('id', '肩背' if role=='back' else '手部')
        rig.name = f"镜头 {shot['id']} · 人物 {label}"
        rig['octap_previs_actor'] = str(label)
        rig['octap_previs_identity'] = identity if identity!='0' else 'unknown:'+rig.name
        rig['octap_previs_character_family'] = 'CUSTOM' if rig.get('octap_custom_character') else family
        rig['octap_previs_character_model'] = (model or kind) if family!='BLOCK' else 'BLOCK'
        rig[previs_project.PROFILE] = context.scene[previs_project.PROFILE]
        rig['octap_previs_detail_role'] = role
        rig['octap_previs_detail_anchor'] = 12 if role=='back' else (20 if int(data.get('hand_side',0))>=0 else 21)
        rotations, roots = solver.solve(made, data, matrices, ks, fps)
        if (rotations.shape != (len(frames),24,3,3) or roots.shape != (len(frames),3)
                or not np.isfinite(rotations).all() or not np.isfinite(roots).all()):
            raise ValueError('近景角色姿态无效')
        bake(context,rig,rotations,roots,frames)
        _visibility(made['objects'],int(frames[0]),int(frames[-1])+1)
        rig.show_in_front = False


def add_to_scene(scene, shot):
    """Read historical surface-only caches when opening an earlier preview."""
    import bpy
    from .compat import action_curves, solid_material

    with np.load(shot['detail_proxy'], allow_pickle=False) as data:
        indices, names, colors = (data[k] for k in ('indices', 'part_names', 'colors'))
        vertices, faces, confidence = (data[k] for k in ('vertices', 'faces', 'confidence'))
        front_counts = data.get('front_vertex_counts')
    if (vertices.ndim != 4 or vertices.shape[:2] != (len(indices), len(names))
            or vertices.shape[3] != 3 or confidence.shape != vertices.shape[:2]
            or colors.shape != (len(names), 3) or not np.isfinite(colors).all()
            or indices.dtype.kind not in 'iu' or indices.ndim != 1 or not len(indices)
            or np.any(np.diff(indices.astype(float)) <= 0) or indices[0] < 0
            or indices[-1] >= shot['end'] - shot['first']
            or faces.ndim not in (2, 3) or faces.shape[-1] != 3 or not faces.size
            or (faces.ndim == 3 and faces.shape[0] != len(names))
            or faces.dtype.kind not in 'iu' or faces.min() < -1 or faces.max() >= vertices.shape[2]
            or not np.isfinite(confidence).all()
            or (front_counts is not None and
                (front_counts.shape != (len(names),) or front_counts.dtype.kind not in 'iu'
                 or np.any(front_counts < 3) or np.any(front_counts > vertices.shape[2] // 2)))):
        raise ValueError('近景轮廓数据无效')
    timeline = shot['first'] + 1 + indices
    for part, name in enumerate(names):
        observed = np.flatnonzero(confidence[:, part] > 0)
        if not len(observed):
            continue
        poses = vertices[observed, part]
        if not np.isfinite(poses).all():
            raise ValueError('近景轮廓坐标无效')
        triangles = faces if faces.ndim == 2 else faces[part]
        triangles = triangles[~np.all(triangles == -1, axis=1)]
        if not len(triangles) or np.any(triangles < 0):
            raise ValueError('近景轮廓面无效')
        label = f"镜头 {shot['id']} · {name}"
        mesh = bpy.data.meshes.new(label)
        mesh.from_pydata(poses[0].tolist(), [], triangles.tolist())
        mesh.update()
        smooth = np.ones(len(mesh.polygons), dtype=bool)
        if front_counts is not None:
            # The narrow side wall has its own normals, so it cannot pull a
            # long dark triangle into the illuminated hand or shoulder.
            front = triangles < front_counts[part]
            smooth = np.all(front, axis=1) | ~np.any(front, axis=1)
        mesh.polygons.foreach_set('use_smooth', smooth)
        mesh.set_sharp_from_angle(angle=np.deg2rad(50.))
        obj = bpy.data.objects.new(label, mesh)
        scene.collection.objects.link(obj)
        obj['octap_previs_detail'] = str(name)
        material = solid_material(label, (*colors[part], 1.))
        mesh.materials.append(material)
        if len(poses) > 1:
            basis = obj.shape_key_add(name='起始姿态')
            keys = mesh.shape_keys
            keys.use_relative = False
            for i, sample in enumerate(observed):
                block = basis if i == 0 else obj.shape_key_add(name=f'第 {timeline[sample]} 帧', from_mix=False)
                if i:
                    block.data.foreach_set('co', np.ascontiguousarray(poses[i], dtype=np.float32).ravel())
                block.interpolation = 'KEY_LINEAR'
                keys.eval_time = block.frame
                keys.keyframe_insert('eval_time', frame=int(timeline[sample]))
            for curve in action_curves(keys.animation_data.action):
                for point in curve.keyframe_points:
                    point.interpolation = 'LINEAR'
        # A missing observation hides the part until it has a visible estimate.
        visible = False
        for frame, show in [(0, False), *zip(timeline, confidence[:, part] > 0),
                            (int(timeline[-1]) + 1, False)]:
            if frame == 0 or visible != show:
                obj.hide_render = obj.hide_viewport = not show
                obj.keyframe_insert('hide_render', frame=int(frame))
                obj.keyframe_insert('hide_viewport', frame=int(frame))
                visible = show
        for curve in action_curves(obj.animation_data.action):
            for point in curve.keyframe_points:
                point.interpolation = 'CONSTANT'
