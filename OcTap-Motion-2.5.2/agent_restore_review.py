"""Read source-supported temporal residuals and geometric occlusion witnesses."""
from statistics import median

import numpy as np
from mathutils import Vector

from . import agent_frame_review, agent_previs_review, agent_restore_geometry


def animation_window(context, shot, data, args):
    scene = context.scene
    rig = scene.objects.get(args['actor'])
    if (rig is None or rig.type != 'ARMATURE' or 'octap_previs_actor' not in rig
            or str(rig.get('octap_previs_shot_id')) != str(shot['id'])):
        raise ValueError('请选择本镜内的插件角色')
    first, last = args['first'], args['last']
    if (type(first) is not int or type(last) is not int or not shot['first'] < first <= last <= shot['end']
            or last - first >= 96):
        raise ValueError('请选择同镜不超过 96 帧的连续窗口')
    selected = args.get('joints')
    if selected is not None and (not isinstance(selected, list) or not 1 <= len(selected) <= 20
                                 or any(not isinstance(j, str) or j not in rig.pose.bones for j in selected)):
        raise ValueError('请选择有效的角色骨骼')
    samples = []
    for start in range(first, last+1, 4):
        frames = range(max(first, start-1), min(last+1, start+5))
        report = agent_previs_review.live_joints(scene, data, str(shot['id']), list(frames))
        samples.extend(r for r in report['samples'] if r['actor'] == rig.name and
                       start <= r['frame'] <= min(last, start+3))
    rows = []
    for sample in samples:
        joints = {key: value for key, value in sample['joints'].items()
                  if selected is None or key in selected}
        reversing = {key: value for key, value in sample['unsupported_reversals_px'].items()
                     if key in joints}
        rows.append(dict(frame=sample['frame'], segment=sample['segment'], status=sample['status'],
                         joints=joints, unprojected=sample['unprojected'], unsupported_reversals_px=reversing))
    errors = [v['error_px'] for r in rows for v in r['joints'].values()]
    measured = {r['frame'] for r in rows if r['joints']}
    return dict(actor=rig.name, first=first, last=last, observed_frames=len(measured),
                missing_frames=[f for f in range(first, last+1) if f not in measured],
                median_px=median(errors) if errors else None, joint_samples=len(errors),
                unsupported_reversals=sum(len(r['unsupported_reversals_px']) for r in rows), samples=rows)


def _mesh_names(scene, shot, ident):
    obj = scene.objects.get(ident)
    if not obj or obj.type not in {'MESH', 'ARMATURE'}:
        raise ValueError('请选择明确的独立网格或插件角色')
    scope = obj.get('octap_previs_shot_id', obj.get('octap_blockout_shot'))
    if scope and str(scope) != str(shot['id']):
        raise ValueError('探针实体不属于所选镜头')
    if obj.type == 'MESH':
        return {obj.name}
    meshes = {m.name for m in agent_frame_review._owners(scene).get(obj, ())}
    if not meshes:
        raise ValueError('角色缺少蒙皮网格')
    return meshes


def _source_order(probe):
    # Visible masks alone are insufficient away from their shared boundary.
    # The caller supplies a witness at the apparent intersection of the forms.
    if not all(key in probe for key in ('a_visible', 'b_visible')):
        return None
    x, y = probe['xy']
    sample = lambda key, x, y: agent_restore_geometry._inside(probe[key], np.asarray(x), np.asarray(y))
    a = bool(sample('a_visible', x, y))
    b = bool(sample('b_visible', x, y))
    if a == b:
        return None
    other = 'b_visible' if a else 'a_visible'
    continuation = 'b_continuation' if a else 'a_continuation'
    if continuation not in probe or not sample(continuation, x, y):
        return None
    offsets = np.arange(-5, 6)
    ox, oy = np.meshgrid(offsets, offsets)
    if not sample(other, x + ox, y + oy).any():
        return None
    return 'a' if a else 'b'


def _ray(pv, origin, gate, xy):
    u, v = (xy-origin)/gate
    if not (0 <= u < 1 and 0 <= v < 1):
        return None
    points = np.array([[2*u-1, 1-2*v, -1, 1], [2*u-1, 1-2*v, 1, 1]]) @ np.linalg.inv(pv).T
    near, far = (Vector(point[:3]/point[3]) for point in points)
    delta = far - near
    return near, delta.normalized(), delta.length


def _transmissive(scene, names):
    for name in names:
        for slot in scene.objects[name].material_slots:
            material = slot.material
            if not material:
                continue
            if material.diffuse_color[3] < .99:
                return True
            if material.node_tree:
                for node in material.node_tree.nodes:
                    for ident in ('Transmission Weight', 'Alpha'):
                        value = node.inputs.get(ident) if node.type == 'BSDF_PRINCIPLED' else None
                        if value is not None and (value.is_linked or
                                (value.default_value > .01 if ident == 'Transmission Weight' else value.default_value < .99)):
                            return True
                    if node.type in {'BSDF_TRANSPARENT', 'BSDF_GLASS', 'BSDF_REFRACTION'}:
                        return True
    return False


def depth_order(context, shot, data, args):
    scene = context.scene
    a = _mesh_names(scene, shot, args['a'])
    b = _mesh_names(scene, shot, args['b'])
    if a & b:
        raise ValueError('请选择两个不同的实体')
    size = [int(data['width']), int(data['height'])]
    rows = args['probes']
    if not isinstance(rows, list) or not 1 <= len(rows) <= 24:
        raise ValueError('请选择 1–24 个遮挡探针')
    by_frame = {}
    for i, row in enumerate(rows):
        agent_restore_geometry._fields(row, ('frame', 'xy', 'a_visible', 'b_visible',
                                             'a_continuation', 'b_continuation'), ('frame', 'xy'))
        f = row['frame']
        if type(f) is not int or not shot['first'] < f <= shot['end']:
            raise ValueError('探针帧不属于本镜头')
        agent_restore_geometry._xy(row['xy'], size)
        for field in ('a_visible', 'b_visible', 'a_continuation', 'b_continuation'):
            if field in row:
                for point in agent_restore_geometry._list(row[field], 3, 128, '分割轮廓'):
                    agent_restore_geometry._xy(point, size)
        by_frame.setdefault(f, []).append((i, row))
    before, subframe, old_camera = scene.frame_current, scene.frame_subframe, scene.camera
    output = [None] * len(rows)
    try:
        for f, probes in by_frame.items():
            scene.frame_set(f)
            graph = context.evaluated_depsgraph_get()
            camera = scene.camera
            if camera is None:
                raise ValueError('所选帧没有活动相机')
            opaque = not _transmissive(scene, a | b)
            _, scene_tree, _ = agent_restore_geometry._tree(context, graph, a | b, True)
            _, ta, _ = agent_restore_geometry._tree(context, graph, a, True, only_targets=True)
            _, tb, _ = agent_restore_geometry._tree(context, graph, b, True, only_targets=True)
            matrix = agent_restore_geometry._matrix(context, graph, camera.evaluated_get(graph), size)
            for i, row in probes:
                ray = _ray(*matrix, row['xy'])
                source = _source_order(row) if opaque else None
                current = None
                if opaque and ray and ta and tb and scene_tree:
                    distances = [tree.ray_cast(*ray)[3] for tree in (ta, tb, scene_tree)]
                    da, db, front = distances
                    if all(d is not None for d in distances):
                        if abs(da-db) > 1e-4 and abs(min(da, db)-front) < 1e-4:
                            current = 'a' if da < db else 'b'
                output[i] = dict(frame=f, xy=row['xy'], source_front=source, scene_front=current,
                                 agrees=(source == current) if source and current else None)
    finally:
        scene.frame_set(before, subframe=subframe)
        scene.camera = old_camera
    return dict(a=args['a'], b=args['b'], source_size=size, probes=output,
                agreed=sum(r['agrees'] is True for r in output),
                determinate=sum(r['agrees'] is not None for r in output), total=len(output))
