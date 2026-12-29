"""Restore depth order for two cropped speaking faces with intersecting native skins."""
from collections import defaultdict
import numpy as np
from . import previs_closeup


def face_extent(shot, actor, fps, width, height):
    if actor.get('schematic') or actor.get('support') or actor.get('interaction_heads'):
        return None
    n = shot['end'] - shot['first']
    with np.load(actor['data'],allow_pickle=False) as pose:
        indices=pose['indices']
    samples = previs_closeup.observations(shot, actor, indices, fps, min_seconds=.35,
                                         include_held_edges=True)
    if samples is None:
        return None
    box, kp = samples
    eyes = kp[:,1:3]
    span = kp[:,5:7,:2].mean(1)[:,1] - eyes[:,:,:2].mean(1)[:,1]
    good = ((eyes[:,:,2].max(1) > .55) & (box[:,3] > .94 * height)
            & (span > .12 * height) & (np.ptp(box[:,[0,2]],axis=1) > .25 * width))
    if good.sum() < max(5, .35 * len(indices)):
        return None
    return float(np.median(span[good]))


def _surface(meshes, graph):
    from mathutils.bvhtree import BVHTree
    vertices, faces = [], []
    for obj in meshes:
        ob = obj.evaluated_get(graph)
        mesh = ob.to_mesh()
        try:
            base = len(vertices)
            vertices.extend(ob.matrix_world @ v.co for v in mesh.vertices)
            faces.extend(tuple(base + i for i in p.vertices) for p in mesh.polygons)
        finally:
            ob.to_mesh_clear()
    return vertices, faces, BVHTree.FromPolygons(vertices, faces)


def _clear_measured_actor(scene, camera, items, first, end):
    """Try a small displacement of the newly framed actor, preserving the camera and partner."""
    import bpy
    from mathutils import Vector
    from mathutils.bvhtree import BVHTree

    fitted = [row for row in items if row[0].get('octap_closeup_measured_shoulders')]
    if len(fitted) != 1 or len(items) != 2:
        return False
    mover, _, skin = fitted[0]
    partner, _, other = next(row for row in items if row[0] != mover)
    if not skin or not other:
        return False
    offsets = []
    last = 0.
    for frame in range(first, end):
        scene.frame_set(frame)
        delta = Vector((0., 0., 0.))
        step = 0.
        if not mover.hide_render and not partner.hide_render:
            graph = bpy.context.evaluated_depsgraph_get()
            _, _, fixed = _surface(other, graph)
            vertices, faces, mesh = _surface(skin, graph)
            if fixed.overlap(mesh):
                ray = mover.matrix_world @ mover.pose.bones['head'].head - camera.matrix_world.translation
                # The one-percent bound limits changes to the measured image scale.
                # Only commit if every original exposure is geometrically clear.
                for step in (.0025, -.0025, .005, -.005, .01, -.01):
                    delta = ray * step
                    trial = BVHTree.FromPolygons([p + delta for p in vertices], faces)
                    if not fixed.overlap(trial):
                        break
                else:
                    return False
        if abs(step - last) > .005:
            return False
        offsets.append(delta)
        last = step
    if any(delta.length_squared for delta in offsets):
        for frame, delta in enumerate(offsets, first):
            mover.delta_location = delta
            mover.keyframe_insert(data_path='delta_location', frame=frame, group='镜头纵深')
    return True


def apply(scene, measured, width, height, fps):
    import bpy
    from mathutils.bvhtree import BVHTree
    groups = defaultdict(list)
    for camera, rig, shot, actor in measured:
        if rig.get('octap_block_preset') == 'REFERENCE' and not rig.get('octap_custom_character'):
            groups[shot['id']].append((camera,rig,shot,actor))
    start = scene.frame_current
    try:
        for rows in groups.values():
            if len({row[3]['id'] for row in rows}) != 2:
                continue
            sizes = {actor['id']: size for _,_,shot,actor in rows
                     if (size := face_extent(shot,actor,fps,width,height)) is not None}
            if len(sizes) != 2:
                continue
            rear, front = sorted(sizes,key=sizes.get)
            if sizes[front] < 1.08*sizes[rear]:
                continue
            camera, _, shot, _ = rows[0]
            items = [(rig,actor['id'],[o for o in rig.children_recursive if o.type=='MESH' and o.find_armature()==rig])
                     for _,rig,_,actor in rows]
            first, end = shot['first']+1, shot['end']+1
            if any(rig.parent or any(rig.delta_location) or tuple(rig.delta_scale)!=(1.,1.,1.)
                   for rig,_,_ in items):
                continue
            if _clear_measured_actor(scene, camera, items, first, end):
                continue
            factors=[1.,1.35,1.7,2.2,2.8,3.5,4.5,6.,8.]
            touches=False
            records=[]
            for frame in range(first,end):
                scene.frame_set(frame)
                eye=camera.matrix_world.translation.copy()
                axis=-camera.matrix_world.to_3x3().col[2].normalized()
                shown=[(rig,who,meshes) for rig,who,meshes in items if meshes and not rig.hide_render]
                heads={rig:rig.matrix_world@rig.pose.bones['head'].head-eye for rig,_,_ in items}
                depths={rig:axis.dot(v) for rig,v in heads.items()}
                front_depth=next((depths[rig] for rig,who,_ in shown if who==front),0.)
                def shifts(factor):
                    result={}
                    for rig,who,_ in items:
                        z=depths[rig]
                        if z<=.01:continue
                        target=factor*z if who==front else factor*max(z,front_depth)/.82
                        lateral=heads[rig]-z*axis
                        result[rig]=axis*(target-z)+lateral*(target/(factor*z)-1)
                    return result
                if len(shown)==2 and shown[0][1]!=shown[1][1]:
                    a,b=sorted(shown,key=lambda row:row[1]!=front)
                    graph=bpy.context.evaluated_depsgraph_get()
                    _,_,near=_surface(a[2],graph)
                    verts,faces,far=_surface(b[2],graph)
                    touches=bool(near.overlap(far)) or touches
                    for factor in factors.copy():
                        offsets=shifts(factor)
                        if a[0] not in offsets or b[0] not in offsets:
                            factors.remove(factor)
                            continue
                        delta=offsets[b[0]]-offsets[a[0]]
                        trial=BVHTree.FromPolygons([p+delta for p in verts],faces)
                        if near.overlap(trial):factors.remove(factor)
                records.append((frame,camera.data.lens,{factor:shifts(factor) for factor in factors}))
            if not touches or not factors:
                continue
            factor=min(factors)
            # A longer lens preserves the measured head positions while allowing real
            # separation in depth. Both performers keep their original physical scale.
            for frame,lens,positions in records:
                camera.data.lens=lens*factor
                camera.data.keyframe_insert('lens',frame=frame)
                for rig,delta in positions[factor].items():
                    rig.delta_location=delta
                    rig.keyframe_insert(data_path='delta_location',frame=frame,group='镜头纵深')
                    rig['octap_close_pair_clearance']=factor
    finally:
        scene.frame_set(start)
