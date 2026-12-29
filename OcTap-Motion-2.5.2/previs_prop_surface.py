"""Place original block forearms on the held surface in root space."""

import bpy
from mathutils import Vector
from mathutils.bvhtree import BVHTree

from .compat import action_curves

ORIGIN = 'octap_prop_surface_origin'


def install(scene,data,retake=None):
    """The final armature action, including any automatic reduction, controls elbow roll."""
    from . import previs_prop_scene as props
    if not scene.get('octap_previs_transaction'):
        return
    before = scene.frame_current,scene.frame_subframe
    try:
        for shot,key,rows in props._groups(data,retake):
            if (len(rows)!=1 or rows[0].get('kind')!='umbrella'
                    or not rows[0].get('posture',{}).get('paired_shaft')):
                continue
            camera = props._camera(scene,shot)
            if not camera or not camera.get('octap_walk_rate'):
                continue
            controls = props._controls(scene,key)
            root = controls.get('root')
            rig = props._carrier(scene,shot,rows[0])
            if (not root or not rig or rig.get('octap_block_preset')!='REFERENCE'
                    or any(ORIGIN in obj for obj in controls.values())
                    or not props._matches(root,controls,[rig])):
                continue
            skin = next((o for o in props._skins(rig) if o.get('octap_cuff_vertices')),None)
            if skin and fit(scene,rig,skin,rows[0],controls):
                root[props.DIGEST] = props._signature(controls,[rig],source=True)
    finally:
        scene.frame_set(before[0],subframe=before[1])


def _block(rig, skin, side):
    name = side+'_forearm'
    pb = rig.pose.bones[name]
    index = skin.vertex_groups[name].index
    basis = pb.bone.matrix_local.inverted() @ rig.matrix_world.inverted() @ skin.matrix_world
    ids = [v.index for v in skin.data.vertices if any(g.group==index and g.weight>.97 for g in v.groups)]
    pts = [basis @ skin.data.vertices[i].co for i in ids]
    skin.data.calc_loop_triangles()
    faces = [[ids.index(i) for i in p.vertices] for p in skin.data.loop_triangles if all(i in ids for i in p.vertices)]
    if len(pts)!=8 or len(faces)!=12:
        return
    return pb,pts,faces


def _handle(root):
    vertices, faces = [],[]
    for obj in root.children:
        if obj.type!='MESH' or not obj.get('octap_prop_role','').startswith('piece'):
            continue
        # Include the complete shaft, curved handle and trim. Cloth and
        # stays do not enter the lower grip volume of the stock umbrella.
        if min((obj.matrix_local @ Vector(p)).z for p in obj.bound_box)>.18:
            continue
        obj.data.calc_loop_triangles()
        index = len(vertices)
        faces.extend([index+i for i in p.vertices] for p in obj.data.loop_triangles)
        vertices.extend(obj.matrix_local@v.co for v in obj.data.vertices)
    return BVHTree.FromPolygons(vertices,faces,all_triangles=True) if faces else None


def fit(scene, rig, skin, row, controls):
    """Resolve both wrists together. Keep the release driver, pole planes and mesh dimensions."""
    from .previs_pair_walk import _keys
    shaft = row.get('kind')=='shaft'
    if (not shaft and not skin.get('octap_cuff_vertices')) or skin.data.shape_keys:
        return
    first,last = row['first'],row['last']
    scene.frame_set(first)
    root = controls['root']
    surface = _handle(root)
    if not surface:
        return
    limbs = []
    for side in row['hands']:
        block = _block(rig,skin,side)
        if not block:
            return
        target = controls['hand0'+side]
        limbs.append((target,*block))
    initial = [Vector(target.get(ORIGIN,target.location)) for target,*_ in limbs]
    output = []
    solved = []
    for frame in range(first,last+1):
        for (target,*_),x in zip(limbs,initial):
            target.location = x
        scene.frame_set(frame)
        if shaft and rig.hide_render:
            output.append(None)
            continue
        inv = root.matrix_world.inverted()@rig.matrix_world
        # Move toward each elbow, perpendicular to the handle. Solve using
        # evaluated IK rotations, not a sphere around the wrist target.
        axes = [(inv@pb.head).xy.normalized().to_3d() for _,pb,_,_ in limbs]
        if shaft:
            # The intact stock box continues well beyond the bone tail.
            # Retract along the forearm as well as radially, so that the
            # terminal face stays at the intended station on the shaft.
            axes = [(a*.38+(inv@pb.head-x).normalized()*.62).normalized()
                    for a,x,(_,pb,_,_) in zip(axes,initial,limbs)]
        lo = [0.]*len(limbs)
        boundary = .255 if shaft else .165
        hi = [boundary]*len(limbs)
        for _ in range(10 if shaft else 13):
            mid = [(u+v)*.5 for u,v in zip(lo,hi)]
            for (target,*_),x,a,t in zip(limbs,initial,axes,mid):
                target.location = x+a*t
            bpy.context.view_layer.update()
            for k,(_,pb,verts,faces) in enumerate(limbs):
                m = inv@pb.matrix
                arm = BVHTree.FromPolygons([m@v for v in verts],faces,all_triangles=True)
                if arm.overlap(surface):
                    lo[k] = mid[k]
                else:
                    hi[k] = mid[k]
        if max(hi)>=boundary or min(lo)==0.:
            for (target,*_),x in zip(limbs,initial):
                target.location = x
            return
        output.append([tuple(x+a*(t+.00030)) for x,a,t in zip(initial,axes,hi)])
        solved.append(frame-first)
    if shaft:
        if not solved:
            return
        for i,frame in enumerate(output):
            if frame is None:
                output[i] = output[min(solved,key=lambda f:abs(f-i))]
    for k,(target,*_) in enumerate(limbs):
        target[ORIGIN] = initial[k][:]
        ad = target.animation_data
        for curve in action_curves(ad.action,ad.action_slot,require_slot=True):
            if curve.data_path=='location':
                curve.mute = False
        _keys(target,'location',[step[k] for step in output],first,.000065)
    return True

