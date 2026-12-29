"""Fit the visible owner's sleeve to a measured shirt without moving feet or cameras."""

from pathlib import Path
import numpy as np


def regions(archive, size, fps):
    """Fill only short, bracketed gaps using overlapping measured garment pixels."""
    if 'garment_frames' not in archive:
        return {}
    ids = archive['garment_frames']
    masks = archive['garment_mask']
    origin = archive['garment_origin']
    spacing = archive['garment_spacing']
    targets = archive['targets'][:,:2] / size
    direct = np.flatnonzero(np.isfinite(archive['confirmed_face_px']).all(1))
    separate = archive['independent_body']
    patches = {}
    for i, (lo, hi) in enumerate(zip(ids, ids[1:])):
        if not 0 < hi-lo <= max(2, round(.15*fps)):
            continue
        for f in range(lo, hi+1):
            if (not separate[f] or not np.isfinite(targets[f]).all()
                    or len(direct) and np.min(abs(direct-f)) <= .10*fps):
                continue
            if f == lo or f == hi:
                j = i if f == lo else i+1
                area, start = masks[j], origin[j]
            else:
                area = masks[i] & masks[i+1]
                weight = (f-lo)/(hi-lo)
                start = (1.-weight)*origin[i] + weight*origin[i+1]
            if area.mean() >= .40:
                y,x = np.nonzero(area)
                # A deterministic sparse grid covers the whole measured patch.
                take = (x%2==0) & (y%2==0)
                if np.count_nonzero(take) >= 16:
                    patches[int(f)] = start + (np.column_stack((x[take],y[take]))+.5)*spacing
    return patches


def _mesh(scene, actor, *, fixed):
    import bpy
    from mathutils.bvhtree import BVHTree
    dg = bpy.context.evaluated_depsgraph_get()
    vertices, polygons, tags = [], [], []
    for obj in scene.objects:
        if obj.type!='MESH' or obj.hide_render:
            continue
        rig = obj.find_armature()
        if (rig==actor) == fixed:
            continue
        evaluated = obj.evaluated_get(dg)
        mesh = evaluated.to_mesh()
        try:
            offset = len(vertices)
            vertices.extend(evaluated.matrix_world @ v.co for v in mesh.vertices)
            if not fixed:
                names = [obj.vertex_groups[max(v.groups,key=lambda g:g.weight).group].name
                         if v.groups else '' for v in mesh.vertices]
            for poly in mesh.polygons:
                indexes = list(poly.vertices)
                polygons.append([offset+v for v in indexes])
                if not fixed:
                    name = names[indexes[0]]
                    kind = 1 if name.endswith(('upper_arm','forearm','hand','palm')) else 2 if name=='head' else 3
                    tags.append(kind)
        finally:
            evaluated.to_mesh_clear()
    return BVHTree.FromPolygons(vertices,polygons) if polygons else None, tags


def _wrists(rig, projection):
    points = [rig.matrix_world @ rig.pose.bones[s+'_hand'].head for s in ('left','right')]
    if any(-(projection.view @ pt).z <= projection.near for pt in points):
        return np.full((2,2),np.nan)
    return np.array([projection.project(pt)[0] for pt in points])


def _observe(scene, rig, rays, origin, limits):
    tree,tags = _mesh(scene,rig,fixed=False)
    if tree is None:
        return 0.,0.,0.
    counts = np.zeros(4)
    for ray, limit in zip(rays, limits):
        _,_,j,depth = tree.ray_cast(origin,ray)
        counts[0 if j is None or depth >= limit else tags[j]] += 1
    return counts[[1,2,0]] / len(rays)


def _propose(scene, camera, rig, xy, source_pose, size):
    import bpy
    from mathutils import Quaternion, Vector
    from .agent_screen_pose import Projection
    pr = Projection(scene,camera)
    if not pr.unit:
        return None
    origin = camera.matrix_world.translation
    rays = [(pr.unproject(pt,1.)-origin).normalized() for pt in xy]
    fixed,_ = _mesh(scene,rig,fixed=True)
    far = pr.far
    limits = [] if fixed else [far]*len(rays)
    if fixed:
        for ray in rays:
            hit = fixed.ray_cast(origin,ray)
            limits.append(far if hit[2] is None else hit[3])
    wrist0 = _wrists(rig,pr)
    if not np.isfinite(wrist0).all():
        return None
    raw0 = _observe(scene,rig,rays,origin,limits)
    if raw0[0] > .9 or raw0[1] < .05:
        return [(0., {}, wrist0)]
    view_scale = size / size[0] * 480.
    center = xy.mean(0)
    bounds = np.linalg.norm(source_pose[5:7,:2].mean(0)-source_pose[11:13,:2].mean(0))
    names = []
    for side,prefix in enumerate(('left','right')):
        arm = source_pose[[7+side,9+side]]
        if any(k[2]>.24 and np.linalg.norm(k[:2]-center*size) < max(.046*size[0],.66*bounds) for k in arm):
            names.extend((prefix+'_upper_arm',prefix+'_forearm'))
    bones = {n:rig.pose.bones[n] for n in names if rig.pose.bones[n].rotation_mode=='QUATERNION'}
    saved = {n:b.rotation_quaternion.copy() for n,b in bones.items()}
    axes = [camera.matrix_world.to_quaternion() @ v for v in (Vector((1,0,0)),Vector((0,1,0)),Vector((0,0,1)))]
    def update():
        bpy.context.view_layer.update()
    def evaluate():
        sleeve,head,other = _observe(scene,rig,rays,origin,limits)
        wrist = _wrists(rig,pr)
        if not np.isfinite(wrist).all():
            return -1.,wrist
        if other > raw0[2]+.035 or head > raw0[1]+.02:
            return -1., wrist
        shift = np.linalg.norm((wrist-wrist0)*view_scale,axis=1)
        source = source_pose[9:11,:2]/size
        before = np.linalg.norm((source-wrist0)*view_scale,axis=1)
        after = np.linalg.norm((source-wrist)*view_scale,axis=1)
        # A nearby, independently tracked wrist disambiguates several sleeve silhouettes.
        worse = np.maximum(0.,after-before-3.) * np.clip((source_pose[9:11,2]-.35)/.35,0,1)
        gain = sleeve-raw0[0] + .40*(raw0[1]-head) + .30*(raw0[2]-other)
        return gain-.003*shift.sum()-.004*worse.sum(), wrist
    def current():
        return {n:b.rotation_quaternion.copy() for n,b in bones.items()}
    best = 0.
    try:
        swivel_options = []
        # Turning the elbow about the shoulder-to-wrist axis keeps both
        # endpoints fixed while changing which sleeve surface is visible.
        for name, bone in bones.items():
            if not name.endswith('_upper_arm'):
                continue
            hand = rig.pose.bones[name.split('_')[0] + '_hand']
            axis = rig.matrix_world.to_3x3() @ (hand.head - bone.head)
            if axis.length < 1.e-5:
                continue
            basis = (rig.matrix_world @ bone.matrix).to_quaternion()
            start = bone.rotation_quaternion.copy()
            candidates = []
            for angle in (-44., -30., -15., 15., 30., 44.):
                turn = Quaternion(axis.normalized(), np.radians(angle))
                bone.rotation_quaternion = start @ (basis.inverted() @ turn @ basis)
                update()
                gain, wrist = evaluate()
                displacement = np.linalg.norm((wrist-wrist0)*view_scale, axis=1)
                if gain > .035 and np.max(displacement) < .35:
                    candidates.append((gain, current(), wrist))
            swivel_options.extend(sorted(candidates, key=lambda row: -row[0])[:2])
            bone.rotation_quaternion = start
            update()
        for degrees in (22.,11.,5.5):
            for name,bone in bones.items():
                start = bone.rotation_quaternion.copy()
                basis = (rig.matrix_world @ bone.matrix).to_quaternion()
                chosen = start
                for axis in axes:
                    for sign in (-1,1):
                        rot = start @ (basis.inverted() @ Quaternion(axis, np.deg2rad(sign*degrees)) @ basis)
                        if saved[name].rotation_difference(rot).angle > .95:
                            continue
                        bone.rotation_quaternion = rot
                        update()
                        score,_ = evaluate()
                        if score > best+.004:
                            best,chosen = score,rot
                bone.rotation_quaternion = chosen
                update()
        result = [(0.,{},wrist0), *swivel_options]
        if best < .09:
            return result
        goal = current()
        for weight in (.35,.65,1.):
            for n,b in bones.items():
                b.rotation_quaternion = saved[n].slerp(goal[n],weight)
            update()
            gain,wrist = evaluate()
            if gain > .05:
                result.append((gain,current(),wrist))
        return result
    finally:
        for n,b in bones.items():
            b.rotation_quaternion = saved[n]
        update()


def _sequence(options, view_scale):
    baseline = np.array([o[0][2] for o in options]) * view_scale
    states = {(0,0):(0.,[0,0])}
    for t in range(2,len(options)):
        next_states = {}
        v0 = np.linalg.norm(baseline[t]-baseline[t-1],axis=1)
        a0 = np.linalg.norm(baseline[t]-2*baseline[t-1]+baseline[t-2],axis=1)
        for (previous,current),(value,path) in states.items():
            p = options[t-2][previous][2] * view_scale
            q = options[t-1][current][2] * view_scale
            for j,(gain,_,wrist) in enumerate(options[t]):
                r = wrist * view_scale
                speed = np.linalg.norm(r-q,axis=1)
                acceleration = np.linalg.norm(r-2*q+p,axis=1)
                # Penalize new acceleration relative to the actual source-driven motion.
                cost = .007*np.maximum(0.,speed-v0-1.5).sum() + .011*np.maximum(0.,acceleration-a0-3.).sum()
                new = value+gain-cost
                key = (current,j)
                if key not in next_states or next_states[key][0] < new:
                    next_states[key] = (new,path+[j])
        states = next_states
    limits = []
    for order in (1, 2):
        peak = np.percentile(np.linalg.norm(np.diff(baseline, n=order, axis=0), axis=-1), 95, axis=0)
        limits.append(peak + np.maximum(1., .03*peak))

    def acceptable(path):
        chosen = np.array([row[j][2] for row, j in zip(options, path)]) * view_scale
        for order, limit in enumerate(limits, 1):
            peak = np.percentile(np.linalg.norm(np.diff(chosen, n=order, axis=0), axis=-1), 95, axis=0)
            if np.any(peak > limit):
                return False
        return True

    selected = max(states.values(), key=lambda item: item[0])[1]
    if acceptable(selected):
        return selected
    # On a short overlap a lower-gain elbow-plane change may satisfy both wrist
    # limits even when the strongest arm correction fails. Bound the search.
    from itertools import product
    count = 1
    for row in options:
        count *= len(row)
        if count > 4096:
            return [0]*len(options)
    choice = [0]*len(options)
    best = 0.
    for path in product(*(range(len(row)) for row in options)):
        gain = sum(row[j][0] for row, j in zip(options, path))
        if gain > best and acceptable(path):
            best, choice = gain, list(path)
    return choice


def apply(scene, camera, rig, shot, actor, size, fps):
    from .agent_screen_pose import Projection
    from .previs_pose_constraints import _save_curve_samples
    evidence = actor.get('interaction_heads')
    if (not evidence or rig.get('octap_block_preset')!='REFERENCE' or rig.get('octap_custom_character')
            or any(actor.get(key) for key in ('support', 'deck_contact', 'seated_profile'))
            or not rig.animation_data or not rig.animation_data.action
            or not Path(evidence['path']).is_file()):
        return False
    action = rig.animation_data.action
    if (rig.get('octap_pose_applied_action') == action or action.get('octap_agent_correction')
            or action.get('octap_agent_source_action')):
        return False
    size = np.asarray(size,dtype=float)
    with np.load(evidence['path'],allow_pickle=False) as archive:
        windows = regions(archive,size,fps)
        if not windows:
            return False
        poses = archive['source_joints']
    first = int(shot['first'])+1
    saved_frame, saved_subframe = scene.frame_current, scene.frame_subframe
    try:
        lo,hi = max(0,min(windows)-2), min(len(poses)-1,max(windows)+2)
        options = []
        for i in range(lo,hi+1):
            scene.frame_set(first+i)
            if i in windows and not rig.hide_render and scene.camera==camera:
                row = _propose(scene,camera,rig,windows[i],poses[i],size)
            else:
                row = None
            options.append(row or [(0.,{},_wrists(rig,Projection(scene,camera)))])
        if len(options)<5 or any(not np.isfinite(row[0][2]).all() for row in options):
            return False
        choices = _sequence(options, size/size[0]*480.)
        samples = {}
        for i,(row,j) in enumerate(zip(options,choices)):
            for name,rotation in row[j][1].items():
                samples.setdefault(name,{})[first+lo+i] = (None,rotation)
        if not samples:
            return False
        previous, corrected, _ = _save_curve_samples(rig,samples)
        previous.use_fake_user = True
        corrected.name = previous.name + ' · 原片衣袖遮挡'
        return True
    finally:
        scene.frame_set(saved_frame,subframe=saved_subframe)
