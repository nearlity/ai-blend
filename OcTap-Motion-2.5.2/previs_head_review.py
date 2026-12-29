"""Compare visible source face landmarks with rendered head silhouettes, per cut."""
from itertools import combinations
from pathlib import Path
from zipfile import BadZipFile
import numpy as np


def _ranges(mask, first):
    edges = np.flatnonzero(np.diff(np.r_[False,mask,False].astype(int))).reshape(-1,2)
    return [[int(a+first),int(b+first-1)] for a,b in edges]


def outside_head(centers, bounds):
    """Distance to the closest point of the projected head envelope, in source pixels."""
    delta = np.maximum(bounds[:, :2] - centers, centers - bounds[:, 2:])
    return np.linalg.norm(np.maximum(0., delta), axis=1)


def pixel_errors(distances):
    """Summarize only measured points. Missing or hidden samples have no residual."""
    values = np.asarray(distances)
    values = values[np.isfinite(values)]
    if not len(values):
        return None
    median, p90 = np.percentile(values, (50, 90))
    return dict(samples=int(len(values)), median_px=round(float(median), 3),
                p90_px=round(float(p90), 3))


def _opaque_hit(obj, graph, face):
    """Only identified character or blockout surfaces can establish an occlusion."""
    if obj.hide_render or obj.type != 'MESH' or not (obj.get('octap_blockout_id') or obj.find_armature()):
        return False
    evaluated = obj.evaluated_get(graph)
    if not evaluated.material_slots:
        return True
    polygons = evaluated.data.polygons
    if face < 0 or face >= len(polygons):
        return False
    index = polygons[face].material_index
    if index >= len(evaluated.material_slots):
        return False
    mat = evaluated.material_slots[index].material
    if mat is None:
        return True
    if mat.diffuse_color[3] < .99:
        return False
    if not mat.use_nodes or not mat.node_tree:
        return True
    output = next((n for n in mat.node_tree.nodes if n.type == 'OUTPUT_MATERIAL' and n.is_active_output), None)
    if output is None or not output.inputs['Surface'].is_linked:
        return False
    shader = output.inputs['Surface'].links[0].from_node
    if shader.type in ('BSDF_DIFFUSE', 'EMISSION'):
        return True
    if shader.type != 'BSDF_PRINCIPLED':
        return False
    alpha, transmission = shader.inputs['Alpha'], shader.inputs['Transmission Weight']
    return (not alpha.is_linked and alpha.default_value >= .99 and
            not transmission.is_linked and transmission.default_value <= .01)


def _blocked(scene, rig, head, projection, box):
    """Flag foreground coverage at multiple head probes in the visible image."""
    import bpy
    graph = bpy.context.evaluated_depsgraph_get()
    matrix = np.asarray(projection.view @ rig.matrix_world @ rig.pose.bones['head'].matrix)
    nearest = -np.max(head.points @ matrix[2,:3] + matrix[2,3])
    lo,hi = np.maximum(0.,box[:2]), np.minimum(1.,box[2:])
    if (hi <= lo).any() or nearest <= projection.near:
        return False
    for fraction in ((.5,.5),(.30,.50),(.70,.50),(.50,.30),(.50,.70)):
        uv = lo + (hi-lo)*fraction
        origin = projection.unproject(uv,projection.near)
        ray = projection.unproject(uv,nearest)-origin
        hit,_,_,face,obj,_ = scene.ray_cast(graph,origin,ray.normalized(),distance=ray.length)
        if not hit or not _opaque_hit(obj.original,graph,face):
            return False
    return True


def _faces(scene, camera, rig, shot, actor, size, fps):
    from .agent_screen_pose import Head, Projection
    from .previs_source_joints import observations

    first = int(shot['first'])+1
    observed = observations(shot,actor,size,fps)[:,:5]
    valid = ((observed[:,:,2] >= .65) & np.isfinite(observed).all(axis=2)
             & (observed[:,:,:2] > 1).all(2) & (observed[:,:,:2] < size-1).all(2))
    centers = np.full((len(valid),2), np.nan)
    extent = np.full(len(valid), np.nan)
    bounds = np.full((len(valid),4), np.nan)
    blocked = np.zeros(len(valid),bool)
    direct = np.full_like(centers,np.nan)
    asset = (actor.get('interaction_heads') or {}).get('path')
    if asset and Path(asset).is_file():
        try:
            with np.load(asset,allow_pickle=False) as archive:
                if 'confirmed_face_px' in archive and archive['confirmed_face_px'].shape == direct.shape:
                    direct = archive['confirmed_face_px']
        except (OSError, ValueError, EOFError, BadZipFile):
            pass
    found = np.isfinite(direct).all(1) & (direct>0).all(1) & (direct<size).all(1)
    try:
        head = Head(scene,rig) if valid.any() or found.any() else None
    except (KeyError,ValueError):
        head = None
    if head is None:
        return centers,extent,bounds,blocked
    for i in np.flatnonzero((valid.sum(1) >= 3) | found):
        points = observed[i,valid[i],:2]
        span = np.linalg.norm(np.ptp(points,axis=0)) if len(points)>=3 else 0.
        if not found[i] and span < max(2.,.003*size[1]):
            continue
        centers[i] = direct[i] if found[i] else np.median(points,axis=0)
        extent[i] = span
        scene.frame_set(first+int(i))
        if scene.camera != camera or rig.hide_render:
            continue
        try:
            pr = Projection(scene,camera)
            box = head.bounds(rig,pr)
            bounds[i] = box*np.tile(size,2)
            blocked[i] = _blocked(scene,rig,head,pr,box)
        except ValueError:
            continue
    return centers,extent,bounds,blocked


def review(scene, groups, data, results):
    size = np.array([data['width'],data['height']])
    original, sub = scene.frame_current, scene.frame_subframe
    try:
        for group in groups.values():
            cast = []
            for camera,rig,shot,actor in group:
                centers,extent,bounds,blocked = _faces(scene,camera,rig,shot,actor,size,data['fps'])
                known = np.isfinite(centers).all(1)
                inside = known & ((centers > .35*extent[:,None]) & (centers < size-.35*extent[:,None])).all(1)
                projected = np.isfinite(bounds).all(1)
                outside = (bounds[:,2:] <= 0).any(1) | (bounds[:,:2] >= size).any(1)
                first = int(shot['first'])+1
                results[rig]['source_face'] = dict(observed_frames=int(known.sum()),
                    unprojected_ranges=_ranges(known & ~projected, first),
                    blocked_probe_ranges=_ranges(known & projected & blocked, first),
                    cropped_ranges=_ranges(inside & projected & outside, first))
                visible = inside & projected & ~outside & ~blocked
                # At the picture boundary the projected box centre can lie outside its
                # visible contour. Use fully projected heads for this calibration.
                complete = visible & (bounds[:, :2] >= 0).all(1) & (bounds[:, 2:] <= size).all(1)
                middle = .5 * (bounds[complete, :2]+bounds[complete, 2:])
                results[rig]['source_face']['center_error'] = pixel_errors(
                    np.linalg.norm(middle-centers[complete], axis=1))
                deviation = outside_head(centers, bounds)
                misplaced = inside & projected & ~outside & (deviation > max(3., .02*size[1]))
                if misplaced.any():
                    worst = int(np.argmax(np.where(misplaced, deviation, -1.)))
                    results[rig]['source_face']['outside_envelope'] = dict(
                        ranges=_ranges(misplaced,first), worst_frame=first+worst,
                        max_px=round(float(deviation[worst]),3))
                cast.append((rig,actor,centers,extent,bounds))
            for (r,a,x,ex,bx),(s,b,y,ey,by) in combinations(cast,2):
                ta, tb = (set(map(str,v.get('source_person_ids', ()))) for v in (a,b))
                if not ta or not tb or ta & tb:
                    continue
                source_gap = np.linalg.norm(x-y,axis=1)
                generated_gap = .5*np.linalg.norm((bx[:,:2]+bx[:,2:])-(by[:,:2]+by[:,2:]),axis=1)
                separate = source_gap > np.maximum(.035*size[1],1.6*np.maximum(ex,ey))
                collapsed = separate & (generated_gap < .25*source_gap)
                if collapsed.any():
                    for rig,other in ((r,b),(s,a)):
                        results[rig]['source_face'].setdefault('merged_pairs',[]).append(
                            dict(other_tracks=other.get('source_person_ids',[]),ranges=_ranges(collapsed,first)))
    finally:
        scene.frame_set(original, subframe=sub)


def _eye_ray(scene, graph, projection, uv):
    """Identify the first opaque mesh and rigidly weighted bone at a source landmark."""
    start = projection.unproject(uv, projection.near)
    ray = projection.unproject(uv, projection.far) - start
    ok, _, _, face, hit, _ = scene.ray_cast(graph, start, ray.normalized(), distance=ray.length)
    if not ok:
        return ('', '')
    obj = hit.original
    if not _opaque_hit(obj, graph, face):
        return ('', 'unverified')
    owner = obj.find_armature()
    if not owner:
        return (obj.name, '')
    mesh = obj.evaluated_get(graph).data
    if not 0 <= face < len(mesh.polygons):
        return (owner.name, '')
    tags = set()
    for i in mesh.polygons[face].vertices:
        tag = next((obj.vertex_groups[g.group].name for g in mesh.vertices[i].groups
                    if g.weight > .5 and g.group < len(obj.vertex_groups)), '')
        tags.add(tag)
    return (owner.name, tags.pop() if len(tags) == 1 else '')


def _near_face_runs(points, side, size):
    """Use visible eyes and an approaching wrist, with the source forearm clear of both eyes."""
    cols = [1, 2, 7+side, 9+side]
    sample = points[:, cols]
    xy = sample[:, :, :2]
    trusted = (np.isfinite(sample).all(axis=(1,2)) & (sample[:,:,2] >= .65).all(axis=1)
               & (xy > 1).all(axis=(1,2)) & (xy < size-1).all(axis=(1,2)))
    eyes, elbow, wrist = xy[:,:2], xy[:,2], xy[:,3]
    eye_span = np.linalg.norm(eyes[:,0]-eyes[:,1], axis=1)
    limb = elbow-wrist
    delta = eyes-wrist[:,None,:]
    phase = np.sum(delta*limb[:,None,:], axis=2) / np.maximum(1., np.sum(limb*limb,axis=1)[:,None])
    separation = np.linalg.norm(delta-np.clip(phase,0.,1.)[:,:,None]*limb[:,None,:],axis=2).min(axis=1)
    proximity = np.linalg.norm(delta,axis=2).min(axis=1)
    valid = (trusted & (sample[:,:2,2] >= .85).all(axis=1) & (eye_span >= .02*size[1]) & (proximity <= 3.*eye_span)
             & (separation > .5*eye_span))
    return [(a,b) for a,b in _ranges(valid,0) if b-a+1 >= 6]


def _eye_swivel_run(scene, camera, rig, points, other_points, side, size, first, lo, hi):
    import bpy
    from mathutils import Quaternion
    from .agent_screen_pose import Projection
    from .previs_limb_refinement import local_pose
    from .previs_pose_constraints import _save_curve_samples, _restore

    prefix = ('left_', 'right_')[side]
    names = [prefix+n for n in ('upper_arm','forearm','hand')]
    bones = [rig.pose.bones[n] for n in names]
    head_tag = (rig.name, 'head')
    arm_tag = (rig.name, names[1])
    hand_tag = (rig.name, names[2])
    def observe(i):
        scene.frame_set(first+i)
        if rig.hide_render or scene.camera != camera:
            return None
        projection = Projection(scene,camera)
        graph = bpy.context.evaluated_depsgraph_get()
        xy = points[i,:,:2]
        radius = float(np.linalg.norm(xy[1]-xy[2])*.08)
        offsets = np.array([(0.,0.),(-radius,0.),(radius,0.),(0.,-radius),(0.,radius)])
        # Include both source eyes, the real hand, and the other cast's visible eyes and wrists.
        local = (xy[[1,2,9+side],None,:] + offsets).reshape(-1,2).tolist()
        for other in other_points:
            row = other[i,[1,2,9,10]]
            keep = np.isfinite(row).all(axis=1) & (row[:,2]>=.65) & (row[:,:2]>1).all(axis=1) & (row[:,:2]<size-1).all(axis=1)
            local.extend(row[keep,:2].tolist())
        hits = [_eye_ray(scene,graph,projection,np.asarray(p)/size) for p in local]
        world = [(rig.matrix_world@b.matrix) for b in bones]
        joints = [m.translation.copy() for m in world]
        if any(-(projection.view@p).z <= projection.near for p in joints):
            return None
        return dict(projection=projection,hits=hits,p=joints,hand_matrix=np.array(world[2]),
                    q=[b.rotation_quaternion.copy() for b in bones],basis=[m.to_quaternion() for m in world])
    rows = [observe(i) for i in range(lo,hi+1)]
    if any(r is None for r in rows):
        return None
    def witnessed(row):
        return any(row['hits'][col]==arm_tag and row['hits'][5-col]==head_tag for col in (0,5))
    if any(r['hits'][10] not in (arm_tag,hand_tag) for r in rows):
        return None
    if not any(witnessed(r) for r in rows[::2]) or not any(witnessed(r) for r in rows[1::2]):
        return None
    target = points[lo:hi+1,7+side,:2]
    if any((r['p'][2]-r['p'][0]).length<1.e-5 for r in rows):
        return None
    taper = [min(1., (j+1)/3. if lo>0 else 1., (len(rows)-j)/3. if hi<len(points)-1 else 1.) for j in range(len(rows))]
    def calculate(angle,training=False):
        turns, projected = [],[]
        step=2 if training else 1
        for row,scale in zip(rows[::step],taper[::step]):
            shoulder,elbow,wrist = row['p']
            turn=Quaternion((wrist-shoulder).normalized(),np.deg2rad(angle*scale))
            point=shoulder+turn@(elbow-shoulder)
            if -(row['projection'].view@point).z<=row['projection'].near:
                return None, None
            turns.append(turn)
            projected.append(row['projection'].project(point)[0]*size)
        return turns,np.asarray(projected)-target[::step]
    # Only alternate source exposures select the elbow-plane angle. The others decide acceptance.
    def fit_error(angle):
        _,delta=calculate(angle,training=True)
        return (float(np.median(np.linalg.norm(delta,axis=1))) if delta is not None else float('inf'),abs(angle))
    angle=min(range(-35,36),key=fit_error)
    if not angle:
        return None
    turns,delta=calculate(angle)
    _,raw=calculate(0)
    old=np.linalg.norm(raw,axis=1)
    new=np.linalg.norm(delta,axis=1)
    tol=max(3.,.02*size[1]); allowance=max(1.5,.005*size[1])
    if (np.any(new>old+.75) or np.any((old<=tol)&(new>tol)) or
            np.median(old[1::2]-new[1::2])<1. or
            np.any(np.linalg.norm(np.diff(delta,axis=0),axis=1)>np.linalg.norm(np.diff(raw,axis=0),axis=1)+allowance)):
        return None
    # Both segments turn around the same world axis. The forearm inherits the upper-arm turn.
    edits={names[0]:{},names[2]:{}}
    for j,(row,turn) in enumerate(zip(rows,turns)):
        for name,(orig,q) in zip(names,local_pose((row['q'],row['basis'],[turn,Quaternion()]),1.)):
            if name in edits:
                edits[name][first+lo+j]=(tuple(orig),tuple(q))
    from .compat import action_curves
    # Preserve subframe hand placement during playback/retiming, including any existing fractional arm keys.
    lower,upper=first+lo,first+hi
    times={f+.5 for f in range(lower,upper)}
    if lo>0:times.add(lower-.5)
    if hi<len(points)-1:times.add(upper+.5)
    paths={b.path_from_id('rotation_quaternion') for b in bones}
    ad=rig.animation_data
    for curve in action_curves(ad.action,ad.action_slot,require_slot=True):
        if curve.data_path in paths:
            times.update(float(k.co.x) for k in curve.keyframe_points if lower<k.co.x<upper and k.co.x%1)
    def hand_at(t):
        frame=int(np.floor(t))
        scene.frame_set(frame,subframe=t-frame)
        return np.asarray(rig.matrix_world@bones[2].matrix)
    hands={t:hand_at(t) for t in sorted(times)}
    prior,candidate,index=_save_curve_samples(rig,edits)
    kept=False
    try:
        gained=0
        for j,before in enumerate(rows):
            after=observe(lo+j)
            if after is None or np.max(np.abs(after['hand_matrix']-before['hand_matrix']))>1.e-5:
                return None
            actual=after['projection'].project(after['p'][1])[0]*size
            if np.linalg.norm((actual-target[j])-delta[j])>.1:
                return None
            h0,h1=before['hits'],after['hits']
            if (any(x==head_tag and y!=head_tag for x,y in zip(h0[:10],h1[:10])) or
                    any((x in (arm_tag,hand_tag))!=(y in (arm_tag,hand_tag)) for x,y in zip(h0[10:15],h1[10:15])) or h0[15:]!=h1[15:]):
                return None
            if j%2:
                gained+=sum(h0[k]==arm_tag and h1[k]==head_tag for k in (0,5))
        if gained and all(np.max(np.abs(hand_at(t)-old))<.001 for t,old in hands.items()):
            prior.use_fake_user=True
            candidate.name=rig.name+' · 贴面手臂'
            kept=True
            return dict(side=prefix[:-1],first=first+lo,last=first+hi,angle_deg=angle,
                        heldout_eye_rays_restored=gained,heldout_elbow_before_px=round(float(np.median(old[1::2])),3),
                        heldout_elbow_after_px=round(float(np.median(new[1::2])),3))
    finally:
        if not kept:_restore(rig,prior,candidate,index)


def refine_self_occluded_eyes(scene, camera, rig, shot, actor, size, fps):
    """Keep a source-visible hand pose while fitting the elbow on a fresh simplified cast."""
    from .previs_characters import stable_shoulders
    from .previs_source_joints import observations
    from .people_contact_groups import construction_mask
    if camera.data.type not in {'PERSP','ORTHO'} or not stable_shoulders(rig):
        return None
    ad=rig.animation_data
    if not ad or not ad.action or not ad.action_slot or ad.drivers or any(not t.mute and t.strips for t in ad.nla_tracks):
        return None
    size=np.asarray(size,dtype=float)
    dims=tuple(map(int,size))
    points=observations(shot,actor,dims,fps)
    if points is None:
        return None
    mask = construction_mask(shot,actor,np.arange(len(points)))
    if mask.any():
        points = points.copy()
        points[mask] = np.nan
    start,sub=scene.frame_current,scene.frame_subframe
    others=None;applied=[]
    try:
        for side in (0,1):
            prefix=('left_','right_')[side]
            if any(rig.pose.bones[prefix+n].constraints for n in ('upper_arm','forearm','hand')):
                continue
            for lo,hi in _near_face_runs(points,side,size):
                if others is None:
                    others=[p for a in shot.get('actors',[]) if a is not actor
                            and (p:=observations(shot,a,dims,fps)) is not None and len(p)==len(points)]
                result=_eye_swivel_run(scene,camera,rig,points,others,side,size,int(shot['first'])+1,lo,hi)
                if result:applied.append(result)
        return applied or None
    finally:
        if scene.frame_current!=start or scene.frame_subframe!=sub:
            scene.frame_set(start,subframe=sub)
