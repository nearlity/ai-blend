"""Register a passing actor against the first observed face after occlusion."""
import json

import numpy as np


def _curve(x):
    t = np.clip(x, 0., 1.)
    return t*t*(3.-2.*t)


def _sightline(src, size, fps, start):
    """A sustained side passage. Ignore a brief turn, re-entry or a foot plant."""
    face = src[:, :5]
    visible = (face[..., 2] >= .65) & np.isfinite(face).all(2)
    ticks = np.flatnonzero(visible.sum(1) >= 2)
    gaps = np.flatnonzero((np.diff(ticks) > .16*fps) & (np.diff(ticks) < fps))
    if len(gaps) != 1:
        return
    j = gaps[0]
    left, right = ticks[j:j+2]
    stop = min(start, right + round(.46*fps))
    seen = ticks[(ticks >= right) & (ticks < stop)]
    lead = ticks[(ticks >= left - .55*fps) & (ticks <= left)]
    if (len(seen) < max(5, .28*fps) or len(lead) < max(4, .18*fps)
            or np.count_nonzero(np.any(src[left:stop, 15:17, 2] > .60,axis=1)) >= max(3,.1*fps)):
        return
    xy = np.array([np.median(face[i, visible[i], :2], axis=0) for i in np.r_[lead, seen]])
    x, y = xy[-len(seen):].T
    # Fit the returning track from independent exposures. The detector often
    # resumes several frames later than the leading edge of the face.
    lo, hi = np.triu_indices(len(seen), k=2)
    speed = np.median((x[hi]-x[lo])/(seen[hi]-seen[lo]))
    direction = np.sign(speed)
    origin = np.median(x - speed*(seen-right))
    width, height = size
    distance = direction*(origin - np.median(xy[len(lead)-3:len(lead), 0]))
    if (not .09 < abs(speed)*fps/width < .95 or not .045 < distance/width < .38
            or np.median(abs(x - origin - speed*(seen-right))) > .013*width
            or direction*(xy[len(lead)-1,0]-xy[0,0]) <= .02*width
            or np.ptp(y) > .1*height or abs(np.median(y)-np.median(xy[:len(lead),1])) > .13*height):
        return
    return int(left), int(right), int(stop), float(origin), float(speed), float(np.median(y))


def _plan(track, view, size, fps, sight, clearance=None):
    """Move on the floor plane only. Keep the near actor and camera untouched."""
    left, right, stop, origin, speed, eye = sight
    t = np.arange(len(track))
    u, v, radius, z, front_x, front_y, front_radius, front_z = track.T
    middle = (t >= left) & (t <= right)
    emerged = (t >= right) & (t < stop)
    side = np.sign(speed)
    if (not np.isfinite(track).all() or not np.isfinite(view).all()
            or np.any(radius < .025*size[1]) or np.any(radius > .23*size[1])
            or not np.any((side*(u-front_x))[middle] < 0)
            or not np.any((side*(u-front_x))[middle] > 0)
            or np.min(z-front_z) < .38
            or abs(eye - front_y[right]) > 2.8*front_radius[right]
            or abs(origin-front_x[right]) > 2.5*front_radius[right]
            or np.max(abs(view[:, :2, 2])) > .15 or np.max(np.ptp(view[:,:2],axis=0)) > .09):
        return
    # Facial keypoints lie towards the leading edge of a profile. The head
    # radius is measured from the actual native block mesh, not the crop box.
    offset = -side * .48 * np.median(radius[emerged])
    anchor = origin + offset
    lag = np.median((anchor + speed*(t-right)-u)[emerged]) * side
    if lag < .18*np.median(radius[emerged]):
        return
    ramp = _curve((t-left)/max(1, right-left))
    # Duplicate exposures and holds must not move the actor backwards while
    # the offset is released. Ease out over forward travel in the image.
    if stop >= len(t)-1:
        return
    travel = np.maximum.accumulate(side*(u[stop:]-u[stop]))
    if travel[-1] < max(radius[stop], .35*abs(speed)*(len(travel)-1)):
        return
    fade = np.ones(len(t))
    fade[stop:] = 1.-_curve(travel/travel[-1])
    blend = ramp*fade
    heading = anchor + speed*(t-right)
    # Fit the missing interval, then return to the measured walk with a
    # slowly varying offset, not a sequence of per-frame detection snaps.
    shift = (heading-u)*_curve((stop-t)/max(1, stop-right))
    shift += side*lag*(1-_curve((stop-t)/max(1, stop-right)))
    shift = blend*np.clip(shift, -radius, radius)
    # Camera almost level: if eye height drifts when a hidden leg is
    # reconstructed, solve distance from eye height rather than lifting feet.
    f = view[:, 2, 0]
    cy = view[:, 2, 1]
    cx = view[:, 2, 2]
    right_axis, forward = view[:, 0].copy(), view[:, 1].copy()
    horizon = cy + f*forward[:,2]
    if (f <= 0).any() or np.any(abs(horizon-eye) < .08*size[1]):
        return
    desired_z = z*(horizon-v)/(horizon-eye)
    zfit = np.clip(np.median(desired_z[emerged]), z*.80, z*1.12)
    target_z = z + blend*(np.maximum(zfit, front_z + .50)-z)
    # Separate the actual traverse from noisy depth jumps on reacquisition.
    mid = (t > left) & (t < right)
    target_z[mid] = z[left] + (target_z[right]-z[left])*ramp[mid]
    # Limit the entire depth correction, never individual frames. The gap
    # is measured between the facing surfaces, including swinging limbs.
    # This leaves the lateral fit free to preserve the observed timing.
    if clearance is not None:
        gap = np.asarray(clearance)[left:]
        if not np.all(np.isfinite(gap)) or np.min(gap) <= .02:
            return
        approach = (z-target_z)[left:]
        nearer = approach > 1e-6
        if np.any(nearer):
            weight = min(1., np.min((gap[nearer]-.02)/approach[nearer]))
            target_z = z + weight*(target_z-z)
    if np.min(target_z-front_z) < .38:
        return
    # Keep height fixed even if the camera is tilted.
    right_axis[:,2] = forward[:,2] = 0.
    direction = (target_z - z)[:,None]*forward
    direction += (((u+shift-cx)*target_z - (u-cx)*z)/f)[:,None]*right_axis
    if np.max(np.linalg.norm(np.diff(direction,axis=0),axis=1))*fps > 3.:
        return
    return direction


def _sample(scene, cam, actors, frames, size):
    from bpy_extras.object_utils import world_to_camera_view
    from mathutils import Vector
    import bpy
    skins = [[o for o in actor.children_recursive if o.type == 'MESH'
              and o.find_armature() == actor] for actor in actors]
    if not all(skins):
        return
    centers = []
    for actor in actors:
        bone = actor.pose.bones['head']
        point = bone.bone.matrix_local.inverted() @ Vector(actor['octap_previs_head_center'])
        centers.append((actor, bone, point, .5*actor['octap_previs_head_width']))
    rows, views, base, clearance = [], [], [], []
    for frame in frames:
        scene.frame_set(frame)
        if any(obj.hide_render or obj.hide_viewport for obj in actors):
            return
        axis = cam.matrix_world.to_3x3().normalized()
        # A horizontal separating plane perpendicular to camera right.
        # The lateral term in _plan cannot move either body across it.
        normal = Vector((-axis.col[0].y, axis.col[0].x, 0.)).normalized()
        if normal.dot(-axis.col[2]) < .95:
            return
        graph = bpy.context.evaluated_depsgraph_get()
        limits = []
        for parts, extreme in zip(skins, (min, max)):
            depths = []
            for obj in parts:
                if obj.hide_render:
                    continue
                evaluated = obj.evaluated_get(graph)
                # Transform the plane once instead of every vertex.
                transform = evaluated.matrix_world
                local = transform.to_3x3().transposed() @ normal
                origin = transform.translation.dot(normal)
                depths.extend(v.co.dot(local)+origin for v in evaluated.data.vertices)
            if not depths:
                return
            limits.append(extreme(depths))
        clearance.append(limits[0]-limits[1])
        row = []
        for rig, bone, point, radius in centers:
            p = rig.matrix_world @ bone.matrix @ point
            v = world_to_camera_view(scene,cam,p)
            edge = world_to_camera_view(scene,cam,p+axis.col[0]*radius)
            row.extend((v.x*size[0],(1.-v.y)*size[1],(edge.x-v.x)*size[0],v.z))
        principal = world_to_camera_view(scene,cam,cam.matrix_world.translation-axis.col[2])
        views.append((tuple(axis.col[0]),tuple(-axis.col[2]),
                      (row[2]*row[3]/centers[0][3],(1.-principal.y)*size[1],principal.x*size[0])))
        rows.append(row)
        base.append(tuple(actors[0].delta_location))
    return np.array(rows),np.array(views),np.array(base),np.array(clearance)


def finish(scene, cast, data):
    from .previs_source_joints import observations
    from .previs_finish_ground import _insert
    if not cast or not any(a.get('gap_frames') for _,_,_,a in cast):
        return []
    size = data['width'],data['height']
    fps = data['fps']
    changes = []
    saved = scene.frame_current
    try:
        for cam, rig, shot, actor in cast:
            if (len(actor.get('source_person_ids',())) < 2 or not actor.get('gap_frames')
                    or any(shot.get(k) for k in ('contact_groups','held_props','paired_grip','seat_event','vehicle_view'))
                    or actor.get('support') or actor.get('seated_profile') or rig.get('octap_reveal_fit')):
                continue
            guard = json.loads(rig.get('octap_performance_guard','{}'))
            peers = [r for c,r,s,_ in cast if c==cam and s['id']==shot['id'] and r!=rig]
            if len(peers)!=1:
                continue
            pair = (rig, peers[0])
            if any(r.parent or r.constraints or not r.get('octap_previs_head_width')
                   or not r.get('octap_previs_head_center') or r.get('octap_block_preset')!='REFERENCE'
                   or r.get('octap_stage_locked') or r.get('octap_manual_actor_join') for r in pair):
                continue
            if not actor.get('data'):
                continue
            with np.load(actor['data'],allow_pickle=False) as bundle:
                indices = bundle['indices']
            if not len(indices) or not np.all(np.diff(indices)==1):
                continue
            begin = int(indices[0])
            end = int(guard['walk_exit'][0]) if 'walk_exit' in guard else int(indices[-1])
            src = observations(shot, actor, size, fps)[begin:end+1]
            sight = _sightline(src, size, fps, len(src)-1)
            if not sight:
                continue
            left,right,stop,*_ = sight
            # Limit the adjustment to the passage, including a return to
            # the unmodified path before the next event or screen exit.
            end = min(end, begin + stop + round(.65*fps))
            if end-begin-stop < .25*fps or np.any(src[stop:end-begin+1,15:17,2] >= .65):
                continue
            frames = range(shot['first']+1+begin,shot['first']+2+end)
            sample = _sample(scene,cam,pair,frames,size)
            if sample is None:
                continue
            track,view,base,clearance = sample
            delta = _plan(track,view,size,fps,sight,clearance)
            if delta is None:
                continue
            _insert(rig,[(frames[i],base[i]+delta[i],[]) for i in range(left,len(frames))])
            result = dict(shot=str(shot['id']), actor=str(actor['id']), first=frames[left],
                          face_return=frames[right], last=frames[-1], peak_m=round(float(np.linalg.norm(delta,axis=1).max()),4))
            rig['octap_reveal_fit'] = json.dumps(result)
            changes.append(result)
    finally:
        if saved != scene.frame_current:
            scene.frame_set(saved)
    return changes
