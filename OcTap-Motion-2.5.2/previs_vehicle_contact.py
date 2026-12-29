"""Recover a driver's support and a rigid car path from the same source exposures.

Worker code collects pixel evidence only. Blender solves against the actual camera,
hinge, wheel and stock skeleton after stage and ground correction.
"""
import json
import math

import numpy as np


def _smooth(x, radius):
    x = np.asarray(x, float)
    radius = min(int(radius), (len(x)-1)//2)
    if radius < 1:
        return x
    weights = np.arange(1, radius+2, dtype=float)
    kernel = np.r_[weights, weights[-2::-1]]
    return np.apply_along_axis(lambda v: np.convolve(np.pad(v, radius, mode='edge'),
                               kernel/kernel.sum(), mode='valid'), 0, x)


def _lamp_pair(image, box, side):
    """The far lamp may exit the crop. Require a tall near corner inside the vehicle."""
    import cv2

    x, y, x1, y1 = np.maximum(0, np.rint(box).astype(int))
    crop = image[y:y1, x:x1]
    h, w = crop.shape[:2]
    if min(h, w) < 48:
        return None
    b, g, r = cv2.split(crop.astype(np.float32))
    mask = ((r > 38) & (r > np.maximum(g, b)*1.22+10)).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((max(2, h//51),)*2, np.uint8))
    lamps = []
    for l, t, width, height, area in cv2.connectedComponentsWithStats(mask)[2][1:]:
        u, v = l+.5*width, t+.5*height
        if (.20*h < v < .84*h and .08*h < height < .57*h and .14*height < width < 1.45*height
                and max(10, .0006*w*h, .36*width*height) < area < .08*w*h):
            lamps.append((int(area), float(u), float(v), int(height)))
    if not lamps:
        return None
    _, near, middle, height = max(lamps)
    far = max((a for a in lamps if (near-a[1])*side > .23*w and abs(middle-a[2]) < .18*h),
              default=None)
    return [float(near+x), float(middle+y), height, None if far is None else float(far[1]+x)]


def _rear_evidence(rows, side, size, fps):
    """Accept only a sustained approach, not alternating box jitter or a camera zoom."""
    if len(rows) < max(7, .4*fps):
        return None
    t, box, lamp = zip(*rows)
    if np.max(np.diff(t)) > .25*fps or sum(a[3] is not None for a in lamp) < max(4, .14*len(rows)):
        return None
    box = np.asarray(box, float)
    w = box[:, 2]-box[:, 0]
    near = np.array([a[0] for a in lamp])
    nose = box[:, 2 if side > 0 else 0]
    span = (nose-near)*side
    heights = np.array([a[2] for a in lamp])
    n = max(3, len(rows)//7)
    def gain(x):
        return np.median(x[-n:])-np.median(x[:n])
    # An optical zoom scales both edges together. Require a separate growth
    # of the visible flank relative to the entire vehicle.
    if (gain(w) < .12*np.median(w) or gain(span/w) < .051 or gain(span) < .085*np.median(w)
            or gain(heights) < .055*np.median(heights) or np.median(w) < .095*size[0]
            or np.quantile(abs(np.diff(near))/w[1:], .95) > .08):
        return None
    return dict(side=side, frames=list(t), top=box[:,1].tolist(), bottom=box[:,3].tolist(), nose=nose.tolist(), lamps=list(lamp))


def _vehicle_tracks(data, shot, cancel):
    if __package__:
        from .previs_prop_observation import _images
    else:
        from previs_prop_observation import _images
    size = data['width'], data['height']
    for track in shot.get('object_tracks', ()):
        view = track.get('vehicle_view') or shot.get('vehicle_view', {})
        if (track.get('category') != 'vehicle' or view.get('near_end') != 'rear'
                or view.get('nose_side') not in ('left', 'right') or view.get('body') != 'pickup'
                or track.get('motion') not in ('moving', 'uncertain')):
            continue
        samples = {s['frame']: s['box'] for s in track.get('samples', ()) if s.get('source') != 'region'}
        if len(samples) < 8 or len(samples) < .75*(shot['end']-shot['first']):
            continue
        side = 1 if view['nose_side']=='right' else -1
        rows = []
        for t, frame in _images(data, shot['first'], set(samples), cancel):
            if frame.shape[:2] != size[::-1]:
                continue
            lamps = _lamp_pair(frame, samples[t], side)
            if lamps:
                rows.append((t, samples[t], lamps))
        result = _rear_evidence(rows, side, size, data['fps'])
        if result:
            result['track'] = str(track['id'])
            yield result


def _door_contact(pose, boxes, size, fps):
    """One arm follows a closing leaf and disappears while the vehicle stays in shot."""
    if len(boxes) < 4 or len(pose) < 6:
        return None
    x = np.asarray([row['box'] for row in boxes], float)[:, [0, 2]]
    edge = np.ptp(x, axis=0)
    if max(edge) < .11*size[0] or min(edge) > .09*size[0]:
        return None
    direction = 1 if edge[0] > edge[1] else -1
    if direction*(x[-1]-x[0])[np.argmax(edge)] < .10*size[0]:
        return None
    candidates = []
    for side in (0, 1):
        w, elbow = pose[:, 9+side], pose[:, 7+side]
        good = (w[:, 2] > .52) & (w[:, 1] > .14*size[1]) & (w[:, 1] < .81*size[1])
        indices = np.where(good)[0]
        if (len(indices) < max(5, .17*fps) or indices[0] > .24*len(pose)
                or indices[-1] > .93*len(pose) or np.max(np.diff(indices)) > .22*fps):
            continue
        delta = w[indices[-1], :2]-w[indices[0], :2]
        bend = good & (elbow[:, 2] > .45)
        if (delta[0]*direction < .065*size[0] or abs(delta[1]) > .19*size[1] or bend.sum() < 3
                or np.median(direction*(elbow[bend, 0]-w[bend, 0])) < .018*size[0]):
            continue
        candidates.append(dict(side=side, wrist=[[int(i), *w[i,:2].astype(float)] for i in indices]))
    return candidates[0] if len(candidates) == 1 else None


def _door_edge(data, shot, direction, cancel):
    """Track the outer dark pillar over a bright opening, ignoring the mirror."""
    if __package__:
        from .previs_prop_observation import _images
    else:
        from previs_prop_observation import _images
    import cv2
    sample = []
    count = shot['end']-shot['first']
    for _,frame in _images(data, shot['first'], set(range(count)), cancel):
        h,w = frame.shape[:2]
        if direction<0:
            frame = frame[:,::-1]
        area = frame[round(.21*h):round(.68*h),:round(.68*w)]
        gray = cv2.cvtColor(area,cv2.COLOR_BGR2GRAY)
        lo,hi = np.percentile(gray,[8,80])
        if hi-lo<40:
            return None
        first = np.argmax(gray<lo+.25*(hi-lo),axis=1)
        sample.append(float(np.percentile(first,94)/w))
    if (len(sample)!=count or sample[-1]-sample[0]<.13 or np.min(np.diff(sample))<-.065
            or np.max(np.diff(sample))>.085):
        return None
    edge = _smooth(np.maximum.accumulate(sample),1)
    return (edge if direction>0 else 1.-edge).tolist()


def _source(data, shot, actor):
    if __package__:
        from .previs_source_joints import observations
    else:
        from previs_source_joints import observations
    return observations(shot, actor, (data['width'], data['height']), data['fps'])


def _reaches_head(pose, side, fps):
    """Distinguish a wrist curling back to temple height from a raised door grip."""
    if len(pose)<max(7,.35*fps):
        return False
    p=pose[-max(6,round(.36*fps)):]
    hand,elbow,ear=p[:,9+side],p[:,7+side],p[:,3+side]
    span=p[:,6,:2]-p[:,5,:2]
    scale=np.linalg.norm(span,axis=1)
    known=(np.min(p[:,[5,6,3+side,7+side,9+side],2],axis=1)>.5)&(scale>4.)
    direction=(1 if side else -1)*span/np.maximum(scale[:,None],1.)
    folded=((elbow[:,:2]-hand[:,:2])*direction).sum(1)>.10*scale
    distance=np.linalg.norm(hand[:,:2]-ear[:,:2],axis=1)
    close=known&folded&(distance<.49*scale)&(abs(hand[:,1]-ear[:,1])<.20*scale)
    valid=np.flatnonzero(known)
    if len(valid)<5 or not close[-2:].any() or close.sum()<max(3,.105*fps):
        return False
    return bool(distance[valid[0]]-distance[valid[-1]]>.25*np.median(scale[known]))


def _approach(data, shot):
    """Reuse an earlier identity only with a matching body, explicit handle and lone reaching arm."""
    earlier = [s for s in data['shots'] if s['end'] <= shot['first'] and
               shot['first']-s['end'] < 4*data['fps'] and s.get('vehicle_view')]
    if not earlier:
        return None
    prev = earlier[-1]
    profile = prev['vehicle_view']
    if (profile.get('door') != 'closed' or len(prev.get('vehicle_observations', ())) != 1
            or any(profile.get(k) != shot['vehicle_view'].get(k) for k in ('body','livery','nose_side'))):
        return None
    semantic = (data.get('scene_continuity') or {}).get('performance_candidates', {})
    if not any('door handle' in str(a).lower() for s in semantic.get('shots', ())
               if str(s['shot'])==str(prev['id']) for p in s.get('subjects', ()) for a in p.get('actions', ())):
        return None
    views = prev['vehicle_observations'][0]['views']
    if not views:
        return None
    box = np.asarray(views[-1]['box'])
    found = []
    for actor in prev.get('actors', ()):
        pose = _source(data, prev, actor)[-max(6, round(.4*data['fps'])):]
        for side in (0, 1):
            wrist = pose[:, 9+side]
            near = np.min(abs(wrist[:, :1]-box[[0, 2]]), axis=1) < .055*data['width']
            good = (wrist[:,2] > .55) & near & (wrist[:,1] > box[1]) & (wrist[:,1] < box[3])
            if good.sum() >= .48*len(pose) and np.ptp(wrist[good,1]) > .07*data['height']:
                found.append((actor,side))
    if len(found)!=1:
        return None
    actor,side = found[0]
    pose = _source(data, prev, actor)
    # A visible elbow, hidden wrist, and subsequent reappearance through
    # the same side identify the first grip and its physical release.
    wrist = pose[:,9+side]
    elbow = pose[:,7+side]
    covered = (elbow[:,2]>.55) & (wrist[:,2]<.4)
    seen = np.where(wrist[:,2]>.55)[0]
    evidence = None
    if (len(seen)>6 and seen[0]>.3*len(pose) and covered[:seen[0]].mean()>.65
            and seen[-1]>len(pose)-.14*data['fps'] and len(prev['actors'])==2):
        lift = seen[wrist[seen,1] <= wrist[seen[-1],1]+.12*data['height']]
        if len(lift) and lift[-1]>seen[0]+.5*data['fps']:
            evidence = dict(actor=str(actor['id']),side=side,vehicle=str(prev['vehicle_observations'][0]['id']),
                            release=int(seen[0]),lift=int(lift[lift>seen[0]][0]),
                            to_head=_reaches_head(pose,side,data['fps']))
    return str(actor.get('color_id',actor['id'])),prev,evidence


def collect(data, folder, cancel, retake=None):
    """Annotate automatic takes. A missing or ambiguous observation is a no-op."""
    result = []
    for shot in data.get('shots', ()):
        if retake and str(shot['id']) != str(retake):
            continue
        view = shot.get('vehicle_view') or {}
        if not view:
            continue
        cancel()
        evidence = {}
        if view.get('near_end') == 'rear':
            roads = list(_vehicle_tracks(data, shot, cancel))
            if roads:
                evidence['rear'] = roads
        subjects = shot.get('actors', ())
        cars = shot.get('vehicle_observations', ())
        if (view.get('door') == 'closing' and view.get('body') == 'pickup'
                and len(subjects)==1 and len(cars)==1):
            actor = subjects[0]
            hand = _door_contact(_source(data, shot, actor), cars[0].get('views', ()),
                                 (data['width'], data['height']), data['fps'])
            if hand:
                hand.update(actor=str(actor['id']), vehicle=str(cars[0]['id']))
                direction = np.sign(hand['wrist'][-1][1]-hand['wrist'][0][1])
                edge = _door_edge(data,shot,direction,cancel)
                if edge:
                    hand['edge'] = edge
                prior = _approach(data, shot)
                if prior:
                    identity,prev,approach = prior
                    hand['approach_identity'] = identity
                    actor['color_id'] = identity
                    if approach and not retake:
                        prev.setdefault('vehicle_contact',{})['approach'] = approach
                        result.append(str(prev['id']))
                evidence['door'] = hand
        if evidence:
            shot['vehicle_contact'] = evidence
            result.append(str(shot['id']))
    return result


def _rear_pose(camera, lens, dimensions, xyz, side, near, far, nose, depth, weight):
    """Search yaw on a fixed road. A lamp ray and the front edge fix translation.

    The near lamp supplies a ray through the real light, not the image box
    centre. After the other lamp leaves frame retain wheel-derived range.
    """
    eye = camera[:3, 3]
    right, up, back = camera[:3, :3].T
    f, cx, cy = lens
    width, length, height = dimensions
    axis = -back[:2]/np.linalg.norm(back[:2])
    heading = math.atan2(-axis[0], axis[1])
    yaw = heading-side*np.linspace(-.12, 1.40, 173)
    c, s = np.cos(yaw), np.sin(yaw)
    lamp = np.array([side*.446*width, -.501*length, .064*height])
    anchors = np.array([lamp, lamp*[-1,1,1], [side*.47*width, .485*length,-.09*height]])
    x, y, z = anchors.T
    offsets = np.stack([c[:,None]*x-s[:,None]*y, s[:,None]*x+c[:,None]*y,
                        np.broadcast_to(z+xyz[2]-eye[2], (len(c),3))], axis=-1)
    # For a candidate heading solve x,y from the measured camera rays with a
    # soft range prior. No vertical translation or scaling of the car.
    rays = right+((np.array([near[0],far if far is not None else near[0],nose])-cx)/f)[:,None]*back
    depths = np.maximum(.4, depth-offsets@back)
    coefficient = np.array([1., .4 if far is not None else 0., 1.0])
    factors = coefficient/depths
    a = rays[None,:,:2]*factors[:,:,None]
    b = -(offsets*rays[None,:,:]).sum(-1)*factors
    a = np.concatenate([a,np.broadcast_to(weight*axis/depth,(len(c),1,2))], axis=1)
    b = np.column_stack([b,np.full(len(c),weight)])
    at = a.transpose(0,2,1)
    centers = np.linalg.solve(at@a,(at@b[...,None]))[:,:,0]
    points = offsets.copy()
    points[:,:,:2] += centers[:,None,:]
    actual = -points@back
    error = ((a@centers[...,None])[:,:,0]-b)
    loss = (error**2).sum(axis=1)
    v = cy-f*(points[:,0]@up)/np.maximum(.1,actual[:,0])
    loss += (.23*(v-near[1])/f)**2
    loss[(actual.min(axis=1)<.25) | (abs(centers@axis-depth)>.28*depth)] = np.inf
    i = int(np.argmin(loss))
    if not np.isfinite(loss[i]):
        return None
    return np.r_[centers[i]+eye[:2],xyz[2],yaw[i]]


def _lens(view, size):
    return (view.unit*size[0]/view.span_x, -view.left*size[0]/view.span_x,
            view.top*size[1]/view.span_y)


def _framing(camera, lens, points, target_y):
    """Fit one vertical offset and principal point for a level road across a whole cut."""
    depth = (camera[:3,3]-points)@camera[:3,2]
    vertical = (points-camera[:3,3])@camera[:3,1]
    if np.any(depth<.22):
        return None
    f, _, cy = lens
    slope = f*(camera[2,1]+vertical*camera[2,2]/depth)/depth
    return np.column_stack((slope, np.ones(len(points)), target_y-cy+f*vertical/depth))


def _tracked_tilt(anchors, height, fps):
    """A coherent end-of-cut framing error can indicate a missing tilt.

    Require the lamp and a second visible feature to agree on the direction.
    Ignore isolated changes in the detected roofline and small residuals.
    """
    if len(anchors)<max(.6*fps,8):
        return None
    residual=np.array([r[0] for r in anchors])
    if not np.all(np.isfinite(residual)):
        return None
    trend=_smooth(residual,round(.16*fps))
    consistent=np.array([len(r)>1 and abs(r[0])>.064*height
                         and np.any(np.sign(r[0])*r[1:]>.04*height) for r in anchors])
    span=max(3,round(.2*fps))
    if (np.ptp(trend)<.083*height or np.max(abs(trend))>.23*height
            or max(consistent[:span].sum(),consistent[-span:].sum())<.7*span):
        return None
    return np.clip(trend,-.16*height,.16*height)


def _reframe_road(camera, frames, height, width, moving, ticks=(), fps=30.):
    from .previs_stage_scene import _curves
    if (not frames or camera.parent or camera.constraints or camera.data.users!=1 or
            any(c.data_path=='shift_y' for c in _curves(camera.data)) or
            any(c.data_path=='delta_location' for c in _curves(camera))):
        return
    equations = np.vstack(frames)
    # Median residual over the whole motion keeps a tracking camera's original
    # response, including deliberate tilt. Do not chase the box at every tick.
    offsets = np.linspace(-.56 if moving else -2.9,.38,201)
    residual = equations[:,2,None]-equations[:,0,None]*offsets
    shift = np.clip(np.median(residual,axis=0),-.28*height,.28*height)
    loss = np.mean(abs(residual-shift[None,:]),axis=0)+abs(offsets)*1.5
    i = np.argmin(loss)
    dz,dy=0.,0.
    if loss[i] < .72*np.mean(abs(equations[:,2])):
        dz,dy=float(offsets[i]),float(shift[i])
        camera.delta_location.z += dz
        camera.data.shift_y += dy/width
    if moving and len(ticks)==len(frames):
        anchors=[eq[:,2]-dz*eq[:,0]-dy for eq in frames]
        tilt=_tracked_tilt(anchors,height,fps)
        if tilt is not None:
            baseline=camera.data.shift_y
            for f,y in zip(ticks,tilt):
                camera.data.shift_y=baseline+float(y/width)
                camera.data.keyframe_insert('shift_y',frame=f)
            for curve in _curves(camera.data):
                if curve.data_path=='shift_y':
                    for pt in curve.keyframe_points:
                        pt.interpolation='LINEAR'


def _drive(scene, cam, shot, row, size, fps, objects):
    from mathutils import Quaternion
    from .agent_screen_pose import Projection
    from .previs_stage_scene import _curves
    sid = str(shot['id'])
    key = 'shot-'+sid+'-vehicle-'+row['track']
    vehicle = next((o for o in scene.objects if o.get('octap_previs_shot_id')==sid
                    and str(o.get('octap_object_track_id'))==row['track']
                    and o.get('octap_object_track_asset')=='vehicle.pickup'), None)
    moving = vehicle is not None
    if not moving:
        vehicle = objects.get(key)
    if not vehicle or vehicle.parent or vehicle.constraints or (not moving and vehicle.get('octap_scene_part_kind') != 'vehicle.pickup'):
        return None
    start = 1+shot['first']
    times = row['frames']
    lamps = np.array(row['lamps'], dtype=float)
    far = lamps[:,3]
    both = np.isfinite(far)
    gaps = abs(lamps[both,0]-far[both])
    if len(gaps)<3 or min(gaps)<=0:
        return None
    initial = np.median(gaps[:max(3, len(gaps)//8)])
    radius = round(.13*fps)
    heights = _smooth(lamps[:,2], radius)
    gain = _smooth(np.interp(times,np.array(times)[both],gaps)/initial, radius)
    chosen = []
    camera_samples = []
    for i,t in enumerate(times):
        scene.frame_set(start+t)
        view = Projection(scene, cam)
        if vehicle.hide_render or not view.unit:
            return None
        world = np.asarray(view.world)
        xyz = np.array(vehicle.location)
        forward = -world[:2,2]
        if np.linalg.norm(forward)<.65:
            return None
        depth = (xyz[:2]-world[:2,3])@(forward/np.linalg.norm(forward))
        if depth <= .4:
            return None
        # Static classifications can hide a slow reverse. Lamp separation
        # measures the missing approach even while the box centre barely moves.
        if not moving:
            depth = (depth-.5*vehicle.dimensions.y)/np.clip(gain[i],1.,1.6)+.5*vehicle.dimensions.y
        else:
            # A clipped tailgate drops out of the silhouette fit. Use its
            # surviving measured lamp height as an additional range constraint.
            length = vehicle.dimensions.y
            light = _lens(view,size)[0]*.22*vehicle.dimensions.z/heights[i]
            depth = max(depth, min(depth+1.05, light+.50*length))
        dims = vehicle.dimensions
        pose = _rear_pose(world,_lens(view,size), (dims.x*(.86 if moving else .92),dims.y*.98,dims.z*.97),
                          xyz,row['side'],lamps[i,:2],far[i] if both[i] else None,row['nose'][i],depth,
                          .85 if moving else .16)
        if pose is None:
            return None
        chosen.append(pose)
        camera_samples.append((world, _lens(view,size)))
    chosen = np.asarray(chosen)
    chosen[:,3] = np.unwrap(chosen[:,3])
    # Reject isolated jumps in an automatic outline, then smooth in time.
    window = max(1,round(.06*fps))
    chosen = _smooth([np.median(chosen[max(0,i-window):i+window+1], axis=0)
                      for i in range(len(chosen))], radius)
    frames = range(start+times[0], start+times[-1]+1)
    path = np.array([np.interp(np.array(frames)-start,times,axis) for axis in chosen.T]).T
    if np.max(np.linalg.norm(np.diff(path[:,:2],axis=0),axis=1)) > 18/fps:
        return None
    constraints = []
    for i, (pose,(camera,lens)) in enumerate(zip(chosen,camera_samples)):
        c,s = math.cos(pose[-1]), math.sin(pose[-1])
        a,b,h = dims.x*(.86 if moving else .92),dims.y*.98,dims.z*.97
        mat = np.array([[c,-s,0.],[s,c,0.],[0.,0.,1.]])
        points = np.array([[row['side']*.446*a,-.501*b,.064*h],
                           [row['side']*.42*a,-.32*b,-.5*h],
                           [row['side']*.4*a,-.1*b,.5*h]])@mat.T+pose[:3]
        target = np.array([lamps[i,1],row['bottom'][i],row['top'][i]])
        # A cropped rear tyre is a lower bound, not a contact on the image edge.
        valid = np.array([True,target[1]<size[1]*.975, target[2]>size[1]*.03])
        eq = _framing(camera,lens,points[valid],target[valid])
        if eq is not None:
            constraints.append(eq)
        if i%max(1,round(fps/3))==0:
            from .previs_stage_scene import _head
            for actor in scene.objects:
                if actor.type=='ARMATURE' and actor.get('octap_previs_shot_id')==sid:
                    scene.frame_set(start+times[i])
                    if not actor.hide_render:
                        point = np.asarray(_head(actor))
                        d = (camera[:3,3]-point)@camera[:3,2]
                        if d>1:
                            constraints.append(np.tile([lens[0]/d,1.,0.],(12,1)))
    ticks=[] if shot.get('actors') else [start+t for t in times]
    _reframe_road(cam,constraints,size[1],size[0],moving,ticks,fps)
    # Keep all separately generated trim on the same rigid transform.
    parts = [vehicle]
    if not moving:
        parts.extend(o for k,o in objects.items() if k.startswith(key+'-') and not o.parent
                     and not k.endswith('-door') and (o.location-vehicle.location).length < .001)
    for obj in parts:
        channel = 'rotation_quaternion' if obj.rotation_mode=='QUATERNION' else 'rotation_euler'
        for frame,(x,y,z,yaw) in zip(frames,path):
            obj.location = x,y,z
            if channel=='rotation_quaternion':
                obj.rotation_quaternion = Quaternion((0.,0.,1.),float(yaw))
            else:
                obj.rotation_euler.z = float(yaw)
            obj.keyframe_insert('location', frame=frame)
            obj.keyframe_insert(channel, frame=frame)
        for curve in _curves(obj):
            if curve.data_path in ('location', channel):
                for pt in curve.keyframe_points:
                    pt.interpolation='LINEAR'
    return dict(type='rear', track=row['track'], lamps=len(chosen), paired=int(both.sum()),
                travel_m=round(float(np.linalg.norm(path[-1,:2]-path[0,:2])),3),
                yaw_deg=round(float(np.rad2deg(path[-1,3]-path[0,3])),2))

def _rig(scene, sid, actor):
    from .base_bodies import NAMES
    rigs = [o for o in scene.objects if o.type=='ARMATURE' and o.get('octap_previs_shot_id')==sid
            and str(o.get('octap_previs_actor'))==actor and o.get('octap_block_preset')=='REFERENCE'
            and not o.get('octap_custom_character') and not o.constraints and not o.parent
            and o.animation_data and o.animation_data.action and all(k in o.pose.bones for k in NAMES)]
    return rigs[0] if len(rigs)==1 else None


def _write(scene, rig, rotations, roots, frames):
    """Rebake only generated pose channels. Keep object movement, visibility and slots."""
    import bpy
    from .base_bodies import MODEL_TO_BODY
    from .compat import action_curves
    from .previs_scene import bake
    from .previs_stage_scene import _curves
    anim = rig.animation_data
    action, slot = anim.action, anim.action_slot
    curves = {(c.data_path,c.array_index):c for c in _curves(rig)}
    world = np.asarray(rig.matrix_world)
    local = world[:3,:3].T
    if not np.allclose(local@local.T, np.eye(3), atol=1.e-4):
        return False
    temp = None
    try:
        temp = bake(bpy.context, rig, local@rotations@MODEL_TO_BODY, (roots-world[:3,3])@local.T,
                    np.array(frames, float))
        sources = list(action_curves(temp))
        if any((c.data_path,c.array_index) not in curves for c in sources):
            return False
        for src in sources:
            dst = curves[src.data_path,src.array_index]
            values = np.empty(len(src.keyframe_points)*2, dtype=np.float32)
            src.keyframe_points.foreach_get('co',values)
            dst.keyframe_points.clear()
            dst.keyframe_points.add(len(values)//2)
            dst.keyframe_points.foreach_set('co',values)
            for k in dst.keyframe_points:
                k.interpolation='LINEAR'
            dst.update()
    finally:
        anim.action = action
        anim.action_slot = slot
        if temp and not temp.users:
            bpy.data.actions.remove(temp)
    # Generic standing support can add a second animated offset after FK.
    # Keep the offset used to solve this seated pose throughout the cut.
    for c in curves.values():
        if c.data_path == 'delta_location':
            value = c.evaluate(frames[0])
            for pt in c.keyframe_points:
                pt.co.y = value
            c.update()
    return True


def _unit(v):
    return v/max(np.linalg.norm(v),1.e-9)


def _horizontal(forward):
    forward = _unit(np.r_[forward[:2],0.])
    up = np.array([0.,0.,1.])
    return np.column_stack((np.cross(up,forward),-forward,up))


def _seated(rest, body, count):
    from .previs_detail_back import _aim
    lateral, back, up = body.T
    result = np.tile(body, (count,len(rest),1,1))
    for side in (0,1):
        thigh, shin, ankle = 1+side,4+side,7+side
        result[:,thigh] = _aim(body@(rest[shin]-rest[thigh]),-back-.15*up)@body
        result[:,shin] = _aim(body@(rest[ankle]-rest[shin]),-up-.48*back)@body
    return result


def _arm(rest, frame, shoulder, side, target, pole, tip):
    from .previs_detail_hand import _elbow
    from .previs_detail_back import _aim
    upper, lower = 16+side,18+side
    a = rest[lower]-rest[upper]
    b = tip-rest[lower]
    elbow, end = _elbow(shoulder,target,pole,np.linalg.norm(a),np.linalg.norm(b))
    basis = frame[upper]
    frame[upper] = _aim(basis@a,elbow-shoulder)@basis
    frame[lower] = _aim(basis@b,end-elbow)@basis
    frame[20+side] = frame[22+side] = frame[lower]
    return end


def _tips(scene, rig, rest):
    """Reference blocks can end at the forearm shell, beyond the wrist pivot."""
    from .base_bodies import NAMES
    mesh = next((o for o in scene.objects if o.type=='MESH' and o.find_armature()==rig),None)
    tips = []
    for s in (0,1):
        tip = rest[20+s].copy()
        if mesh:
            idx = mesh.vertex_groups.find(NAMES[18+s])
            verts = np.array([v.co[:] for v in mesh.data.vertices
                              if any(g.group==idx and g.weight>.5 for g in v.groups)])
            if len(verts)>=4:
                d = (verts-tip)@_unit(tip-rest[18+s])
                if .035<max(d)<.21:
                    tip = verts[d>=max(d)-.03].mean(axis=0)
        tips.append(tip)
    return np.array(tips)


def _target(points, threshold=.5):
    ok = points[:,2] > threshold
    if ok.sum() < 3:
        return None
    return np.median(points[ok,:2], axis=0).astype(float)


def _profile_progress(points, sign, width, fps, observed, yaw):
    """Follow a measured profile through a nose dropout, keeping both anchors."""
    eye = points[:,2 if sign>0 else 1]
    ear = points[:,4 if sign>0 else 3]
    visible = ((eye[:,2]>.75) & (ear[:,2]>.75)
               & (eye[:,0]>=0.) & (eye[:,0]<width) & (eye[:,1]>=0.)
               & (ear[:,0]>=0.) & (ear[:,0]<width) & (ear[:,1]>=0.))
    span = sign*(eye[:,0]-ear[:,0])/width
    ticks = np.flatnonzero(observed)
    for lo,hi in zip(ticks[:-1],ticks[1:]):
        if not (.4*fps<hi-lo<3.*fps and visible[lo] and visible[hi]):
            continue
        delta = span[hi]-span[lo]
        change = sign*(yaw[hi]-yaw[lo])
        if abs(delta)<.024 or abs(change)<np.deg2rad(12.) or change*delta>=0.:
            continue
        ids = lo+np.flatnonzero(visible[lo:hi+1])
        if len(ids)<.72*(hi-lo) or np.max(np.diff(ids))>.32*fps:
            continue
        height = np.abs(eye[ids,1]-ear[ids,1])/width
        if (not np.isfinite(height+span[ids]).all() or np.min(span[ids])<.018
                or np.max(span[ids])>.25 or np.max(height)>.65*np.min(span[ids])):
            continue
        # Use the timing of the near ear and eye. Reject swaps, reversals,
        # and plateaus interrupted by a second turn during the missing span.
        phase = (span[ids]-span[lo])/delta
        if (np.min(phase)<-.14 or np.max(phase)>1.14
                or np.max(np.maximum.accumulate(phase)-phase)>.18):
            continue
        phase = .5*(np.maximum.accumulate(phase)+np.minimum.accumulate(phase[::-1])[::-1])
        phase = _smooth(np.interp(np.arange(lo,hi+1),ids,phase),round(.09*fps))
        if np.max(abs(np.diff(phase)))*fps>4.:
            continue
        arc = yaw[lo] + sign*change*np.clip(phase[1:-1],0.,1.)
        if np.max(np.abs(arc-yaw[lo+1:hi])) <= np.deg2rad(14.):
            yaw[lo+1:hi] = arc


def _gaze(points, sign, width, fps):
    # In a side view the nose-to-near-ear span contracts as the driver turns
    # away from the lens. Keep the seat still while the face turns independently.
    ear = points[:,4 if sign>0 else 3]
    nose = points[:,0]
    ok = (ear[:,2]>.55) & (nose[:,2]>.53)
    if ok.sum() < .25*len(points):
        return None
    span = sign*(nose[ok,0]-ear[ok,0])/width
    low, high = np.quantile(span,[.15,.85])
    if high-low < .04 or high<.068 or low<-.02:
        return None
    yaw = np.clip((high-span)/(high-low),0.,1.)*np.deg2rad(63.)*sign
    smooth = np.interp(np.arange(len(points)),np.where(ok)[0],yaw)
    _profile_progress(points,sign,width,fps,ok,smooth)
    return _smooth(smooth,round(.18*fps))


def _cabin_layout(view, size, points, state, rest, tips, center):
    from mathutils import Vector
    from .previs_deck_contact import _positions
    sign, side = state['sign'],state['side']
    w,h = size
    near = _target(points[:,9+side])
    shoulder = _target(points[:,5+side])
    ear = _target(points[:,3+side])
    if any(p is None for p in (near,shoulder,ear)):
        return None
    # A head's centre lies between the two ears in profile, moving towards
    # the shoulder axis as the measured near ear turns out of view.
    head = np.array([.5*(ear[0]+shoulder[0]+sign*.08*w),ear[1]])
    if not (0.<head[0]<w and 0.<head[1]<.55*h and sign*(near[0]-head[0])>.24*w):
        return None
    anchor = head/size
    body = _horizontal(sign*np.array(view.world)[:3,0])
    left, back, up = body.T
    forward = -back
    support = _seated(rest,body,1)
    pos = _positions(support,np.zeros((1,3)),rest)[0]
    offset = pos[15]+body@(center-rest[15])
    # Fit a single mount, steering-column length and seat depth. The visible
    # grip is on the near rim. The far arm stays lower if not independently seen.
    desired = near+.15*(near-shoulder)
    target = np.array([desired[0]/w,desired[1]/h])
    best = None
    for depth in np.linspace(.76,1.48,37):
        root = np.array(view.unproject(anchor,depth))-offset
        for reach in np.linspace(.53,.66,8):
            for rise in np.linspace(.22,.36,8):
                wheel = root+forward*reach+rise*up
                hand = wheel+(.161 if side==0 else -.161)*left
                projected = view.project(Vector(hand))[0]
                sh = view.project(Vector(root+pos[16+side]))[0]
                delta = np.linalg.norm(hand-root-pos[16+side])
                limit = np.linalg.norm(rest[16+side]-rest[18+side])+np.linalg.norm(tips[side]-rest[18+side])
                score = (np.linalg.norm(projected-target)+.18*np.linalg.norm(sh-shoulder/size)
                         +.42*max(0.,delta-limit+.04))
                if best is None or score<best[0]:
                    best = score,root,wheel,body
    return best[1:] if best and best[0]<.17 else None


def _fold_release(points, fps):
    """A side-on hug of the forearms ends when both hands drop below the sill."""
    if len(points)<fps or points.shape[1]<11:
        return None
    arms = points[:,[5,6,7,8,9,10]]
    shoulder, elbow, hand = arms[:,:2], arms[:,2:4], arms[:,4:]
    lengths = np.linalg.norm(elbow[:,:,:2]-shoulder[:,:,:2],axis=-1)
    known = (shoulder[:,:,2]>.45) & (elbow[:,:,2]>.5)
    if known.sum()<.45*fps:
        return None
    span = float(np.median(lengths[known]))
    if span<1:
        return None
    # In profile the two wrists are foreshortened. A hand stays by the
    # opposite elbow even while both elbows travel with the shoulders.
    near = np.linalg.norm(hand[:,:,:2]-elbow[:,::-1,:2],axis=-1)<.53*span
    held = ((hand[:,:,2]>.50)&near&known[:,::-1]).any(1) & known.all(1)
    joined = np.linalg.norm(elbow[:,0,:2]-elbow[:,1,:2],axis=-1)<.64*span
    idx = np.where(held&joined)[0]
    if (len(idx)<.7*fps or idx[0]>.25*fps or idx[-1]-idx[0]<.65*fps
            or len(points)-idx[-1]<.6*fps):
        return None
    last = int(idx[-1])
    missing = (hand[:,:,2]<.46).all(1)
    # Do not infer a release from a tracker outage or a second gesture.
    after = np.where((np.arange(len(points))>last)&known.any(1))[0]
    if len(after)<.45*fps or missing[after].mean()<.90:
        return None
    valid = known[after].all(1)
    if valid.sum()<.28*fps:
        return None
    rise = elbow[:,:,1]-shoulder[:,:,1]
    open_arms = np.where((np.mean(rise,axis=1) > np.median(rise[idx].mean(1))+.08*span)
                         & known.all(1)&missing & (np.arange(len(points))>last))[0]
    if len(open_arms)<.2*fps or open_arms[0]-last>.32*fps:
        return None
    return last


def _window_performance(scene, rig, frames, pose, fps, near_side):
    from mathutils import Matrix
    from .base_bodies import NAMES
    from .previs_detail_back import _aim, _rotation
    from .previs_prop_posture import _curves, _record
    release = _fold_release(pose,fps)
    if release is None or len(pose)!=len(frames):
        return None
    from . import previs_driving_dialogue as dialogue
    drop = dialogue.drop_center(pose,release,fps)
    swing = [dialogue.arm_swing(pose,release,fps,s) for s in (0,1)]
    sign = 1 if near_side else -1
    # Keep a stable inclination through occlusion. The wrists establish the
    # hold, the higher-confidence shoulder/elbow pairs determine its slope.
    slopes = []
    for s in (0,1):
        shoulder,elbow = pose[:release+1,5+s],pose[:release+1,7+s]
        dx,dy = (elbow[:,:2]-shoulder[:,:2]).T
        known = (np.minimum(shoulder[:,2],elbow[:,2])>.55)&(dy>1.)
        slopes.append(float(np.median(dx[known]/dy[known])) if known.sum()>.20*fps else None)
    ids = (13,14,16,18,17,19,15)
    bones = {i:rig.pose.bones[NAMES[i]] for i in ids}
    if any(len(_curves(rig,bone))!=4 for bone in bones.values()):
        return None
    rest = np.array([rig.data.bones[n].head_local[:] for n in NAMES])
    tips = _tips(scene,rig,rest)
    # The second ear becomes visible as the passer-by turns to the driver.
    near,far,nose = pose[:,3+near_side],pose[:,4-near_side],pose[:,0]
    ok = (near[:,2]>.55)&(nose[:,2]>.55)
    gaze = None
    if ok.sum()>.3*fps and (far[ok,2]>.53).sum()>.25*fps:
        pitch = np.clip((nose[ok,1]-near[ok,1])/np.maximum(1.,abs(nose[ok,0]-near[ok,0])),0.,.8)
        facing = np.clip((far[ok,2]-.43)*4.,0.,1.)
        gaze = _smooth(np.column_stack([np.interp(np.arange(len(frames)),np.where(ok)[0],x)
                                        for x in (pitch,facing)]),round(.25*fps))
    else:
        ids=ids[:-1]
    output = {i:[] for i in ids}
    for i,f in enumerate(frames):
        scene.frame_set(f)
        chest = rig.pose.bones[NAMES[9]]
        basis = np.array((chest.matrix@chest.bone.matrix_local.inverted()).to_3x3())
        left,back,up = basis.T
        front = -back
        t = np.clip((i-drop+.175*fps)/(.50*fps),0.,1.)
        for s in (0,1):
            reach = np.clip((t-(.24 if s==near_side else 0.))/.76,0.,1.)
            reach = reach*reach*(3.-2.*reach)
            out = left if not s else -left
            a,b,c = 16+s,18+s,13+s
            # Protract the clavicles, leaving room for the forearms without
            # lifting the elbows. The nearer hand folds above the other.
            near_arm = s==near_side
            roll = (34. if near_arm else 37.)*(1. if s else -1.)
            clavicle = basis@_rotation(2,roll*(1.-reach))
            forward = .27 if near_arm else .23
            down = .045*out-up
            if reach<1. and slopes[s] is not None and scene.camera:
                # Intersect the upper arm's swing plane with the measured
                # shoulder-elbow line back-projected through the camera.
                view = np.asarray(scene.camera.matrix_world.inverted()@rig.matrix_world)
                joint = np.array(bones[c].head)+clavicle@(rest[a]-rest[c])
                p = view[:3,:3]@joint+view[:3,3]
                normal = np.cross(p, [slopes[s],-1.,0.])@view[:3,:3]
                scale = float(normal@front)
                if abs(scale)>.1*np.linalg.norm(normal):
                    forward = float(np.clip(-(normal@down)/scale,
                                            .26 if near_arm else .22, .33 if near_arm else .29))
            upper = down+forward*front
            lower = (.035*front+.42*up-.91*out if near_arm else .11*front-.23*up-.97*out)
            # Separate moving forearms in front of the chest before letting
            # them hang. The two hinges have different arcs and heights.
            lift = math.sin(math.pi*reach)
            stride = sign*swing[s][i]*np.clip((i-release)/(.35*fps),0.,1.)
            upper = (1-reach)*upper+reach*(.13*out+(-.09+stride)*front-up)+.30*lift*out+.13*lift*front
            lower = (1-reach)*lower+reach*((.15+stride)*front-up)+lift*(.24*front-.48*up)
            targets = [(c,None,clavicle),(a,rest[b]-rest[a],upper),(b,tips[s]-rest[b],lower)]
            if s==0 and gaze is not None:
                down,turn = gaze[i]
                yaw = (-1 if near_side else 1)*(42.*turn-8.)
                look = basis@_rotation(2,yaw)@_rotation(0,np.clip(55.*down-17.*turn,3.,36.))
                targets.append((15,None,look))
            parent = None
            for n,delta,direction in targets:
                bone=bones[n]
                rotation = direction if delta is None else _aim(basis@delta,direction)@basis
                local = Matrix(rotation).to_4x4()@bone.bone.matrix_local
                local.translation = bone.matrix.translation
                value = bone.bone.convert_local_to_pose(local,bone.bone.matrix_local,invert=True,
                    parent_matrix=parent if n in (a,b) else bone.parent.matrix,
                    parent_matrix_local=bone.parent.bone.matrix_local)
                output[n].append(value.to_quaternion())
                parent=local
    for n in ids:
        _record(rig,bones[n],frames,output[n])
    return frames[drop]


def _aperture_scale(eye, lateral, inner_points, driver):
    """Keep the original view of the window but clear the seated elbow."""
    limit = np.max((driver-eye)@lateral)
    aperture = np.min((inner_points-eye)@lateral)
    if aperture<=.12:
        return None
    scale=max(1.,(limit+.022)/aperture)
    return scale if scale<=1.33 else None


def _cabin_surfaces(scene, objects, sid, view, rig, lateral, forward):
    import bpy
    from mathutils import Vector
    prefix='shot-'+sid+'-driving-'
    def vertices(o):
        return np.array([o.matrix_world@v.co for v in o.data.vertices],float)
    def editable(obj):
        from .previs_stage_scene import _curves
        return (obj and obj.type=='MESH' and not obj.parent and not obj.constraints
                and all(c.data_path in ('hide_viewport','hide_render') for c in _curves(obj)))
    scene.frame_set(scene.frame_current)
    mesh=next((o for o in scene.objects if o.type=='MESH' and o.find_armature()==rig),None)
    portal = [objects.get(prefix+n) for n in ('door','sill','pillar','roof')]
    eye=np.asarray(view.world.translation)
    if not mesh:
        return None
    from mathutils.bvhtree import BVHTree
    evaluated=mesh.evaluated_get(bpy.context.evaluated_depsgraph_get())
    driver=vertices(evaluated)
    skin=BVHTree.FromPolygons(driver.tolist(),[list(p.vertices) for p in evaluated.data.polygons])
    # Seat edge, backrest and footwell are independent of the ground datum.
    # Fit the first contact against actual block geometry, including its soles.
    up=np.array([0.,0.,1.])
    for name,axis,limit in (('seat',up,.085),('floor',up,.085),('back',forward,.19)):
        part=objects.get(prefix+name)
        if not editable(part):
            continue
        verts=vertices(part)
        faces=[list(p.vertices) for p in part.data.polygons]
        def intersects(distance):
            test=BVHTree.FromPolygons((verts+distance*axis).tolist(),faces)
            return bool(skin.overlap(test))
        lo,hi=0.,limit
        if not intersects(lo) and intersects(hi):
            for _ in range(10):
                mid=(lo+hi)*.5
                if intersects(mid):
                    hi=mid
                else:
                    lo=mid
            part.location+=Vector(max(0.,lo-.003)*axis)
    if all(editable(o) for o in portal):
        factor=_aperture_scale(eye,lateral,np.vstack([vertices(o) for o in portal[:2]]),driver)
        if factor is not None and factor>1.:
            for o in portal:
                o.location=Vector(eye+factor*(np.asarray(o.location)-eye))
                o.scale*=factor
    wheels=[o for k,o in objects.items() if k.startswith(prefix+'tire') and o.type=='MESH']
    ground=[o for k,o in objects.items() if k.startswith('shot-'+sid+'-')
            and o.name.split('.')[0]=='地面' and editable(o)]
    if len(wheels)!=4 or len(ground)!=1:
        return None
    floor=ground[0]
    bottoms=np.array([vertices(o)[:,2].min() for o in wheels])
    if np.ptp(bottoms)>.035 or abs(floor.matrix_world[2][2])<.01:
        return None
    z=vertices(floor)[:,2]
    if np.ptp(np.sort(z)[-4:])>.02:
        return None
    dz=float(np.median(bottoms)-z.max())
    if abs(dz)>.65:
        return None
    floor.location.z+=dz
    return float(np.median(bottoms))


def _cabin(scene,cam,data,shot,state,objects):
    from mathutils import Vector
    from .agent_screen_pose import Projection
    from .base_bodies import NAMES
    from .previs_deck_contact import _positions
    from .previs_detail_back import _rotation
    from .previs_stage_scene import _head
    sid = str(shot['id'])
    rig = _rig(scene,sid,state['driver'])
    other = _rig(scene,sid,state['outside'])
    if not rig or not other or not (state.get('window') or {}).get('steady_mount'):
        return None
    first = shot['first']+1
    frames = range(first,shot['end']+1)
    size = data['width'],data['height']
    scene.frame_set(first)
    view = Projection(scene,cam)
    prefix = 'shot-'+sid+'-driving-'
    wheel = objects.get(prefix+'wheel')
    seat = objects.get(prefix+'seat')
    if not wheel or not seat or not view.unit:
        return None
    actors = {str(a['id']):a for a in shot['actors']}
    if state['driver'] not in actors or state['outside'] not in actors:
        return None
    pose = _source(data,shot,actors[state['driver']])
    fragment = state.get('nested_wrist_source')
    if fragment and state.get('window') and len(state.get('removed', ())) == 1:
        # Re-evaluate the same per-exposure proof used during actor preparation.
        from .previs_source_joints import observations
        extra = observations(shot, actors[state['driver']], size, data['fps'], wrist_fragment=fragment)
        current = pose[:,9:11]
        recovered = (current[:,:,2] <= .5) & (extra[:,9:11,2] > .5)
        current[recovered] = extra[:,9:11][recovered]
    sign,side = state['sign'],state['side']
    rest = np.array([rig.data.bones[n].head_local[:] for n in NAMES])
    tips = _tips(scene,rig,rest)
    center = np.asarray(rig.get('octap_previs_head_center',rest[15]))
    layout = _cabin_layout(view,size,pose,state,rest,tips,center)
    if layout is None:
        return None
    root,wheel_center,body = layout
    left,back,up = body.T
    forward = -back
    result = _seated(rest,body,len(frames))
    from . import previs_driving_dialogue as dialogue
    yaw = _gaze(pose,sign,size[0],data['fps'])
    lean = dialogue.driver_lean(pose,yaw,side,size[0],data['fps'])
    if yaw is not None:
        for i,angle in enumerate(np.rad2deg(yaw)):
            # Bending above the pelvis keeps the seat, legs and footwell fixed.
            bend = np.rad2deg(lean[i])
            if lean[i]>0.:
                result[i,6] = body@_rotation(0,bend*.55)
                result[i,[9,13,14]] = body@_rotation(0,bend)
            result[i,12] = _rotation(2,angle*.4)@body@_rotation(0,bend*1.25)
            result[i,15] = _rotation(2,angle)@body@_rotation(0,bend*.5)
    roots = np.tile(root,(len(frames),1))
    pos = _positions(result,roots,rest)
    from mathutils import Euler
    from mathutils.bvhtree import BVHTree
    wheel_rot = (math.radians(134),0.,math.atan2(-forward[0],forward[1])+.14*sign)
    wheel_matrix = np.asarray(Euler(wheel_rot).to_matrix())
    rim = BVHTree.FromPolygons([(wheel_matrix@v.co+wheel_center).tolist() for v in wheel.data.vertices],
                               [list(p.vertices) for p in wheel.data.polygons])
    _,first_pose,group = np.unique(lean,return_index=True,return_inverse=True)
    for s in (0,1):
        hand_side = 1 if s==0 else -1
        angle = .03 if s==side else -.74
        ring_up = .93*wheel_matrix[:,1]-.36*wheel_matrix[:,2]
        hand = wheel_center+.165*(-hand_side*math.cos(angle)*wheel_matrix[:,0]+math.sin(angle)*ring_up)
        shell = _forearm(scene,rig,s)
        # Re-solve both rim contacts whenever the supported shoulder moves.
        for i in first_pose:
            start = pos[i,16+s]
            pole = start+.32*forward-.33*up+hand_side*.07*left
            _touch_shell(shell,rest,s,result[i],start,hand,pole,tips[s],rim,back)
        arm = [16+s,18+s,20+s,22+s]
        result[:,arm] = result[first_pose[group,None],arm]
    if not _write(scene,rig,result,roots,frames):
        return None
    # The library ring already has an inclined rim in its local XY plane.
    wheel.rotation_euler = wheel_rot
    wheel.location = wheel_center
    delta = root-.14*up-np.array(seat.location)
    for key,obj in objects.items():
        if key.startswith(prefix) and key[len(prefix):] not in ('wheel','door','pillar','roof','sill'):
            obj.location += Vector(delta)
    # The exterior actor stands on the same pavement as the tires. Change
    # range along the face ray when the support surface moves, not body size.
    road = _cabin_surfaces(scene, objects, sid, view, rig, sign*left, forward)
    poses = _source(data,shot,actors[state['outside']])
    samples = dialogue.window_samples(shot,actors[state['outside']],poses,pose,size,data['fps'],side)
    release = _window_performance(scene,other,frames,samples,data['fps'],side)
    outside = next((o for o in scene.objects if o.type=='MESH' and o.find_armature()==other),None)
    shifts,feet = [],[]
    for i in range(0,len(frames),max(1,round(.23*data['fps']))):
        pts=poses[i,1:5]
        good=pts[:,2]>.52
        if good.sum()<2:
            continue
        scene.frame_set(first+i)
        if other.hide_render:
            continue
        eye = _head(other)
        depth = -(view.view@eye).z
        if depth<.2:
            continue
        uv=pts[good,:2].mean(0)/size
        if road is not None and outside:
            import bpy
            obj=outside.evaluated_get(bpy.context.evaluated_depsgraph_get())
            foot=min((obj.matrix_world@v.co).z for v in obj.data.vertices)
            shift_z=road+.0055-foot
            feet.append(shift_z)
            ray=view.unproject(uv,1.)-view.world.translation
            if ray.z>.05:
                depth=np.clip((eye.z+shift_z-view.world.translation.z)/ray.z,.79*depth,1.2*depth)
        shifts.append(np.array(view.unproject(uv,depth)-eye))
    if len(shifts)>=4:
        shift=np.median(shifts,axis=0)
        if feet:
            shift[2]=np.median(feet)
        if np.linalg.norm(shift)<.90:
            from .previs_stage_scene import _curves
            channels = {c.array_index:c for c in _curves(other) if c.data_path=='delta_location'}
            for i,value in enumerate(shift):
                if i in channels:
                    for pt in channels[i].keyframe_points:
                        pt.co.y += value
                    channels[i].update()
                else:
                    other.delta_location[i] += value
    # Use final actor positions, including the ground and window-depth correction.
    turn = dialogue.window_turn(samples,data['fps'],side)
    if release is not None and turn is not None:
        dialogue.face_partner(scene,other,rig,frames,turn,-sign)
        if yaw is not None:
            reply = np.clip((abs(yaw)-np.deg2rad(28.))/np.deg2rad(33.),0.,1.)
            dialogue.face_partner(scene,rig,other,frames,turn*reply,sign)
    return dict(type='cabin', actor=state['driver'], frames=len(frames), head_turn=yaw is not None,
                release=release,road=road)

def _forearm(scene,rig,side):
    from .base_bodies import NAMES
    mesh = next((o for o in scene.objects if o.type=='MESH' and o.find_armature()==rig),None)
    if mesh is None:
        return None
    idx = mesh.vertex_groups.find(NAMES[18+side])
    verts = [v for v in mesh.data.vertices if any(g.group==idx and g.weight>.5 for g in v.groups)]
    slots = {v.index:i for i,v in enumerate(verts)}
    faces = [[slots[j] for j in f.vertices] for f in mesh.data.polygons if all(j in slots for j in f.vertices)]
    if not faces:
        return None
    return np.array([v.co[:] for v in verts]),faces


def _forearm_tree(shell,rest,side,frame,shoulder):
    from mathutils.bvhtree import BVHTree
    if not shell:
        return None
    verts, faces = shell
    el = shoulder+frame[16+side]@(rest[18+side]-rest[16+side])
    exposed = el+(verts-rest[18+side])@frame[18+side].T
    return BVHTree.FromPolygons(exposed.tolist(),faces)


def _touch_shell(shell, rest, side, pose, shoulder, goal, pole, tip, leaf, inward, clearance=.002):
    """Move the shell up to the metal without pushing its corners through it."""
    if not shell:
        return _arm(rest,pose,shoulder,side,goal,pole,tip)
    basis = pose.copy()
    def overlap(offset):
        pose[:] = basis
        _arm(rest,pose,shoulder,side,goal+offset*inward,pole,tip)
        return _forearm_tree(shell,rest,side,pose,shoulder).overlap(leaf)
    low,high = -.03,.25
    if overlap(0.):
        low = 0.
    if overlap(low) and not overlap(high):
        for _ in range(10):
            mid = (low+high)*.5
            if overlap(mid):
                low=mid
            else:
                high=mid
    else:
        high = 0.
    pose[:] = basis
    return _arm(rest,pose,shoulder,side,goal+(high+clearance)*inward,pole,tip)

def _opening(vehicle, side, rear, front):
    """Open only the generated stock cab's front side and inner floor panels."""
    import bmesh
    if vehicle.data.users!=1:
        return
    bm = bmesh.new()
    try:
        bm.from_mesh(vehicle.data)
        height = vehicle.dimensions.z
        width = vehicle.dimensions.x
        # Split long flat roof/floor proxies at the two seat bay limits.
        for y in (rear,front):
            bmesh.ops.bisect_plane(bm,geom=list(bm.verts)+list(bm.edges)+list(bm.faces),
                                   plane_co=(0.,y,0.),plane_no=(0.,1.,0.),dist=.00001)
        remove = []
        for face in bm.faces:
            center = face.calc_center_median()
            if not rear < center.y < front:
                continue
            if abs(face.normal.z)>.99 and -.31*height<center.z<.05*height:
                remove.append(face)
            elif (center.x*side>.32*width and center.z < .425*height
                  and (abs(face.normal.x)>.93 or abs(center.z)<.1*height)):
                remove.append(face)
        bmesh.ops.delete(bm,geom=remove,context='FACES')
        # Recess the footwell below the shins and close it with a floor.
        z = -.405*height
        floor = bmesh.ops.create_cube(bm,size=1.)['verts']
        for vert in floor:
            vert.co.x *= .86*width
            vert.co.y = (front+rear)*.5+vert.co.y*(front-rear)
            vert.co.z = z+.04*vert.co.z
        # Rebuild a sloping seat beneath the hips, independent of the leaf.
        seat = bmesh.ops.create_cube(bm,size=1.)['verts']
        for vert in seat:
            vert.co.x = side*(.255*width)+vert.co.x*.60
            vert.co.y = rear+.257+.48*vert.co.y
            vert.co.z = -.067*height-.024-.145*(vert.co.y-rear-.17)+.115*(vert.co.z-.5)
        bm.to_mesh(vehicle.data)
        vehicle.data.update()
    finally:
        bm.free()


def _door(scene,cam,data,shot,row,objects):
    from .agent_screen_pose import Projection
    from .base_bodies import NAMES
    from .previs_deck_contact import _positions
    from .previs_detail_back import _rotation
    from .previs_stage_scene import _visible,_curves
    key = 'shot-'+str(shot['id'])+'-vehicle-'+row['vehicle']
    vehicle,door = objects.get(key),objects.get(key+'-door')
    rig = _rig(scene,str(shot['id']),row['actor'])
    if (not vehicle or not door or not rig or vehicle.get('octap_scene_part_kind')!='vehicle.pickup'
            or door.data.users!=1 or vehicle.data.users!=1 or door.parent or vehicle.parent):
        return None
    frames = range(shot['first']+1,shot['end']+1)
    scene.frame_set(frames[0])
    if door.hide_render or rig.hide_render or vehicle.hide_render:
        return None
    transform = np.asarray(vehicle.matrix_world)
    center = transform[:3,3]
    right,forward,up = transform[:3,:3].T
    origin = np.asarray(door.location)
    hand = int(row['side'])
    side = np.sign((origin-center)@right)
    if side != (1 if hand else -1) or abs(up[2]-1.)>.01:
        return None
    out = side*right
    shape = np.array([v.co[:] for v in door.data.vertices])
    length = np.max(shape[:,0])
    width = abs((origin-center)@right)
    height = vehicle.dimensions.z
    levels = np.unique(shape[:,2])
    if len(levels)<4 or not .75<length<1.75:
        return None
    wrist = np.array(row['wrist'])
    indices = wrist[:,0].astype(int)
    last = indices[-1]
    angles = np.linspace(0.,math.pi*.51,201)
    axes = np.sin(angles[:,None])*out-np.cos(angles[:,None])*forward
    swing, views = [],[]
    size = data['width'],data['height']
    observed = row.get('edge')
    offset = np.zeros(3)
    if observed:
        # A fixed closing edge constrains the side wall too. Only use part
        # of the residual: the dark pillar overlaps the mirror at closure.
        from mathutils import Vector
        scene.frame_set(frames[-1])
        view = Projection(scene,cam)
        shut = Vector(origin-length*forward)
        depth = -(view.view@shut).z
        if depth<.35:
            return None
        u = view.project(shut)[0][0]
        error = np.median(observed[-3:])-u
        if abs(error)<.32:
            offset = np.array(view.world)[:3,0]*np.clip(.62*error*depth*view.span_x/view.unit,
                                                      -.17*length,.17*length)
            offset[2] = 0.
            center = center+offset
            origin = origin+offset
    leaf = origin+axes*length
    for i,f in enumerate(frames):
        scene.frame_set(f)
        view = Projection(scene,cam)
        if not view.unit:
            return None
        world = np.asarray(view.world)
        focal,cx,cy = _lens(view,size)
        views.append((world,focal,cx,cy))
        if observed:
            coords = (leaf-world[:3,3])@world[:3,:3]
            if min(-coords[:,2])<.25:
                return None
            pixel = cx-focal*coords[:,0]/coords[:,2]
            angle = angles[np.argmin(abs(pixel-observed[i]*size[0]))]
        else:
            axis = np.asarray(door.matrix_world)[:3,0]
            angle = math.atan2(axis@out,-axis@forward)
        swing.append(angle)
    if swing[0]<.35:
        return None
    swing = np.minimum.accumulate(swing)
    # Merge the leaf into the wall on measured closure, never extend to another cut.
    end = min(len(swing)-2,max(last+1,len(swing)-max(2,round(.32*data['fps']))))
    swing[end:] = np.linspace(swing[end],0.,len(swing)-end)
    axes = np.sin(swing[:,None])*out-np.cos(swing[:,None])*forward
    # One material point on the rotating door best explains all the wrist
    # measurements. Recover the actual window ledge from its measured height.
    radii = length*np.linspace(.32,.86,81)
    losses, levels_z = [],[]
    for i,(_,u,v) in zip(indices,wrist):
        world,focal,cx,cy=views[i]
        local = (origin+axes[i]*radii[:,None]-world[:3,3])@world[:3,:3]
        losses.append(abs(cx-focal*local[:,0]/local[:,2]-u))
        levels_z.append(((v-cy)/focal*local[:,2]-local[:,1])/max(.3,world[2,1]))
    best = np.argmin(np.median(losses,axis=0))
    radius = radii[best]
    belt = np.clip(np.median(np.array(levels_z)[:,best])-.05,.085*height,.23*height)
    target = origin+axes*radius+(belt+.057)*up
    # The contact continues through the short occlusion before the door seals.
    # Withdraw towards the lap when the aperture narrows beyond reach.
    close = np.where((np.arange(len(frames))>=last) & (swing < .22))[0]
    release = int(close[0]) if len(close) else int(last)
    amount = np.clip((np.arange(len(frames))-release)/max(3,.23*data['fps']),0.,1.)
    amount = amount**2*(3.-2.*amount)
    rest = np.array([rig.data.bones[n].head_local[:] for n in NAMES])
    tips = _tips(scene,rig,rest)
    body = _horizontal(forward)
    result = _seated(rest,body,len(frames))
    front = (origin-center)@forward
    rear = front-length
    seat = center+(width-.415)*out+(rear+.33*length)*forward-.067*height*up
    roots = []
    for i,angle in enumerate(swing):
        lean = np.clip((angle-.28)/max(.35,swing[0]-.28),0.,1.)
        roots.append(seat+(.205*out+.046*forward)*lean)
        bend = _rotation(2,math.degrees(math.atan2(right[1],right[0])))
        torso = bend@_rotation(1,side*lean*35)@_rotation(0,-10-12*lean)@bend.T
        result[i,[3,6,9,12,13,14,15]]=torso@body
        result[i,15]=_rotation(2,-side*lean*20)@result[i,15]
    roots = np.asarray(roots)
    pos = _positions(result,roots,rest)
    # Estimate a standing-to-seated drop from the visible shoulder. Tie its
    # decay to the remaining opening, so the pelvis settles before release.
    actor=next((a for a in shot['actors'] if str(a['id'])==row['actor']),None)
    lift=[]
    fraction=np.clip((swing-.28)/max(.35,swing[0]-.28),0.,1.)
    if actor:
        source=_source(data,shot,actor)
        for i,point in enumerate(source[:len(frames),5+hand]):
            if fraction[i]<.55 or point[2]<.55:
                continue
            world,focal,cx,cy=views[i]
            joint=(pos[i,16+hand]-world[:3,3])@world[:3,:3]
            if joint[2]<-.3 and world[2,1]>.65:
                lift.append(((point[1]-cy)*joint[2]/focal-joint[1])/(fraction[i]*world[2,1]))
    if len(lift)>=3:
        roots+=fraction[:,None]*up*np.clip(np.median(lift),0.,.075*height)
        pos=_positions(result,roots,rest)
    from mathutils.bvhtree import BVHTree
    shell = _forearm(scene,rig,hand)
    door_verts = shape.copy()
    door_verts[shape[:,2]==levels[1],2] = belt
    door_verts[shape[:,2]>levels[1],2] += .45*height-levels[-1]
    door_faces = [list(p.vertices) for p in door.data.polygons]
    gaps = []
    for i,frame in enumerate(result):
        for s in (0,1):
            start = pos[i,16+s]
            lateral = out if s==hand else -out
            lap = roots[i]+forward*.49+lateral*.17+up*.21
            goal = target[i]*(1-amount[i])+lap*amount[i] if s==hand else lap
            pole = start-.26*up+.06*lateral-.075*forward
            if s==hand:
                clearance=radius*math.sin(swing[i])
                open_fraction=np.clip((clearance-.22)/.20,0.,1.)
                pole += (.205*up-.22*forward)*open_fraction*(1.-amount[i])
            if s==hand and amount[i]<.6:
                mat = np.column_stack((axes[i],np.cross(up,axes[i]),up))
                leaf = BVHTree.FromPolygons((door_verts@mat.T+origin).tolist(),door_faces)
                inward = -out*math.cos(swing[i])-forward*math.sin(swing[i])
                end_pt = _touch_shell(shell,rest,s,frame,start,goal,pole,tips[s],leaf,inward,clearance=.005)
                if i<=release:
                    gaps.append(float(np.linalg.norm(end_pt-goal)))
            else:
                _arm(rest,frame,start,s,goal,pole,tips[s])
    if np.median(gaps)>.09:
        return None
    scene.frame_set(frames[0])
    if not _write(scene,rig,result,roots,frames):
        return None
    _visible(rig,frames[0],frames[-1])
    _opening(vehicle,side,rear+.17*length,front)
    if np.linalg.norm(offset)>.00001:
        for uid,obj in objects.items():
            if uid==key or uid.startswith(key+'-'):
                obj.location += Vector(offset)
    # The stock window template starts at the truck's lower sill; match the
    # observed upper rail without moving the hinge or the wheel support.
    top = height*.45
    old_top = levels[-1]
    for v in door.data.vertices:
        if abs(v.co.z-levels[1])<1.e-5:
            v.co.z = belt
        elif v.co.z > levels[1]:
            v.co.z += top-old_top
    door.data.update()
    yaw = np.unwrap(np.arctan2(axes[:,1],axes[:,0]))
    for i,f in enumerate(frames):
        door.rotation_euler.z = float(yaw[i])
        door.keyframe_insert('rotation_euler',index=2,frame=f)
    for curve in _curves(door):
        if curve.data_path=='rotation_euler':
            for pt in curve.keyframe_points:
                pt.interpolation='LINEAR'
    return dict(type='door', actor=row['actor'], observed=len(indices), supported=len(frames),
                release=int(frames[release]), max_tip_offset_m=round(max(gaps),4), radius_m=round(float(radius),3))

def _two_depth_offsets(shoulders, observed, slopes, height, fps):
    """Correct foreground parallax and preserve the farther actor's projection."""
    slopes = np.asarray(slopes)
    observed = np.asarray(observed)
    valid = ((observed[:,2]>.52) & (slopes[:,0]>1.55*slopes[:,1]) &
             (slopes[:,1]>0) & np.isfinite(slopes).all(axis=1))
    ids = np.where(valid)[0]
    if len(ids)<max(5,.65*len(shoulders)):
        return None
    error = observed[ids,1]-np.asarray(shoulders)[ids]
    if np.mean(abs(error)>.10*height)<.06:
        return None
    dz = error/(slopes[ids,0]-slopes[ids,1])
    if np.quantile(abs(dz),.95)>.55:
        return None
    z = _smooth(np.interp(np.arange(len(shoulders)),ids,dz),round(.08*fps))
    dy = -z*slopes[:,1]
    if not np.isfinite(dy).all() or np.max(abs(dy))>.23*height:
        return None
    return z,dy


def _foreground(scene,cam,data,shot,driver,frames):
    from .agent_screen_pose import Projection
    from .previs_stage_scene import _curves
    if (cam.parent or cam.constraints or cam.data.users!=1
            or any(c.data_path=='shift_y' for c in _curves(cam.data))
            or any(c.data_path=='delta_location' for c in _curves(cam))):
        return False
    peers = [a for a in shot['actors'] if str(a['id'])!=str(driver.get('octap_previs_actor'))]
    if len(peers)!=1:
        return False
    rig = _rig(scene,str(shot['id']),str(peers[0]['id']))
    if not rig:
        return False
    pose = _source(data,shot,peers[0])
    w,h = data['width'],data['height']
    observed = np.column_stack((pose[:,5:7,:2].mean(1),pose[:,5:7,2].min(1)))
    if np.mean((pose[:,5,2]>.5)&(pose[:,6,2]>.5)&(abs(pose[:,5,0]-pose[:,6,0])>.29*w)) < .55:
        return False
    shoulders,slopes = [],[]
    for f in frames:
        scene.frame_set(f)
        view = Projection(scene,cam)
        if rig.hide_render or driver.hide_render:
            return False
        gradients = []
        for subject in (rig,driver):
            bones = subject.pose.bones
            pivot = subject.matrix_world@((bones['left_upper_arm'].head+bones['right_upper_arm'].head)*.5)
            eye = view.view@pivot
            if -eye.z<.24:
                return False
            if subject==rig:
                shoulders.append(view.project(pivot)[0][1]*h)
            gradients.append(view.unit*h/view.span_y*(view.world[2][1]-eye.y*view.world[2][2]/eye.z)/(-eye.z))
        slopes.append(gradients)
    offsets = _two_depth_offsets(shoulders,observed,slopes,h,data['fps'])
    if offsets is None:
        return False
    z0 = cam.delta_location.z
    y0 = cam.data.shift_y
    for frame,z,y in zip(frames,*offsets):
        cam.delta_location.z = z0+float(z)
        cam.keyframe_insert('delta_location',index=2,frame=frame)
        cam.data.shift_y = y0+float(y/w)
        cam.data.keyframe_insert('shift_y',frame=frame)
    for curve in _curves(cam)+_curves(cam.data):
        if curve.data_path in ('shift_y','delta_location'):
            for point in curve.keyframe_points:
                point.interpolation = 'LINEAR'
    return True


def _exterior(scene,cam,data,shot,row,objects):
    """Disambiguate the side of a cropped parked pickup from the approach path."""
    from mathutils import Matrix,Vector
    from mathutils.bvhtree import BVHTree
    from .base_bodies import NAMES
    from .previs_prop_posture import _record,_curves
    sid = str(shot['id'])
    key = 'shot-'+sid+'-vehicle-'+row['vehicle']
    vehicle = objects.get(key)
    rig = _rig(scene,sid,row['actor'])
    if not vehicle or not rig or vehicle.get('octap_scene_part_kind')!='vehicle.pickup':
        return None
    side = int(row['side'])
    rest = np.array([rig.data.bones[n].head_local[:] for n in NAMES])
    tips = _tips(scene,rig,rest)
    arm = rig.pose.bones[NAMES[16+side]]
    elbow = rig.pose.bones[NAMES[18+side]]
    if any(len(_curves(rig,b))!=4 for b in (arm,elbow)):
        return None
    local_tip = elbow.bone.matrix_local.inverted()@Vector(tips[side])
    frames = range(shot['first']+1,shot['end']+1)
    def sample(idx):
        scene.frame_set(frames[idx])
        return (np.array(rig.matrix_world@rig.pose.bones['hips'].head),
                np.array(rig.matrix_world@elbow.matrix@local_tip))
    start,a = sample(0)
    end,b = sample(-1)
    delta = np.r_[end[:2]-start[:2],0.]
    forward = _unit(delta)
    up = np.array([0.,0.,1.])
    right = np.cross(forward,up)
    inward = right*(1 if side else -1)
    if (np.linalg.norm(delta)<1.35 or abs((a-b)@right)>.25 or (b-a)@forward<1.6
            or (a-start)@inward<.26 or forward@np.array(vehicle.matrix_world)[:3,1]>-.56
            or forward@np.array(cam.matrix_world)[:3,2]>-.66):
        return None
    # Match the rear side wall to the elbow-supported grip, while keeping
    # the wheels on the original ground and the whole body behind the foreground actor.
    dims = np.array(vehicle.dimensions)
    factor = np.clip(2.30*((b-a)@forward)/dims[1],.81,1.)
    center = a+inward*(.45*dims[0]*factor+.175)+forward*(.49*dims[1]*factor)
    center[2] = vehicle.location.z+.5*(factor-1.)*dims[2]
    basis = np.column_stack((right,forward,up))
    verts = np.array([v.co[:] for v in vehicle.data.vertices])*factor@basis.T+center
    shell = BVHTree.FromPolygons(verts.tolist(),[list(p.vertices) for p in vehicle.data.polygons])
    # Reject a depth reversal that places the vehicle in front of the camera.
    if ((verts-np.array(cam.matrix_world.translation))@(-np.array(cam.matrix_world)[:3,2])).min()<.4:
        return None
    forearm = _forearm(scene,rig,side)
    arrival,departure = row['lift'],row['release']
    head_mesh = None
    if row.get('to_head'):
        import bpy
        mesh = next((o for o in scene.objects if o.type=='MESH' and o.find_armature()==rig),None)
        if mesh:
            index=mesh.vertex_groups.find('head')
            faces=[list(p.vertices) for p in mesh.data.polygons
                   if all(any(g.group==index and g.weight>.5 for g in mesh.data.vertices[j].groups)
                          for j in p.vertices)]
            if faces:
                head_mesh=mesh,faces
                arrival=min(arrival+round(.10*data['fps']),len(frames)-1)
    width = max(3,round(.24*data['fps']))
    rotations = [[],[]]
    touches = 0
    for i,frame in enumerate(frames):
        scene.frame_set(frame)
        weight = float(np.clip(max((departure+width-i)/width,(i-arrival+width)/width),0.,1.))
        parts = [arm,elbow]
        q = [bone.rotation_quaternion.copy() for bone in parts]
        if weight:
            joint = np.array(rig.matrix_world@arm.head)
            pole = np.array(rig.matrix_world@elbow.head)
            tip = np.array(rig.matrix_world@elbow.matrix@local_tip)
            moving_to_head = bool(head_mesh) and i>=arrival-width
            if moving_to_head:
                from .previs_stage_scene import _head
                head = np.asarray(_head(rig))
                radius = .5*float(rig.get('octap_previs_head_width',.245))
                normal = _unit(inward+.68*up+.12*forward)
                evaluated=head_mesh[0].evaluated_get(bpy.context.evaluated_depsgraph_get())
                skull=BVHTree.FromPolygons([evaluated.matrix_world@v.co for v in evaluated.data.vertices],
                                           head_mesh[1])
                hit = head+normal*radius
                pole = joint+.26*forward+.12*inward-.03*up
            else:
                ref = a if i<arrival-width else tip
                hit,_,_,_ = shell.ray_cast(Vector(ref-.30*inward),Vector(inward),.85)
            if hit is not None and np.linalg.norm(np.array(hit)-joint)<.81:
                pose = np.tile(_horizontal(forward),(len(rest),1,1))
                goal = np.array(hit)
                if moving_to_head:
                    _touch_shell(forearm,rest,side,pose,joint,goal,pole,tips[side],skull,normal,clearance=.005)
                else:
                    # Keep the elbow on the actor's side of the window.
                    if i>departure:
                        pole -= inward*max(0.,(pole-joint)@inward+.06)
                    end = _touch_shell(forearm,rest,side,pose,joint,goal,pole,tips[side],shell,-inward)
                    if departure<i<arrival-width:
                        _arm(rest,pose,joint,side,end-inward*.085*math.sin(math.pi*weight),pole,tips[side])
                parent = arm.parent.matrix.copy()
                for n,bone in enumerate(parts):
                    world = Matrix(pose[16+side+2*n].tolist()).to_4x4()
                    local = rig.matrix_world.inverted()@world@bone.bone.matrix_local
                    local.translation = bone.head
                    value = bone.bone.convert_local_to_pose(local,bone.bone.matrix_local,invert=True,
                                    parent_matrix=parent,parent_matrix_local=bone.parent.bone.matrix_local)
                    q[n] = q[n].slerp(value.to_quaternion(),weight*weight*(3-2*weight))
                    parent = local
                touches += 1
        for seq,value in zip(rotations,q):
            seq.append(value)
    if touches<.6*departure:
        return None
    for bone,sequence in zip((arm,elbow),rotations):
        _record(rig,bone,frames,sequence)
    for k,obj in objects.items():
        if k==key or k.startswith(key+'-'):
            obj.location = center
            obj.scale = (factor,)*3
            obj.rotation_euler.z = math.atan2(-forward[0],forward[1])
    framed = _foreground(scene,cam,data,shot,rig,frames)
    return dict(foreground=framed,type='approach',actor=row['actor'],release=frames[departure],lift=frames[arrival],
                supported=touches)


def install(scene, data, retake=None):
    """Work only on a freshly generated stock take, leaving other cuts alone."""
    result = dict(changed=[])
    original = scene.frame_current,scene.frame_subframe
    cameras = {m.frame:m.camera for m in scene.timeline_markers if m.camera}
    objects = {o['octap_blockout_id']:o for o in scene.objects if o.get('octap_blockout_id')}
    try:
        for shot in data.get('shots', ()):
            sid = str(shot['id'])
            if retake and sid!=str(retake):
                continue
            cam = cameras.get(shot['first']+1)
            if not cam or cam.data.type!='PERSP':
                continue
            records = []
            evidence = shot.get('vehicle_contact') or {}
            state = shot.get('driving_interior')
            if state:
                records.append(_cabin(scene,cam,data,shot,state,objects))
            if evidence.get('approach'):
                records.append(_exterior(scene,cam,data,shot,evidence['approach'],objects))
            if evidence.get('door'):
                records.append(_door(scene,cam,data,shot,evidence['door'],objects))
            if len(evidence.get('rear',()))==1:
                size = data['width'],data['height']
                records.append(_drive(scene,cam,shot,evidence['rear'][0],size,data['fps'],objects))
            for record in records:
                if record:
                    cam['octap_vehicle_contact'] = json.dumps(record)
                    result['changed'].append(dict(shot=sid,**record))
    finally:
        if (scene.frame_current,scene.frame_subframe) != original or result['changed']:
            scene.frame_set(original[0],subframe=original[1])
    return result
