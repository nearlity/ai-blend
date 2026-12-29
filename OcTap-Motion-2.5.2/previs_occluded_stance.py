"""Support and frame upright people whose lower bodies remain out of sight in a dark shot."""
from pathlib import Path

import numpy as np

from . import base_bodies, previs_floor_contact
from .previs_closeup import _smooth, observations
from .previs_height import rig_scale


def _filtered(values, valid, fps, seconds=.12):
    time = np.arange(len(values))
    good = np.flatnonzero(valid)
    filled = np.column_stack([np.interp(time, good, axis[good]) for axis in values.T])
    radius = max(1, round(seconds*fps))
    median = _smooth(filled, radius)
    kernel = np.hanning(2*radius+3)[1:-1]
    kernel /= kernel.sum()
    padded = np.pad(median, ((radius,radius),(0,0)), mode='edge')
    return np.stack([np.convolve(axis, kernel, mode='valid') for axis in padded.T], axis=1)


def _dark_thumbnail(path):
    import bpy
    if not path or not Path(path).is_file():
        return False
    # Image.pixels is linear light. Test broad image exposure, not actor skin or clothing.
    try:
        image = bpy.data.images.load(str(path), check_existing=False)
    except (OSError, RuntimeError):
        return False
    try:
        pixels = np.empty(len(image.pixels), np.float32)
        image.pixels.foreach_get(pixels)
        luminance = pixels.reshape(-1,4)[::8,:3] @ [.2126,.7152,.0722]
        return bool(len(luminance) and np.median(luminance) < .07 and np.percentile(luminance,80) < .20)
    finally:
        bpy.data.images.remove(image)


def _upper_track(observed, width, height, fps):
    if observed is None:
        return None
    box, k = observed
    if len(k) < 1.25*fps:
        return None
    shoulder = k[:,5:7,:2].mean(1)
    hip = k[:,11:13,:2].mean(1)
    torso = hip - shoulder
    upright = (torso[:,1] > .18*height) & (abs(torso[:,0]) < .55*torso[:,1])
    knee, ankle = k[:,13:15], k[:,15:17]
    lower_seen = ((knee[:,:,2] > .49) & (ankle[:,:,2] > .46) &
                  (abs(knee[:,:,1]-ankle[:,:,1]) > .05*height))
    hips = k[:,11:13]
    bent = ((knee[:,:,2] > .55) & (hips[:,:,2] > .57)
            & (knee[:,:,1] < hips[:,:,1]+.13*height)
            & (abs(knee[:,:,0]-hips[:,:,0]) > .12*height))
    if upright.mean() < .83 or lower_seen.any(1).mean() > .035 or bent.any(1).mean() > .035:
        return None
    left = box[:,0] < .035*width
    right = box[:,2] > .965*width
    near_edge = max(left.mean(), right.mean()) > .50
    eye = k[:,1:3,:2].mean(1)
    reliable = ((k[:,1:3,2].max(1) > .58) & (k[:,5:7,2].min(1) > .40)
                & (shoulder[:,1]-eye[:,1] > .075*height))
    if reliable.sum() < max(.45*fps, .09*len(k)):
        return None
    span = abs(k[:,5,0]-k[:,6,0])
    # Inter-eye distance is unreliable in profile. Use eye-to-shoulder distance
    # and the visible hairline; reject hairline measurements on cropped tops.
    size = np.maximum(.08*height, 1.12*(shoulder[:,1]-eye[:,1]))
    hair = (eye[:,1]-box[:,1])*1.73
    with_hair = (box[:,1] > .015*height) & (hair > .65*size) & (hair < 1.5*size)
    size[with_hair] = .5*(size[with_hair]+hair[with_hair])
    # Where both eyes are distinct, their separation bounds the head even
    # when heavy clothing or lowered shoulders inflate the neck measurement.
    eyes = np.linalg.norm(k[:,1,:2]-k[:,2,:2],axis=1)
    frontal = (k[:,1:3,2].min(1) > .62) & (eyes > .19*size)
    size[frontal] = np.minimum(size[frontal],3.15*eyes[frontal])
    ear = k[:,3:5,:2].mean(1)
    center = eye.copy()
    center[:,0] += .65*(ear[:,0]-eye[:,0])
    center[:,1] -= .035*size
    if near_edge:
        touching = left if left.mean() > right.mean() else right
        good = reliable & ~touching & (span > .12*width)
        if good.sum() < .45*fps:
            return None
        # Once one shoulder leaves the picture, its extrapolated keypoints
        # cannot measure distance. Retain the last measured upper-body scale.
        size = np.maximum(size, .85*span)
        reference = _filtered(np.column_stack((center,size)), good, fps)
        sign = 1 if left.mean() > right.mean() else -1
        inner = box[:,2] if sign == 1 else width-box[:,0]
        # A partial shoulder line still measures the edge of the visible
        # upper body. A hand reaching farther into frame is not a head.
        shoulder_edge = np.max(sign*k[:,5:7,0],axis=1)+(width if sign<0 else 0)
        extent = np.clip(.5*(shoulder_edge+.30*reference[:,2]+.79*inner),.50*inner,.98*inner)
        # A shoulder can be outside while both facial landmarks are still
        # inside the actor's own detection. Keep the measured bearing then.
        in_box = ((eye[:,0]>=box[:,0]) & (eye[:,0]<=box[:,2])
                  & (eye[:,1]>=box[:,1]) & (eye[:,1]<=box[:,3]))
        face_weight = np.clip((k[:,1:3,2].min(1)-.40)/.28,0,1)*in_box
        # At the top edge, coincident eye detections alone cannot locate a face.
        # A visible side profile still gives an eye-to-ear baseline.
        ears = k[:, 3:5]
        ear_seen = ((ears[:, :, 2] > .58)
                    & (ears[:, :, :2] >= box[:, None, :2]).all(axis=2)
                    & (ears[:, :, :2] <= box[:, None, 2:4]).all(axis=2))
        ear_scores = np.where(ear_seen, ears[:, :, 2], 0.)
        best_ear = ears[np.arange(len(k)), np.argmax(ear_scores, axis=1)]
        ear_span = np.linalg.norm(best_ear[:, :2] - eye, axis=1)
        face_span = np.maximum(eyes, np.where(ear_seen.any(axis=1), ear_span, 0.))
        cropped = touching & (eye[:, 1] < .5 * reference[:, 2])
        baseline = .19 * reference[:, 2]
        face_weight[cropped] *= np.clip(2. * face_span[cropped] / baseline[cropped] - 1., 0., 1.)
        reference[:,:2] += face_weight[:,None]*(center-reference[:,:2])
        blend = (1-face_weight)*touching
        edge_position = extent-.60*reference[:,2]
        if sign < 0:
            edge_position = width-edge_position
        reference[:,0] += blend*(edge_position-reference[:,0])
        # When the shoulder is at the top edge and the face has been lost,
        # infer which direction it left from its last measured head size.
        projected_y = shoulder[:,1]-.97*reference[:,2]
        reference[:,1] += blend*(projected_y-reference[:,1])
        # If the whole hip line is below the visible torso and the head has
        # crossed the top, the view must retain enough upper-body magnification.
        cropped_hip = (hip[:,1]>.88*height) & (k[:,11:13,2].max(1)<.52)
        span_needed = (height-reference[:,1])*.42
        reference[:,2] += blend*cropped_hip*np.maximum(span_needed-reference[:,2],0)
        scan_y = np.full(len(k),.37*height)
        contour = np.column_stack((extent if sign>0 else width-extent,scan_y,blend,np.full(len(k),sign)))
        return _filtered(np.column_stack((reference,contour)),np.ones(len(k),bool),fps,.21), good, near_edge
    if reliable.mean() < .55:
        return None
    # The eye line sits just above the centre of a complete head.
    center[:,1] += .14*size
    reference = _filtered(np.column_stack((center,size)), reliable, fps, .21)
    return reference, reliable, near_edge


def measured_door_cast(cast, shot, blockout):
    """Keep texture-tracked boundary frames out of the shared ground and camera fit."""
    report = next((row for row in blockout.get('reports', ())
                   if str(row.get('shot_id')) == str(shot['id'])), {})
    opening = report.get('structures') or {}
    if not opening.get('swing_side') or len(opening.get('confirmations', ())) < 3:
        return cast
    if not any(actor.get('presence', {}).get('within_shot') for _, actor, _, _, _ in cast):
        return cast
    measured = []
    for created, actor, indices, rotations, roots in cast:
        presence = actor.get('presence', {})
        bounds = presence.get('within_shot', {}).get('previous_range')
        if not bounds:
            measured.append((created, actor, indices, rotations, roots))
            continue
        first, end = bounds
        valid = (indices >= first) & (indices < end)
        if not np.any(valid):
            return cast
        source_actor = dict(actor, presence=dict(presence, visible_range=[first, end]))
        measured.append((created, source_actor, indices[valid], rotations[valid], roots[valid]))
    return measured


def evidence(shot, width, height, fps, *, sampled_indices=None):
    actors = shot['actors']
    if (len(actors)<2 or any(a.get('support') or a.get('schematic') or a.get('complete_partial') for a in actors)
            or shot.get('partials') or shot.get('hand_detail') or shot.get('detail_proxy')):
        return {}
    if not _dark_thumbnail(shot.get('thumbnail')):
        return {}
    tracks = {}
    sources = {}
    for actor in actors:
        if sampled_indices is not None and actor['id'] in sampled_indices:
            indices = sampled_indices[actor['id']]
        else:
            with np.load(actor['data'],allow_pickle=False) as data:
                indices = data['indices']
        observed = observations(shot,actor,indices,fps)
        tracked = _upper_track(observed,width,height,fps)
        if tracked is None:
            return {}
        tracks[actor['id']] = tracked
        sources[actor['id']] = (indices,observed)
    if not any(row[2] for row in tracks.values()) or all(row[2] for row in tracks.values()):
        return {}
    edge = [a for a in tracks if tracks[a][2]]
    inner = [a for a in tracks if not tracks[a][2]]
    if not any(len(np.intersect1d(sources[a][0],sources[b][0])) >= fps for a in edge for b in inner):
        return {}

    # Two inside actors may briefly be assigned exactly the same face
    # while one passes behind the other. The owner is the actor whose
    # detection actually contains that face close to its own centre.
    for i, a in enumerate(inner):
        for b in inner[i+1:]:
            _,ia,ib = np.intersect1d(sources[a][0],sources[b][0],return_indices=True)
            if not len(ia):
                continue
            ba,ka = sources[a][1]
            bb,kb = sources[b][1]
            size = np.minimum(tracks[a][0][ia,2],tracks[b][0][ib,2])
            same = np.linalg.norm(ka[ia,:3,:2]-kb[ib,:3,:2],axis=2).mean(1) < .24*size
            owners = []
            for box,k,ix in ((ba,ka,ia),(bb,kb,ib)):
                face = k[ix,1:3,0].mean(1)
                owners.append(abs(face-(box[ix,0]+box[ix,2])*.5)/np.maximum(1,box[ix,2]-box[ix,0]))
            for actor,other,ix,jx,cost,other_cost in ((a,b,ia,ib,*owners),(b,a,ib,ia,*owners[::-1])):
                target,valid,_ = tracks[actor]
                duplicate = same & (cost>other_cost+.06)
                if not duplicate.any():
                    continue
                bad = np.zeros(len(target),bool)
                bad[ix[duplicate]] = True
                valid = valid & ~bad
                if valid.sum()<.45*fps:
                    return {}
                target = _filtered(target,valid,fps)
                tracks[actor] = target,valid,False

                # When a track repeatedly borrows its neighbour's face,
                # it is the hidden person. Carry this depth order through
                # the same silhouette overlap, including after both faces
                # can be read again. Separate overlaps retain their own order.
                winner = tracks[other][0]
                left = np.maximum(ba[ia,0],bb[ib,0])
                right = np.minimum(ba[ia,2],bb[ib,2])
                bbox_width = np.minimum(ba[ia,2]-ba[ia,0],bb[ib,2]-bb[ib,0])
                overlap = (right-left>.09*bbox_width) & (abs(target[ix,0]-winner[jx,0])<2.8*size)
                inside = np.flatnonzero(overlap)
                for group in np.split(inside,np.flatnonzero(np.diff(inside)>1)+1):
                    if len(group)<.25*fps or duplicate[group].sum()<.16*fps:
                        continue
                    if (same[group] & (other_cost[group]>cost[group]+.06)).sum()>.5*duplicate[group].sum():
                        continue
                    weight=np.zeros(len(ix))
                    weight[group]=1
                    weight=_filtered(weight[:,None],np.ones(len(ix),bool),fps)[:,0]
                    # Equal-height block characters use a shared physical
                    # scale. Share the correction between their depths.
                    ratio=np.maximum(1,target[ix,2]/(.89*winner[jx,2]))
                    ratio=1+weight*(np.sqrt(ratio)-1)
                    target[ix,2] /= ratio
                    winner[jx,2] *= ratio
    return tracks


def _steady_upper_body(rotations, fps):
    """Suppress reciprocal orientation noise without delaying a deliberate fast gesture."""
    radius = max(1,round(.15*fps))
    padded = np.pad(rotations,((radius,radius),(0,0),(0,0),(0,0)),mode='edge')
    window = np.hanning(2*radius+3)[1:-1]
    window /= window.sum()
    average = sum(weight*padded[i:i+len(rotations)] for i,weight in enumerate(window))
    # Reject smoothing on a joint moving rapidly in one direction across the window.
    # An alternating one-frame error has near-zero net turn and is still removed.
    net = np.sum(padded[:-2*radius]*padded[2*radius:],axis=(-2,-1))
    turn = np.arccos(np.clip((net-1)*.5,-1.,1.))
    keep = np.clip((turn-np.radians(15))/np.radians(25),0,1)[...,None,None]
    u,_,vt = np.linalg.svd(average*(1-keep)+rotations*keep)
    u[:,:,:,-1] *= np.linalg.det(u@vt)[...,None]
    return u@vt


def _stand(rotations, reliable, fps):
    m = base_bodies.MODEL_TO_BODY
    # Keep the upper-body performance relative to its carrier. The basis
    # projected onto the floor gives yaw without a hallucinated forward fall.
    body = rotations[:,0] @ m.T
    side = body[:,:,0].copy()
    side[:,2] = 0
    length = np.linalg.norm(side,axis=1)
    good = reliable & (length>.45)
    if not good.any():
        return None
    angle = np.zeros((len(body),1))
    angle[good,0] = np.unwrap(np.arctan2(side[good,1],side[good,0]))
    yaw = _filtered(angle,good,fps,.20)[:,0]
    r = np.zeros_like(body)
    r[:,0,0] = r[:,1,1] = np.cos(yaw)
    r[:,1,0] = np.sin(yaw)
    r[:,0,1] = -r[:,1,0]
    r[:,2,2] = 1
    result = (r @ body.transpose(0,2,1))[:,None] @ rotations
    # Ankles and knees are unobserved throughout this track. Preserve the
    # natural leg geometry of the chosen rest model on the common support.
    for j in (0,1,2,3,4,5,6,7,8,9,10,11,12,13,14):
        result[:,j] = r @ m
    result[:,15:] = _steady_upper_body(result[:,15:],fps)
    return result


def _fit_edge(rig,ref,rotations,roots,view,k,mount,fps):
    from .previs_characters import block_path
    from .previs_deck_contact import _positions

    with np.load(block_path(rig['octap_block_preset']),allow_pickle=False) as block:
        height = base_bodies.starter_height()*rig_scale(rig)
        rest = block['joints'] @ base_bodies.MODEL_TO_BODY * height
        vertices = block['vertices'] @ base_bodies.MODEL_TO_BODY * height
        joints = block['weights'].argmax(1)
        faces = block['faces'][np.all(joints[block['faces']]!=15,axis=1)]
        edges = np.unique(np.sort(np.vstack((faces[:,[0,1]],faces[:,[1,2]],faces[:,[2,0]])),axis=1),axis=0)
    # Limit the projection to the block's body. The head may already be
    # outside the crop when a hand or sleeve is still inside.
    active = np.unique(edges)
    edges = np.searchsorted(active,edges)
    vertices,joints = vertices[active],joints[active]
    pos = _positions(rotations,roots,rest)
    offsets = np.zeros(len(ref))
    for i in np.flatnonzero(ref[:,5]>.01):
        world = (rotations[i,joints]@(vertices-rest[joints])[:,:,None])[:,:,0]+pos[i,joints]
        origin = view[i,:3,3].copy()
        origin[2] += mount[i,0]
        xyz = (world-origin) @ view[i,:3,:3]
        pitch=mount[i,1]
        c,s=np.cos(pitch),np.sin(pitch)
        eye_y = c*xyz[:,1]+s*xyz[:,2]
        depth = s*xyz[:,1]-c*xyz[:,2]
        if np.min(depth)<.01:
            continue
        xy = np.column_stack((xyz[:,0],-eye_y))/depth[:,None]*k[i,[0,1],[0,1]]+k[i,:2,2]
        start,end = edges.T
        y = ref[i,4]
        crossing = ((xy[start,1]<=y) != (xy[end,1]<=y))
        if not crossing.any():
            continue
        start,end = start[crossing],end[crossing]
        t = (y-xy[start,1])/(xy[end,1]-xy[start,1])
        x = xy[start,0]+t*(xy[end,0]-xy[start,0])
        ix = int(np.argmax(ref[i,6]*x))
        z = 1/((1-t[ix])/depth[start[ix]]+t[ix]/depth[end[ix]])
        offsets[i] = ref[i,5]*(ref[i,3]-x[ix])*z/k[i,0,0]
    offset = _filtered(offsets[:,None],np.ones(len(ref),bool),fps)[:,0]
    roots[:,:2] += offset[:,None]*view[:,:2,0]


def solve(cast, tracks, cameras, intrinsics, floor, fps):
    """Fit the horizontal bearings and relative sizes and plant the soles together."""
    if not tracks:
        return {}, None
    if np.min(cameras[:,2,1]) < .9:
        return {}, None
    rows = []
    inside = []
    count = len(cameras)
    sums = np.zeros((count,5))
    for created,actor,indices,rotations,_ in cast:
        rig = created['armature']
        reference, good, edge = tracks[actor['id']]
        rotations = _stand(rotations, good, fps)
        if rotations is None:
            return {}, None
        head = np.array(rig['octap_previs_head_center']) @ base_bodies.MODEL_TO_BODY
        rest = np.array([rig.data.bones[n].head_local[:] for n in base_bodies.NAMES]) @ base_bodies.MODEL_TO_BODY
        zeros = np.zeros((len(indices),3))
        pts,joints = previs_floor_contact._contact_points(actor['kind'],rotations,zeros,rig['octap_block_preset'],
                                                         height_scale=rig_scale(rig))
        head_offset = joints[:,15] + rotations[:,15] @ (head-rest[15])
        k = intrinsics[indices]
        depth = k[:,0,0]*rig['octap_previs_head_width']/reference[:,2]
        xy = (reference[:,:2]-k[:,:2,2])/k[:,[0,1],[0,1]]
        ray = np.column_stack((xy[:,0],-xy[:,1],-np.ones(len(xy))))*depth[:,None]
        view = cameras[indices]
        target = (view[:,:3,:3] @ ray[:,:,None])[:,:,0] + view[:,:3,3]
        roots = target-head_offset
        floor_roots = floor-pts[:,:,2].min(1)
        # In a level view, a vertical shift changes image Y by 1/depth.
        # Pitch moves both depth layers together. Fit just this shared
        # mount, leaving all soles on the same plane.
        x = 1/depth
        residual = (floor_roots-roots[:,2])*x
        weight = np.where(good, 1., .5 if edge else .07)
        sums[indices] += weight[:,None]*np.column_stack((np.ones(len(x)),x,x*x,residual,x*residual))
        rows.append((actor,rig,indices,rotations,ray,head_offset,floor_roots))
        if not edge:
            inside.append((indices,good,x,residual))

    covered = sums[:,0]>0
    if not covered.any():
        return {}, None
    time = np.arange(count)
    radius = max(2,round(.40*fps))
    kernel = np.hanning(2*radius+3)[1:-1]
    kernel /= kernel.sum()
    c,x,xx,y,xy = [np.convolve(np.pad(col,(radius,radius),mode='edge'),kernel,'valid') for col in sums.T]
    variance = xx*c-x*x
    paired = (variance > .0035*c*c) & covered
    pitch = np.zeros(count)
    if paired.any():
        # Extrapolate only the camera calibration when one depth layer
        # leaves the frame. A new face cannot suddenly pull down the camera.
        raw = (y*xx-x*xy)/np.maximum(variance,1e-10)
        pitch = np.interp(time,time[paired],np.clip(raw[paired],-.25,.25))
    lift = (xy-pitch*x)/np.maximum(xx,1e-10)
    lift = np.interp(time,time[covered],lift[covered])
    mount = _filtered(np.column_stack((lift,pitch)),np.ones(count,bool),fps)
    upper_bound = np.full(count,np.inf)
    visible = np.zeros(count,int)
    for indices,good,x,residual in inside:
        indices = indices[good]
        visible[indices] += 1
        upper_bound[indices] = np.minimum(upper_bound[indices],(residual[good]-mount[indices,1])/x[good])
    together = visible>1
    lowering = np.where(together,np.clip(mount[:,0]-upper_bound,0,.16),0)
    mount[:,0] -= _filtered(lowering[:,None],np.ones(count,bool),fps)[:,0]
    results = {}
    for actor,rig,indices,rotations,ray,head_offset,floor_roots in rows:
        actor_id = actor['id']
        # Reproject on the pitched camera's ray so the measured horizontal
        # bearing and image size survive the common camera adjustment.
        theta = mount[indices,1]
        pitched = ray.copy()
        pitched[:,1] = np.cos(theta)*ray[:,1]-np.sin(theta)*ray[:,2]
        pitched[:,2] = np.sin(theta)*ray[:,1]+np.cos(theta)*ray[:,2]
        view = cameras[indices]
        target = (view[:,:3,:3] @ pitched[:,:,None])[:,:,0]+view[:,:3,3]
        roots = target-head_offset
        # The nearer adult may lean down behind a sill or rail. Its face
        # and shoulders can then be lower than its partner's despite its
        # closer depth. Flex only invisible legs, without changing stature.
        if not tracks[actor_id][2] and together[indices].any():
            drop = np.clip(floor_roots-roots[:,2]-mount[indices,0],0,.20)
            drop *= together[indices]
            drop = _filtered(drop[:,None],np.ones(len(indices),bool),fps)[:,0]
            rest = np.array([rig.data.bones[n].head_local[:] for n in base_bodies.NAMES])
            leg = np.linalg.norm(rest[1]-rest[4])+np.linalg.norm(rest[4]-rest[7])
            bend = np.arccos(np.clip(1-drop/max(leg,1e-4),.65,1))
            torso = rotations[:,0] @ base_bodies.MODEL_TO_BODY.T
            for joints, direction in (((1,2),-1),((4,5),1)):
                angle=bend*direction
                sagittal=np.zeros_like(torso)
                sagittal[:,0,0]=1
                sagittal[:,1,1]=sagittal[:,2,2]=np.cos(angle)
                sagittal[:,2,1]=np.sin(angle)
                sagittal[:,1,2]=-np.sin(angle)
                rotations[:,joints]=(torso @ sagittal @ base_bodies.MODEL_TO_BODY)[:,None]
            pts,_ = previs_floor_contact._contact_points(actor['kind'],rotations,np.zeros_like(roots),rig['octap_block_preset'],
                                                        height_scale=rig_scale(rig))
            floor_roots = floor-pts[:,:,2].min(1)
        roots[:,2] = floor_roots
        if tracks[actor_id][2]:
            _fit_edge(rig,tracks[actor_id][0],rotations,roots,view,intrinsics[indices],mount[indices],fps)
        results[actor_id] = rotations,roots
    return results, mount
