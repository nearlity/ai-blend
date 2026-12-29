"""Associate disjoint, frame-filling lower limbs with their visible tracks.

The full-body detector can put both shoulders on a rail at the upper
crop, or follow a neighbour after an occlusion. Confirm this in another
set of overlapping windows before using the complete-partial FK chain.
"""
import itertools
import numpy as np


def _anchors(actors,rows,keypoints,n,fps,w,h):
    if (not actors or not 1.0<=n/fps<=6. or len(rows)!=len(actors)
            or any(not str(a.get('color_id',a['id'])).isdecimal() for a in actors)
            or len({a.get('color_id',a['id']) for a in actors})!=len(actors)
            or any(a.get('support') or a.get('role_type') or a.get('track_handoffs')
                   or a.get('schematic') or a.get('complete_partial') for a in actors)):
        return
    by_id = {tuple(map(str,a.get('source_person_ids',()))):a for a in actors}
    evidence = []
    for r in rows:
        actor = by_id.get((str(r['person_id']),))
        if actor is None or r['end']-r['first']<max(9,.4*30):
            return
        kp = keypoints(r)
        if kp.shape!=(r['end']-r['first'],17,3) or not np.isfinite(kp).all():
            return
        uv = kp[:,:,:2]
        c = kp[:,:,2]*np.all((uv>[2,2])&(uv<[w-2,h-2]),axis=-1)
        # A real torso has vertical extent. A foreground horizontal edge
        # coincident with both the pelvis and the shoulders does not.
        torso = uv[:,11:13,1].mean(1)-uv[:,5:7,1].mean(1)
        thigh = uv[:,13:15,1]-uv[:,11:13,1]
        shin = uv[:,15:17,1]-uv[:,13:15,1]
        low = (np.minimum(c[:,13:15],c[:,15:17])>.40)&(shin>.20*h)
        visible = low.any(1)
        if (visible.mean()<.50 or np.mean((c[:,:5]>.46).sum(1)>=2)>.07
                or np.mean((torso>.13*h)&(np.max(c[:,5:7],1)>.45))>.11
                or np.median(uv[visible,11:13,1])>.21*h or np.median(abs(torso[visible]))>.105*h
                or np.median(shin[low])<.265*h or np.median(thigh[low])>.32*h):
            return
        valid = (np.maximum(c[:,15],c[:,16])>.42)&visible
        ticks = (r['first']+np.where(valid)[0])*fps/30.
        points = np.full((n,17,3),np.nan)
        nearest = np.rint(ticks).astype(int)
        take = (nearest>=0)&(nearest<n)
        points[nearest[take]] = kp[valid][take]
        evidence.append((actor,points))
    return evidence


def _order(evidence,w,fps):
    # Associate *existing* actor ids by their simultaneous ankle anchors.
    # Do not extrapolate cast size from the number of visible shoes.
    a = np.array([v[:,15:17,:2].mean(1) for _,v in evidence])
    together = np.isfinite(a[:,:,0]).all(0)
    if together.sum()<max(4,.2*fps):
        return
    x = a[:,together,0].T
    distinct = (np.diff(np.sort(x,axis=1),axis=1)>.18*w).all(1)
    if distinct.sum()<max(4,.16*fps):
        return
    votes = np.argsort(x[distinct],axis=1)
    ids,counts = np.unique(votes,axis=0,return_counts=True)
    if counts.max()<.80*len(votes):
        return
    return ids[counts.argmax()]


def _associate(scans,evidence,order,w,h,fps):
    n = len(scans)
    count = len(order)
    if not count or count>scans.shape[1] or scans.shape[1]+count>11:
        return
    ref = np.stack([evidence[j][1]for j in order])
    raw = ref.transpose(1,0,2,3)
    seq = np.concatenate([scans,raw],axis=1)
    uv = seq[:,:,13:17,:2]/[w,h]
    c = np.clip(seq[:,:,13:17,2],0.,1.)
    chain = (uv[:,:,2:,1]-uv[:,:,:2,1]>.145)&(np.minimum(c[:,:,:2],c[:,:,2:])>.27)
    edge = (uv[:,:,2:,1]>.32)&(uv[:,:,2:,1]<.93)
    enough = (chain & edge).any(-1)
    centers = .64*uv[:,:,2:,0].mean(2)+.36*uv[:,:,:2,0].mean(2)
    widths = abs(uv[:,:,2,0]-uv[:,:,3,0])
    anchor = np.nan_to_num(centers[:,-count:],nan=-2.)
    ref_valid = np.isfinite(centers[:,-count:]).all(1)
    ref_valid &= (np.diff(anchor,axis=1)>.13).all(1)
    if ref_valid.sum()<4:
        return
    reference = np.stack([np.interp(np.arange(n),np.where(ref_valid)[0],v[ref_valid])for v in anchor.T],axis=1)
    pools = []
    scores = []
    for i in range(n):
        ids = np.where(enough[i]&np.isfinite(centers[i]))[0]
        ids = ids[np.argsort(centers[i,ids])]
        if len(ids)>11 or len(ids)<count:
            continue
        pairs = np.array(list(itertools.combinations(ids,count)))
        pos = centers[i,pairs]
        keep = (np.diff(pos,axis=1)>.168).all(1)
        # If one crop locks onto the other actor's boot, accepting both
        # makes a second leg chase its shadow. Leave a short repair gap.
        for j in range(1,count):
            l = uv[i,pairs[:,j-1],2:]
            r = uv[i,pairs[:,j],2:]
            d = np.linalg.norm(l[:,:,None]-r[:,None],axis=-1)
            keep &= (d.min((1,2))>.047)
        if not keep.any():
            continue
        pairs = pairs[keep]
        pos = pos[keep]
        score = c[i,pairs].mean(2)+.08*np.minimum(1.,widths[i,pairs]/.09)
        # A raw row is useful even if it changed detector ID, but must
        # still be assigned by its position in the simultaneous scene.
        score += .115*(pairs>=scans.shape[1])
        score -= np.minimum(.26,abs(pos-reference[i]))*(1.3 if ref_valid[i]else .42)
        cost = -score.mean(1)
        pools.append((i,pairs,pos))
        scores.append(cost)
    if len(pools)<.68*n or pools[0][0]>.17*fps or pools[-1][0]<n-1-.17*fps:
        return
    links = []
    for i in range(1,len(pools)):
        previous,_,x = pools[i-1]
        current,_,y = pools[i]
        gap = current-previous
        if gap>.36*fps:
            return
        delta = ((x[:,None]-y[None])**2).mean(2)
        transition = scores[i-1][:,None]+4.8*delta/gap
        scores[i] += transition.min(0)
        links.append(transition.argmin(0))
    path = [scores[-1].argmin()]
    for row in reversed(links):
        path.append(row[path[-1]])
    final = np.zeros((count,n,17,3))
    for (i,pairs,_),j in zip(pools,reversed(path)):
        final[:,i] = seq[i,pairs[j]]
    for values in final:
        if np.mean((values[:,15:17,2]>.3).any(1))<.62:
            return
        # Choose between the two anatomical labels jointly. Reflections
        # caused by the railing should not make one shin jump to its mate.
        legs = values[:,13:17].reshape(n,2,2,3)
        ids = np.where((legs[:,1,:,2]>.28).any(1))[0]
        positions = legs[ids,:,:,:2]/[w,h]
        p = np.stack([positions,positions[:,:,::-1]],axis=1)
        state = np.array([0.,.1])
        prev = []
        for k in range(1,len(p)):
            e = ((p[k-1,:,None]-p[k,None])**2).sum((2,3,4))
            e += state[:,None]+.022*(1.-np.eye(2))
            state = e.min(0)
            prev.append(e.argmin(0))
        chosen = [state.argmin()]
        for step in reversed(prev):
            chosen.append(step[chosen[-1]])
        ids = ids[np.asarray(chosen[::-1])>0]
        legs[ids] = legs[ids,:,::-1,:]
        # Occluded ankles often collapse to a duplicate of the visible
        # one. Only discard the weak duplicate. Real crossings survive.
        feet = legs[:,1]
        merged = np.linalg.norm((feet[:,0,:2]-feet[:,1,:2])/[w,h],axis=1)<.052
        weak = (feet[:,:,2].min(1)<.47)&(np.ptp(feet[:,:,2],axis=1)>.10)
        merged_ticks = np.where(merged&weak)[0]
        legs[merged_ticks,:,np.argmin(feet[merged_ticks,:,2],axis=1),2] = 0.
        if np.sum((values[:,13:17,2]>.27),0).min()<.34*n:
            return
    return final

def observe(folder,out,actors,rows,keypoints,n,fps,w,h,cancel):
    evidence = _anchors(actors,rows,keypoints,n,fps,w,h)
    if not evidence:
        return
    order = _order(evidence,w,fps)
    if order is None:
        return
    import cv2
    if __package__:
        from .runtime import runtime_root
    else:
        from runtime import runtime_root
    checkpoint = runtime_root()/'models/checkpoints/rtmpose/rtmpose-m.onnx'
    if not checkpoint.is_file():
        return
    from rtmlib import RTMPose
    model = RTMPose(str(checkpoint),device='cpu')
    # Overlap the evaluation windows so a knee can travel across a crop
    # boundary. Recover only when enough simultaneous tracks survive.
    windows = [[(x-.24)*w,.055*h,(x+.24)*w,.83*h]for x in np.arange(.1,.98,.16)]
    cap = cv2.VideoCapture(str(folder/'input.mp4'))
    rows = []
    try:
        if abs(cap.get(cv2.CAP_PROP_FPS)-fps)>.02:
            return
        for frame in range(n):
            cancel()
            ok,image = cap.read()
            if not ok or image.shape[:2]!=(h,w):
                return
            xy,c = model(image,bboxes=windows)
            rows.append(np.concatenate((xy,c[:,:,None]),axis=-1))
    finally:
        cap.release()
    kp = _associate(np.array(rows),evidence,order,w,h,fps)
    if kp is None:
        return
    matched = [evidence[j][0]for j in order]
    report = dict(color_ids=[int(a.get('color_id',a['id']))for a in matched],windows=windows,
                  mode='moving lower-body insert',fps=fps,identity_source='simultaneous ankle order',
                  measured_frames=[int(np.sum(np.any(v[:,15:17,2]>.3,axis=1))) for v in kp])
    archive = out/'lower-body-observed.npz'
    np.savez_compressed(archive,kp=kp)
    return dict(kp=kp),report,matched,archive

def _filtered(kp):
    # Propagate geometry only for a display curve, never upgrade its
    # measured confidence. Interpolate a short loss in the source clock.
    tracks = kp[:,13:17].copy()
    for j in range(4):
        ok = tracks[:,j,2]>.28
        if ok.sum()<4:
            return
        for c in (0,1):
            y = np.interp(np.arange(len(kp)),np.where(ok)[0],tracks[ok,j,c])
            median = np.median(np.lib.stride_tricks.sliding_window_view(np.pad(y,1,mode='edge'),3),axis=1)
            tracks[:,j,c] = np.convolve(np.pad(.30*y+.70*median,2,mode='edge'),[.065,.235,.4,.235,.065],'valid')
    return tracks[:,:,:2]


def _fit(body,points,camera,focus,ground,frame_size,lane):
    from .base_bodies import NAMES,MODEL_TO_BODY
    from .previs_leg_insert import _contact_pose,_aim
    rest = np.array([body.rest[n] for n in NAMES])@MODEL_TO_BODY
    caps = []
    for side in ('left_','right_'):
        v = body.skin[side+'shin']@MODEL_TO_BODY
        caps.append(v[np.argsort(v[:,1])[:4]])
    caps = np.array(caps)
    width,height = frame_size
    ankles = points[:,2:]
    lengths = np.linalg.norm(points[:,:2]-ankles,axis=2)
    size = float(np.mean(np.linalg.norm(rest[4:6]-caps.mean(1),axis=1)))
    depth = np.median(focus)*size/max(10.,np.quantile(lengths,.73))
    depth = np.clip(depth,1.15,4.)
    # Near-ground perspective from the actual camera/sole support.
    offset = camera[:,2,3]-ground
    sole = np.quantile(ankles[:,:,1].max(1),.62)+.064*height
    if sole>.54*height:
        plane = np.median(offset*focus/(sole-.5*height))
        depth = .42*depth+.58*np.clip(plane,.86*depth,1.15*depth)
    # Preserve the measured scale within the visible calf crop. Space
    # motion planes by the actual block thickness and hip separation.
    hip_span = np.linalg.norm(rest[1]-rest[2])
    spacing = hip_span+max(np.ptp(p[:,0])for p in caps)+.093
    width_scale = np.median(focus)/height
    depth = np.clip(depth,.92*width_scale,.945*width_scale)-spacing*lane
    if depth<.57*width_scale:
        return
    up = np.array([0.,0.,1.])
    view = -camera[:,:3,2].copy()
    view[:,2] = 0.
    view /= np.linalg.norm(view,axis=1,keepdims=True)
    # Use the sign of the observed knee lead; the local 2-link solve
    # already accounts for cap thickness and the knee bend plane.
    horizontal = np.cross(view,up)
    center = ankles[:,:,0].mean(1)
    lead = np.median(points[:,:2,0].mean(1)-center)
    sign = np.sign(lead) if abs(lead)>.015*width else np.sign(np.median(np.diff(center))+1.e-7)
    basis = np.stack([view*sign,np.tile(up,(len(view),1)),horizontal*sign],axis=2)
    depths = depth+sign*np.array([.103,-.103])
    x = (ankles[:,:,0]-.5*width)*depths[None]/focus[:,None]
    lift = np.maximum(0.,ankles[:,:,1].max(1,keepdims=True)-ankles[:,:,1]-.033*height)*depth/focus[:,None]
    lift = np.minimum(lift,.44)
    desired = camera[:,None,:3,3]+view[:,None]*depths[None,:,None]+horizontal[:,None]*x[:,:,None]
    desired[:,:,2] = ground+.004+lift
    local = desired@basis
    # Leave enough reach for the two actual foot positions, rather than
    # reducing every long stride to suit a fixed standing hip height.
    bend = np.full(len(points),.026)
    angles,roots = _contact_pose(rest,caps,local,bend,torso=True)
    for j in (0,1):
        a,b = 18+j,20+j
        angles[:,a] = _aim(rest[b]-rest[a],np.array([.11*(1.-2*j),.39,.92]))
    world = basis[:,None]@angles@MODEL_TO_BODY.T
    roots = np.einsum('nij,nj->ni',basis,roots)
    keys = list(body.place(np.zeros(3),np.eye(3)).parts)
    keys += [s+p for s in ('left_','right_')for p in ('upper_arm','forearm','thigh','shin')]
    return [(p,{k:world[i,NAMES.index(k)]for k in keys})for i,p in enumerate(roots)]


def _apply(scene,data,shot,cast,blockout):
    from contextlib import ExitStack
    from . import previs_acro_support as ac
    from .previs_finish_ground import _GroundActionTrials,_floor
    from .previs_prop_scene import _locked
    report = shot['partial_report']
    frames = list(range(shot['first']+1,shot['end']+1))
    if not cast or len(cast)!=len(report['color_ids']) or len(cast)!=len(shot['actors']):
        return
    if not all(a.get('complete_partial') and a.get('raw') for a in shot['actors']):
        return
    cam = cast[0][0]
    floor = _floor(scene,shot['id'],blockout)
    size = data['width'],data['height']
    with np.load(shot['actors'][0]['raw'],allow_pickle=False) as archive:
        kp = archive['kp']
    if kp.shape!=(len(cast),len(frames),17,3) or not np.all(np.isfinite(kp)):
        return
    cameras,focus = [],[]
    for frame in frames:
        scene.frame_set(frame)
        if (scene.camera!=cam or cam.data.type!='PERSP' or abs(cam.matrix_world[2][2])>.21
                or abs(cam.matrix_world[2][0])>.12):
            return
        cameras.append(np.asarray(cam.matrix_world))
        focus.append(size[0]*cam.data.lens/cam.data.sensor_width)
    # Layers are ranked only by the observed ground line. A shared
    # reconstructed depth would let two separate actors pass through.
    filtered = [_filtered(v)for v in kp]
    if any(p is None for p in filtered):
        return
    lines = np.array([np.quantile(v[:,2:,1].max(1),.7)for v in filtered])
    lanes = np.argsort(np.argsort(lines))
    rigs = []
    with ExitStack() as stack:
        trials = []
        for _,rig,_,a in cast:
            if (rig.parent or rig.constraints or _locked(rig) or not rig.animation_data
                    or not rig.animation_data.action or rig.get('octap_shins')
                    or rig.get('octap_custom_character') or rig.get('octap_block_preset')!='REFERENCE'):
                return
            geo = ac._geometry(rig)
            if not geo:
                return
            body,mesh = geo
            hips = np.array([(rig.matrix_world@rig.pose.bones['hips'].head)[:]])
            ground = float(floor.at(hips)[0])
            if not np.isfinite(ground):
                return
            identity = int(a.get('color_id',a['id']))
            if identity not in report['color_ids']:
                return
            j = report['color_ids'].index(identity)
            points = filtered[j]
            if points is None:
                return
            poses = _fit(body,points,np.array(cameras),np.array(focus),ground,size,lanes[j])
            if poses is None:
                return
            trial = stack.enter_context(_GroundActionTrials(scene,rig,list(rig.pose.bones)))
            take = trial.copy(trial.original)
            trial.bind(take)
            if not ac._bind(scene,rig,poses,frames,group='下肢特写'):
                return
            trials.append((trial,take))
            rigs.append((rig,mesh))
        if not _verify(scene,rigs,frames,cam,floor,size):
            return
        for trial,take in trials:
            trial.commit(take)
    for rig,mesh in rigs:
        rig['octap_shins'] = True
    return dict(shot=str(shot['id']),frames=len(frames),actors=len(rigs))


def _verify(scene,rigs,frames,cam,floor,size):
    import bpy
    from mathutils.bvhtree import BVHTree
    masks = []
    for rig,mesh in rigs:
        lower = {g.index for g in mesh.vertex_groups if g.name.endswith(('thigh','shin'))}
        mask = np.array([any(g.group in lower and g.weight>.90 for g in v.groups)for v in mesh.data.vertices])
        if not mask.any() or mask.all():
            return False
        masks.append(mask)
    visible = np.zeros(len(rigs),int)
    for frame in frames:
        scene.frame_set(frame)
        graph = bpy.context.evaluated_depsgraph_get()
        P = cam.calc_matrix_camera(graph,x=size[0],y=size[1])@cam.matrix_world.inverted()
        trees = []
        for i,(_,mesh) in enumerate(rigs):
            obj = mesh.evaluated_get(graph)
            verts = np.empty((len(obj.data.vertices),3),dtype='f')
            obj.data.vertices.foreach_get('co',verts.ravel())
            M = np.array(obj.matrix_world)
            points = verts@M[:3,:3].T+M[:3,3]
            if len(points)!=len(masks[i]) or obj.hide_render or not np.isfinite(points).all():
                return False
            proj = np.column_stack((points,np.ones(len(points))))@np.asarray(P).T
            if np.min(proj[:,3])<=.025:
                return False
            uv = proj[:,:2]/proj[:,3:]
            part = masks[i]
            if uv[~part,1].min()<.81:
                return False
            visible[i] += bool((abs(uv[part])<1.).all(1).any())
            foot = points[points[:,2].argmin()]
            if not -.006<=foot[2]-floor.at(foot[None])[0]<=.019:
                return False
            obj.data.calc_loop_triangles()
            tris = [tuple(t.vertices)for t in obj.data.loop_triangles if part[t.vertices[0]]]
            tree = BVHTree.FromPolygons(points.tolist(),tris,all_triangles=True)
            if any(tree.overlap(other) for other in trees):
                return False
            trees.append(tree)
    return bool((visible>=.85*len(frames)).all())


def install(scene,data,blockout,retake=None):
    from .previs_acceptance import current_cast
    cast = current_cast(scene,data)
    previous,sub = scene.frame_current,scene.frame_subframe
    installed = []
    try:
        for shot in data['shots']:
            sid = str(shot['id'])
            if ((shot.get('partial_report') or {}).get('mode')!='moving lower-body insert'
                    or shot.get('foot_contact_mode') or shot.get('footwear_detail')
                    or retake is not None and str(retake)!=sid):
                continue
            rows = [r for r in cast if str(r[2]['id'])==sid]
            try:
                item = _apply(scene,data,shot,rows,blockout)
            except (OSError,ValueError,KeyError,IndexError):
                continue
            if item:
                installed.append(item)
    finally:
        scene.frame_set(previous,subframe=sub)
    return installed
