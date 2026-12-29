"""Repair a split frame-edge detection in a cropped two-person lower-body shot."""
import json
import numpy as np


def _proof(person,other,poses,ticks,run,size,fps):
    """One merged observation then an independently measured repeated exposure."""
    w,h = size
    n = len(person['body'])
    ids = person['ids']
    if (len(ids)<5 or not 1<=ids[0]<=max(2,.11*fps) or not np.array_equal(ids,np.arange(ids[0],n))
            or not np.array_equal(other['ids'],np.arange(n))):
        return
    start = int(ids[0])
    u = person['body'].copy()
    near = u[:,11:17,:]
    spread = np.abs(near[:,2,0]-near[:,3,0])
    crop = ((near[:,2:4,2].min(1)>.56)&(spread>.25*w)&(near[:,:2,2].mean(1)>.48)
            &(near[:,:2,1].mean(1)<.30*h)&(np.abs(u[:,5:7,1].mean(1)-near[:,:2,1].mean(1))<.08*h)
            &(near[:,2:4,1].mean(1)>.40*h))
    if crop.sum()<max(4,.46*len(ids)) or not crop[start] or (u[:,0,2]>.55).mean()>.34:
        return
    prior = other['body']
    x = person['boxes'][start]
    y = other['boxes'][start]
    sign = np.sign(y[0]+y[2]-x[0]-x[2])
    if abs(y[0]+y[2]-x[0]-x[2])<.52*w:
        return
    side = int((u[start,13,0]-u[start,14,0])*sign>0)
    j = 13+side
    # The duplicate must share the decoded image. A nearby camera exposure
    # is not evidence and is never borrowed across a shot cut.
    found = False
    for i in reversed(range(start)):
        candidates = np.flatnonzero((ticks==i)&(np.arange(len(ticks))>=run['first'])&
                                    (np.arange(len(ticks))<run['end']))
        knee = u[i+1,j]
        options = [poses[t] for t in candidates if poses[t,j,2]>.55 and
                   np.linalg.norm(poses[t,j,:2]-knee[:2])<.16*h]
        if options:
            u[i] = max(options,key=lambda a:a[j,2])
            found = True
            continue
        # In a merged edge box the extra knee must be close to the new
        # track and distinctly outside the continuing person's footprint.
        box = other['boxes'][i]
        points = [v for v in prior[i,13:15] if v[2]>.54 and np.linalg.norm(v[:2]-knee[:2])<.14*h
                  and (y[0]-v[0] if sign>0 else v[0]-y[2])>.17*w and box[0]<=v[0]<=box[2]]
        if (not found or i!=0 or not points or prior[i,0,2]<.65 or
                box[2]-box[0]<1.38*(y[2]-y[0]) or (prior[i,0,0]-knee[0])*sign<.37*w):
            return
        u[i] = u[i+1]
        anchor = max(points,key=lambda a:a[2])
        u[i,11:17,:2] += anchor[:2]-knee[:2]
        u[i,j] = anchor
    if not found:
        return
    return side,u


def recover(shot,folder,data,output):
    n = shot['end']-shot['first']
    actors = shot.get('actors',())
    if (len(actors)!=2 or not 6<=n<=1.0*data['fps'] or not shot.get('camera')
            or any(shot.get(k) for k in ('contact_groups','held_props','vehicle_view','detail_view','partial_report'))
            or any(a.get('presence') or a.get('role_type') or a.get('support') or a.get('complete_partial')
                   or len(a.get('source_person_ids',()))!=1 for a in actors)):
        return
    if __package__:
        from .previs_frame_continuity import _observations
        from .previs_crop_continuity import write_extension
    else:
        from previs_frame_continuity import _observations
        from previs_crop_continuity import write_extension
    try:
        people = _observations(folder,actors,n,data['fps'])
        if len(people)!=2 or any(not len(p['ids']) for p in people) or all(p['ids'][0]==0 for p in people):
            return
        manifest = json.loads((folder/'people.json').read_bytes())
        ticks = np.asarray(manifest['decoded_source_frames'])
        for i,p in enumerate(people):
            if p['ids'][0]==0:
                continue
            actor = p['actor']
            source = str(actor['source_person_ids'][0])
            runs = [r for t in manifest['tracks'] if str(t['id'])==source for r in t['runs']]
            if len(runs)!=1:
                continue
            with np.load(folder/f'person-{source}-source-pose.npz') as f:
                poses = f['keypoints']
            if ticks.ndim!=1 or poses.shape!=(len(ticks),17,3) or not np.isfinite(poses).all():
                continue
            result = _proof(p,people[1-i],poses,ticks,runs[0],(data['width'],data['height']),data['fps'])
            if not result:
                continue
            side,u = result
            start = int(p['ids'][0])
            rows = np.arange(start,-1,-1)
            centers = u[rows,11:13,:2].mean(1)
            bounds = np.concatenate((u[rows,11:15,:2].min(1),u[rows,11:15,:2].max(1)),axis=1)
            write_extension(actor,shot,output,[(rows,centers,bounds.tolist())],[start,n],'knee_prefix')
            label = actor.get('presence',{}).get('knee_prefix')
            if label:
                label.update(side=side,limbs=u[:,11:17].round(3).tolist())
                return True
    except (OSError,KeyError,ValueError,TypeError,IndexError):
        return

def _fit(limbs,side,sample,model,size,fps):
    from .previs_high_step import _smooth,_project,_positions,align
    cam,p,r,t = sample
    rest,vertices,groups = model
    n = len(t)
    if limbs.shape!=(n,6,3) or not np.isfinite(limbs).all():
        return
    ok = (limbs[:,:2,2].mean(1)>.47)&(np.abs(limbs[:,2,0]-limbs[:,3,0])>.24*size[0])
    if ok.sum()<4:
        return
    root = _smooth(limbs[:,:2,:2].mean(1),ok,fps)
    q = _positions(r,t,rest)
    pivot = q[:,1:3].mean(1)
    center = _project(pivot,p,size)
    right = cam[:,:3,0]
    ppm = _project(pivot+right,p,size)[:,0]-center[:,0]
    if not np.all((ppm>size[1]*.65)&(ppm<size[1]*2.8)):
        return
    R,T = r.copy(),t.copy()
    if not np.allclose(np.linalg.norm(cam[:,:3,0],axis=1),1.,atol=.01):
        return
    T += right*np.clip((root[:,0]-center[:,0])/ppm,-.19,.19)[:,None]
    for leg in (side,1-side):
        hip = _smooth(limbs[:,leg,:2],ok,fps)
        knee = _smooth(limbs[:,2+leg,:2],ok&(limbs[:,2+leg,2]>.52),fps)
        ankle = limbs[:,4+leg]
        anchors = ok&(ankle[:,2]>.54)&(ankle[:,1]>knee[:,1]+.1*size[1])
        hi,kn,an = leg+1,leg+4,leg+7
        # Compare the projected axes, keeping the support under the same
        # measured knee instead of mistaking two occluded ankles for a rest pose.
        thigh = knee-hip
        shin = np.zeros_like(thigh)
        shin[:,1] = .38*size[1]
        if anchors.any():
            measured = _smooth(ankle[:,:2]-knee,anchors,fps)
            shin[:,0] = measured[:,0]
            if leg!=side:
                shin[:,1] = np.maximum(.08*size[1],measured[:,1])
        if leg!=side:
            lift = (limbs[:,2+side,1]-knee[:,1])/size[1]
            # When the advancing knee is still visibly up, do not plant
            # an ankle from the later crouch on it.
            shin[:,1] *= np.clip(1.-lift*2.8,.18,1.)
        for i in range(n):
            for j,end,line in ((hi,kn,thigh),(kn,an,shin)):
                target = right[i]*line[i,0]-np.array([0.,0.,line[i,1]])
                R[i,j] = align(R[i,j]@(rest[end]-rest[j]),target)@R[i,j]
    def sole(rot,root):
        pos = _positions(rot,root,rest)
        v = np.flatnonzero((groups==4)|(groups==5))
        return (pos[:,groups[v],2]+np.einsum('tij,ij->ti',rot[:,groups[v],2],vertices[v]-rest[groups[v]])).min(1)
    # The prior sole can sit a few millimetres inside the support shell.
    floor = np.percentile(sole(r,t),10)+.005
    T[:,2] += floor-sole(R,T)
    # In a lower-body crop the detector can label a knee as a wrist.
    # Keep a completely cropped forearm clear of the head sphere.
    for start in (18,19):
        wrist = start+2
        elbow = q[:,start]
        axis = q[:,wrist]-elbow
        if np.max(_project(q[:,wrist],p,size)[:,1])>0:
            continue
        u = np.clip(((q[:,15]-elbow)*axis).sum(1)/(axis*axis).sum(1),0,1)
        gap = np.linalg.norm(elbow+u[:,None]*axis-q[:,15],axis=1)
        if gap.min()<.27:
            for i in range(n):
                direction = axis[i]-.34*cam[i,:3,2]
                R[i,start] = align(axis[i].copy(),direction)@R[i,start]
    return R,T

def _view(scene,cam,other,sample,model,plan,frames,points,size):
    """Resolve parallax with one low view, keeping the distant hip in place."""
    from mathutils import Matrix
    from .previs_high_step import _project,_positions
    views,p = sample[:2]
    if cam.parent or cam.constraints or cam.rotation_mode!='QUATERNION' or np.max(abs(views-views[0]))>.001:
        return
    bones = _positions(*plan,model[0])
    rows = []
    for f in frames:
        scene.frame_set(f)
        if other.hide_render:
            return
        rows.append(np.array(other.matrix_world@other.pose.bones['hips'].head))
    rear = np.array(rows)
    eye = views[0,:3,3]
    forward = -views[0,:3,2]
    distance = np.median((rear-eye)@forward)
    if distance<1.25*np.median((bones[:,0]-eye)@forward) or abs(forward[2])>.14:
        return
    # Use the lower of the support soles as a bound for the lens.
    rest,v,groups = model
    foot = np.flatnonzero((groups==4)|(groups==5))
    rows = groups[foot]
    floor = (bones[:,rows,2]+np.einsum('tij,ij->ti',plan[0][:,rows,2],v[foot]-rest[rows])).min()
    limit = min(.58,eye[2]-floor-.115)
    if limit<.1:
        return
    valid = points[:,:4,2].min(1)>.47
    if valid.sum()<4:
        return
    def error(proj):
        return np.median([abs(_project(bones[:,j],proj,size)[valid,1]-points[valid,k,1])
                          for k,j in enumerate((1,2,4,5))])
    best = error(p)-.08*size[1]
    updated = None
    back = _project(rear,p,size)
    for drop in np.linspace(.10,limit,7):
        m = views[0].copy()
        m[2,3] -= drop
        theta = np.arctan(drop/distance)
        c,s = np.cos(theta),np.sin(theta)
        m[:3,:3] = m[:3,:3]@np.array([[1,0,0],[0,c,-s],[0,s,c]])
        refined = p@views@np.linalg.inv(m)
        penalty = np.max(np.linalg.norm(_project(rear,refined,size)-back,axis=1))
        cost = error(refined)+penalty
        if penalty<.04*size[1] and cost<best:
            best,updated = cost,m
    if updated is not None:
        for f in frames:
            scene.frame_set(f)
            cam.matrix_world = Matrix(updated.tolist())
            cam.keyframe_insert('location',frame=f)
            cam.keyframe_insert('rotation_quaternion',frame=f)




def install(context,data,retake=None):
    from .base_bodies import MODEL_TO_BODY,NAMES
    from .previs_high_step import _sample
    from .previs_seated_contact import _body
    from .previs_acceptance import current_cast
    from .previs_finish_ground import _GroundActionTrials
    from .previs_prop_scene import _locked
    from . import previs_finish_collision,previs_acro_support as ac
    size = data['width'],data['height']
    scene = context.scene
    original = scene.frame_current
    changed = []
    cast = current_cast(scene,data)
    try:
        for cam,rig,sh,actor in cast:
            record = actor.get('presence',{}).get('knee_prefix')
            if (not record or _locked(rig) or rig.parent or rig.constraints or not rig.animation_data
                    or not rig.animation_data.action or rig.get('octap_block_preset')!='REFERENCE'
                    or rig.get('octap_custom_character') or (retake and str(sh['id'])!=str(retake))):
                continue
            frames = list(range(sh['first']+1,sh['end']+1))
            sample = _sample(scene,cam,rig,frames,size)
            if not sample:
                continue
            plan = _fit(np.array(record['limbs']),record['side'],sample,_body(rig),size,data['fps'])
            if not plan:
                continue
            poses = [(t,{NAMES[i]:r[i]@MODEL_TO_BODY.T for i in (1,2,4,5,18,19)}) for r,t in zip(*plan)]
            with _GroundActionTrials(scene,rig,list(rig.pose.bones)) as trial:
                action = trial.copy(trial.original)
                trial.bind(action)
                if not ac._bind(scene,rig,poses,frames,group='近景跨步'):
                    continue
                pair = [row for row in cast if row[2] is sh]
                report = previs_finish_collision.scan(context,pair,dict(data,shots=[sh])).get(str(sh['id']))
                if not report or report.get('unmeasured') or any(
                        row.get('kind')!='self' for row in report.get('contacts',())):
                    continue
                trial.commit(action)
            if len(pair)==2:
                other = next(row[1] for row in pair if row[1]!=rig)
                _view(scene,cam,other,sample,_body(rig),plan,frames,np.array(record['limbs']),size)
            changed.append(str(sh['id']))
    finally:
        scene.frame_set(original)
    return changed
