"""Bridge an observed walk to a lower crop, without moving its floor or camera."""
from pathlib import Path

import numpy as np

from . import previs_prop_walk as walk
from .previs_temporal_review import reversals


def _window(points,height,rate):
    """Require a real final footfall, then a bottom exit at both ankles and knees."""
    falls = walk._footfalls(points,height,rate)
    if falls is None or not 15.<=rate<=60.:
        return
    marks,first,count = falls
    step = np.median(np.diff(marks))
    if not .28*step<count-1-marks[-1]<1.2*step:
        return
    feet = points[:,15:17]
    knees = points[:,13:15]
    if (np.min(feet[count-1,:,2])<.60 or np.max(feet[count-1,:,1])<.925*height
            or np.max(feet[count-1,:,1])>height):
        return
    cropped = np.flatnonzero((knees[count:,:,1].min(1)>.97*height)
                             &(knees[count:,:,2].min(1)>.55))
    if not len(cropped) or cropped[0]>3.*step:
        return
    lost = count+int(cropped[0])
    stance = (first+len(marks)-1)%2
    start = int(marks[-1])-1
    stop = lost+1+round(.86*rate)
    if start<=0 or stop>=len(points)-1 or stop-start>150 or lost-count<.25*rate:
        return
    # A kick or a genuine reversal of the last foot must survive.
    triplet = feet[count-2:count+1,stance]
    if (np.min(triplet[:,2])<=.65 or np.min(knees[count-2:count+1,stance,2])<=.65
            or np.any(triplet[:,:2]<0.) or np.any(triplet[:,1]>=height)
            or np.linalg.norm(np.ptp(triplet[:,:2],axis=0))>.035*height):
        return
    inside = feet[count:lost]
    bottom = feet[lost:]
    if (not np.isfinite(points[start:stop]).all() or np.any(np.max(inside[:,:,2],0)<.6)
            or np.any((bottom[:,:,2]>.60)&(bottom[:,:,1]<.93*height))
            or np.mean((knees[lost:stop,:,1]>.94*height)&(knees[lost:stop,:,2]>.55))<.82
            or np.mean(knees[start:lost,:,2]>.6)<.90
            or np.min(points[lost,11:13,1]-points[start,11:13,1])<.10*height):
        return
    return start,count-1,stop,stance


def _project(p,x):
    q = np.einsum('nij,nkj->nki',p[:,:,:3],x)+p[:,None,:,3]
    if np.min(q[...,2])<=.01:
        raise ValueError('invalid camera')
    return q[:,:,:2]/q[:,:,2:]


def _axes(angles,basis):
    """Orthonormal frames for the upper and lower links with a common hinge."""
    thigh,shin,roll = angles.T
    cr,sr = np.cos(roll),np.sin(roll)
    hinge = np.stack([cr,np.zeros_like(cr),sr],1)

    def frame(pitch):
        c,s = np.cos(pitch),np.sin(pitch)
        along = np.stack([-sr*s,c,cr*s],1)
        down = np.stack([sr*c,s,-cr*c],1)
        return np.stack([hinge,along,down],1)@basis

    return frame(thigh),frame(shin)


def _angles(hip,knee,ankle,basis):
    x,y,z = basis
    return np.stack([np.arctan2((knee-hip)@y,-(knee-hip)@z),
                     np.arctan2((ankle-knee)@y,-(ankle-knee)@z),
                     np.arctan2((ankle-hip)@x,-(ankle-hip)@z)],1)


def _solve(links,gaps,basis,shell,floor,projection,source,size,repeated,rate,side,push):
    """Damped least squares on the existing two links, in world space."""
    hip,knee,ankle = links.transpose(1,0,2)
    a,b = np.linalg.norm(knee[0]-hip[0]),np.linalg.norm(ankle[0]-knee[0])
    if not (.3<a<.6 and .25<b<.55):
        raise ValueError('unexpected leg scale')
    n = len(hip)
    raw = _angles(hip,knee,ankle,basis)
    q = raw.copy()
    sign = 1-2*side
    if push is not None:
        # The grounded leg must be able to flex, even when FK is fully extended.
        start = 0.16*np.exp(-((np.arange(n)-push-1)/(.20*rate))**2)
        q[:,0] += start
        q[:,1] -= start
    valid = (source[:,:,2]>.65)&(source[:,:,:2]>0.).all(2)&(source[:,:,:2]<size).all(2)
    trust = valid*np.clip((size[1]-source[:,:,1])/(size[1]/24.),0.,1.)
    ends = np.arange(n)
    weight = np.minimum(1.,np.minimum(ends/(rate*.133),ends[::-1]/(rate*.233)))

    def pose(q):
        upper,lower = _axes(q,basis)
        knee = hip+a*upper[:,2]
        ankle = knee+b*lower[:,2]
        low = (shell@lower)[:,:,2].min(1)+knee[:,2]-floor
        return np.stack([knee,ankle],1),low

    def details(q):
        body,gap = pose(q)
        projected = (_project(projection,body)-source[:,:,:2])*trust[:,:,None]
        error = projected/(size[1]*np.array([1./24.,1./48.]))
        regular = (q-raw)*(0.5+15.*(1.-weight[:,None])**2)/np.array([.15,.18,0.06])
        bend = np.minimum(0.,q[:,0]-q[:,1]-.025)
        lift = (gap-gaps)/np.where(gaps>.016,.014,.003)
        swing = gaps>.016
        barrier = np.minimum(gap-np.where(swing,.75*gaps,.002),0.)/np.where(swing,.005,.0009)
        inward = np.minimum(sign*q[:,2]+.010,0.)/.003
        return body,np.c_[error.reshape(n,-1),regular,bend/.018,lift,barrier,inward]

    # Acceleration spans real exposures. A duplicated image has no new step.
    eye = np.eye(n)
    edge = np.diff(eye,axis=0)
    keep = np.flatnonzero(~repeated)
    speed = np.diff(eye[keep],axis=0)/np.diff(keep)[:,None]
    acceleration = np.diff(speed,axis=0)
    contact = np.clip((.018-np.maximum(gaps[1:],gaps[:-1]))/.012,0.,1.)
    held = edge*repeated[1:,None]
    anchors = edge*contact[:,None]

    # Pin only uninterrupted low intervals of roughly a step or less.
    ground = np.flatnonzero(gaps < .012)
    latch = []
    for group in np.split(ground,np.flatnonzero(np.diff(ground)>1)+1):
        if .18*rate <= len(group) <= .72*rate:
            latch.append(eye[group]-eye[group].mean(axis=0))
    pin = np.vstack(latch) if latch else np.empty((0,n))

    def iterate(q):
        body,errors = details(q)
        parts = []
        for change in np.eye(3)*1.e-5:
            trial,delta = details(q+change)
            parts.append(((trial-body)*1.e5,(delta-errors)*1.e5))
        per_frame = np.stack([e for b,e in parts],-1)
        matrices = [np.einsum('nik,nm->nimk',per_frame,eye).reshape(-1,n*3)]
        values = [errors.ravel()]
        for link in range(2):
            for dim in range(3):
                jac = np.stack([b[:,link,dim] for b,e in parts],-1)
                for op,scale in ((acceleration,0.02 if link else .011),
                                 (edge,.12 if link else .085),(held,.010),(pin,0.005),(anchors,0.008)):
                    if (op is anchors or op is pin) and (not link or dim==2):
                        continue
                    normalized = op*(rate/30.)/scale
                    matrices.append(np.einsum('ij,jk->ijk',normalized,jac).reshape(-1,n*3))
                    values.append(normalized@body[:,link,dim])
        projected = _project(projection,body)
        dpx = np.stack([(_project(projection,body+b*1.e-5)-projected)*1.e5 for b,e in parts],-1)
        for joint in range(2):
            for dim in range(2):
                for op,scale in ((np.diff(edge,axis=0),size[1]/120.),(held,size[1]/180.)):
                    normalized = op*(rate/30.)/scale
                    matrices.append(np.einsum('ij,jk->ijk',normalized,dpx[:,joint,dim]).reshape(-1,n*3))
                    values.append(normalized@projected[:,joint,dim])
        jac = np.vstack(matrices)
        residual = np.hstack(values)
        change = np.linalg.solve(jac.T@jac+np.eye(n*3)*25.,-jac.T@residual)
        return residual@residual,change.reshape(n,3)

    low = q.copy()
    best = np.inf
    for _ in range(16):
        err,delta = iterate(q)
        if err<best:
            best,low = err,q.copy()
        q += .58*delta
    q = low
    body,level = pose(q)
    # At straight-leg singularities use the actual sole vertices and both
    # inverse solutions, preserving the planted ankle before the knee position.
    for i in range(n):
        if level[i]>=.0018 and (level[i]<.012 or gaps[i]>.012) and q[i,0]>=q[i,1]:
            continue
        shin = q[i,1]+np.linspace(-.48,.48,257)
        test = np.repeat(q[i][None],len(shin),axis=0)
        test[:,1] = shin
        down = -(shell@_axes(test,basis)[1])[:,:,2].min(1)
        offsets = np.unique(np.maximum(.002,[.002,.003,.004,.006,.009,.011,gaps[i]]))
        ratio = (hip[i,2]-floor-down[:,None]-offsets[None])/(np.cos(q[i,2])*a)
        angle = np.arccos(np.clip(ratio,-1.,1.))
        pitch = np.r_[angle,-angle].ravel()
        other = np.tile(np.repeat(shin,len(offsets)),2)
        test = np.stack([pitch,other,np.full_like(pitch,q[i,2])],1)
        upper,lower = _axes(test,basis)
        k = hip[i]+a*upper[:,2]
        h = k[:,2]+(shell@lower)[:,:,2].min(1)-floor
        foot = k+b*lower[:,2]
        distance = np.linalg.norm(foot-body[i,1],axis=1)/.006+np.linalg.norm(k-body[i,0],axis=1)/.014
        loss = distance+np.abs(h-gaps[i])/.004
        loss += 1.e4*np.maximum(other-pitch+.0001,0.)
        loss += 5.e4*(np.maximum(.0018-h,0.)+np.maximum(h-max(.011,gaps[i]),0.))
        q[i] = test[np.argmin(loss)]
    if (not np.isfinite(q).all() or np.any(q[:,0]<q[:,1]-.001)
            or np.max(q[:,0]-q[:,1])>1.8 or np.max(np.abs(q[:,2]))>.36):
        raise ValueError('unsafe leg hinge')
    return _axes(q,basis)


def _opposing(ankles,j,side,rate):
    steps = np.diff(ankles[j-1:j+2,side,:2],axis=0)
    a,b = np.linalg.norm(steps,axis=1)
    return min(a,b)*rate>1.1 and steps[0]@steps[1]<-.45*a*b


def _hits(meshes,tri,tags):
    from mathutils.bvhtree import BVHTree
    hits = set()
    for i,mesh in enumerate(meshes):
        body = BVHTree.FromPolygons(mesh.tolist(),tri.tolist(),all_triangles=True)
        for a,b in body.overlap(body):
            tag,other = tags[a],tags[b]
            if tag in (1,2,4,5) and tag!=other and not (tag in (1,2) and other==0):
                if (min(tag,other),max(tag,other)) not in ((1,4),(2,5)):
                    hits.add((i,tag,other))
    return hits


def _accept(before,after,window,labels,floor,points,size,rate,tri):
    start,last,stop,stance = window
    if (not np.array_equal(before['roots'],after['roots'])
            or not np.array_equal(before['projection'],after['projection'])
            or not np.array_equal(before['points'][:,:,:8],after['points'][:,:,:8])):
        return False
    interval = slice(start-1,stop+2)
    support = np.s_[last-1:last+2,stance]
    scores = []
    src = points[interval,13:17]
    obs = src[:,:,:2].copy()
    obs[(src[:,:,2]<=.65)|(obs<0.).any(-1)|(obs>=size).any(-1)] = np.nan
    for sample in (before,after):
        ground = _floor(sample,labels,floor)
        active = sample['points'][:,0,8:]
        reach = np.linalg.norm(np.diff(active[support[0],2+stance,:2],axis=0),axis=1)
        screen = _project(sample['projection'][interval],active[interval])
        error = np.linalg.norm(screen-obs,axis=2)
        jitter = np.nan_to_num(reversals(obs,screen-obs,rate))
        risk = jitter.max(1)>max(1.5,.005*size[1])
        scores.append((np.nanmedian(error,axis=0),np.nanpercentile(error,90),
                       jitter,risk,reach.max(),ground))
    (error,p90,shake,risk,travel,gaps),(now,new90,jitter,new,step,levels) = scores
    if (shake[last-start+1,2+stance]<=.005*size[1]
            or step>min(.5*travel,.9/rate) or np.min(levels[interval])<.001
            or np.max(levels[interval].min(1))>.013 or np.max(levels[support])>.013
            or np.any(levels[interval][gaps[interval]<.012]>.015)
            or not np.all(now<=error+.004*size[1]) or new90>p90
            or np.any(new&~risk) or jitter.sum()>.8*shake.sum()
            or jitter.max()>shake.max() or new[last-start+1]):
        return False
    active = after['points'][interval,0,8:]
    original = before['points'][interval,0,8:]
    if (np.max(np.linalg.norm(active-original,axis=2))>.42
            or np.max(np.linalg.norm(np.diff(active,axis=0),axis=2))>
            np.max(np.linalg.norm(np.diff(original,axis=0),axis=2))+.001):
        return False
    tags = labels[tri[:,0]]
    return _hits(after['meshes'][interval,0],tri,tags)<=_hits(before['meshes'][interval,0],tri,tags)


def _emit(rig,scene,frames,indices,side,chain,links,basis,goal,rate):
    from mathutils import Matrix, Quaternion
    curves,raw = chain
    scene.frame_set(int(frames[0]))
    first = _axes(_angles(*links[:1].transpose(1,0,2),basis),basis)
    bones = [rig.pose.bones[side+'_'+key] for key in ('thigh','shin','foot')]
    rest = [ax[0]@np.asarray(b.matrix.to_3x3()) for b,ax in zip(bones,first)]
    rotations = [ax.swapaxes(1,2)@r for ax,r in zip(goal,rest)]
    result = []
    for i,frame in enumerate(indices):
        scene.frame_set(int(frames[frame]))
        if rig.matrix_world.to_quaternion().angle>.001:
            raise ValueError('moving local axes')
        parent = bones[0].parent.matrix.copy()
        row = []
        for j,bone in enumerate(bones):
            # Preserve the old world orientation of the foot.
            target = (Matrix(rotations[j][i]).to_4x4() if j<2 else bone.matrix.copy())
            # Restore axial roll as the leg leaves the bottom of the frame.
            # Matching joint positions alone can still jump at the FK seam.
            blend = min(1.,(i+1)/(.10*rate),(len(indices)-1-i)/(.17*rate))
            if j<2 and blend<1.:
                w = blend*blend*(3.-2.*blend)
                target = bone.matrix.to_quaternion().slerp(target.to_quaternion(),w).to_matrix().to_4x4()
            q = bone.bone.convert_local_to_pose(target,bone.bone.matrix_local,invert=True,
                    parent_matrix=parent,parent_matrix_local=bone.parent.bone.matrix_local).to_quaternion()
            parent = target
            q.make_compatible(result[-1][j] if result else Quaternion(raw[frame,j]))
            row.append(q)
        result.append(row)
    walk._write(curves,indices,result)


def _floor(samples,labels,floor):
    return np.stack([samples['meshes'][:,0,labels==tag,2].min(1)-floor for tag in (4,5)],1)


def _run(scene,data,shot,row,rig,frames,points):
    import bpy
    from . import previs_prop_scene as props,previs_sole_guard as soles,previs_stationary_clearance as st
    rate = float(data['fps'])
    window = _window(points,data['height'],rate)
    if (not window or rig.get('octap_block_preset')!='REFERENCE' or rig.constraints
            or rig.parent or rig.get('octap_generated_custom_cast') or rig.get('octap_custom_character')
            or data.get('motion_profile')!='SIMPLIFIED' or len(shot.get('held_props',()))!=1):
        return
    start,last,stop,stance = window
    camera = props._camera(scene,shot)
    surface = soles._floor_surface(scene,shot['id'])
    if not surface:
        return
    floor = max((surface[0].matrix_world@v.co).z for v in surface[0].data.vertices)
    if (not camera or len(shot['actors'])!=1 or shot.get('contact_groups') or row['last']<frames[stop]
            or np.any(points[last-1:last+2,15+stance,0]>=data['width'])):
        return
    item = [(camera,rig,shot,shot['actors'][0])]
    indices = np.arange(start,stop)
    controls = [walk._chain(rig,side,('thigh','shin','foot'),frames) for side in ('left','right')]
    if any(c is None for c in controls):
        return
    labels = st.gap._resources(Path(st.gap.__file__).parent)[1]['weights'].argmax(1)

    def read():
        s = st._samples(bpy.context,item,data,int(frames[0]),int(frames[stop+1]))
        if not s['visible'].all() or not all(np.isfinite(v).all() for v in s.values()):
            raise ValueError('incomplete mesh')
        return s

    before = read()
    floor0 = _floor(before,labels,floor)
    old = before['points'][:,0]
    hips = old[:,6:8].mean(1)
    travel = hips[last]-hips[0]
    travel[2] = 0.
    if (np.linalg.norm(travel)<.7 or not _opposing(old[:,10:],last,stance,rate)
            or floor0[last-1:last+2,stance].max()>.013 or np.min(floor0)<0.
            or np.max(floor0[start:stop].min(1))>.015):
        return
    travel /= np.linalg.norm(travel)
    basis = np.array([[-travel[1],travel[0],0.],travel,[0.,0.,1.]])
    if (np.ptp(hips[start:stop]@basis[0])>.38 or (hips[stop]-hips[last])@travel<.25
            or np.min((old[start:stop,6]-old[start:stop,7])@basis[0])<.08):
        return
    skin = props._skins(rig)[0]
    skin.data.calc_loop_triangles()
    tri = np.array([tuple(t.vertices) for t in skin.data.loop_triangles],dtype=int)
    if len(skin.data.vertices)!=len(labels) or not len(tri) or np.any(np.ptp(labels[tri],axis=1)):
        return
    size = np.array([data['width'],data['height']])
    repeated = np.isin(indices,shot.get('repeated_exposures',()))
    skip = 1+max(1,round(.067*rate))
    goals = []
    for side in (0,1):
        links = old[:,6+side::2]
        neutral = _axes(_angles(*links[:1].transpose(1,0,2),basis),basis)
        shell = (before['meshes'][0,0,labels==4+side]-links[0,1])@neutral[1][0].T
        goal = _solve(links[indices],floor0[indices,side],basis,shell,floor,before['projection'][indices],
                      points[indices,13+side::2],size,repeated,rate,side,last-start if side==stance else None)
        goals.append((links,tuple(g[skip:] for g in goal)))
    indices = indices[skip:]
    keep = False
    action = rig.animation_data.action
    try:
        for j,side in enumerate(('left','right')):
            _emit(rig,scene,frames,indices,side,controls[j],goals[j][0],basis,goals[j][1],rate)
        action.update_tag()
        after = read()
        keep = _accept(before,after,window,labels,floor,points,size,rate,tri)
        if keep:
            return dict(first=int(frames[indices[0]]),last=int(frames[stop-1]))
    finally:
        if not keep:
            for curves,raw in controls:
                walk._write(curves,indices,raw[indices])
            action.update_tag()


def attempt(scene,data,shot,row,rig,frames,points):
    current = scene.frame_current,scene.frame_subframe
    try:
        return _run(scene,data,shot,row,rig,frames,points)
    except (KeyError,TypeError,ValueError,RuntimeError,IndexError,OSError,np.linalg.LinAlgError):
        return
    finally:
        scene.frame_set(current[0],subframe=current[1])
