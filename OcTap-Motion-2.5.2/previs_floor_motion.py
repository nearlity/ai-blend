"""Fit a sustained, hand-supported floor sequence on the stock block skeleton."""
import json
from pathlib import Path

import numpy as np


def _blur(x, radius):
    k = max(1, int(round(radius)))
    w = np.hanning(2*k+3)[1:-1]
    return np.apply_along_axis(lambda z: np.convolve(np.pad(z,k,mode='edge'),w/w.sum(),'valid'),0,x)


def _fill(x, mask, radius):
    ticks = np.arange(len(x))
    good = np.where(mask)[0]
    if not len(good):
        return x.copy()
    return _blur(np.apply_along_axis(lambda v: np.interp(ticks,good,v[good]),0,x),radius)


def _range(J, B, fps):
    n = len(J)
    if not (2.*fps<n<=min(28.*fps,840)) or not np.isfinite(J).all() or not np.isfinite(B).all():
        return
    seen = B[:,3]>B[:,1]
    full = seen & (J[:,0,2]>.6) & (np.max(J[:,15:17,2],1)>.62)
    height = np.max(J[:,15:17,1],1)-J[:,0,1]
    if full.sum()<fps*.44:
        return
    scale = np.quantile(height[full],.93)
    if scale<66:
        return
    upright = full & (height>.76*scale)
    low = seen & (B[:,3]-B[:,1]<.89*scale)
    # Legs return above the pelvis repeatedly while a wrist reaches sole height.
    touch = ((J[:,9:11,1]>B[:,3,None]-.15*scale)&(J[:,9:11,2]>.52)).any(1)
    fold = ((J[:,13:15,1]<J[:,11:13,1]-.035*scale)&
            (np.minimum(J[:,11:13,2],J[:,13:15,2])>.52)).any(1)
    contact = np.where(low & touch)[0]
    if (len(contact)<fps or np.sum(low & fold)<.53*fps or np.sum(low & fold & touch)<.26*fps
            or np.sum(upright)<.25*fps or np.ptp(B[contact,0]+B[contact,2])<.38*scale):
        return
    acts = np.where(_blur(low.astype(float),fps*.22)>.6)[0]
    active = acts[(acts>=contact[0]-.65*fps)&(acts<=contact[-1]+.65*fps)]
    if not len(active) or active[-1]-active[0]<fps:
        return
    first,last = int(active[0]),int(active[-1])
    if upright[first:last].sum()>.12*fps or np.sum(seen[first:last])<.82*(last-first):
        return
    return first,last,float(scale)


def _profile(images,B,scale,n,frame_width):
    """A broad, low foreground mass plus a separated moving extension.

    A detector dropout by itself is not a license to invert the skeleton.
    Use only static-background pixels and require both asymmetric occupancy
    and independent lower and upper extremities over multiple exposures.
    """
    import cv2
    ratio = min(1.,640./frame_width)
    size = scale*ratio
    if size<48 or len(images)<12:
        return []
    refs = np.stack([images[k] for k in sorted(images)[::max(1,len(images)//45)]])
    bg = np.median(refs,axis=0).astype('f')
    left,top,right,floor = (B*ratio).T
    output = []
    for i,g in images.items():
        if not (n[0]<=i<=n[1]):
            continue
        cx = .5*(left[i]+right[i])
        fy = floor[i]
        region = (abs(g-bg)>np.maximum(15.,bg*.37)) & (g<.7*bg)
        kernel = np.ones((max(2,int(.021*size)),)*2,'uint8')
        region = cv2.morphologyEx(region.astype('uint8'),cv2.MORPH_OPEN,kernel)
        y,x = np.where(region)
        ax = (x-cx)/size
        z = (fy-y)/size
        valid = (abs(ax)<.9) & (z>.04) & (z<.53)
        x,z = ax[valid],z[valid]
        dense = (abs(x)<.33) & (z<.33)
        if np.sum(dense)<.043*size**2:
            continue
        main = np.median(x[dense])
        # Determine direction from the independent endpoint. Reject a
        # foreground shadow that continues down past the support plane.
        far = (abs(x-main)>.36)&(z>.13)
        if np.sum(far)<.004*size**2:
            continue
        sign = np.sign(np.median(x[far])-main)
        away = sign*(x-main)
        head = (away<-.09)&(z<.18)
        edge = (away>.33)&(z>.12)
        if np.sum(head)<.005*size**2 or np.sum(edge)<.004*size**2:
            continue
        foot = edge & (away>np.quantile(away[edge],.75))
        output.append([i,sign,(cx+main*size)/ratio,
                       (cx+size*np.median(x[foot]))/ratio,(fy-size*np.median(z[foot]))/ratio])
    return output


def _read(shot,actor,data):
    if __package__:
        from .previs_source_joints import observations
    else:
        from previs_source_joints import observations
    source = set(map(str,actor.get('source_person_ids',())))
    if not source or any(a is not actor and source.intersection(map(str,a.get('source_person_ids',())))
                         for a in shot['actors']):
        return
    folder = Path(shot['camera']).parent.parent
    rows = json.loads((folder/'people.json').read_bytes())
    count = shot['end']-shot['first']
    size = np.array([data['width'],data['height']])
    if (count!=rows['frames'] or abs(rows['fps']-data['fps'])>.001 or min(rows['width'],rows['height'])<=0):
        return
    B = np.zeros((count,4))
    for track in rows['tracks']:
        if str(track['id']) in source:
            for row in track['runs']:
                b = np.asarray(row['boxes'])[:,:4]
                if len(b)!=row['end']-row['first']:
                    return
                B[row['first']:row['end']] = b*np.tile(size/[rows['width'],rows['height']],2)
    J = observations(shot,actor,tuple(size),data['fps'])
    plan = _range(J,B,data['fps'])
    if plan:
        return J,B,plan


def collect(data,folder,cancel,retake=None):
    if (data.get('motion_profile')!='SIMPLIFIED' or data.get('block_model')!='REFERENCE'
            or data.get('people_focus')!='ALL' or any(data.get('cast_signature') or ())):
        return
    for shot in data['shots']:
        if retake is not None and str(retake)!=str(shot['id']):
            continue
        n = shot['end']-shot['first']
        fps = data['fps']
        if (not 2.*fps<n<=min(28.*fps,840) or not shot.get('pose_observations')
                or any(shot.get(k)for k in ('contact_groups','held_props','acro_support','stack_contact','mobile_support','detail_view'))):
            continue
        plans = []
        for a in shot['actors']:
            if any(a.get(k)for k in ('role_type','support','schematic','presence','complete_partial')) or not a.get('data'):
                continue
            try:
                with np.load(a['data'],allow_pickle=False) as pose:
                    if not np.array_equal(pose['indices'],np.arange(n)):
                        continue
                result = _read(shot,a,data)
            except (KeyError,TypeError,OSError,ValueError,IndexError):
                continue
            if result is not None:
                plans.append((a,result))
        if len(plans)!=1:
            continue
        a,(J,B,(first,last,scale)) = plans[0]
        B = _fill(B,B[:,3]>B[:,1],.09*fps)
        extras = []
        holes = np.flatnonzero((J[:,:,2].max(1)<.36))
        if len(holes):
            import cv2
            if __package__:
                from .previs_prop_observation import _images
            else:
                from previs_prop_observation import _images
            windows = [(int(v[0]),int(v[-1]))for v in np.split(holes,np.where(np.diff(holes)>1)[0]+1)
                       if .38*fps<=len(v)<.85*fps and first<v[0]<v[-1]<last]
            if windows:
                ticks = set(range(0,n,max(1,n//48)))
                for lo,hi in windows:
                    ticks.update(range(lo,hi+1))
                ratio = min(1.,640./data['width'])
                imgs = {i:cv2.cvtColor(cv2.resize(im,None,fx=ratio,fy=ratio,interpolation=cv2.INTER_AREA),
                                       cv2.COLOR_BGR2GRAY)for i,im in _images(data,shot['first'],ticks,cancel)}
                for lo,hi in windows:
                    samples = _profile(imgs,B,scale,(lo,hi),data['width'])
                    if len(samples)>.4*(hi-lo) and abs(np.mean([v[1]for v in samples]))>.7:
                        extras.append([lo,hi,samples])
        shot['floor_motion'] = dict(actor=str(a['id']),first=first,last=last,scale=scale,extensions=extras)

def _unit(v):
    return v/np.maximum(1.e-9,np.linalg.norm(v,axis=-1,keepdims=True))


def _orthogonal(v):
    u,_,vt = np.linalg.svd(v)
    u[...,2] *= np.linalg.det(u@vt)[...,None]
    return u@vt


def _weighted(J, ids, floor, px, fps, fallback):
    c = J[:,ids,2]
    uv = J[:,ids,:2]
    conf = np.clip((c-.36)*4.,0.,1.)
    seen = conf.sum(1)>.24
    if seen.sum()<5:
        return fallback.copy()
    p = (uv*conf[:,:,None]).sum(1)/np.maximum(.001,conf.sum(1)[:,None])
    p[:,1] = (floor-p[:,1])/px
    reliable = seen & (p[:,1]>-.12) & (p[:,1]<1.9)
    if reliable.sum()<5:
        return fallback.copy()
    interp = _fill(p,reliable,.072*fps)
    distance = np.min(abs(np.arange(len(J))[:,None]-np.where(reliable)[0]),1)
    w = np.clip((.36*fps-distance)/(.25*fps),0,1)
    return w[:,None]*interp+(1-w[:,None])*fallback


def _targets(J,B,plan,px,fps):
    floor = B[:,3]
    mid = (B[:,0]+B[:,2])*.5
    wide = np.clip((floor-B[:,1])/px,.52,1.7)
    def base(t):
        return np.stack((mid,wide*t),1)
    hips = _weighted(J,[11,12],floor,px,fps,base(.49))
    shoulders = _weighted(J,[5,6],floor,px,fps,base(.66))
    head = _weighted(J,[0,1,2,3,4],floor,px,fps,base(.71))
    hips[:,1] = np.clip(hips[:,1],.20,.84)
    front = _weighted(J,[13,14],floor,px,fps,base(.35))
    limbs = []
    for side in range(2):
        knees = _weighted(J,[13+side],floor,px,fps,front)
        ankle = _weighted(J,[15+side],floor,px,fps,base(.04))
        elbow = _weighted(J,[7+side],floor,px,fps,base(.41))
        hand = _weighted(J,[9+side],floor,px,fps,base(.065))
        limbs.append([knees,ankle,elbow,hand])
    invert = np.zeros(len(J))
    for lo,hi,rows in plan.get('extensions',()):
        values = np.array(rows)
        t = np.arange(len(J))
        weight = np.clip(np.minimum((t-lo)/(.32*fps)+1,(hi-t)/(.15*fps)+1),0,1)
        weight = _blur(weight,.11*fps)
        sign = np.sign(np.median(values[:,1]))
        core,edge,high = [_blur(np.interp(t,values[:,0],values[:,k]),.16*fps)for k in range(2,5)]
        reach = np.clip(abs(core-edge)/px,.46,1.06)
        def align(track,delta,height):
            target = np.column_stack((core+sign*delta*px,np.broadcast_to(height,px.shape)))
            track += weight[:,None]*(target-track)
        align(head,-.31,.16)
        align(shoulders,-.13,.24)
        align(hips,.18,.47)
        for s,(knee,ankle,elbow,hand) in enumerate(limbs):
            outer = s==(0 if sign>0 else 1)
            align(knee,.56*reach if outer else .08,.57 if outer else .87)
            align(ankle,reach if outer else .38, np.clip((floor-high)/px,.08,.56) if outer else .9)
            align(elbow,.03 if outer else -.3,.26)
            align(hand,.07 if outer else -.37,.03)
        invert = np.maximum(invert,weight)
    return hips,shoulders,head,limbs,invert


def _torso(source,px,hips,shoulders,head,invert,fps):
    # Fit the projected long axis without choosing an arbitrary depth sign.
    def relative(p):
        return np.column_stack(((p[:,0]-hips[:,0])/px,p[:,1]-hips[:,1]))
    du = .62*relative(shoulders)/.425+.38*relative(head)/.63
    du[:,1] -= .085*(1.-invert)
    du[:,1] = np.clip(du[:,1],-.66,1.)
    du /= np.maximum(1,np.linalg.norm(du,axis=1,keepdims=True))
    depth = np.sqrt(np.maximum(.001,1.-(du*du).sum(1)))
    sign = np.sign(_blur(source[:,1,2],.14*fps)+1.e-8)
    y = depth*sign
    axis = _unit(_blur(np.column_stack((du[:,0],y,du[:,1])),.12*fps))
    # Constrain the roll using the fitted chest, then regularize around
    # depth ambiguity, where a small pixel change can flip the view.
    adjust = np.tile(np.eye(3),(len(axis),1,1))
    adjust[:,:,2] = axis
    adjust[:,:,1] = source[:,:,1]
    adjust[:,:,0] = source[:,:,0]
    adjust[:,:,2] *= 3.4
    result = _orthogonal(adjust)
    return _orthogonal(_blur(result,.10*fps))



def _sq(v):
    return np.sum(v*v,axis=-1)


def _dot(a,b):
    return np.sum(a*b,axis=-1)


def _gap(p,a,b):
    delta = b-a
    t = np.clip(_dot(p-a,delta)/np.maximum(1.e-8,_sq(delta)),0.,1.)
    return np.sqrt(_sq(p-a-t[...,None]*delta))


def _transport(direction,reference):
    unit = _unit(direction)
    last = _unit(np.cross(unit,reference))
    return np.stack((unit,np.cross(last,unit),last),axis=-1)


def _track(cost,hinge,tip,fps):
    # A limb can bend on either side of the same projected line. Penalize
    # depth sign flips over time instead of choosing each exposure alone.
    keep = min(36,cost.shape[1])
    ids = np.argpartition(cost,keep-1,axis=1)[:,:keep]
    rows = np.arange(len(cost))
    e,h,t = [a[rows[:,None],ids]for a in (cost,hinge,tip)]
    links = []
    for i in range(1,len(e)):
        delta = _sq(h[i-1,:,None]-h[i,None])+_sq(t[i-1,:,None]-t[i,None])
        edges = e[i-1,:,None]+3.8*(fps/30.)**2*delta
        e[i] += edges.min(0)
        links.append(edges.argmin(0))
    path = [e[-1].argmin()]
    for link in reversed(links):
        path.append(link[path[-1]])
    return rows,ids[rows,path[::-1]]


def _chain(body,root,local,R,floor,s,leg,wrist,hinge,contact,obstacles,fps):
    side = ('left_','right_')[s]
    a,b = [side+k for k in (('thigh','shin')if leg else ('upper_arm','forearm'))]
    rest = body.rest
    l1 = np.linalg.norm(rest[b]-rest[a])
    l2 = np.linalg.norm(body.ends[b]-rest[b])
    start = root+R@(rest[a]-body.pivot)
    right,depth,up = local.transpose(2,0,1)
    out = R[:,:,0]*(1-2*s)
    front = -R[:,:,1]
    offset = .19*out+(.20 if leg else -.18)*front
    lift = np.array([-.56,-.28,0.,.28,.56])
    offsets = np.concatenate([np.stack((lift,np.zeros(5)),1),
                             np.array([[d,q]for q in (.18,.38,.58,-.22) for d in (-.36,.0,.36)])])
    goal = wrist[:,None]+depth[:,None]*(offsets[:,0,None]+_dot(offset,depth)[:,None,None])+out[:,None]*offsets[:,1,None]
    goal[:,:,2] = wrist[:,2,None]
    line = goal-start[:,None]
    axis = _unit(line)
    d = np.clip(np.linalg.norm(line,axis=2),abs(l1-l2)+.077,l1+l2-.003)
    along = (l1*l1-l2*l2+d*d)/(2*d)
    radius = np.sqrt(np.maximum(0.,l1*l1-along*along))
    aim = ((.75*front+.42*out) if leg else (-.52*front+.63*out))
    aim += .57*(hinge-start)
    y = _unit(np.cross(axis,aim[:,None]))
    x = _unit(np.cross(y,axis))
    angles = np.arange(12)*np.pi/6.
    fan = x[:,:,None]*np.cos(angles)[:,None]+y[:,:,None]*np.sin(angles)[:,None]
    mid = (start[:,None]+axis*along[...,None])[:,:,None]+fan*radius[:,:,None,None]
    tip = start[:,None]+axis*d[...,None]
    tip = np.broadcast_to(tip[:,:,None],mid.shape).reshape(len(root),-1,3)
    mid = mid.reshape(tip.shape)
    visible = lambda v:_sq(v)-.93*_dot(v,depth[:,None])**2
    cost = 2.5*visible(tip-wrist[:,None])+1.65*visible(mid-hinge[:,None])
    cost += .08*_sq(mid-start[:,None]-.31*aim[:,None])
    cost += 27.*np.minimum(0.,mid[:,:,2]-floor-.105)**2
    cost += 55.*np.minimum(0.,tip[:,:,2]-floor-.047)**2
    cost += 28.*contact[:,None]*(tip[:,:,2]-floor-.04)**2
    lateral = _dot(mid-start[:,None],out[:,None])
    cost += 95.*np.minimum(0.,lateral-(.035 if leg else .09))**2
    cost += .45*np.maximum(0.,-_dot(mid-start[:,None],front[:,None]))**2 if leg else 0.
    # Capsule checks for all non-neighbour links. For the torso, sample
    # its real rectangular cross section including the inner shoulder.
    for p in (mid,tip,.5*(mid+tip),.7*mid+.3*start[:,None],.25*mid+.75*tip,.25*tip+.75*mid):
        v = (p-root[:,None])@R
        gap = np.max(abs(v-[0.,0.,.212])-[.175,.10,.273],axis=2)
        cost += 320.*np.maximum(0.,.106-gap)**2
        cost += 80.*np.maximum(0.,.23-np.linalg.norm(v-[0.,-.02,.63],axis=2))**2
        for pa,pb in obstacles:
            cost += 340.*np.maximum(0.,.184-_gap(p,pa[:,None],pb[:,None]))**2
    selection = _track(cost,mid,tip,fps)
    mid,tip = mid[selection],tip[selection]
    obstacles.extend([(start,mid),(mid,tip)])
    rotations = {}
    for name,v,ref in ((a,mid-start,rest[b]-rest[a]),(b,tip-mid,body.ends[b]-rest[b])):
        # Choose the side axis via parallel transport to avoid roll jumps.
        basis = _transport(ref,np.array([1.,0.,0.]))
        prev = R[0]@basis[:,1]
        running = []
        for j,x in enumerate(v):
            prev = _transport(x,prev+.10*(R[j]@basis[:,1]))[:,1]
            running.append(prev)
        rotations[name] = _orthogonal(_blur(_transport(v,np.array(running))@basis.T,.047*fps))
    return rotations


def _solve(body,J,B,plan,px,orig,bases,cameras,fps,floor):
    hip,chest,head,limbs,invert = _targets(J,B,plan,px,fps)
    right = cameras[:,:3,0].copy()
    right[:,2] = 0.
    right = _unit(right)
    up = np.broadcast_to([0.,0.,1.],right.shape)
    forward = np.cross(up,right)
    local = np.stack((right,forward,up),axis=2)
    R = local@_torso(local.transpose(0,2,1)@bases['upper_chest'],px,hip,chest,head,invert,fps)
    root = orig.copy()
    root[:,2] = floor+hip[:,1]
    # A planted hand bounds shoulder height. A body detector trained on
    # standing people often places the hip too high for that reach.
    caps = np.empty((len(J),2))
    for s,side in enumerate(('left_','right_')):
        shoulder = (R@(body.rest[side+'upper_arm']-body.pivot))[:,2]
        witness = (J[:,9+s,2]>.49)&(J[:,9+s,1]>B[:,3]-.15*px)
        support = np.clip(_blur(witness.astype(float),.15*fps)*2.4,0.,1.)
        caps[:,s] = np.maximum(0.,hip[:,1]+shoulder-.62)*support
    root[:,2] -= _blur(np.minimum(.18,caps.max(1)),.095*fps)
    def target(p):
        v = root+right*((p[:,0]-hip[:,0])/px)[:,None]
        v[:,2] = floor+p[:,1]
        return v
    rotations = {k:R for k in body.parts}
    obstacles = []
    for leg in (True,False):
        for s,(knee,ankle,elbow,hand) in enumerate(limbs):
            hinge,tip = (knee,ankle)if leg else (elbow,hand)
            wrist = target(tip)
            touch = np.clip((.23-tip[:,1])/.095,0.,1.)
            wrist[:,2] = floor+np.maximum(.044,tip[:,1]-.06)*(1.-touch)+.044*touch
            rotations.update(_chain(body,root,local,R,floor,s,leg,wrist,target(hinge),touch,obstacles,fps))
    return [(p+v@(body.rest['hips']-body.pivot),{k:x[i]for k,x in rotations.items()})
            for i,(p,v) in enumerate(zip(root,R))]



def _arm_clearance(body,poses,fps):
    """Resolve non-neighbour intersections before grounding the FK chains."""
    rest = body.rest
    tracks = {k:np.array([r[k] for _,r in poses]) for k in poses[0][1]}
    torso = tracks['hips']
    def box(k,p,Q,part=None):
        verts = body.skin[k] if part is None else part
        mid = .5*(verts.min(0)+verts.max(0))
        return p+Q@(mid-rest[k]),Q,.5*np.ptp(verts,axis=0)
    def gap(first,second):
        p,Q,d = first
        x,Y,w = second
        D = np.concatenate((Q,np.broadcast_to(Y,Q.shape)),axis=-1)
        u = np.abs(Q.transpose(0,1,3,2)@D)
        v = np.abs(Y.transpose(0,1,3,2)@D)
        radius = (d@u)+(w@v)
        return (abs(((p-x)[...,None,:]@D)[...,0,:])-radius).max(-1)
    zero = np.zeros((len(torso),1,3))
    ribs = box('hips',zero,torso[:,None],np.vstack([body.skin['hips'],body.skin['upper_chest']]))
    skull = box('head',(torso@(rest['head']-rest['hips']))[:,None],torso[:,None])
    prior = []
    for kind,end in [('thigh','shin'),('upper_arm','forearm')]:
        for s,side in enumerate(('left_','right_')):
            a,b = side+kind,side+end
            origin = (torso@(rest[a]-rest['hips']))[:,None]
            angles = np.array([(0.,0.)]+[(angle,az) for angle in (.12,.25,.40,.58,.75,.95,1.17)
                                          for az in np.arange(8)*np.pi*.25])
            axis = np.array([np.sin(angles[:,1]),np.cos(angles[:,1]),np.zeros(len(angles))]).T
            K = np.cross(np.eye(3),axis[:,None])
            theta = angles[:,0,None,None]
            mat = np.eye(3)+np.sin(theta)*K+(1.-np.cos(theta))*(K@K)
            change = tracks[a][:,None]@mat@tracks[a].transpose(0,2,1)[:,None]
            qa = change@tracks[a][:,None]
            qb = change@tracks[b][:,None]
            joint = origin+qa@(rest[b]-rest[a])
            upper,lower = box(a,origin,qa),box(b,joint,qb)
            limits = [gap(lower,ribs),gap(upper,skull),gap(lower,skull)]
            for obstacle in prior:
                limits += [gap(upper,obstacle),gap(lower,obstacle)]
            clear = np.minimum.reduce(limits)
            reach = joint+qb@(body.ends[b]-rest[b])
            penalty = 365.*np.maximum(0.,.004-clear)**2+.11*angles[:,0]**2
            penalty += .53*(reach[:,:,2]-reach[:,0:1,2])**2
            change_cost = (fps/30.)**2*.275*_sq((mat[:,None]-mat[None]).reshape(len(mat),len(mat),9))
            cost = penalty.copy()
            links = []
            for i in range(1,len(cost)):
                best = cost[i-1,:,None]+change_cost
                cost[i] += best.min(0)
                links.append(best.argmin(0))
            path = [cost[-1].argmin()]
            for link in reversed(links):
                path.append(link[path[-1]])
            pick = np.arange(len(cost)),path[::-1]
            for k,Q in ((a,qa),(b,qb)):
                tracks[k] = Q[pick]
                for j,(_,pose) in enumerate(poses):
                    pose[k] = tracks[k][j]
            for p,Q,d in [upper,lower]:
                prior.append((np.broadcast_to(p,Q.shape[:2]+(3,))[pick][:,None],Q[pick][:,None],d))

def _ground(body,poses,height):
    names = list(poses[0][1])
    rotations = {k:np.array([r[k]for p,r in poses])for k in names}
    def base(k):
        r = body.rest
        if k.endswith('shin') or k.endswith('forearm'):
            p = k.split('_')[0]+('_thigh' if k.endswith('shin') else '_upper_arm')
            return base(p)+rotations[p]@(r[k]-r[p])
        return rotations['hips']@(r[k]-r['hips'])
    low = np.full(len(poses),np.inf)
    for k,vertices in body.skin.items():
        if k not in rotations:
            continue
        z = rotations[k][:,2,:]@(vertices-body.rest[k]).T
        low = np.minimum(low,base(k)[:,2]+z.min(1))
    for j,(root,_) in enumerate(poses):
        root[2] = height+.004-low[j]
def _apply(scene,data,shot,actor,cam,rig,blockout):
    from . import previs_acro_support as ac
    from .previs_finish_ground import _GroundActionTrials,_floor
    import bpy
    geo = ac._geometry(rig)
    if not geo:
        return
    body,mesh = geo
    plan = shot['floor_motion']
    evidence = _read(shot,actor,data)
    if evidence is None:
        return
    J,B,observed = evidence
    if observed[:2]!=(plan['first'],plan['last']):
        return
    fps = data['fps']
    B = _fill(B,B[:,3]>B[:,1],fps*.09)
    lo,hi = plan['first'],plan['last']
    first,last = max(0,lo-round(.25*fps)),min(len(J)-1,hi+round(.18*fps))
    frames = list(range(shot['first']+1+first,shot['first']+2+last))
    selected = slice(first,last+1)
    bones = rig.pose.bones
    names = list(body.place(np.zeros(3),np.eye(3)).parts)+[s+k for s in ('left_','right_')for k in ('upper_arm','forearm','thigh','shin')]
    mats = {name:np.array(rig.data.bones[name].matrix_local.inverted())for name in names}
    rotations = {name:[] for name in names}
    positions,views,scale,before = [],[],[],[]
    names2d = ['head']+[side+part for part in ('upper_arm','forearm','hand','thigh','shin','foot')
                       for side in ('left_','right_')]
    def observe():
        w = rig.matrix_world
        v = np.array([(w@bones[k].head)[:]for k in names2d])
        P = cam.calc_matrix_camera(bpy.context.evaluated_depsgraph_get(),x=data['width'],y=data['height'])
        q = np.column_stack((v,np.ones(len(v))))@np.asarray(P@cam.matrix_world.inverted()).T
        if q[:,3].min()<.01:
            return np.full((len(v),2),np.nan)
        return (.5+.5*q[:,:2]/q[:,3:]*[1,-1])*[data['width'],data['height']]
    for frame in frames:
        scene.frame_set(frame)
        if rig.hide_render or mesh.hide_render or scene.camera!=cam or cam.data.type!='PERSP':
            return
        w = np.array(rig.matrix_world)
        for name in names:
            rotations[name].append((w@np.array(bones[name].matrix)@mats[name])[:3,:3])
        root = (rig.matrix_world@bones['hips'].head)[:]
        camera = np.array(cam.matrix_world)
        views.append(camera)
        positions.append(root)
        before.append(observe())
        depth = (camera[:3,3]-root)@camera[:3,2]
        scale.append(data['width']*cam.data.lens/(cam.data.sensor_width*max(depth,.01)))
    positions = np.asarray(positions)
    views = np.asarray(views)
    scale = np.asarray(scale)
    if np.min(scale)<20 or np.max(abs(views[:,2,2]))>.23:
        return
    floor = _floor(scene,shot['id'],blockout,actor)
    ground = floor.at(positions)
    ray = positions.copy()
    ray[:,2] = ground
    projected = data['height']*.5-((ray-views[:,:3,3])*views[:,:3,1]).sum(1)*scale
    B[selected,3] += np.clip((projected-B[selected,3])*.80,-.149*scale,.12*scale)
    if not np.isfinite(ground).all() or np.ptp(ground)>.025:
        return
    times = np.arange(first,last+1)
    gates = np.minimum(np.clip((times-first)/max(1,lo-first),0,1),np.clip((last-times)/max(1,last-hi),0,1))
    gates = gates*gates*(3-2*gates)
    rotations = {k:np.array(v) for k,v in rotations.items()}
    local_plan = dict(plan,extensions=[[a-first,b-first,[[row[0]-first,*row[1:]]for row in samples]]
                                       for a,b,samples in plan.get('extensions',())])
    trial = _solve(body,J[selected],B[selected],local_plan,scale,positions,rotations,views,fps,float(ground.mean()))
    from mathutils import Matrix
    target = []
    for i,(p,r) in enumerate(trial):
        offset = lo-first if times[i]<lo else hi-first
        j = 0 if times[i]<lo else len(times)-1
        w = float(gates[i])
        if w<1.:
            vectors = {}
            for k,v in trial[offset][1].items():
                a = Matrix(rotations[k][j]).to_quaternion()
                b = Matrix(v).to_quaternion()
                vectors[k] = np.asarray(a.slerp(b,w).to_matrix())
            r = vectors
        target.append((positions[i]+(p-positions[i])*w,r))
    _arm_clearance(body,target,fps)
    _ground(body,target,float(ground.mean()))
    measured = J[selected][:,[0,*range(5,17)]]
    mask = (measured[:,:,2]>.52)&(gates[:,None]==1.)
    def error(samples):
        return np.linalg.norm(measured[:,:,:2]-samples,axis=2)[mask]
    if not mask.any() or not np.isfinite(before).all():
        return
    prior = error(before)
    if np.median(prior)<.104*plan['scale']:
        return
    with _GroundActionTrials(scene,rig,[bones[n] for n in names]) as trials:
        action = trials.copy(trials.original)
        trials.bind(action)
        if not ac._bind(scene,rig,target,frames,group='地面支撑'):
            return
        solved = []
        for frame in frames:
            scene.frame_set(frame)
            graph = bpy.context.evaluated_depsgraph_get()
            obj = mesh.evaluated_get(graph)
            verts = np.empty((len(obj.data.vertices),3),dtype='f')
            obj.data.vertices.foreach_get('co',verts.ravel())
            w = np.asarray(obj.matrix_world)
            world = verts@w[:3,:3].T+w[:3,3]
            point = world[world[:,2].argmin()]
            gap = point[2]-floor.at(point[None])[0]
            if not -.006<=gap<=.025:
                return
            solved.append(observe())
        if not np.isfinite(solved).all():
            return
        post = error(solved)
        jumps = lambda seq:np.linalg.norm(np.diff(seq,axis=0),axis=2).max(1)
        if (np.median(post)>.85*np.median(prior)
                or np.quantile(post,.90)>np.quantile(prior,.90)
                or np.quantile(jumps(solved),.95)>1.1*np.quantile(jumps(before),.95)):
            return
        trials.commit(action)
    report = dict(shot=str(shot['id']),actor=str(actor['id']),samples=len(frames),
                  before_px=float(np.median(prior)),after_px=float(np.median(post)))
    from . import previs_floor_balance
    change = previs_floor_balance.refine(scene,data,shot,cam,rig,geo,floor,evidence,
                                         np.quantile(prior,[.5,.9]))
    if change:
        report.update(exchange=change,after_px=change['after_px'])
    return report


def install(scene,data,blockout,retake=None):
    from .previs_acceptance import current_cast
    from .previs_prop_scene import _locked
    out = []
    previous,sub = scene.frame_current,scene.frame_subframe
    try:
        for cam,rig,shot,actor in current_cast(scene,data):
            plan = shot.get('floor_motion')
            if not plan or plan.get('actor')!=str(actor['id']) or retake is not None and str(retake)!=str(shot['id']):
                continue
            if (_locked(rig) or rig.parent or rig.constraints or not rig.animation_data or not rig.animation_data.action
                    or rig.get('octap_block_preset')!='REFERENCE' or rig.get('octap_custom_character')
                    or rig.get('octap_floor_motion') or rig.get('octap_previs_actor_segments')):
                continue
            row = _apply(scene,data,shot,actor,cam,rig,blockout)
            if row:
                rig['octap_floor_motion'] = True
                out.append(row)
    finally:
        scene.frame_set(previous,subframe=sub)
    return out
