"""Recover a merged partner only with two independently observed separations."""
import json
from pathlib import Path
import numpy as np


def _sample(rows, ids, size, repeats, first, last):
    values = []
    for i in range(first+1, last):
        if i in repeats:
            continue
        pair = [d for d in rows[i] if float(d['confidence']) >= .35]
        main = [d for d in pair if str(d['id']) in ids]
        if len(pair) != 2 or len(main) != 1:
            continue
        a, b = (np.array(d['box'], float) for d in sorted(pair, key=lambda d: d is not main[0]))
        if a.shape != (4,) or b.shape != (4,) or not np.isfinite([a,b]).all():
            return
        x, y = a[2:] - a[:2], b[2:] - b[:2]
        if min(x[1],y[1]) < .28 * size[1] or min(x[0],y[0]) < .06 * size[0]:
            continue
        span = max(x[0],y[0])
        if min(a[0],b[0]) < .02*size[0] or max(a[2],b[2]) > .98*size[0]:
            continue
        separation = (b[0]+b[2]-a[0]-a[2]) * .5
        if .13*span <= abs(separation) <= span and abs(a[1]-b[1]) < .45*min(x[1],y[1]):
            values.append((i-first, separation))
    return np.asarray(values)


def _arc(driver, anchors, cam, k, evidence, fps):
    # Test both directions around the moving partner. Keep separate exposures
    # aside to reject the wrong orbit as well as coincident detector boxes.
    from scipy.ndimage import gaussian_filter1d
    count = len(driver)
    if evidence is None or len(evidence) < 6 or count < 5:
        return
    ix = evidence[:,0].astype(int)
    if np.ptp(ix) < .30 * count or np.diff(np.r_[0,ix,count-1]).max() > 1.1 * fps:
        return
    delta = anchors-driver[[0,-1]]
    length = np.linalg.norm(delta[:,:2],axis=1)
    if length.min()<.30 or length.max()>.84 or np.max(np.abs(delta[:,2]))>.52:
        return
    u = np.linspace(0.,1.,count)
    start, end = np.arctan2(delta[:,1],delta[:,0])
    end = (end-start)%(2*np.pi)
    driver = np.asarray(driver, float).copy()
    movement = np.linalg.norm(np.diff(driver,axis=0),axis=1)
    if np.max(movement)*fps>9. or np.percentile(movement,90)*fps>4.:
        return
    smooth = gaussian_filter1d(driver,max(1.,.072*fps),axis=0,mode='nearest')
    weight = np.minimum(1., np.minimum(u,1.-u)*5)[:,None]
    origin = driver + (smooth-driver)*weight
    radius = np.interp(u,[0.,1.],length)
    radius += weight[:,0] * (np.clip(radius,.41,.49)-radius)
    dz = np.interp(u,[0.,1.],delta[:,2])
    dz *= 1.-.72*weight[:,0]
    def horizontal(x):
        rays = np.einsum('tij,ti->tj',cam[:,:3,:3],x-cam[:,:3,3])
        if np.any(-rays[:,2]<.45):
            raise ValueError('Projection behind near plane')
        return k[:,0,0]*rays[:,0]/-rays[:,2]
    ref = horizontal(driver)
    keep = np.arange(len(ix))%3 != 1
    def errors(root):
        projected = horizontal(root)-ref
        return np.abs(projected[ix]-evidence[:,1])
    best = []
    from scipy.interpolate import PchipInterpolator
    # Monotone timing permits a change of speed, not a reversal.
    controls = np.array([(a,b) for a in np.arange(.11,.68,.055)
                         for b in np.arange(.33,.92,.055) if .08 < b-a < .7])
    phases = PchipInterpolator([0,.33,.67,1.],
              np.column_stack((np.zeros(len(controls)),controls,np.ones(len(controls)))),axis=1)(u)
    for turn in (end,end-2*np.pi):
        if abs(turn)*fps/(count-1)>3.5:
            continue
        for phase in phases:
            if np.diff(phase).max()*fps*abs(turn)>3.7:
                continue
            angle = start+turn*phase
            root = origin+np.column_stack((radius*np.cos(angle),radius*np.sin(angle),dz))
            if (np.linalg.norm(np.diff(root,axis=0),axis=1).max()*fps>6.
                    or np.linalg.norm((root-driver)[:,:2],axis=1).min()<.31):
                continue
            err = errors(root)
            best.append((np.mean(err[keep]),phase,root,err))
    if not best:
        return
    fit,phase,root,err = min(best,key=lambda b:b[0])
    scale = np.median(np.abs(evidence[:,1]))
    if (fit>.63*scale or np.median(err[~keep])>.72*scale
            or np.mean(err[~keep])>.85*np.mean(np.abs(evidence[~keep,1]))):
        return
    return root,phase,dict(observations=len(ix),fit_error_px=float(fit),
                           held_out_px=float(np.mean(err[~keep])),held_out_indices=ix[~keep].tolist(),
                           typical_separation_px=float(scale))


def _pose(a,b,u,relative):
    from scipy.spatial.transform import Rotation
    # World rotations are converted to parent space so interpolating a turn
    # does not independently swing the wrists or knees through the torso.
    parent = np.array([-1,0,0,0,1,2,3,4,5,6,7,8,9,9,9,12,13,14,16,17,18,19,20,21])
    if a.shape != (len(parent),3,3) or b.shape != a.shape:
        raise ValueError('Unknown pose')
    def local(r):
        return np.concatenate((r[:1],r[parent[1:]].transpose(0,2,1)@r[1:]))
    x,y = local(a),local(b)
    vec = Rotation.from_matrix(y@x.transpose(0,2,1)).as_rotvec()
    out = Rotation.from_rotvec((u[:,None,None]*vec).reshape(-1,3)).as_matrix()
    out = out.reshape(len(u),len(a),3,3) @ x
    # When the partner travels around the torso follow that measured
    # turn in body space. A shortest world rotation can spin against it.
    angle = np.unwrap(np.arctan2(relative[:,1],relative[:,0]))
    yaw = np.arctan2(np.array([a[0],b[0]])[:,1,2],np.array([a[0],b[0]])[:,0,2])
    offset = np.unwrap(yaw-angle[[0,-1]])
    if abs(offset[1]-offset[0]) < np.deg2rad(55):
        expected = angle[1:-1]+offset[0]+(offset[1]-offset[0])*u
        correction = expected-np.arctan2(out[:,0,1,2],out[:,0,0,2])
        out[:,0] = Rotation.from_euler('z',correction[:,None]).as_matrix()@out[:,0]
    for i in range(1,len(parent)):
        out[:,i] = out[:,parent[i]] @ out[:,i]
    return out.astype(a.dtype)


def recover(shot, actors, routes, folder, manifest, path, fps):
    # Anchor A ends exactly where the observed source changes ownership.
    # B survives the merge and both reappear on independent tracks.
    if (not 12 <= fps <= 60 or not shot.get('camera') or manifest.get('cut_frames')
            or shot.get('cutaway_gaps')
            or len(actors)!=len(routes) or not (folder/'people-detections.json').is_file()):
        return
    candidates = []
    for i,(src,lo,hi,owner) in enumerate(routes):
        for j,(source,start,stop,target) in enumerate(routes):
            if source!=src or hi!=start or owner==target or actors[i]['id']==actors[j]['id']:
                continue
            for k,(new,right,end,who) in enumerate(routes):
                if (new==src or actors[k]['id']!=actors[i]['id'] or not .3*fps<=right-hi<=3*fps
                        or min(end,stop)-right<fps*.35 or hi-lo<.4*fps):
                    continue
                peers = [b for b,(_,f,g,_) in enumerate(routes) if g==hi and actors[b]['id']==actors[j]['id']]
                if len(peers)!=1 or any(f<right and g>hi and a!=j for a,(_,f,g,_) in enumerate(routes)):
                    continue
                candidates.append((i,j,k,peers[0],hi,right))
    if len(candidates)!=1:
        return
    i,j,k,peer,hi,right = candidates[0]
    rows = json.loads((folder/'people-detections.json').read_bytes())
    if (not isinstance(rows,list) or len(rows)!=manifest['frames']
            or actors[i]['kind']!=actors[k]['kind']
            or abs(actors[i].get('height_scale',1.)-actors[k].get('height_scale',1.))>.01):
        return
    ids = {str(value) for t in manifest['tracks'] if str(t['id']) in actors[j]['source_person_ids']
           for value in t['source_ids']}
    samples = _sample(rows, ids, (manifest['width'],manifest['height']),
                      set(shot.get('repeated_exposures',())),hi-1,right)
    def read(idx):
        with np.load(actors[idx]['data'],allow_pickle=False) as f:
            return dict(f)
    start,end,other,prev = map(read,(i,k,j,peer))
    if set(start)-{'indices','root_positions','block_rotations','world_rotations'}:
        return
    if any(v['indices'][pos]!=n for v,pos,n in ((start,-1,hi-1),(prev,-1,hi-1),(other,0,hi),(end,0,right))):
        return
    driver = np.concatenate((prev['root_positions'][-1:],other['root_positions'][:right-hi+1]))
    anchors = np.stack((start['root_positions'][-1],end['root_positions'][0]))
    with np.load(shot['camera'],allow_pickle=False) as camera:
        section = slice(hi-1,right+1)
        view = camera['camera_to_world'][section]
        lens = camera['intrinsics_frames'][section]
        solution = _arc(driver,anchors,view,lens,samples,fps)
    if solution is None:
        return
    root,t,info = solution
    info['held_out_indices'] = [n+hi-1 for n in info['held_out_indices']]
    tick = np.arange(hi,right,dtype=start['indices'].dtype)
    extra = dict(indices=tick,root_positions=root[1:-1].astype(start['root_positions'].dtype))
    for name in ('world_rotations','block_rotations'):
        if name in start:
            extra[name] = _pose(start[name][-1],end[name][0],t[1:-1],driver-root)
    res = _resources(Path(__file__).parent)
    if __package__:
        from . import previs_contact_pose_library as library, previs_geometry as geo, previs_support
    else:
        import previs_contact_pose_library as library, previs_geometry as geo, previs_support
    # A pose that is compact in the occluded actor's local chest plane,
    # borrowed from that same actor immediately before the merge.
    prev_pose=start['world_rotations'][-max(3,round(.75*fps)):]
    joints=res[0]['joints'][0 if actors[i]['kind']=='BASE_1' else 1]@geo.MODEL_TO_BODY
    xyz=previs_support.joint_positions(prev_pose,np.zeros((len(prev_pose),3)),joints)@prev_pose[:,0]
    wrists=xyz[:,20:22]
    cost=abs(wrists[:,:,0])*1.5+2*np.maximum(0.,.15-wrists[:,:,2])
    cost+=np.abs(wrists[:,:,1]-.35)*1.1
    idx=np.argmin(cost,axis=0)
    local=np.array([prev_pose[idx[j%2],0].T@prev_pose[idx[j%2],k]for j,k in enumerate(library.ARM_BONES)])
    blend=np.minimum(1,np.minimum(np.arange(1,len(tick)+1),np.arange(len(tick),0,-1))/(.39*fps))
    blend=blend**2*(3.-2.*blend)
    extra['world_rotations']=library.realize(extra['world_rotations'],local,blend*.90)
    a1 = _mesh(actors[i],extra['world_rotations'],extra['root_positions'],res)
    a2 = _mesh(actors[j],other['world_rotations'][:len(tick)],driver[1:-1],res)
    turn,move = _separate(a1,a2,extra['root_positions'],driver[1:-1],res[1],fps,view[1:-1])
    extra['root_positions']+=move
    for key in ('world_rotations','block_rotations'):
        if key in extra:
            extra[key]=(turn[:,None]@extra[key]).astype(start[key].dtype)
    # Recheck the actual post-clearance result on the unused raw detections.
    held=samples[1::3]
    rel=held[:,0].astype(int)
    def project(x):
        camera=np.einsum('tij,ti->tj',view[rel,:3,:3],x-view[rel,:3,3])
        if np.min(-camera[:,2])<.45:
            raise ValueError('Occlusion has insufficient depth')
        return -lens[rel,0,0]*camera[:,0]/camera[:,2]
    prediction=project(extra['root_positions'][rel-1])-project(driver[rel])
    error=np.abs(prediction-held[:,1])
    info['after_clearance_px']=float(np.mean(error))
    if np.mean(error)>.70*np.mean(np.abs(held[:,1])) or np.max(error)>manifest['width']*.14:
        return
    motion = {key:np.concatenate((v,extra[key])) for key,v in start.items()}
    if not all(np.isfinite(v).all() for v in motion.values()):
        return
    dest = path/f'linked-{i}.npz'
    np.savez_compressed(dest,**motion)
    a = actors[i]
    a.update(continuity_source=a['data'],data=str(dest),inferred_partner_range=[hi,right],
             continuity_inferred=sorted(set(a.get('continuity_inferred',())).union(tick.tolist())))
    return dict(first=hi,end=right,actor=a['id'],partner=actors[j]['id'],**info)


def _mesh(actor,pose,root,resources):
    if __package__:
        from . import previs_block_motion as bm, previs_geometry as geo
    else:
        import previs_block_motion as bm, previs_geometry as geo
    base,template=resources
    scale=actor.get('height_scale',1.)
    rest=template['joints']*base['height']*scale
    body=template['vertices']*base['height']*scale
    source=base['joints'][0 if actor['kind']=='BASE_1' else 1]*scale
    r,_=bm.retarget(pose,rest,body,template['weights'],source)
    xyz=np.zeros((len(root),24,3))
    xyz[:,0]=root
    for j,p in enumerate(geo.PARENTS[1:],1):
        xyz[:,j]=xyz[:,p]+r[:,p]@(geo.MODEL_TO_BODY.T@(rest[j]-rest[p]))
    tags=template['weights'].argmax(axis=1)
    return xyz[:,tags]+np.einsum('tkij,kj->tki',r[:,tags],(body-rest[tags])@geo.MODEL_TO_BODY)


def _resources(folder):
    with np.load(folder/'base-bodies.npz',allow_pickle=False) as b:
        base=dict(height=np.ptp(b['vertices'][0,:,2]),joints=b['joints'])
    with np.load(folder/'previs-reference.npz',allow_pickle=False) as r:
        template={k:r[k] for k in ('joints','vertices','weights')}
    return base,template


def _bounds(v,template):
    labels=template['weights'].argmax(axis=1)
    centres=[];axes=[];half=[]
    for tag in sorted(set(labels)):
        xyz=template['vertices'][labels==tag].astype(float)
        xyz-=xyz.mean(0)
        ref=v[:,labels==tag]
        if tag==15:
            centres.append((ref.max(1)+ref.min(1))*.5)
            axes.append(np.broadcast_to(np.eye(3),(len(v),3,3)))
            half.append(np.full(3,np.ptp(ref[0],axis=0).max()*.5))
        else:
            basis=np.linalg.svd(xyz,full_matrices=False)[2] if tag else np.eye(3)
            local=xyz@basis.T
            lo,hi=local.min(0),local.max(0)
            inverse=np.linalg.pinv(local)
            mat=inverse@(ref-ref.mean(1,keepdims=True))
            scale=np.linalg.norm(mat,axis=-1)
            axes.append(mat/scale[:,:,None])
            centres.append(ref.mean(1)+((lo+hi)*.5)@mat)
            half.append((hi-lo)*.5*np.median(scale,axis=0))
    return np.stack(centres,1),np.stack(axes,1),np.array(half)


def _separate(a,b,r,p,template,fps,view):
    """Look for a small, time-coherent yaw and clearance for the inferred actor.
    Both source anchors and every pose of the visible partner stay unmodified.
    """
    from scipy.ndimage import gaussian_filter1d
    from scipy.spatial.transform import Rotation
    # The neutral node must be able to reach its neighbours at every fps.
    limit=np.deg2rad(105.)
    steps=max(14,int(np.ceil(limit*fps/5.)))
    angle,dist=np.meshgrid(np.linspace(-limit,limit,steps*2+1),np.arange(0,.251,.025))
    angles,dist=angle.ravel(),dist.ravel()
    normal=r[:,:2]-p[:,:2]
    normal/=np.maximum(np.linalg.norm(normal,axis=-1,keepdims=True),1.e-6)
    offset=np.column_stack((normal,np.zeros(len(r))))[:,None,:]*dist[None,:,None]
    mat=Rotation.from_euler('z',angles[:,None]).as_matrix()
    x,A,m=_bounds(a,template)
    y,B,n=_bounds(b,template)
    def score(t):
        centers=(x[t]-r[t])@mat.transpose(0,2,1)+r[t]+offset[t,:,None]
        u=A[t][None]@mat[:,None].transpose(0,1,3,2)
        d=centers[:,:,None]-y[t]
        dots=np.abs(u[:,:,None]@B[t].transpose(0,2,1))
        sa=np.abs(np.einsum('tiac,tijc->tija',u,d))-m[:,None]-np.einsum('tijab,jb->tija',dots,n)
        sb=np.abs(np.einsum('jbc,tijc->tijb',B[t],d))-n-np.einsum('tijab,ia->tijb',dots,m)
        gap=np.maximum(sa.max(-1),sb.max(-1))
        return np.sum(np.minimum(gap-.027,0.)**2,axis=(1,2))
    # Cost is measured in units of a centimetre of shell overlap.
    da=np.abs(np.subtract.outer(angles,angles))
    dr=np.abs(np.subtract.outer(dist,dist))
    smooth=12*(da/.15)**2+14*(dr/.045)**2
    smooth[(da*fps>5.0)|(dr*fps>1.7)]=np.inf
    neutral=int(np.argmin(dist**2+angles**2))
    total=smooth[neutral].copy()
    penalty=(angles/.78)**2+(dist/.045)**2
    paths=[]
    for t in range(len(r)):
        lateral=offset[t]@view[t,:3,0]
        total+=score(t)*2.5e4+penalty+np.square(lateral/.025)
        costs=total[:,None]+smooth
        paths.append(costs.argmin(0))
        total=costs.min(0)
    choices=[neutral]
    for links in reversed(paths):
        choices.append(links[choices[-1]])
    choices=choices[:0:-1]
    def ease(seq):
        return gaussian_filter1d(seq,max(1.,fps*.04),axis=0,mode='constant')
    degrees=ease(angles[choices])
    move=ease(offset[np.arange(len(r)),choices])
    return Rotation.from_euler('z',degrees[:,None]).as_matrix(),move
