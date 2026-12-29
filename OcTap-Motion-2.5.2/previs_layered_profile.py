"""Handle a measured side profile emerging behind back-facing passers."""
from pathlib import Path

import numpy as np


def _smooth(x,fps):
    from scipy.ndimage import gaussian_filter1d,median_filter
    return gaussian_filter1d(median_filter(x,3,mode='nearest'),max(.7,.04*fps),mode='nearest')


def _follow(frames,path,anchor,step,point,radius,max_shift):
    """Move a crop only if the same texture survives round-trip optical flow."""
    import cv2
    t = anchor
    n = len(frames)
    h,w = frames[t].shape
    moved = []
    x,y = point
    while 0<=t+step<n:
        prev,target = frames[t],frames[t+step]
        mask = np.zeros_like(prev)
        cv2.circle(mask,(round(x),round(y)),round(radius),255,-1)
        starts = cv2.goodFeaturesToTrack(prev,60,.015,4,mask=mask)
        if starts is None or len(starts)<4:
            break
        ends,ok,error = cv2.calcOpticalFlowPyrLK(prev,target,starts,None)
        check,back,_ = cv2.calcOpticalFlowPyrLK(target,prev,ends,None)
        good = ((ok*back).ravel()>0)&(error.ravel()<15.)
        good &= np.linalg.norm(check[:,0]-starts[:,0],axis=1)<1.25
        good &= ((ends[:,0]>0)&(ends[:,0]<[w,h])).all(1)
        delta = (ends-starts)[good,0]
        if len(delta)<4:
            break
        offset = np.median(delta,axis=0)
        if np.linalg.norm(offset)>max_shift or np.median(np.linalg.norm(delta-offset,axis=1))>3.:
            break
        path[t+step] = path[t]+offset
        x,y = (x,y)+offset
        t += step
        moved.append(t)
    return moved


def _back(row,w,h,fps):
    body,box = row['body'],row['boxes']
    ears = body[:,3:5]
    shoulders = body[:,5:7]
    width = shoulders[:,1,0]-shoulders[:,0,0]
    span = ears[:,1,0]-ears[:,0,0]
    supported = ((ears[:,:,2].min(1)>.65)&(shoulders[:,:,2].min(1)>.60)
                 &(width>.64*h)&(span>.29*h)&(span<.60*width)
                 &(shoulders[:,:,1].min(1)>.76*h)&(box[:,3]>.90*h))
    good = np.flatnonzero(supported)
    if len(good)<max(7,.38*fps) or good[0]>1:
        return
    edge = row['ids'][-1]
    size = np.median(width[good])
    spread = np.median(span[good])
    direction = int(np.sign(ears[good[-1],0,0]-ears[good[0],0,0]))
    if (not direction or np.std(width[good])>.1*size or np.std(span[good])>.13*spread
            or abs(ears[good[-1],0,0]-ears[good[0],0,0])<.23*w):
        return
    trailing = ears[:,int(direction<0)]
    ids = np.flatnonzero((trailing[:,2]>.66)&(trailing[:,1]>.12*h))
    pos = trailing[ids,:2].copy()
    pos[:,0] += direction*.5*spread
    if (len(ids)<2 or len(ids)<.78*edge or ids[-1]<edge-.15*fps
            or np.median(np.abs(np.polyval(np.polyfit(ids,pos[:,0],1),ids)-pos[:,0]))>.045*w
            or (direction>0 and pos[-1,0]<.91*w) or (direction<0 and pos[-1,0]>.09*w)):
        return
    slope = np.polyfit(ids,pos[:,0],1)[0]
    observed = np.arange(len(body))
    path = np.array([np.interp(observed,ids,x) for x in pos.T]).T
    path[good] = ears[good,:,:2].mean(1)
    # Interpolate only the tiny span where a shoulder was still detected
    # but the trailing ear had already cleared the edge.
    path[ids[-1]+1:,0] += slope*(observed[ids[-1]+1:]-ids[-1])
    if np.sign(slope)!=direction:
        return
    return direction,slope,size,spread,path


def _profile(row,w,h,fps):
    body,box = row['body'],row['boxes']
    ids = row['ids']
    if ids[-1]!=len(body)-1 or len(ids)<.5*fps:
        return
    pair = max([(1,3),(2,4)], key=lambda p:np.min(body[:,p,2],axis=1).sum())
    nose,eye,ear = body[:,0],body[:,pair[0]],body[:,pair[1]]
    width = nose[:,0]-ear[:,0]
    valid = ((nose[:,2]>.75)&(eye[:,2]>.7)&(ear[:,2]>.72)
             &(abs(width)>.17*h)&(abs(width)<.4*h)
             &(abs(body[:,1,0]-body[:,2,0])<.08*h)
             &(box[:,3]>.82*h)&(box[:,1]<.22*h))
    good = np.flatnonzero(valid)
    if (not len(good) or len(good)<.82*len(ids) or np.abs(np.mean(np.sign(width[good])))<.97
            or np.ptp(ear[good,0])>.24*w or np.std(width[good])>.036*h):
        return
    axis = np.sign(np.median(width[good]))
    span = np.median(abs(width[good]))
    path = np.column_stack([np.interp(np.arange(len(body)),good,col[good])
                            for col in (nose[:,0],eye[:,1])])
    return axis,span,path


def _entry(row,w,h,fps,front):
    direction,slope,size,spread,_ = front
    body,box,ids = row['body'],row['boxes'],row['ids']
    if (ids[-1]!=len(body)-1 or ids[0]<.25*fps or len(ids)<.32*fps
            or np.any(box[ids,3]<.90*h)):
        return
    margin = box[ids,0] if direction>0 else w-box[ids,2]
    leading = box[ids,2 if direction>0 else 0]
    velocity = np.polyfit(ids,leading,1)[0]
    if (np.max(margin)>.04*w or not .60<velocity/slope<1.5
            or np.ptp(leading)<.18*w or np.ptp(leading)>.70*w):
        return
    ear = body[:,3+int(direction>0)]
    shoulder = body[:,5+int(direction>0)]
    valid = ((ear[:,2]>.73)&(shoulder[:,2]>.42)&(shoulder[:,1]>.76*h)
             &(ear[:,1]>.09*h)&(ear[:,1]<.55*h)
             &(direction*(shoulder[:,0]-ear[:,0])>.10*h))
    seen = np.flatnonzero(valid)
    if len(seen)<max(3,.23*len(ids)):
        return
    offset = np.median(box[seen,2 if direction>0 else 0]-ear[seen,0])
    if not .16*size<direction*offset<.65*size:
        return
    path = np.zeros((len(body),2))
    path[ids,0] = leading-offset-direction*.5*spread
    path[ids,1] = np.interp(ids,seen,ear[seen,1])
    return path


def _read(folder,n,w,h,cancel):
    import cv2
    cap = cv2.VideoCapture(str(folder/'input.mp4'))
    try:
        frames = []
        for i in range(n):
            cancel()
            ok,image = cap.read()
            if not ok or image.shape[:2]!=(h,w):
                return
            frames.append(cv2.cvtColor(cv2.resize(image,(w//2,h//2)),cv2.COLOR_BGR2GRAY))
        return frames
    finally:
        cap.release()


def _solve(rows,folder,n,w,h,fps,cancel,repeated):
    backs = [(row,r) for row in rows if (r:=_back(row,w,h,fps)) is not None]
    side = [(row,r) for row in rows if (r:=_profile(row,w,h,fps)) is not None]
    if len(backs)!=1 or len(side)!=1 or backs[0][0] is side[0][0]:
        return
    front,info = backs[0]
    rear,profile = side[0]
    direction,speed,size,spread,path = info
    axis,span,face = profile
    others = [row for row in rows if row is not front and row is not rear]
    entry = [_entry(row,w,h,fps,info) for row in others]
    if (any(v is None for v in entry) or axis*direction>=0
            or np.abs(path[0,0]-face[0,0])>.37*w or .72*size<1.55*span
            or (n-1-front['ids'][-1])>.60*fps or rear['ids'][0]>.8*fps):
        return
    images = _read(folder,n,w,h,cancel)
    if not images:
        return
    witnesses = {}
    for row in others:
        seen = _witnesses(images,row,face[:,0],direction,h,repeated)
        if len(seen)<max(3,.25*min(fps,len(row['ids']))):
            return
        witnesses[row['actor']['id']] = seen
    # Follow an exposed cheek towards the earlier occlusion. The opposite
    # boundary may still contain a moving shoulder when its head has left.
    anchor = rear['ids'][0]
    cheek = (face[anchor]+[-axis*.18*span,.23*span])/2
    face /= 2
    previous = _follow(images,face,anchor,-1,cheek,.125*span,.08*w)
    face *= 2
    begin = previous[-1] if previous else anchor
    last = front['ids'][-1]
    measured = np.flatnonzero(front['boxes'][:,3]>0)[-1]
    box = front['boxes'][measured]
    shirt = [box[0]+.08*h if direction>0 else box[2]-.08*h,.91*h]
    path /= 2
    following = _follow(images,path,measured,1,np.array(shirt)/2,.095*h,.08*w)
    path *= 2
    if following and (path[following[-1],0]-path[measured,0])*direction>.15*abs(speed)*len(following):
        last = max(last,following[-1])
    results = {}
    def add(row,p,start,end,diameter,yaw):
        body = row['body']
        ticks = np.arange(start,end)
        if abs(yaw)<2:
            ear = max((3,4),key=lambda j:body[:,j,2].sum())
            valid = (body[:,ear,2]>.70)&(body[:,0,2]>.75)
            roll = -np.sign(yaw)*np.arctan((body[:,0,1]-body[:,ear,1])/span)
        else:
            ears = body[:,3:5]
            shoulders = body[:,5:7]
            valid = (ears[:,:,2].min(1)>.62)&(shoulders[:,:,2].min(1)>.6)
            delta = shoulders[:,:,:2].mean(1)-ears[:,:,:2].mean(1)
            roll = np.arctan(delta[:,0]/np.maximum(delta[:,1],.20*h))
            if row is not front:
                # Only the entering shoulder, not the opposite clipped one,
                # provides a measurable offset to this performer's ear.
                side = int(direction>0)
                valid = (ears[:,side,2]>.74)&(shoulders[:,side,2]>.44)
                delta = shoulders[:,side,:2]-ears[:,side,:2]
                roll = np.arctan((delta[:,0]-.5*direction*(size-spread))
                                 /np.maximum(delta[:,1],.20*h))
        known = np.flatnonzero(valid)
        lean = np.zeros(len(ticks))
        if len(known)>=3:
            lean = np.clip(_smooth(np.interp(ticks,known,roll[known]),fps),-.34,.34)
        head = np.column_stack([_smooth(c,fps) for c in p[start:end].T])
        if row is front:
            head[:,0] -= .22*diameter*np.sin(lean)
        results[row['actor']['id']] = dict(first=int(start),xy=head.round(3).tolist(),
                                            roll=lean.round(4).tolist(),
                                            diameter=float(diameter),yaw=float(yaw),foreground_width=float(width),
                                            edge_observations=witnesses.get(row['actor']['id'],[]))
    width = .65*size
    face[:,0] -= .87*axis*span
    add(rear,face,begin,n,1.80*span,axis*1.43)
    for row,p in [(front,path),*zip(others,entry)]:
        p[:,1] -= width*.15
        add(row,p,row['ids'][0],last+1 if row is front else n,width,np.pi)
    return results

def _witnesses(images,row,profile_x,direction,h,repeated):
    """Confirm distinct advancing garment material near the leading shoulder."""
    ids = row['ids']
    body = row['body']
    ear = body[:,3+int(direction>0)]
    shoulder = body[:,5+int(direction>0)]
    observed = []
    for t in ids[1:]:
        if (t in repeated or ear[t,2]<.73 or shoulder[t,2]<.41
                or shoulder[t,1]<.76*h or abs(ear[t,0]-profile_x[t])<.17*h):
            continue
        xy = shoulder[t,:2]/2
        path = np.zeros((2,2))
        if not _follow(images[t-1:t+1],path,1,-1,xy,.085*h,.06*h):
            continue
        flow = -2*path[0]
        growth = row['boxes'][t,2 if direction>0 else 0]-row['boxes'][t-1,2 if direction>0 else 0]
        if (flow[0]*direction>.004*h and growth*direction>0 and
                abs(flow[0]-growth)<.06*h and abs(flow[1])<.06*h):
            observed.append(int(t))
    return observed

def measure(shot,folder,data,cancel):
    """Independent box, ear and shoulder evidence is required for every subject."""
    actors = shot.get('actors',())
    n = shot['end']-shot['first']
    fps = data['fps']
    if (not 2<=len(actors)<=3 or not fps<=n<=6*fps
            or n*(data['width']//2)*(data['height']//2)>100_000_000
            or data.get('block_model')!='REFERENCE' or data.get('motion_profile')!='SIMPLIFIED'
            or data.get('people_focus')!='ALL' or any(data.get('cast_signature',()))
            or data['width']<data['height'] or min(data['height'],data['width'])<192
            or any(shot.get(k) for k in ('layered_profiles','contact_groups','paired_head_framing',
                   'hand_detail','verified_exit_framing','held_props','vehicle_view','grasp_segments',
                   'near_seats','ground_z','cabin_partition','stack_contact','foreground_pass','vehicle_observations'))
            or any(len(a.get('source_person_ids',()))!=1 or any(a.get(k) for k in ('role_type','presence',
                   'support','hand_supports','seated_profile','schematic','crop_return','continuity_subject',
                   'raw_segments','complete_partial','seat_event','foreground_pass','occluded_faces','edge_profile'))
                   for a in actors)
            or any(a.get('height_scale',1.)!=1. for a in actors)
            or len({a['id'] for a in actors})!=len(actors)
            or len({a['source_person_ids'][0] for a in actors})!=len(actors)):
        return
    if __package__:
        from .previs_frame_continuity import _observations
    else:
        from previs_frame_continuity import _observations
    try:
        import cv2
    except ImportError:
        return
    try:
        w,h = data['width'],data['height']
        rows = _observations(Path(folder),actors,n,fps)
        if (len(rows)!=len(actors) or any(not _cropped(r,h) for r in rows)):
            return
        result = _solve(rows,Path(folder),n,w,h,fps,cancel,set(shot.get('repeated_exposures',())))
        if result:
            shot['layered_profiles'] = result
    except InterruptedError:
        raise
    except (ImportError,OSError,ValueError,KeyError,IndexError,TypeError,cv2.error):
        return


def _cropped(row,h):
    ids = row['ids']
    body = row['body'][ids]
    if (len(ids)<5 or not np.isfinite(body).all() or not np.isfinite(row['boxes'][ids]).all()
            or np.mean(row['boxes'][ids,3]>.9*h)<.82):
        return False
    # An ankle accidentally assigned to the bottom edge of a collar is
    # not a leg. A genuine, raised wrist or a thigh above the crop wins.
    limbs = body[:,7:]
    visible = (limbs[:,:,2]>.6)&(limbs[:,:,1]<.80*h)
    return not (np.any(visible[:,:2]&visible[:,2:4]) or np.any(visible.sum(0)>=3)
                or np.any(visible&(limbs[:,:,2]>.85)))


def fit(rig,kind,record,indices,rotations,roots,cameras,ks,rest,floor):
    from . import base_bodies,previs_portrait_framing
    center = np.asarray(rig['octap_previs_head_center'])@base_bodies.MODEL_TO_BODY
    physical = float(rig['octap_previs_head_width'])
    head = np.column_stack([np.asarray(record['xy']),np.full(len(indices),record['diameter'])])
    yaw = record['yaw']
    if abs(yaw)<2:
        # Keep enough room for a cropped, nearer shoulder on another depth plane.
        near = np.median(ks[:,0,0])*physical/record['foreground_width']
        head[:,2] = np.minimum(head[:,2],ks[:,0,0]*physical/(near+1.54*physical))
        head[:,0] += np.sign(yaw)*(record['diameter']-head[:,2])*.45
    c,s = np.cos(yaw),np.sin(yaw)
    ref = cameras[:,:3,:3]@np.array([[c,0,s],[0.,1.,0.],[-s,0,c]])
    # Shoulders are measured at the bottom of the image. Unobserved elbows
    # and wrists stay below them in the reference character's native pose.
    aligned = np.broadcast_to(ref[:,None],rotations.shape).copy()
    for side,angle in enumerate((.085,-.085)):
        c,s = np.cos(angle),np.sin(angle)
        arm = ref@np.array([[c,-s,0],[s,c,0],[0,0,1.]])
        aligned[:,16+side:24:2] = arm[:,None]
    roll = np.asarray(record['roll'])
    for joint,weight in ((12,.8),(15,1.)):
        c,s = np.cos(roll*weight),np.sin(roll*weight)
        z = np.zeros_like(roll)
        rz = np.array([[c,-s,z],[s,c,z],[z,z,z+1]]).transpose(2,0,1)
        aligned[:,joint] = cameras[:,:3,:3]@rz@cameras[:,:3,:3].transpose(0,2,1)@ref
    fitted = previs_portrait_framing.frame_roots(aligned,rest,center,physical,head,cameras,ks)
    fitted[:,2] = floor+rest[0,1]
    return aligned,fitted

def support(cast,shot,blockout,cameras,ks):
    """Only resolve an unsupported toe fallback, never a measured ground plane."""
    from . import base_bodies,previs_deck_contact
    profiles = shot['layered_profiles']
    if len(profiles)!=len(cast) or np.min(cameras[:,2,1])<.998 or np.ptp(cameras[:,2,3])>.025:
        return
    sid = str(shot['id'])
    reports = [r for r in blockout.get('reports',()) if str(r.get('shot_id'))==sid]
    if len(reports)!=1 or any(reports[0].get(k) for k in ('ground_edge_coverage','semantic_model',
                                'raised_supports','entrance_door','cabin_context')):
        return
    rows = [r for r in blockout['objects'] if str(r.get('shot_id'))==sid]
    floors = [r for r in rows if r.get('kind')=='BOX' and r.get('name')=='地面']
    if (len(floors)!=1 or any(any(r.get('rotation',())) for r in rows)
            or any(r is not floors[0] and r.get('kind')!='HULL' for r in rows)):
        return
    floor = floors[0]
    fallback = floor['location'][2]+floor['size'][2]*.5
    heights,feet = [],[]
    for made,actor,indices,_,_ in cast:
        rig = made['armature']
        record = profiles.get(actor['id'])
        if (not record or rig.get('octap_block_preset')!='REFERENCE' or rig.get('octap_custom_character')
                or actor.get('kind') not in ('BASE_1','BASE_2') or 'octap_previs_head_center' not in rig):
            return
        rest = base_bodies.data()['joints'][int(actor['kind']=='BASE_2')]@base_bodies.MODEL_TO_BODY
        with np.load(actor['data'],allow_pickle=False) as src:
            points = previs_deck_contact._positions(src['world_rotations'],src['root_positions'],rest)
            feet.extend(points[:,[10,11],2].ravel().tolist())
        xy = np.asarray(record['xy'])
        ids = record['first']+np.arange(len(xy))
        if ids[0]>indices[0] or ids[-1]<indices[-1] or len(ids)>len(cameras):
            return
        center = np.array(rig['octap_previs_head_center'])@base_bodies.MODEL_TO_BODY
        width = rig['octap_previs_head_width']
        local = np.column_stack([(xy-ks[ids,:2,2])*[1,-1],-ks[ids,0,0]])*width/record['diameter']
        heights.extend(np.sum(local*cameras[ids,2,:3],1)+cameras[ids,2,3]-center[1])
    if abs(fallback-(float(np.percentile(feet,8))-.04))>1.e-4 or np.ptp(heights)>.18:
        return
    level = float(np.median(heights))
    if not .05<level-fallback<.75:
        return
    floor['location'][2] += level-fallback
    return level
