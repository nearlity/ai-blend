"""Detect a widening, backlit doorway near an observed character entrance."""
import numpy as np

try:
    from .blockout_spec import primitive
    from .previs_geometry import PARENTS, project
    from .previs_presence import observed_boxes
except ImportError:
    from blockout_spec import primitive
    from previs_geometry import PARENTS, project
    from previs_presence import observed_boxes


def aperture(gray, x):
    """Return a tall, bright opening flanked by darker surfaces, in image pixels."""
    import cv2
    h, w = gray.shape
    band = gray[int(h*.12):int(h*.82)]
    bright = np.mean(band > 105, axis=0) > .56
    # Join narrow mullions and small interruptions by the incoming person.
    mask = cv2.morphologyEx(bright.astype('uint8')[None], cv2.MORPH_CLOSE,
                            np.ones((1, max(3, round(w*.017))), 'uint8'))[0]
    edges = np.flatnonzero(np.diff(np.r_[0, mask, 0].astype(int))).reshape(-1, 2)
    found = []
    for left, right in edges:
        width = (right-left)/w
        if not .012 <= width <= .46 or left < w*.035 or right > w*.965:
            continue
        center = (left+right)/2
        if abs(center/w-x) > .20:
            continue
        margin = max(4, round(w*.045))
        sides = [band[:, max(0, left-margin):left], band[:, right:right+margin]]
        if max(np.median(side) for side in sides) > 83:
            continue
        found.append((abs(center/w-x), left, right))
    return min(found)[1:] if found else None


def _upper_opening(gray, previous):
    """Follow the already confirmed opening above a person entering the frame."""
    import cv2
    h, w = gray.shape
    band = gray[round(.05*h):round(.30*h)]
    bright = (band > 105).mean(axis=0) > .52
    mask = cv2.morphologyEx(bright.astype('uint8')[None], cv2.MORPH_CLOSE,
                            np.ones((1, max(3, round(.035*w))), 'uint8'))[0]
    runs = np.flatnonzero(np.diff(np.r_[0, mask, 0].astype(int))).reshape(-1, 2)
    last_width = previous[1] - previous[0]
    candidates = [row for row in runs
                  if max(abs(row - previous)) <= max(3, .023*w)
                  and last_width-2 <= row[1]-row[0] <= .46*w]
    return min(candidates, key=lambda row: max(abs(row-previous)), default=None)


def opening_event(frames, start, fps, entry, x):
    """Require closed evidence, sustained expansion and a nearby real entrance."""
    import cv2
    from scipy.ndimage import median_filter
    if len(frames) < 6:
        return None
    h, w = frames[0].shape
    edges = [aperture(img, x) for img in frames]
    widths = np.array([pair[1]-pair[0] if pair is not None else 0 for pair in edges])
    widths = median_filter(widths, size=3, mode='nearest')
    strong = widths >= max(8, w*.043)
    spans = np.flatnonzero(np.diff(np.r_[False,strong,False].astype(int))).reshape(-1,2)
    for first, end in spans:
        if end-first < max(4, round(.19*fps)) or abs(start+first-entry) > fps*.65:
            continue
        peak = first+int(np.argmax(widths[first:end]))
        if widths[peak] < w*.09:
            continue
        begin = first
        while begin and widths[begin-1] > 0:
            begin -= 1
        before = frames[max(0,begin-round(fps*.40)):begin]
        if len(before) < max(3, round(.17*fps)):
            continue
        ref = edges[peak]
        if ref is None:
            continue
        left,right = ref
        if np.median([np.mean(img[int(.12*h):int(.82*h),left:right]>90)
                      for img in before]) > .10:
            continue
        valid = [i for i in range(begin,peak+1) if edges[i] is not None]
        if len(valid)<4 or widths[valid[0]] > .55*widths[peak]:
            continue
        if np.mean(np.diff(widths[valid])>=-2)<.75:
            continue
        # Estimate image pan from the surrounding wall. Subtracting it from
        # jamb motion distinguishes a moving door edge from a passing window.
        shifts = []
        for a,b in zip(valid,valid[1:]):
            mask=np.full((h,w),255,'uint8')
            l,r=edges[a];mask[:,max(0,l-8):min(w,r+8)]=0
            pts=cv2.goodFeaturesToTrack(frames[a],100,.008,5,mask=mask)
            if pts is None or len(pts)<5:
                continue
            to,ok,_=cv2.calcOpticalFlowPyrLK(frames[a],frames[b],pts,None)
            if to is None:
                continue
            dx=(to-pts).reshape(-1,2)[ok.ravel().astype(bool),0]
            if len(dx)>=5:
                shifts.append(float(np.median(dx))/(b-a))
        pan=np.median(shifts)*(valid[-1]-valid[0]) if len(shifts)>=3 else None
        side=None
        if pan is not None:
            dl,dr=np.array(edges[valid[-1]])-edges[valid[0]]-pan
            if dr > w*.045 and abs(dl) < .55*dr:
                side='RIGHT'
            elif dl < -w*.045 and abs(dr) < -.55*dl:
                side='LEFT'
        samples = [[start+i, int(widths[i])] for i in valid]
        edge_samples = [[start+i, int(edges[i][0]), int(edges[i][1])] for i in valid]
        # A body can hide the lower half of the bright gap while the door is
        # still opening. Follow a continuous pair of upper edges only after
        # the full-height observation established the event and hinge.
        if side:
            # After confirmation, recover a faint first sliver. A measured
            # narrow gap should not turn into a large one-frame rotation.
            a, b = edges[valid[0]]
            for i in range(valid[0]-1, max(-1,valid[0]-round(fps*.15)-1), -1):
                band = frames[i][int(.12*h):int(.82*h)]
                cols = np.flatnonzero((band>105).mean(axis=0)>.32)
                cols = cols[(cols>=a-w*.018)&(cols<=b+w*.018)]
                if not len(cols) or cols[-1]-cols[0]+1 > samples[0][1]:
                    break
                a,b = int(cols[0]),int(cols[-1])+1
                samples.insert(0,[start+i,b-a])
            previous = np.array([left, right])
            for i in range(peak+1, len(frames)):
                pair = _upper_opening(frames[i], previous)
                if pair is None:
                    break
                previous = pair
                gap = int(pair[1]-pair[0])
                if gap > samples[-1][1] + 1:
                    samples.append([start+i, gap])
                    edge_samples.append([start+i, int(pair[0]), int(pair[1])])
                    peak = i
                    left, right = pair
        return dict(first=samples[0][0], peak=int(start+peak), entry=entry,
                    bounds=[float(left/w),float(right/w)], side=side,
                    sample_width=w, width_samples=samples, edge_samples=edge_samples)
    return None


def detect(video, manifest, fps, count, cancel):
    import cv2
    tracks=manifest.get('tracks',[])
    if not tracks:
        return None
    cap=cv2.VideoCapture(str(video))
    try:
        for track in tracks:
            run=next(iter(track.get('runs',[])),None)
            if not run:
                continue
            boxes=np.asarray(run['boxes'],float)
            seen=np.flatnonzero(run.get('observed',np.ones(len(boxes),bool)))
            if len(seen)<max(4,.3*manifest['fps']):
                continue
            entry=round((run['first']+seen[0])*fps/manifest['fps'])
            if entry<fps*.8:
                continue
            near=boxes[seen[seen<=seen[0]+manifest['fps']*.55]]
            if np.median(near[:,3]-near[:,1])<manifest['height']*.38:
                continue
            x=float(np.median(near[:,0]+near[:,2])/(2*manifest['width']))
            first=max(0,entry-round(fps*1.7));end=min(count,entry+round(fps*.60)+1)
            cap.set(cv2.CAP_PROP_POS_FRAMES,first);frames=[]
            for f in range(first,end):
                cancel();ok,img=cap.read()
                if not ok:break
                img=cv2.resize(img,(320,max(32,round(img.shape[0]*320/img.shape[1]))),interpolation=cv2.INTER_AREA)
                frames.append(cv2.cvtColor(img,cv2.COLOR_BGR2GRAY))
            event=opening_event(frames,first,fps,entry,x)
            if event:
                # Match the observed body and doorway at the same instant.
                peak_index = event['peak']*manifest['fps']/fps-run['first']
                nearest = int(seen[np.argmin(abs(seen-peak_index))])
                if abs(nearest-peak_index) <= .25*manifest['fps']:
                    x = float((boxes[nearest,0]+boxes[nearest,2])/(2*manifest['width']))
                return dict(event,person_id=track['id'],entry_center_x=x)
    finally:
        cap.release()
    return None


def _swing_keys(event, camera, intrinsics, width, center, axis, leaf_width, first, toward=False):
    """Fit the observed gap on screen using the actual projected swing arc."""
    sample_width = event['sample_width']
    sign = 1 if event['side']=='RIGHT' else -1
    hinge = center + sign*.5*leaf_width*axis
    away = np.array([-axis[1],axis[0],0.])
    if toward:
        away = -away
    angles = np.linspace(0., 98., 197)
    radians = np.radians(angles)[:,None]
    edge = hinge + leaf_width*(-sign*np.cos(radians)*axis + np.sin(radians)*away)
    keys = [[first + max(0,event['first']-1), 0.]]
    last_angle = 0.
    samples = event['width_samples']
    # Leave the result editable even for a high-frame-rate or long opening.
    for n in np.unique(np.linspace(0,len(samples)-1,min(24,len(samples))).round().astype(int)):
        local_frame, gap = samples[n]
        view = camera[local_frame]
        K = intrinsics[local_frame] if intrinsics.ndim==3 else intrinsics
        points = (edge-view[:3,3])@view[:3,:3]
        if np.min(-points[:,2]) <= .1:
            return None
        x = K[0,0]*points[:,0]/-points[:,2]
        projected = np.maximum.accumulate(sign*(x-x[0]))
        target = width*gap/sample_width
        if projected[-1] <= 1. or target > projected[-1]*1.25:
            return None
        last_angle = max(last_angle,float(np.interp(target,projected,angles)))
        key=[first+local_frame,round(last_angle,2)]
        if keys[-1][0]==key[0]:
            keys[-1]=key
        else:
            keys.append(key)
    # Keep the rotation curve easy to edit. Remove a key only when linear
    # interpolation stays within one degree of every measured interior key.
    keep = {0,len(keys)-1}
    spans = [(0,len(keys)-1)]
    while spans:
        a,b = spans.pop()
        if b <= a+1:
            continue
        t0,angle0 = keys[a]
        t1,angle1 = keys[b]
        errors = [abs(angle-(angle0+(angle1-angle0)*(t-t0)/(t1-t0)))
                  for t,angle in keys[a+1:b]]
        idx = int(np.argmax(errors))
        if errors[idx] > 1.:
            mid=a+1+idx
            keep.add(mid)
            spans.extend([(a,mid),(mid,b)])
    return [keys[i] for i in sorted(keep)]


def geometry(event, camera, intrinsics, width, actor_root, floor, fps, shot, fit=None):
    """Upright, grounded rehearsal proxy with an editable, optional swing."""
    frame=event['peak'];c=camera[frame]
    K=intrinsics[frame] if intrinsics.ndim==3 else intrinsics
    position=(actor_root-c[:3,3])@c[:3,:3]
    depth=float(-position[2])
    if not np.isfinite(depth) or depth<=.15 or floor is None:
        return None
    left,right=event['bounds'];distance=depth+.6
    right_axis=c[:2,0];yaw=float(np.arctan2(right_axis[1],right_axis[0]))
    # A detection-box center can shift when a hand appears through a door.
    # Balance the measured jamb and the actor-relative fit: matching the
    # latter alone would move a clearly visible wall with a partial body.
    on_screen=K[0,2]+K[0,0]*position[0]/depth
    correction=.5*np.clip(on_screen-event['entry_center_x']*width,
                          -(right-left)*width*.5,(right-left)*width*.5)
    if fit is not None:
        distance,correction=fit
    # The fixed jamb is the optical anchor. The other observed edge belongs
    # to the moving leaf, so the visible gap is only part of the door width.
    side=event['side']
    anchor_x=left if side=='RIGHT' else right if side=='LEFT' else (left+right)/2
    u=anchor_x*width+correction
    span=float(np.clip((right-left)*width*distance/K[0,0]*1.35,.85,2.4))
    height=max(2.15,span*1.65)
    z=float(floor+height/2)
    axes=np.stack([c[:3,0],-c[:3,2]])
    if abs(np.linalg.det(axes[:,:2]))<.18:
        return None
    offset=np.array([distance*(u-K[0,2])/K[0,0],distance])-axes[:,2]*(z-c[2,3])
    anchor=c[:2,3]+np.linalg.solve(axes[:,:2],offset)
    axis=np.array([np.cos(yaw),np.sin(yaw),0.])
    opening=.88
    center=np.r_[anchor,z]
    if side:
        center+=(1 if side=='RIGHT' else -1)*span*opening*.5*axis
    first=shot['first']+1
    row=primitive('DOOR','入口',location=center.tolist(),
                  rotation=[0.,0.,yaw],size=[span,.12,height],opening=[opening,.95],
                  color=[.62,.60,.54],frames=[first+max(0,event['first']-round(fps*.45)),shot['end']+1])
    if side:
        keys=_swing_keys(event,camera,intrinsics,width,center,axis,span*opening,first,toward=fit is not None)
        if keys:
            row['swing']=dict(side=side,keys=keys)
            if fit is not None:
                row['swing']['toward']=True
    return row


def _wall_evidence(points, view, K, gray, depth, boxes):
    """Test vertical strips on the proposed wall, skipping people and off-screen pixels."""
    h,w=gray.shape
    cv=(points-view[:3,3])@view[:3,:3]*[1,-1,-1]
    uv=project(cv,K)
    # A surface can initially lie behind the lens during the camera pan.
    # Avoid casting its unbounded projected coordinates to native integers.
    safe=np.where(np.isfinite(uv),uv,-8.)
    x,y=np.rint(np.clip(safe,[-8.,-8.],[w+8.,h+8.])).astype(int).transpose(2,0,1)
    valid=(cv[:,:,2]>.1)&(x>=7)&(y>=7)&(x<w-7)&(y<h-7)
    for l,t,r,b in boxes:
        valid&=~((x>=l)&(x<=r)&(y>=t)&(y<=b))
    rows=[]
    for xc,yc,zc,keep in zip(x,y,cv[:,:,2],valid):
        if keep.sum()<3:
            rows.append(None)
            continue
        u,v=xc[keep],yc[keep]
        levels=[np.median(gray[j-4:j+5,i-4:i+5]) for i,j in zip(u,v)]
        dark=np.median(levels)<90 and np.mean(np.asarray(levels)<98)>=.6
        ratio=None
        planar=False
        if depth is not None:
            dh,dw=depth.shape
            u=np.rint(u*(dw-1)/w).astype(int)
            v=np.rint(v*(dh-1)/h).astype(int)
            measured=np.array([np.median(depth[max(0,j-1):j+2,max(0,i-1):i+2]) for i,j in zip(u,v)])
            good=np.isfinite(measured)&(measured>.1)
            if good.sum()>=3:
                ratios=measured[good]/zc[keep][good]
                ratio=float(np.median(ratios))
                planar=np.ptp(ratios)<.30*ratio
        rows.append((dark,ratio,planar))
    return rows


def _wall_clear(center,axis,size,bodies,cameras):
    """Check the whole visible interval, including rays to the head, limbs and chest."""
    normal=np.array([-axis[1],axis[0],0.])
    for fs,joints in bodies:
        # Limbs and chest occupy space between joints. Pad the lateral and
        # vertical silhouette and require clearance in front of the near face.
        mids=.5*(joints[:,1:]+joints[:,PARENTS[1:]])
        points=np.concatenate([joints,mids],axis=1)
        eye=cameras[fs,None,:3,3]
        rays=points-eye
        den=rays@normal
        camera_side=np.sign((eye-center)@normal)
        face=center+camera_side[:,:,None]*normal*(size[1]/2)
        with np.errstate(divide='ignore',invalid='ignore'):
            fraction=((face-eye)@normal)/den
            hits=eye+fraction[:,:,None]*rays
        relevant=(fraction>0)&(abs((hits-center)@axis)<size[0]/2+.12)&(abs(hits[:,:,2]-center[2])<size[2]/2+.12)
        if np.any(relevant & ((fraction-1)*np.linalg.norm(rays,axis=2)<=.12)):
            return False
    return True


def _first_visible(obj,cameras,K,hw,end):
    """First frustum intersection. Test homogeneous bounds before perspective division."""
    if end<=0:return 0
    center=np.array(obj['location']);angle=obj['rotation'][2]
    axis=np.array([np.cos(angle),np.sin(angle),0.])
    normal=np.array([-axis[1],axis[0],0.])
    w,d,h=np.array(obj['size'])/2
    corners=np.array([center+s*w*axis+t*d*normal+[0,0,z*h]
                      for s in (-1,1) for t in (-1,1) for z in (-1,1)])
    c=cameras[:end]
    xyz=np.einsum('tvi,tij->tvj',corners-c[:,None,:3,3],c[:,:3,:3])*[1,-1,-1]
    k=K[:end] if K.ndim==3 else np.broadcast_to(K,(end,3,3))
    u,v,z=np.einsum('tij,tvj->tvi',k,xyz).transpose(2,0,1)
    height,width=hw
    visible=(z.max(1)>.01)&(u.max(1)>=0)&((u-width*z).min(1)<=0)&(v.max(1)>=0)&((v-height*z).min(1)<=0)
    found=np.flatnonzero(visible)
    return max(0,int(found[0])-1) if len(found) else end


def wall_wings(door,shot,video,man,depth_data,cameras,K,fps,bodies,cancel):
    """Extend each jamb only as far as adjacent solid, coplanar material is observed."""
    import cv2
    start,end=np.asarray(door['frames'])-shot['first']-1
    depth_indices=np.asarray(depth_data['indices'])
    selected=np.flatnonzero((depth_indices>=start)&(depth_indices<end))
    if len(selected)<2:
        return []
    selected=selected[np.unique(np.linspace(0,len(selected)-1,min(6,len(selected))).round().astype(int))]
    depth_at={int(depth_indices[i]):i for i in selected}
    rgb=np.arange(start,end,max(1,round(fps/3)))
    rgb=rgb[np.unique(np.linspace(0,len(rgb)-1,min(12,len(rgb))).round().astype(int))]
    frames=np.unique(np.r_[rgb,list(depth_at)]).astype(int)
    center=np.asarray(door['location']);yaw=door['rotation'][2]
    axis=np.array([np.cos(yaw),np.sin(yaw),0.])
    width,thick,height=door['size'];step=np.clip(width*.16,.09,.25)
    # Six samples next to the jambs set a per-frame depth reference. The
    # following strips grow outward continuously on each side.
    inner=(width/2 + step*np.array([.25,.75,1.5]))
    outer=(width/2 + step*(np.arange(18)+.5))
    # Sample the closed door interior as well as potential wings during the
    # preceding pan. A bright neighbouring window excludes a wall extension.
    offsets=np.r_[-inner,inner,-outer,outer,width*np.array([-.33,0.,.33])]
    points=center+offsets[:,None,None]*axis+np.array([.32,.46,.60,.74,.87])[None,:,None]*[0.,0.,height]
    points[:,:,2]-=height/2
    observations=[]
    earlier=[]
    hw=int(man.get('height',0)),int(man.get('width',0))
    if min(hw)>0 and start>0:
        envelope=dict(door,size=[width+2*len(outer)*step,thick,height])
        first=_first_visible(envelope,cameras,K,hw,start)
        if first<start:
            earlier=np.unique(np.linspace(first,start-1,min(24,start-first)).round().astype(int))
    frames=np.unique(np.r_[earlier,frames]).astype(int)
    boxes=[observed_boxes(t,frames,man['fps'],fps) for t in man.get('tracks',[])]
    early_samples=[]
    cap=cv2.VideoCapture(str(video))
    try:
        for n,f in enumerate(frames):
            cancel();cap.set(cv2.CAP_PROP_POS_FRAMES,int(f));ok,img=cap.read()
            if not ok:continue
            gray=cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)
            depth=depth_data['depth'][depth_at[f]] if f in depth_at else None
            rows=_wall_evidence(points,cameras[f],K[f] if K.ndim==3 else K,gray,depth,[v[n] for v in boxes])
            if f<start:
                early_samples.append((int(f),rows))
                continue
            refs=[r[1] for r in rows[:6] if r and r[0] and r[2]]
            reference=np.percentile(refs,25) if refs else None
            # A person can hide two of three strips at the near jamb. Taking a
            # percentile across a foreground wall and a room behind the open
            # door would then pick empty space between those surfaces.
            near_rows=[*rows[:6],*rows[6:9],*rows[6+len(outer):9+len(outer)]]
            levels=sorted(r[1] for r in near_rows if r and r[0] and r[2])
            if len(levels)>=4:
                gaps=np.array(levels[1:])/levels[:-1]
                split=1+int(np.argmax(gaps))
                if 2<=split<=len(levels)-2 and gaps[split-1]>1.5:
                    reference=float(np.median(levels[:split]))
            observations.append((int(f),reference,rows[6:]))
    finally:
        cap.release()
    # Closed geometry is static. Let the same physical object enter through
    # the camera edge when the earlier image and whole-shot body paths agree.
    door_hits=[(f,r[0]) for f,samples in early_samples for r in samples[-3:] if r is not None]
    closed_bodies=bodies
    if door.get('swing',{}).get('toward'):
        # The closed slab exists here only before the first opening key.
        # Later bodies are tested against the animated leaf by the contact fit.
        closed_end=door['swing']['keys'][0][0]-shot['first']-1
        closed_bodies=[(fs[fs<=closed_end],joints[fs<=closed_end]) for fs,joints in bodies]
    door_clear=_wall_clear(center,axis,door['size'],closed_bodies,cameras)
    natural_door=(_first_visible(door,cameras,K,hw,start) if min(hw)>0 else start)
    if (natural_door<start and len({f for f,_ in door_hits})>=2 and
            sum(not dark for _,dark in door_hits)<=.1*len(door_hits) and door_clear):
        door['frames']=[int(shot['first']+1+natural_door),door['frames'][1]]
    walls=[]
    for side,sign in enumerate((-1,1)):
        witnessed=set();length=0.
        for i in range(len(outer)):
            strip=[(f,ref,rows[side*len(outer)+i]) for f,ref,rows in observations if rows[side*len(outer)+i] is not None]
            dark=sum(bool(sample[0]) for _,_,sample in strip)
            z=[(f,ref,sample) for f,ref,sample in strip if ref is not None and sample[1] is not None]
            if dark<max(3,.75*len(strip)) or not z:
                break
            if any(not sample[0] or not sample[2] or not .76*ref<sample[1]<1.26*ref for _,ref,sample in z):
                break
            prior=[samples[6+side*len(outer)+i] for _,samples in early_samples]
            # Explicit contrary evidence (e.g. a tall bright window) takes
            # priority even if the same strip is dark late in the shot.
            if any(r is not None and not r[0] for r in prior):
                # The last confirmed sample is a strip centre. Keep its
                # uncertain outer half clear at a newly observed window edge.
                length=max(0.,length-step/2)
                break
            witnessed.update(f for f,_,_ in z)
            length+=step
        if len(witnessed)<2 or length<1.9*step:
            continue
        location=center+axis*sign*(width+length)/2
        size=[float(length),thick*.92,height]
        if door.get('swing',{}).get('toward') and not _wall_clear(location,axis,size,bodies,cameras):
            # A thick frame permits an adjacent wall to meet its rear face.
            # Keep the solids touching and recheck the whole cast at that
            # small setback, e.g. where an entering elbow grazes the margin.
            normal=np.array([-axis[1],axis[0],0.])
            toward_room=np.sign((center-cameras[min(end-1,len(cameras)-1),:3,3])@normal)
            max_setback=.5*(thick+size[1])-.012
            for setback in (.5*max_setback,max_setback):
                behind=location+normal*toward_room*setback
                if _wall_clear(behind,axis,size,bodies,cameras):
                    location=behind
                    break
        if _wall_clear(location,axis,size,bodies,cameras):
            wing=primitive('BOX','门侧墙',location=location.tolist(),rotation=door['rotation'],size=size,
                           color=[.43,.42,.40],frames=list(door['frames']))
            if min(hw)>0:
                natural=_first_visible(wing,cameras,K,hw,start)
                if natural<start:
                    # Only carry a side wall back when it was seen before the
                    # originally scheduled cue on at least two distinct frames.
                    witnessed_frames=[f for f,samples in early_samples if any(
                        r is not None and r[0] for r in samples[6+side*len(outer):6+side*len(outer)+round(length/step)])]
                    if len(witnessed_frames)<2:
                        continue
                wing['frames'][0]=int(shot['first']+1+natural)
            wing['id']=door['id']+('-left-wall' if sign<0 else '-right-wall')
            walls.append(wing)
    return walls
