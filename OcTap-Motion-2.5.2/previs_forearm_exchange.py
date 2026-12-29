"""Separate an incoming, displaced sleeve from a cropped partner's duplicated arm observations."""
from pathlib import Path
import numpy as np


def _smooth(points, width):
    from scipy.ndimage import gaussian_filter1d
    return gaussian_filter1d(points,width,axis=0,mode='nearest')


def _fill(n,x,values):
    return np.stack([np.interp(np.arange(n),x,v) for v in np.asarray(values).T],axis=-1)


def _row(actor,folder,n,scale):
    ids=actor.get('source_person_ids') or ()
    if (len(ids)!=1 or not str(ids[0]).isdecimal() or actor.get('support')
            or set(actor.get('presence') or ())-{'cut_continuity','visible_range'}):
        return
    path=folder/('person-'+str(ids[0])+'-source-pose.npz')
    if not path.is_file():
        return
    with np.load(actor['data'],allow_pickle=False) as pose:
        ix=pose['indices']
    if len(ix)<6 or ix[-1]!=n-1 or np.any(np.diff(ix)!=1):
        return
    with np.load(path,allow_pickle=False) as pose:
        if not {'keypoints','decoded_source_frames'}.issubset(pose.files):
            return
        pts=pose['keypoints']
        ids=pose['decoded_source_frames']
    if (pts.shape!=(len(ids),17,3) or ids[0]!=0 or ids[-1]!=n-1 or not np.isfinite(pts).all()
            or np.any(np.diff(ids)<0) or np.any(np.diff(ids)>1)):
        return
    k=pts[np.searchsorted(ids,np.arange(n))].astype(float)
    k[:,:,:2]*=scale
    return int(ix[0]),actor['id'],k


def _merged(k,w):
    def same(j):
        pair=k[:,j:j+2]
        return (np.min(pair[:,:,2],axis=1)>.30)&(np.linalg.norm(pair[:,0,:2]-pair[:,1,:2],axis=1)<.045*w)
    return same(9),same(7)


def _hue(images,poses,valid):
    import cv2
    patches=[]
    for i in np.flatnonzero(valid):
        x,y=np.floor(poses[i,7:11,:2].mean(0)).astype(int)
        if x<5 or y<5 or x>=images.shape[2]-5 or y>=images.shape[1]-5:
            continue
        patch=cv2.cvtColor(images[i,y-4:y+5,x-4:x+5],cv2.COLOR_BGR2HSV).reshape(-1,3)
        patches.extend(patch[(patch[:,2]>45)&(patch[:,1]>38),0])
    if len(patches)<90:
        return
    hist=np.bincount(patches,minlength=180)
    center=int(np.argmax(sum(np.roll(hist,j) for j in range(-7,8))))
    delta=abs(np.array(patches,int)-center)
    if np.mean(np.minimum(delta,180-delta)<14)<.64:
        return
    return center


def _evidence(images,body,peer,start,fps):
    if __package__:
        from . import previs_cropped_sleeve as sleeve
    else:
        import previs_cropped_sleeve as sleeve
    n,h,w=images.shape[:3]
    time=np.arange(n)
    wrist,elbow=_merged(body,w)
    tone=_hue(images,body,wrist&(time<start))
    if tone is None:
        return
    # The same pair of wrists must have merged onto an independent long,
    # moving garment. A stationary stripe or two hands alone cannot trigger.
    choices=[]
    for sign in (1,-1):
        frames=images if sign>0 else images[:,:,::-1]
        p=body.copy()
        r=peer.copy()
        if sign<0:
            for pose in (p,r):
                pose[:,:,0]=w-pose[:,:,0]
                pose[:,1:]=pose[:,1:].reshape(n,8,2,3)[:,:,::-1].reshape(n,16,3)
        samples=[]
        for i,image in enumerate(frames[:start+1]):
            item=sleeve._axis_sample(image,tone)
            if not item:
                continue
            area,q,tip,axis,width=item
            dist=np.linalg.norm(tip-p[i,9:11,:2].mean(0))
            samples.append([i,*tip,*axis,width,q,float(wrist[i] and dist<.12*w)])
        if not samples:
            continue
        track=np.array(samples)
        good=(track[:,6]>.055)&(track[:,5]>.085*h)&(track[:,1]>.40*w)
        agree=good&(track[:,-1]>0)
        if good.sum()<.27*fps or agree.sum()<.18*fps:
            continue
        trust=track[agree,0].astype(int)
        if trust[0]>.40*fps or np.ptp(trust)<.22*fps:
            continue
        choices.append((sign,frames,p,r,track,good))
    if len(choices)!=1:
        return
    sign,frames,p,r,track,good=choices[0]
    left=np.flatnonzero(good)[0]
    gaps=np.flatnonzero(np.diff(track[:,0])>max(.22*fps,3))
    stop=next((i+1 for i in gaps if i>=left),len(track))
    seg=track[left:stop]
    if len(seg)<.72*fps or np.ptp(seg[:,2])<.36*h:
        return
    raised=np.median(seg[-4:,2])<.34*h
    if not raised and np.median(seg[-4:,2])<.65*h:
        return
    # A hand and forearm move through the crop and the torso follows.
    # Extrapolate only the section which has actually left the frame.
    ii=seg[:,0].astype(int)
    if ii[0]>.4*fps or ii[-1]<.28*n:
        return
    cuff=seg[:,1:3].copy()
    live=(seg[:,6]>.035)&(seg[:,1]>.39*w)
    if live.sum()<.24*fps:
        return
    peak=np.percentile(cuff[live,0],94)
    projected=~live
    cuff[projected,1]+=(peak-cuff[projected,0])*seg[projected,4]/seg[projected,3]
    cuff[projected,0]=peak
    early=np.flatnonzero(wrist & (time<ii[0]))
    keys=np.r_[early,ii]
    stroke=_fill(n,keys,np.vstack([p[early,9:11,:2].mean(1),cuff]))
    direction=_fill(n,ii,seg[:,3:5])
    end=ii[-1]
    extra=np.maximum(time-end,0)
    stroke[:,1]+=np.minimum(extra,.32*fps)*h/(.36*fps)*(-.52 if raised else .78)
    if raised:
        # Follow the last exposed sleeve column when the hand has gone
        # through the upper edge. Continuing at peak reach crosses the face.
        trace=[(end,float(stroke[end,0]))]
        for i in range(end+1,n):
            seen=sleeve._axis_sample(frames[i],tone)
            if seen and seen[2][1]<.18*h:
                trace.append((i,min(trace[-1][1],seen[2][0]+.03*w)))
        if len(trace)>.21*fps:
            x=np.array(trace)
            slope=np.median(np.diff(x[:,1])/np.diff(x[:,0]))
            stroke[end:,0]=np.interp(time[end:],x[:,0],x[:,1])+np.maximum(0,time[end:]-x[-1,0])*slope
            stroke[end:,1]=cuff[-1,1]-.28*h*np.minimum(1.,extra[end:]/(.53*fps))
    stroke=_smooth(stroke,.07*fps)
    direction=_smooth(direction,.13*fps)
    # Track the separate face behind the passing sleeve. Never let one
    # mislabelled ear drag the rear head onto the incoming shoulder.
    def face(points):
        ear=points[:,3:5]
        width=ear[:,0,0]-ear[:,1,0]
        valid=(ear[:,:,2].min(1)>.34)&(width>.18*h)&(width<.62*h)
        return ear[:,:,:2].mean(1),width,valid
    eyes,span,live=face(p)
    alternate,alt_width,valid=face(r)
    if np.sum(live&(time<start))<.34*fps:
        return
    width=np.median(span[live&(time<start)])
    live &= abs(span-width)<.31*width
    replace=valid&(time>=start)&(abs(alt_width-width)<.32*width)&(r[:,0,2]>.55)
    if np.sum(replace)>.18*fps:
        same=np.linalg.norm(r[replace,0,:2]-p[replace,0,:2],axis=1)<.09*w
        if same.mean()<.60:
            return
        eyes[replace]=alternate[replace]
        live|=replace
    if live.sum()<.36*n or np.max(np.diff(np.r_[0,time[live],n]))>1.1*fps:
        return
    behind=_smooth(_fill(n,time[live],eyes[live]),fps*.095)
    # Re-entry comes from the same crop as the sleeve. Use the actual
    # trailing head or the broad shoulder patch, not another wrist.
    if raised:
        visible=(r[:,0,2]>.36)&(r[:,0,0]<.18*w)&(time>=start)
        if visible.sum()<.26*fps:
            return
        late=_fill(n,time[visible],r[visible,0,:2])+[-.73*width,0]
        onset=max(0,start-round(.92*fps))
        mix=np.clip((time-onset)/max(1,start-onset),0.,1.)
        near=np.stack([-.40*width+mix*(late[:,0]+.40*width),late[:,1]],axis=1)
    else:
        trace=[]
        for i in range(end+1,n):
            mask=sleeve._mask_and_band(frames[i],tone)
            ys,xs=np.where(mask[int(.69*h):])
            if len(xs)>.022*h*w and np.ptp(xs)>.25*w:
                trace.append((i,np.median(xs)))
        if len(trace)<.30*fps or trace[-1][1]-trace[0][1]<.23*w or replace.sum()<.20*fps:
            return
        trace=[r for r in trace if r[0]>end+.46*fps]
        if len(trace)<.26*fps:
            return
        first=max(end+1,trace[0][0]-round(.42*fps))
        trail=np.array([(first,-.51*width),*trace])
        near=np.stack([np.interp(time,trail[:,0],trail[:,1]),behind[:,1]],axis=1)
    near=_smooth(near,.11*fps)

    # Locate the other wrist independently of the merged span. A hand
    # aligned with the cloth is not the receiver's unless the wrist
    # shifts away from the moving cuff and has its own tracked position.
    guard=p[:,9]
    distance=stroke[:,0]-guard[:,0]
    axis_y=stroke[:,1]-distance*direction[:,1]/direction[:,0]
    visible=(guard[:,2]>.40)&(distance>.065*w)&(guard[:,0]>.08*w)&(abs(guard[:,1]-axis_y)<.32*h)
    if visible.sum()<.22*fps:
        return
    ix=time[visible]
    alpha=np.interp(time,ix,guard[visible,0]/stroke[visible,0].clip(1.))
    contact=_fill(n,ix,guard[visible,:2])
    weight=np.clip(1.-np.min(abs(time[:,None]-ix),axis=1)/(.45*fps),0.,1.)
    contact[:,0]=alpha*stroke[:,0]
    axis_y=stroke[:,1]-(stroke[:,0]-contact[:,0])*direction[:,1]/direction[:,0]
    contact[:,1]=axis_y-.07*h+weight*.67*(contact[:,1]-axis_y+.07*h)
    catch=_smooth(contact,.15*fps)
    # A second independent edge hand sometimes follows at face height.
    spare=None
    if not raised:
        free=r[:,10]
        signal=(free[:,2]>.41)&(time>=start)&(free[:,0]<.12*w)&(abs(free[:,1]-behind[:,1])<.36*h)
        if signal.sum()>=max(3,.11*fps) and signal[-1]:
            first=int(time[signal][0])
            spare=dict(first=first,xy=_fill(n,time[signal],free[signal,:2]).round(3).tolist())
    return dict(catch=catch.round(3).tolist(),spare=spare,sign=sign,tone=tone,raised=bool(raised),width=round(float(width),2),
                size=[w,h],last=int(end),measured=int(live.sum()),peak=round(float(peak),2),
                cuff=stroke.round(3).tolist(),line=direction.round(5).tolist(),
                front=near.round(3).tolist(),back=behind.round(3).tolist())


def observe(shot,data,cancel):
    n=shot['end']-shot['first']
    fps=data['fps']
    if (len(shot.get('actors',()))!=2 or not 1.3*fps<n<4.2*fps
            or any(shot.get(k) for k in ('vehicle_view','contact_groups','held_props','detail_view',
                                       'continuity_fragments','partial_report','paired_head_framing','floor_motion'))
            or not shot.get('camera')):
        return
    w=320
    h=round(w*data['height']/data['width'])
    folder=Path(shot['camera']).parents[1]
    scale=np.array([w/data['width'],h/data['height']])
    rows=[_row(a,folder,n,scale) for a in shot['actors']]
    if not all(rows):
        return
    (i,a,p),(j,b,r)=sorted(rows,key=lambda row:row[0])
    if i!=0 or not .52*n<j<.89*n or a==b:
        return
    wrists,elbows=_merged(p[:j],w)
    if (wrists.sum()<.32*fps or (wrists&elbows).sum()<.15*fps
            or (p[:,13:,2].max(1)>.55).mean()>.15):
        return
    import cv2
    images=[]
    cap=cv2.VideoCapture(str(folder/'input.mp4'),cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,1])
    try:
        for t in range(n):
            if not t%6:
                cancel()
            ok,frame=cap.read()
            if not ok:
                return
            images.append(cv2.resize(frame,(w,h),interpolation=cv2.INTER_AREA))
    finally:
        cap.release()
    plan=_evidence(np.array(images),p,r,j,fps)
    if plan:
        return dict(plan,receiver=a,entrant=b)


def collect(data,cancel,retake=None):
    if data.get('block_model')!='REFERENCE' or any(data.get('cast_signature') or ()):
        return
    for shot in data['shots']:
        if retake and str(shot['id'])!=str(retake):
            continue
        shot.pop('forearm_exchange',None)
        try:
            evidence=observe(shot,data,cancel)
        except (KeyError,OSError,ValueError,IndexError):
            continue
        if evidence:
            shot['forearm_exchange']=evidence

def _plant(body,floor):
    neutral=floor+.002+body.pivot[2]-min(body.skin[s+'_shin'][:,2].min() for s in ('left','right'))
    depth=max(0.,neutral-body.root[2])
    for side in ('left_','right_'):
        thigh,shin=side+'thigh',side+'shin'
        hip=body.point(thigh)
        span=np.linalg.norm(body.rest[thigh]-body.rest[shin])+np.linalg.norm(body.rest[shin]-body.ends[shin])
        body.move([0.,0.,min(0.,floor+span-.012-hip[2])])
    for side in ('left_','right_'):
        thigh,shin=side+'thigh',side+'shin'
        outward=body.basis[:,0]*(1 if side=='left_' else -1)
        hip=body.point(thigh)
        crouch=np.clip((floor+span-.012-hip[2])/.12,0.,1.)
        toe=hip+.053*outward+.21*crouch*body.basis[:,1]
        toe[2]=floor+.02
        for _ in range(3):
            body.limb(side,True,toe,hip-.38*body.basis[:,1])
            toe[2]+=floor+.002-body.shapes[shin][:,2].min()
    # Do not invent a squat to follow small vertical crop noise.
    weight=np.clip((depth-.032)/.115,0.,1.)
    weight=weight*weight*(3.-2.*weight)
    lowest=np.inf
    for side in ('left_','right_'):
        thigh,shin=side+'thigh',side+'shin'
        from . import previs_acro_support as ac
        foot=side+'foot'
        rest=body.rest[foot]-body.rest[shin]
        thigh_axis=body.rest[shin]-body.rest[thigh]
        relaxed=ac._unit(thigh_axis)*.53+ac._unit(rest)*.47
        neutral_shin=body.basis@ac._axes(relaxed,np.array([0.,1.,0.]))@ac._axes(rest,np.array([0.,1.,0.])).T
        for name in (thigh,shin):
            rest_pose=body.basis if name==thigh else neutral_shin
            u,_,v=np.linalg.svd((1.-weight)*rest_pose+weight*body.parts[name])
            body.parts[name]=u@v
        knee=body.point(thigh)+body.parts[thigh]@(body.rest[shin]-body.rest[thigh])
        sole=knee+(body.skin[shin]-body.rest[shin])@body.parts[shin].T
        lowest=min(lowest,sole[:,2].min())
    body.move([0.,0.,floor+.002-lowest])


def _flexion(body,side):
    # Align the elbow bend plane with the upper arm's anatomical front.
    # Rotation around the humerus does not move the elbow or the wrist.
    from . import previs_acro_support as ac
    a,b=side+'upper_arm',side+'forearm'
    rest=body.rest[b]-body.rest[a]
    elbow=body.parts[a]@rest
    axis=ac._unit(elbow)
    hand=body.parts[b]@(body.ends[b]-body.rest[b])
    forward=hand-axis*(axis@hand)
    if np.linalg.norm(forward)>.018:
        body.parts[a]=ac._axes(axis,ac._unit(forward))@ac._axes(rest,np.array([0.,-1.,0.])).T

def _poses(scene,frames,cam,bodies,plan,fps,floor):
    from . import previs_acro_support as ac
    w,h=plan['size']
    sign=plan['sign']
    lead='left_' if sign>0 else 'right_'
    incoming='right_' if sign>0 else 'left_'
    last=plan['last']
    result=[[],[]]
    near,far=bodies
    centers=[(body.skin['head'].max(0)+body.skin['head'].min(0))*.5-body.pivot for body in bodies]
    for i,f in enumerate(frames):
        scene.frame_set(f)
        if scene.camera!=cam or cam.data.type!='PERSP' or abs(cam.matrix_world[2][2])>.23:
            return
        c=np.asarray(cam.matrix_world)
        focal=w*cam.data.lens/cam.data.sensor_width
        if not .55*w<focal<2.8*w:
            return
        right=ac._unit(c[:3,0]*[1.,1.,0.])
        up=np.array([0.,0.,1.])
        away=np.cross(up,right)
        axis=sign*right
        def point(xy,z):
            return c[:3,3]+c[:3,:3]@[(xy[0]-w*.5)*sign*z/focal,(h*.5-xy[1])*z/focal,-z]
        def orientation(angle):
            return np.stack([np.cos(angle)*right+sign*np.sin(angle)*away,
                             np.cos(angle)*away-sign*np.sin(angle)*right,up],axis=1)
        def ease(v):
            t=np.clip(v,0.,1.)
            return t*t*(3.-2.*t)
        cuff=np.array(plan['cuff'][i])
        dx,dy=plan['line'][i]
        z=focal*.67/(plan['peak']+.12*w)
        zback=z+.59
        basis=orientation(np.pi-.60)
        release=ease((i-last+.10*fps)/(.60*fps))
        mix=.91*ease((i-last+.94*fps)/(1.20*fps)) if plan['raised'] else release
        tip=point(cuff,z)
        shoulder=tip-.692*(dx*axis-dy*up)-.05*away
        anchor=shoulder-basis@(near.rest[incoming+'upper_arm']-near.pivot)
        entry=point(plan['front'][i],z)-basis@centers[0]
        if not plan['raised']:
            anchor+=ease((i-last+.2*fps)/(.41*fps))*up*((entry-anchor)@up)
        near.place(anchor+(entry-anchor)*mix,basis)
        if plan['raised'] and near.shoulder_fk:
            # A raised sleeve lifts the shoulder with the arm. Keep the collar
            # at its actual length while the torso stays below the cuff.
            angle=.27*mix
            a,b=np.cos(angle),np.sin(angle)*sign
            near.parts[incoming+'shoulder']=basis@np.array([[a,0.,b],[0.,1.,0.],[-b,0.,a]])
        basis=orientation(-1.13+.52*ease((i-last+.82*fps)/(.91*fps)))
        back=point(plan['back'][i],zback)
        far.place(back-basis@centers[1],basis)
        gaze=np.arctan2(plan['front'][i][0]-plan['back'][i][0],focal*.55/zback)
        far.parts['head']=orientation(np.clip(gaze,-.91,.91))
        for k,body in enumerate(bodies):
            _plant(body,floor)
            for side in ('left_','right_'):
                start=body.point(side+'upper_arm')
                outward=body.basis[:,0]*(1 if side=='left_' else -1)
                if k==0 and side==incoming:
                    goal=tip
                    if not plan['raised']:
                        goal=goal*(1.-release)+release*(start+.19*outward-.62*up+.13*away)
                    bend=start+.20*outward-.12*up-.12*away
                    if plan['raised']:
                        target=start+.10*axis+.35*up-.29*away
                        bend+=mix*(target-bend)
                elif k==1 and side==lead:
                    contact=plan['catch'][i]
                    goal=point(contact,z+.236)
                    goal+=min(0.,-.21-(goal-start)@basis[:,1])*basis[:,1]
                    goal+=max(0.,-.485-(goal-start)@axis)*axis
                    goal+=max(0.,z+.151-(goal-c[:3,3])@away)*away
                    if not plan['raised']:
                        goal=goal*(1.-release)+release*(start+.29*axis-.55*up-.044*away)
                    bend=start+.24*axis-.43*away+.12*up
                else:
                    goal=start+.09*outward-.60*up-.17*body.basis[:,1]
                    bend=start+.34*outward-.22*up
                    if k==1 and plan['spare']:
                        hand=plan['spare']
                        weight=ease((i-hand['first']+.75*fps)/(.82*fps))
                        edge=point(hand['xy'][i]+np.array([.03*w,-.04*h]),zback-.28)
                        goal+=weight*(edge-goal)
                        bend-=weight*.18*away
                body.limb(side,False,goal,bend)
                if k==1:
                    _flexion(body,side)
            result[k].append(body.result())
    # Smooth only FK rotations, with a compact, symmetric window, returning
    # each mean to SO(3). Neither the stock lengths nor the camera are keyed.
    radius=max(2,round(fps*.21))
    for k,track in enumerate(result):
        weights=np.exp(-.5*(np.arange(-radius,radius+1)/((.068 if k==0 else .102)*fps))**2)
        for name in ('left_upper_arm','right_upper_arm','left_forearm','right_forearm'):
            motion=np.stack([r[name] for _,r in track])
            samples=np.pad(motion,((radius,radius),(0,0),(0,0)),mode='edge')
            smoothed=np.stack([np.average(samples[i:i+len(weights)],axis=0,weights=weights) for i in range(len(track))])
            u,_,v=np.linalg.svd(smoothed)
            if np.any(np.linalg.det(u@v)<0):
                return
            for (_,rotations),rot in zip(track,u@v):
                rotations[name]=rot
    return result


def _apply(scene,cam,rigs,frames,plan,fps,clear,blockout):
    from contextlib import ExitStack
    from . import previs_acro_support as ac
    from .compat import action_curves
    from .previs_scene import _visibility
    from .previs_finish_ground import _GroundActionTrials
    near,far=rigs
    meshes=[obj for obj in near.children if obj.type=='MESH']
    if len(meshes)!=1 or len(near.children)!=1:
        return
    with ExitStack() as stack:
        trials=[]
        for obj in [*rigs,meshes[0]]:
            if not obj.animation_data or not obj.animation_data.action:
                return
            bones=list(obj.pose.bones) if obj.type=='ARMATURE' else []
            trial=stack.enter_context(_GroundActionTrials(scene,obj,bones))
            action=trial.copy(trial.original)
            trial.bind(action)
            trials.append((trial,action))
            if obj==far:
                continue
            curves=[c for c in action_curves(action,obj.animation_data.action_slot)
                    if c.data_path in ('hide_viewport','hide_render')]
            if len(curves)!=2 or any(p.co.y<.5 for c in curves for p in c.keyframe_points):
                return
            for c in curves:
                for p in reversed(list(c.keyframe_points)):
                    if frames[0]-1<=p.co.x<=frames[-1]+1:
                        c.keyframe_points.remove(p,fast=True)
                c.update()
            _visibility([obj],frames[0],frames[-1]+1)
        scene.frame_set(frames[0])
        geometry=[ac._geometry(rig) for rig in rigs]
        if not all(geometry):
            return
        from .previs_finish_ground import _floor
        surface=_floor(scene,near.get('octap_previs_shot_id'),blockout)
        floor=surface.at(np.asarray([tuple(far.matrix_world@far.pose.bones['hips'].head)]))[0]
        if not np.isfinite(floor):
            return
        poses=_poses(scene,frames,cam,[g[0] for g in geometry],plan,fps,floor)
        if not poses:
            return
        for rig,keys in zip(rigs,poses):
            if not ac._bind(scene,rig,keys,frames,group='前景手臂格挡'):
                return
        if not clear():
            return
        for trial,action in trials:
            trial.commit(action)
        return True


def install(scene,data,retake=None):
    import bpy
    from . import previs_finish_collision
    from .previs_acceptance import current_cast
    from .previs_prop_scene import _locked
    from .storage import read_json
    blockout=read_json(data['blockout'],{}) or {}
    initial=scene.frame_current
    changed=[]
    cast=current_cast(scene,data)
    try:
        for shot in data['shots']:
            plan=shot.get('forearm_exchange')
            if not plan or retake and str(shot['id'])!=str(retake):
                continue
            rows=[r for r in cast if r[2] is shot]
            rigs={r[3]['id']:r[1] for r in rows}
            if (len(rows)!=2 or set(rigs)!={plan['entrant'],plan['receiver']}
                    or any(_locked(r) or r.parent or r.constraints
                           or r.get('octap_block_preset')!='REFERENCE' or r.get('octap_custom_character')
                           for r in rigs.values())):
                continue
            frames=list(range(shot['first']+1,shot['end']+1))
            def clear():
                report=previs_finish_collision.scan(bpy.context,rows,dict(data,shots=[shot])).get(str(shot['id']))
                return report and not report.get('contacts') and not report.get('unmeasured')
            if _apply(scene,rows[0][0],[rigs[plan['entrant']],rigs[plan['receiver']]],frames,plan,data['fps'],clear,blockout):
                changed.append(shot['id'])
    finally:
        scene.frame_set(initial)
    return changed
