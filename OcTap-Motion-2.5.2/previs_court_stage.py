"""Measured court replay. Require two semantic votes and a persistent painted rectangle."""
from pathlib import Path
import numpy as np


def _lane(image):
    import cv2
    h,w=image.shape[:2]
    view=cv2.resize(image,(640,360))
    hue,s,v=cv2.split(cv2.cvtColor(view,cv2.COLOR_BGR2HSV))
    ok=(s>91)&(v>58)
    ok[:76]=False
    ok[269:]=False
    hist=np.bincount((hue[ok]//9).astype(int),minlength=20)
    if hist.max()<.019*ok.size:
        return
    ok &= np.abs(hue.astype(float)-hist.argmax()*9-4)<11
    mask=cv2.morphologyEx(ok.astype(np.uint8),cv2.MORPH_CLOSE,np.ones((7,9),np.uint8))
    contours,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return
    hull=cv2.convexHull(max(contours,key=cv2.contourArea))
    corners=cv2.approxPolyDP(hull,.04*cv2.arcLength(hull,True),True)[:,0,:]
    if len(corners)!=4 or not .022*mask.size<cv2.contourArea(hull)<.14*mask.size:
        return
    return _quad(corners,w,h)


def _quad(corners,w,h):
    corners=corners[np.argsort(corners[:,1])]
    far,near=[r[np.argsort(r[:,0])] for r in np.split(corners,2)]
    a,b=far[1]-far[0],near[1]-near[0]
    if not (95<a[0]<305 and a[0]*.97<b[0]<a[0]*1.39 and
            abs(a[1]-b[1])<.08*a[0] and .15<(near[:,1]-far[:,1]).mean()/a[0]<.54):
        return
    return np.vstack((far,near))*[w/640,h/360]


def _jersey(im,box):
    import cv2
    x,y,u,v=box[:4]
    h,w=v-y,u-x
    roi=im[int(y+.25*h):int(y+.59*h),int(x+.35*w):int(x+.65*w)]
    if not roi.size:
        return .5
    gray=cv2.cvtColor(roi,cv2.COLOR_BGR2GRAY)
    m=np.median(gray)
    return float(np.clip((m-55)/100.,0.,1.))


def _tracks(obs,h,fps):
    from scipy.optimize import linear_sum_assignment
    tracks=[]
    for t,hits in sorted(obs.items()):
        hits=np.asarray(hits)
        if not len(hits):
            continue
        active=[tr for tr in tracks if t-tr[-1][0]<=.84*fps]
        cost=np.full((len(active),len(hits)),1.e3)
        for i,tr in enumerate(active):
            ar=np.asarray(tr)
            gap=t-ar[-1,0]
            speed=np.zeros(2)
            if len(tr)>1:
                front=ar[max(0,len(tr)-4)]
                speed=(ar[-1,1:3]-front[1:3])/(ar[-1,0]-front[0])
            forecast=ar[-1,1:3]+speed*min(gap,.48*fps)
            dist=np.linalg.norm((hits[:,:2]-forecast)*[1.,1.45],axis=1)/h
            step=.036+.020*gap*30/fps
            team=np.median(ar[:,4])
            clash=abs(team-hits[:,3])
            size=abs(np.log(hits[:,2]/ar[-1,3]))
            costs=dist/step+.54*clash+.52*size+.19*gap/fps
            cost[i]=np.where((dist<step)&(costs<1.08),costs,100.)
        todo=set(range(len(hits)))
        for i,j in zip(*linear_sum_assignment(cost)):
            if cost[i,j]<1.08:
                active[i].append([t,*hits[j]])
                todo.discard(j)
        for j in sorted(todo):
            tracks.append([[t,*hits[j]]])
    return [np.asarray(t) for t in tracks if len(t)>=3]


def _hits(im,raw,lane,h):
    base=lane[:2,1].mean()
    scale=lane[3,0]-lane[2,0]
    rows=[]
    for r in raw:
        x,y,u,v,conf=r[:5]
        size=v-y
        if not (.215*scale<size<.56*scale and v>base-.155*scale and v<h*.95 and .15<(u-x)/size<1.3):
            continue
        import cv2
        roi=im[max(0,int(v-.13*size)):int(v+.04*size),max(0,int(x)):int(u)]
        if not roi.size:
            continue
        hue,sat,val=cv2.split(cv2.cvtColor(roi,cv2.COLOR_BGR2HSV))
        hist=np.bincount(hue[(sat>132)&(val>145)]//15,minlength=12)
        patch=int(hist.argmax()) if hist.max()>.012*roi.shape[0]*roi.shape[1] else -1
        rows.append([.5*(x+u),v,size,_jersey(im,r),conf,patch])
    return rows


def _native_window(member,tick,xy,fps):
    """Contiguous source support only. A recycled track ID is not a pose witness."""
    boxes=member['boxes'][tick]
    d=np.hypot(.5*(boxes[:,0]+boxes[:,2])-xy[:,0],boxes[:,3]-xy[:,1])
    matched=(member['valid'][tick].astype(bool) & (d<.35*(boxes[:,3]-boxes[:,1]))
             & (tick>=member['first']) & (tick<=member['last']))
    valid=tick[matched]
    if len(valid)<3:
        return
    # Bridge one missed detection, never an extended crossover.
    best=max(np.split(valid,np.flatnonzero(np.diff(valid)>.23*fps)+1),key=len)
    if len(best)>=3:
        return int(best[0]),int(best[-1])


def _assemble(shot,members,w,h,fps,observations,lanes):
    from scipy.optimize import linear_sum_assignment
    from scipy.ndimage import gaussian_filter1d,median_filter
    tracks=_tracks(observations,h,fps)
    if len(lanes)<6 or len(tracks)<7:
        return
    # Nearby fragments of one uniform may be joined across an occlusion
    # only if there is no competing contemporary track of the same team.
    end=shot['end']-shot['first']-1
    lane=np.median(list(lanes.values()),axis=0)
    base=lane[:2,1].mean()
    span=lane[3,0]-lane[2,0]
    tracks=[tr for tr in tracks if len(tr)>=4 and np.median(tr[:,2])>base-.19*span]
    def side(tr):
        return float(np.median(tr[:,4]))
    for a in tracks:
        if not len(a):
            continue
        candidates=[]
        for j,b in enumerate(tracks):
            if not len(b) or abs(side(a)-side(b))>.28:
                continue
            gap=b[0,0]-a[-1,0]
            if 0<gap<1.23*fps and len(b)>5:
                dist=np.linalg.norm((a[-1,1:3]-b[0,1:3])*[1.,1.38])
                if dist<.13*h+.009*h*gap:
                    candidates.append((dist/gap,j))
        if len(candidates)==1:
            j=candidates[0][1]
            i=next(k for k,tr in enumerate(tracks) if tr is a)
            tracks[i]=np.concatenate((a,tracks[j]))
            tracks[j]=[]
    tracks=sorted([tr for tr in tracks if len(tr)>=6],key=lambda m:-len(m))
    # Check ambiguous shirt matches against repeated independent footwear
    # evidence on both sides of a crossing. Never exchange on colour alone.
    def mark(rows):
        codes=rows[:,6].astype(int)
        hist=np.bincount(codes[codes>=0],minlength=12)
        return int(hist.argmax()) if hist.max()>=max(4,len(rows)*.48) else None
    for i,tr in enumerate(tracks):
        for j in range(i+1,len(tracks)):
            peer=tracks[j]
            if abs(side(peer)-side(tr))>.17:
                continue
            shared=np.intersect1d(tr[:,0],peer[:,0])
            if len(shared)<9:
                continue
            best=None
            for tick in shared:
                left,right=tr[tr[:,0]<=tick],tr[tr[:,0]>tick]
                x,y=peer[peer[:,0]<=tick],peer[peer[:,0]>tick]
                if min(map(len,(left,right,x,y)))<5:
                    continue
                ab,cd=mark(left),mark(right)
                ef,gh=mark(x),mark(y)
                if not ((ab is not None and ab==gh and ab not in (ef,cd)) or
                        (ef is not None and ef==cd and ef not in (ab,gh))):
                    continue
                dist=max(np.linalg.norm(left[-1,1:3]-y[0,1:3]),np.linalg.norm(x[-1,1:3]-right[0,1:3]))
                if dist<.155*h and (best is None or dist<best[0]):
                    best=(dist,np.concatenate((left,y)),np.concatenate((x,right)))
            if best:
                tracks[i],tracks[j]=best[1:]
                break
    if not (7<=len(tracks)<=len(members)):
        return
    # Associate an entire performer, including both sides of a crossing,
    # to one stock armature. Never clone an actor to fill a numeric quota.
    mat=np.zeros((len(tracks),len(members)))
    for i,tr in enumerate(tracks):
        for j,r in enumerate(members):
            idx=tr[:,0].astype(int)
            boxes=r['boxes'][idx]
            dist=np.hypot(.5*(boxes[:,0]+boxes[:,2])-tr[:,1],boxes[:,3]-tr[:,2])
            votes=np.maximum(0.,1.-dist/(tr[:,3]*.65))*r['valid'][idx]
            mat[i,j]=votes.sum()+votes[:4].sum()*1.5
    assignment=dict(zip(*linear_sum_assignment(-mat)))
    plans=[]
    for i,tr in enumerate(tracks):
        r=members[assignment[i]]
        t=tr[:,0].astype(int)
        lo,hi=int(t[0]),int(t[-1])
        # A stationary border official is distinct from either kit.
        xy=tr[:,1:3].copy()
        official=(np.ptp(xy[:,0])<.11*w and np.median(xy[:,0])<.12*w) or np.median(xy[:,1])>.72*h
        if 0<lo<.16*fps:lo=0
        if end-hi<.34*fps:hi=end
        if not official and hi<end and .12*w<xy[-1,0]<.90*w:
            hi=min(end,hi+round(.28*fps))
        if not official and lo>.35*fps and .12*w<xy[0,0]<.9*w:
            lo=max(0,lo-round(.23*fps))
        if mat[i,assignment[i]]<.90 and (len(t)<7 or tr[:,5].mean()<.38 or np.ptp(xy[:,0])<.13*w):
            continue
        team='official' if official else ('light' if side(tr)>.53 else 'dark')
        tick=np.asarray(sorted(set(range(lo,hi+1,max(1,round(fps/10))))|{hi}))
        poses=tr[:,7:].reshape(len(tr),17,3)
        # Replace any one-frame source flash by its supported neighbourhood.
        tick_xy=[]
        for dim in range(2):
            v=np.interp(tick,t,xy[:,dim])
            bound=median_filter(v,3,mode='nearest')
            tick_xy.append(gaussian_filter1d(np.clip(v,bound-h*.026,bound+h*.026),.73))
        sm=np.transpose(tick_xy)
        body=np.empty((len(tick),17,3))
        for k in range(17):
            known=poses[:,k,2]>.36
            if not known.any():
                body[:,k]=0.
                continue
            for dim in range(2):
                rel=(poses[:,k,dim]-xy[:,dim])/tr[:,3]
                body[:,k,dim]=sm[:,dim]+gaussian_filter1d(np.interp(tick,t[known],rel[known]),.68)*np.interp(tick,t,tr[:,3])
            age=abs(tick[:,None]-t[known][None,:]).min(1)
            body[:,k,2]=np.interp(tick,t,poses[:,k,2])*np.clip(1.-age/(.46*fps),0.,1.)
        samples=[dict(frame=int(shot['first']+fr+1),xy=pt.round(2).tolist(),pose=j.round(3).tolist()) for fr,pt,j in zip(tick,sm,body)]
        plan=dict(segment=r['segment'],team=team,source_tracks=r['tracks'],votes=round(float(mat[i,assignment[i]]),2),
                  confirmed=len(tr),samples=samples)
        native=_native_window(r,tick,sm,fps)
        if native:
            plan['native']=[shot['first']+t0+1 for t0 in native]
        plans.append(plan)
    if min(sum(q['team']==group for q in plans) for group in ('light','dark'))<3:
        return
    times=np.array(sorted(lanes))
    geometry=np.array([lanes[k] for k in times])
    keys=gaussian_filter1d(median_filter(geometry,(5,1,1),mode='nearest'),1.9,axis=0)
    shot['stage_roles']['court']=dict(plans=plans,lane=[[int(t+shot['first']+1),*p.round(2).ravel().tolist()]for t,p in zip(times,keys)])


def prepare(shot,members,w,h,fps,info=None,cancel=lambda:None):
    facts=(info or {}).get('facts') or {}
    if fps and 4<=shot['end']-shot['first']<=.76*fps:
        if __package__:
            from . import previs_court_insert
        else:
            import previs_court_insert
        return previs_court_insert.prepare(shot,members,w,h,facts,cancel)
    if (shot.get('stage_roles',{}).get('kind')!='unknown' or len(members)<7 or
            len(members)!=len(shot.get('actors',())) or not fps or
            shot['end']-shot['first']<=.76*fps or
            sum(r.get('leg',0.)>.42 for r in members)<6):
        return
    for evidence in (facts,facts.get('video_check') or {}):
        text=str((evidence.get('layout') or {}).get('landmarks',())).lower()
        if 'basketball court' not in text and '篮球场' not in text:
            return
    if not shot.get('pose_observations'):
        return
    try:
        import cv2
        if __package__:
            from .runtime import runtime_root
        else:
            from runtime import runtime_root
        folder=Path(shot['pose_observations']).parents[1]
        video=folder/'input.mp4'
        weights=runtime_root()/'models/checkpoints'
        detector=weights/'yolo/yolov8x.pt'
        pose=weights/'rtmpose/rtmpose-m.onnx'
        if not (video.is_file() and detector.is_file() and pose.is_file()):
            return
        n=shot['end']-shot['first']
        # Budget by observations. A long hold can still establish a court.
        frames=range(0,n,max(1,round(fps/10),(n+179)//180))
        lanes={}
        cap=cv2.VideoCapture(str(video))
        try:
            for i in range(n):
                if not cap.grab():
                    return
                if i in frames:
                    cancel()
                    ok,im=cap.retrieve()
                    if not ok:
                        return
                    lane=_lane(im)
                    if lane is not None:
                        lanes[i]=lane
        finally:
            cap.release()
        if len(lanes)<max(6,len(frames)*.68):
            return
        from ultralytics import YOLO
        from rtmlib import RTMPose
        body=RTMPose(str(pose),device='cpu')
        model=YOLO(str(detector))
        observations={}
        cap=cv2.VideoCapture(str(video))
        try:
            for i in range(n):
                if not cap.grab():
                    return
                if i not in frames:
                    continue
                cancel()
                ok,im=cap.retrieve()
                if not ok:
                    return
                out=model.predict(im,classes=[0],imgsz=960,device='cpu',conf=.22,iou=.5,verbose=False)[0]
                rows=out.boxes.data.cpu().numpy()
                lane=lanes[min(lanes,key=lambda t:abs(t-i))]
                raw=[r for r in rows if _hits(im,[r],lane,h)]
                hits=_hits(im,raw,lane,h)
                if hits:
                    xy,score=body(im,bboxes=[r[:4].tolist()for r in raw])
                    for dest,kp,q in zip(hits,xy,score):
                        dest.extend(np.c_[kp,q].ravel())
                observations[i]=hits
        finally:
            cap.release()
        _assemble(shot,members,w,h,fps,observations,lanes)
        if shot['stage_roles'].get('court'):
            shot['stage_roles']['court']['surrounds']=list((facts.get('layout') or {}).get('landmarks',()))
    except (ImportError,FileNotFoundError,KeyError,IndexError,ValueError):
        return

def _camera(scene,cam,w,h,lane,floor):
    from mathutils import Quaternion, Vector
    from .previs_stage_scene import _ray
    import bpy
    cam.animation_data_clear()
    cam.data.animation_data_clear()
    anim=cam.animation_data_create()
    anim.action=bpy.data.actions.new(cam.name+' · 球场机位')
    if hasattr(anim.action,'slots'):
        anim.action_slot=anim.action.slots.new(id_type='OBJECT',name=cam.name)
    cam.location=(0.,0.,0.)
    cam.rotation_mode='QUATERNION'
    cam.delta_location=(0.,0.,0.)
    cam.delta_rotation_quaternion=Quaternion()
    cam.data.clip_start=max(.28,cam.data.clip_start)
    cam.data.lens=cam.data.sensor_width*1.29
    cam.data.shift_x=cam.data.shift_y=0.
    rows=np.asarray(lane)
    quad=rows[:,1:].reshape(-1,4,2)
    span=np.median(quad[:,1]-quad[:,0],axis=0)
    near=np.median(quad[:,2]-quad[:,0],axis=0)
    pitch=np.arcsin(np.clip((near[1]-near[0]*span[1]/span[0])/span[0]*1.10,.25,.46))
    cam.rotation_quaternion=Quaternion((1.,0.,0.),np.pi*.5-float(pitch))
    scene.frame_set(scene.frame_current)
    anchor=Vector((0.,20.,floor))
    spans=[]
    for f,pts in zip(rows[:,0],quad):
        rays=[_ray(scene,cam,x/w,y/h) for x,y in pts]
        units=[r/(-min(-.08,r.z)) for r in rays]
        d=5.79*2./((units[1]-units[0]).length+(units[3]-units[2]).length)
        spans.append([f,*(anchor-sum(units,Vector((0.,0.,0.)))*(.25*d))])
    from .previs_stage_scene import _curves,_simple_keys
    for i in _simple_keys(spans,.024):
        f,*pos=spans[i]
        cam.location=pos
        cam.keyframe_insert('location',frame=float(f),group='场地跟随')
    for c in _curves(cam):
        for p in c.keyframe_points:
            p.interpolation='LINEAR'
    scene.frame_set(int(rows[len(rows)//2,0]))
    points=[]
    for x,y in quad[len(rows)//2]:
        ray=_ray(scene,cam,x/w,y/h)
        p=cam.matrix_world.translation
        points.append(p+ray*((floor-p.z)/ray.z))
    u=((points[1]-points[0])+(points[3]-points[2])).normalized()
    if np.median(quad[:,:,0])<w*.5:
        u=-u
    return anchor,u


def _paint(scene,shot,floor,anchor,u):
    import bpy
    from .previs_scene import _visibility
    from mathutils import Vector
    from .compat import solid_material
    v=Vector((-u.y,u.x,0.))
    def tile(name,color,rings,z):
        verts=[];faces=[]
        for strip in rings:
            for p in strip:
                base=len(verts)
                verts.extend(tuple(anchor+u*x+v*y+Vector((0,0,z)))for x,y in p)
                faces.append(tuple(range(base,base+len(p))))
        mesh=bpy.data.meshes.new(name)
        mesh.from_pydata(verts,[],faces)
        mesh.update()
        obj=bpy.data.objects.new(name,mesh)
        scene.collection.objects.link(obj)
        obj['octap_previs_shot_id']=str(shot['id'])
        obj['octap_stage_part']='court'
        obj['octap_blockout_shot']=str(shot['id'])
        obj['octap_scene_part_kind']='court'
        _visibility([obj],shot['first']+1,shot['end']+1)
        obj.data.materials.append(solid_material(name,(*color,1.)))
    def rect(x,y,w,h):
        return [(x,y),(x+w,y),(x+w,y+h),(x,y+h)]
    def arc(x,y,r,a,b,n=40):
        def p(t,d):
            return x+d*np.cos(t),y+d*np.sin(t)
        return [[p(t,r-.024),p(t+step,r-.024),p(t+step,r+.024),p(t,r+.024)]
                for step in [(b-a)/n] for t in np.linspace(a,b,n,endpoint=False)]
    floor.data.materials.clear()
    floor.data.materials.append(solid_material('场外',(.075,.086,.115,1.)))
    tile('室内球场',(.93,.70,.46),[[rect(-24.4,-7.62,27.3,15.24)]],.003)
    tile('禁区',(.183,.09,.40),[[rect(-2.895,-2.44,5.79,4.88)]],.006)
    dark=(.052,.035,.069)
    tile('半场线',dark,[[rect(-24.4,y,27.3,.05)for y in (-7.62,7.57)],
        [rect(x,-7.62,.05,15.24)for x in (-10.76,2.87)],
        [rect(-1.23,y,4.12,.045)for y in (-6.71,6.67)],
        arc(1.32,0,7.16,1.92,4.36,64),arc(-10.76,0,1.82,0,2*np.pi)],.009)
    tile('罚球线',(.90,.78,.59),[[rect(-2.895,y,5.79,.044) for y in (-2.44,2.40)],
         [rect(-2.895,-2.44,.044,4.88)],arc(-2.895,0,1.81,0,2*np.pi),
         arc(1.32,0,1.21,np.pi/2,np.pi*1.5)],.012)


def _spread_turns(yaw,times,fps):
    # atan2 can reverse by almost pi when the shoulder span collapses.
    # Distribute the turn on both sides of the ambiguous observation.
    result=np.unwrap(yaw)
    limit=np.maximum(1.,np.diff(times))*np.deg2rad(325.)/max(1.,fps)
    if not np.any(abs(np.diff(result))>1.4*limit):
        return result
    for _ in range(32):
        delta=np.diff(result)
        excess=delta-np.clip(delta,-limit,limit)
        if np.max(abs(excess))<.002:
            break
        result[:-1]+=.45*excess
        result[1:]-=.45*excess
    return result


def _look(row,fps=30.):
    samples=row['samples']
    pts=np.array([s['xy']for s in samples])
    pose=np.array([s['pose'] for s in samples])
    torso=pose[:,5:7,:2].mean(1)-pose[:,11:13,:2].mean(1)
    size=np.median(np.maximum(12.,-torso[:,1]))
    width=pose[:,5,0]-pose[:,6,0]
    from .previs_stage_support import _blur
    lat=pose[:,0,0]-pose[:,5:7,0].mean(1)
    vel=np.diff(_blur(pts,1.3),axis=0,prepend=pts[:1])[:,0]
    yaw=np.arctan2(_blur((lat*.94+vel*.65)[:,None],1.5)[:,0],_blur(width[:,None],1.75)[:,0]*.57)
    return _spread_turns(yaw,[s['frame'] for s in samples],fps),size


def _pose(rig,row,fps=30.):
    from mathutils import Vector, Quaternion
    from .previs_stage_scene import _curves
    bones=rig.pose.bones
    # Retain the original solved keys in their supported interval. Only
    # the gaps in this player's identity need projected pose recovery.
    lo,hi=row.get('native',(1,0))
    samples=row['samples']
    if lo<=samples[0]['frame'] and hi>=samples[-1]['frame']:
        return
    targets={'hips','spine','head'} | {s+'_'+part for s in ('left','right')
                   for part in ('thigh','shin','upper_arm','forearm','foot')}
    paths={b.path_from_id('rotation_quaternion'):b.name for b in bones if b.name in targets}
    edges={}
    for c in _curves(rig):
        if c.data_path not in paths:
            continue
        name=paths[c.data_path]
        if lo<=hi:
            for frame in (lo,hi):
                edges.setdefault((name,frame),[1.,0.,0.,0.])[c.array_index]=c.evaluate(frame)
        points=c.keyframe_points
        for i in reversed(range(len(points))):
            if not lo<=points[i].co.x<=hi:
                points.remove(points[i],fast=True)
        c.update()
    angles,span=_look(row,fps)
    # Work outwards from each trusted endpoint, keeping quaternion signs
    # continuous even when the player turns through half a revolution.
    previous={}
    sequence=list(zip(samples,angles))
    if lo<=hi:
        sequence=([item for item in reversed(sequence) if item[0]['frame']<=lo]
                  +[item for item in sequence if item[0]['frame']>=hi])
    for sample,angle in sequence:
        frame=sample['frame']
        if frame==hi and lo<=hi:
            previous.clear()
        j=np.asarray(sample['pose'])
        q=Quaternion((0.,0.,1.),float(angle))
        lean=(j[5:7,0].mean()-j[11:13,0].mean())/span
        body=Quaternion((0.,1.,0.),float(np.clip(lean*.66,-.32,.32)))
        axes={}
        for side,off in (('left',0),('right',1)):
            for name,x,y,default in [('thigh',11,13,(0.,-.20,-1.)),('shin',13,15,(0.,.13,-1.)),
                                   ('upper_arm',5,7,(.33 if not off else -.33,-.08,-1.)),
                                   ('forearm',7,9,(0.,-.76,-.62))]:
                diff=j[y+off,:2]-j[x+off,:2]
                conf=min(j[y+off,2],j[x+off,2])
                strength=float(np.clip((conf-.24)/.38,0.,1.))
                fallback=q@Vector(default).normalized()
                dx,dz=float(diff[0]),float(-diff[1])
                if name in ('thigh','shin'):
                    dz=min(dz,-span*.46)
                    dx=float(np.clip(dx,-span*.61,span*.61))
                axis=Vector((dx,float(-span*.26 if name in ('forearm','thigh') else span*.08),dz))
                if axis.length<4.:
                    strength=0.
                axis=fallback.lerp(axis.normalized(),strength)
                axes[side+'_'+name]=axis.normalized()
        mats={}
        for bone in bones:
            name=bone.name
            if name=='motion_root':
                mats[name]=bone.bone.matrix_local.copy()
                continue
            parent=bone.parent
            rest=bone.bone.matrix_local
            mat=mats[parent.name] @ parent.bone.matrix_local.inverted() @ rest
            if name in ('hips','spine','head') or name in axes or name.endswith('_foot'):
                if name in axes:
                    chain={'thigh':'shin','shin':'foot','upper_arm':'forearm','forearm':'hand'}
                    side,base=name.split('_',1)
                    original=bones[side+'_'+chain[base]].bone.head_local-bone.bone.head_local
                    aligned=(q@original).rotation_difference(axes[name])@q
                elif name=='spine':
                    aligned=body@q
                else:
                    aligned=q
                new=(aligned@rest.to_quaternion()).to_matrix().to_4x4()
                new.translation=mat.translation
                local=bone.bone.convert_local_to_pose(new,rest,invert=True,parent_matrix=mats[parent.name],parent_matrix_local=parent.bone.matrix_local)
                rotation=local.to_quaternion()
                edge=lo if frame<=lo else hi
                if (name,edge) in edges:
                    endpoint=Quaternion(edges[name,edge]).normalized()
                    weight=max(0.,1.-abs(edge-frame)/max(1.,(samples[1]['frame']-samples[0]['frame'])*3.))
                    if weight:
                        rotation.make_compatible(endpoint)
                        rotation=rotation.slerp(endpoint,weight)
                if name in previous:
                    rotation.make_compatible(previous[name])
                bone.rotation_quaternion=rotation
                bone.keyframe_insert('rotation_quaternion',frame=frame,group=name)
                previous[name]=rotation
                mat=new
            mats[name]=mat
    for curve in _curves(rig):
        if curve.data_path in paths:
            for k in curve.keyframe_points:
                if not lo<k.co.x<hi:
                    k.interpolation='LINEAR'


def _stable_rotations(samples,max_angle):
    """Shortest arc interpolation. Preserve slow parts and fix isolated reversals first."""
    q=np.array(samples,dtype=float)
    if len(q)<3 or not np.isfinite(q).all():
        return
    norms=np.linalg.norm(q,axis=1,keepdims=True)
    # Two equivalent endpoint rotations can have opposite signs. A component
    # interpolation through zero has no orientation, so recover the interior
    # from supported neighbours before imposing any angular velocity limit.
    weak=norms[:,0]<.72
    if weak.any():
        trusted=np.flatnonzero(~weak)
        if len(trusted)<2 or trusted[0]!=0 or trusted[-1]!=len(q)-1:
            return
        anchors=q[trusted]/norms[trusted]
        signs=np.where((anchors[:-1]*anchors[1:]).sum(1)<0,-1.,1.)
        anchors[1:]*=np.cumprod(signs)[:,None]
        q=np.column_stack([np.interp(np.arange(len(q)),trusted,x) for x in anchors.T])
        norms=np.linalg.norm(q,axis=1,keepdims=True)
    q/=norms
    def dot(a,b):
        return np.clip(np.sum(a*b,axis=-1),-1.,1.)
    def join(a,b):
        return a+b*np.where(dot(a,b)<0,-1.,1.)[...,None]
    def unit(v):
        return v/np.maximum(np.linalg.norm(v,axis=-1,keepdims=True),1.e-7)
    jumps=dot(q[:-1],q[1:])
    delta=2*np.arccos(abs(jumps))
    if not weak.any() and jumps.min()>=0 and np.max(delta)<1.35*max_angle:
        return
    # Replace an isolated inversion when both neighbours agree.
    bad=np.r_[False,(np.minimum(delta[1:],delta[:-1])>max_angle) &
                      (abs(dot(q[:-2],q[2:]))>np.cos(max_angle*.55)),False]
    idx=np.flatnonzero(bad)
    q[idx]=unit(join(q[idx-1],q[idx+1]))
    for _ in range(12):
        step=2*np.arccos(abs(dot(q[:-1],q[1:])))
        if step.max()<=max_angle+.002:
            break
        excess=np.clip((step-max_angle)/np.maximum(step,.001),0.,1.)[:,None]
        mid=unit(join(q[:-1],q[1:]))
        a,b=q[:-1],q[1:]
        corr=np.zeros_like(q)
        corr[:-1]+=excess*(join(a,mid)-2*a)
        corr[1:]+=excess*(join(b,mid)-2*b)
        q=unit(q+.72*corr)
    flips=np.where(dot(q[:-1],q[1:])<0,-1.,1.)
    q[1:]*=np.cumprod(flips)[:,None]
    return q


def _stabilize(rig,names,first,last,fps,arm=False):
    from .previs_stage_scene import _curves,_simple_keys
    if last-first<2:
        return
    ticks=np.arange(first,last+1)
    curves=list(_curves(rig))
    for name in names:
        bone=rig.pose.bones.get(name)
        if bone is None or bone.constraints or bone.rotation_mode!='QUATERNION':
            continue
        path=bone.path_from_id('rotation_quaternion')
        channels=sorted([c for c in curves if c.data_path==path],key=lambda c:c.array_index)
        if len(channels)!=4 or any(c.modifiers or c.mute or c.lock for c in channels):
            continue
        values=[[c.evaluate(float(t)) for c in channels] for t in ticks]
        # Limit the local increments of a two-link arm separately. The
        # distal change also includes rotation inherited from the shoulder.
        safe=_stable_rotations(values,np.deg2rad(19. if arm else 27.)*30/max(fps,1.))
        if safe is None:
            continue
        indices=_simple_keys(np.column_stack((ticks,safe)),.007)
        for j,c in enumerate(channels):
            points=c.keyframe_points
            points.clear()
            for k in indices:
                pt=points.insert(float(ticks[k]),float(safe[k,j]),options={'FAST'})
                pt.interpolation='LINEAR'
            c.update()


def _independent(scene,shot,cam,floor,actors,locked):
    """Permit rebuilding only the automatic cut's private subjects and set."""
    sid=str(shot['id'])
    first,end=shot['first']+1,shot['end']
    markers=[m for m in scene.timeline_markers if m.camera]
    if ([m.frame for m in markers if m.camera==cam]!=[first] or
            any(m.camera!=cam and first<=m.frame<=end for m in markers) or
            str(cam.get('octap_previs_shot_id',''))!=sid or
            str(floor.get('octap_blockout_shot',''))!=sid or
            not floor.get('octap_blockout_id') or floor.get('octap_detail_floor') or
            cam.get('octap_camera_previous') or cam.parent or cam.constraints or
            floor.parent or floor.constraints or floor.hide_render):
        return False
    def private(obj):
        return (not locked(obj) and not obj.get('octap_stage_locked')
                and not obj.get('octap_set_views') and obj.data and obj.data.users==1
                and not obj.data.library and not obj.data.override_library)
    if not private(cam) or not private(floor):
        return False
    for rig,_ in actors:
        if (str(rig.get('octap_previs_shot_id',''))!=sid or not private(rig)
                or rig.parent or rig.constraints or rig.get('octap_custom_character')):
            return False
        if any(locked(o) for o in rig.children_recursive):
            return False
    for obj in scene.objects:
        if str(obj.get('octap_blockout_shot',''))==sid and obj.get('octap_blockout_kind')=='HULL':
            if obj.parent or obj.constraints or not private(obj):
                return False
    return True


def install(scene,shot,actors,cam,w,h,fps):
    from . import previs_stage_scene as st
    from .compat import solid_material
    import bpy,json
    court=shot.get('stage_roles',{}).get('court')
    if not court or cam.parent or cam.constraints or len(actors)!=len(shot.get('actors',())):
        return
    sid=str(shot['id'])
    scene.frame_set(shot['first']+1)
    floor,z=st._ground(scene,sid)
    from .previs_prop_scene import _locked
    if not floor or z is None or not _independent(scene,shot,cam,floor,actors,_locked):
        return
    plans={r['segment']:r for r in court['plans']}
    rigs={row['segment']:rig for rig,row in actors}
    masks={}
    for seg,rig in rigs.items():
        m=next((m for m in rig.children if m.type=='MESH' and m.find_armature()==rig),None)
        if m is None or m.data.users>1 or not m.material_slots:
            return
        masks[seg]=m
    anchor,u=_camera(scene,cam,w,h,court['lane'],z)
    for o in scene.objects:
        if o!=floor and str(o.get('octap_blockout_shot',''))==sid and o.get('octap_blockout_kind')=='HULL':
            o.animation_data_clear()
            o.hide_render=o.hide_viewport=True
    _paint(scene,shot,floor,anchor,u)
    if 'audience' in court.get('surrounds',()):
        from math import atan2
        from mathutils import Vector
        v=Vector((-u.y,u.x,0.))
        for k in range(7):
            size=.31*(k+1)
            material=solid_material('看台 · '+str(k),(.10+.02*(k%2),.12+.03*(k%2),.16+.03*(k%2),1.))
            st._new_piece(scene,shot,'远侧看台','seating',anchor-u*8.+v*(9.6+k*.77)+Vector((0.,0.,size*.5)),
                          (30.,.76,size),material,yaw=atan2(u.y,u.x))
    palette={'dark':[(.035,.19,.46),(.015,.34,.42),(.12,.13,.38),(.065,.27,.65),(.15,.10,.28)],
             'light':[(.96,.82,.57),(.95,.91,.9),(.69,.85,1.),(.94,.72,.72),(.81,.73,.95)],
             'official':[(.12,.13,.15),(.27,.29,.31)]}
    seen={k:0 for k in palette}
    for seg,rig in rigs.items():
        if seg not in plans:
            # Screen-side spectators have no corroborated playing trajectory.
            st._visible(rig,scene.frame_end+2,scene.frame_end+3)
            continue
        row=plans[seg]
        team=row['team']
        colors=palette[team]
        color=colors[seen[team]%len(colors)]
        seen[team]+=1
        body=masks[seg]
        body.data.materials[0]=solid_material('场上角色 · '+rig.name,(*color,1.))
        if len(body.data.materials)>1:
            body.data.materials[1]=solid_material('队服标记 · '+rig.name,((.21,.054,.17,1.)if team=='light' else (.97,.96,.87,1.)))
        rig['octap_court_role']=team
        rig['octap_court_provenance']=json.dumps({k:v for k,v in row.items() if k!='samples'})
        st._visible(rig,row['samples'][0]['frame'],row['samples'][-1]['frame'])
        _pose(rig,row,fps)
        legs=[side+'_'+part for side in ('left','right') for part in ('thigh','shin','foot')]
        _stabilize(rig,legs,row['samples'][0]['frame'],row['samples'][-1]['frame'],fps)
        arms=[side+'_'+part for side in ('left','right') for part in ('upper_arm','forearm')]
        _stabilize(rig,arms,row['samples'][0]['frame'],row['samples'][-1]['frame'],fps,arm=True)
    scene.frame_set(shot['first']+1)
    offsets={s:[]for s in plans}
    conflicts={}
    for f in range(shot['first']+1,shot['end']+1):
        proxy={}
        scene.frame_set(f)
        deps=bpy.context.evaluated_depsgraph_get()
        for seg,row in plans.items():
            r=rigs[seg]
            if r.hide_render:
                continue
            keys=row['samples']
            times=[k['frame']for k in keys]
            x,y=[np.interp(f,times,[k['xy'][i]for k in keys])for i in [0,1]]
            ray=st._ray(scene,cam,x/w,y/h)
            pos=cam.matrix_world.translation
            target=pos+ray*((z-pos.z)/min(-.05,ray.z))
            ev=masks[seg].evaluated_get(deps)
            low=min((ev.matrix_world@p.co).z for p in ev.data.vertices)
            pivot=st._hip(r)
            pivot.z=low-.014
            offsets[seg].append([f,*(r.location+target-pivot)])
            proxy[seg]=(target,[ev.matrix_world@p.co+target-pivot for p in ev.data.vertices],[p.vertices[:] for p in ev.data.polygons])
        for pair,item in _overlaps(proxy).items():
            conflicts.setdefault(pair,{})[f]=item
    _space(offsets,conflicts,fps)
    from .previs_stage_support import _delta
    for seg,vals in offsets.items():
        if len(vals)>1:
            array=np.asarray(vals)
            _delta(rigs[seg],array[:,0],array[:,1:],.006,'location')
    return dict(shot=sid,changed=True,view='court',cast=len(plans))

def _overlaps(cast):
    from mathutils.bvhtree import BVHTree
    trees={}
    result={}
    for a,(pos,points,faces) in cast.items():
        for b,(ref,other,parts) in cast.items():
            if b<=a or (pos-ref).length>1.45:
                continue
            if a not in trees:
                trees[a]=BVHTree.FromPolygons(points,faces)
            if b not in trees:
                trees[b]=BVHTree.FromPolygons(other,parts)
            if trees[a].overlap(trees[b]):
                result[a,b]=(trees[a],other,parts)
    return result


def _space(offsets,conflicts,fps):
    """Slide the less supported crossing along one direction for the entire overlap."""
    from mathutils import Vector
    from mathutils.bvhtree import BVHTree
    correction={s:np.zeros((len(v),2)) for s,v in offsets.items()}
    for (a,b),ticks in conflicts.items():
        times=np.asarray(list(ticks))
        for group in np.split(times,np.flatnonzero(np.diff(times)>max(3,fps*.18))+1):
            def minimum(unit,limit):
                amount=0.
                for f in group:
                    tree,points,parts=ticks[f]
                    while amount<limit:
                        off=unit*amount
                        if not tree.overlap(BVHTree.FromPolygons([p+off for p in points],parts)):
                            break
                        amount+=.048
                    if amount>=limit:
                        return 100.
                return amount
            best=.81
            direction=None
            for angle in np.arange(0,2*np.pi,np.pi/4):
                unit=Vector((np.sin(angle),np.cos(angle),0.))
                d=minimum(unit,best)
                if d<best:
                    best=d
                    direction=unit
            if direction is None:
                continue
            for seg,sign in ((a,-1.),(b,1.)):
                ts=np.array([r[0]for r in offsets[seg]])
                dist=np.maximum(0.,np.maximum(group[0]-ts,ts-group[-1]))
                weight=np.clip(1.-dist/(fps*.26),0.,1.)
                correction[seg]+=(.5*sign*(best+.021))*(weight**2*(3.-2.*weight))[:,None]*np.array(direction[:2])
    for seg,disp in correction.items():
        for item,(x,y) in zip(offsets[seg],disp):
            item[1]+=float(x)
            item[2]+=float(y)

