"""Low, underarm releases measured against a lane, the source wrist and the rigid cast."""
import json
from pathlib import Path

import numpy as np


def _scope(data, blockout):
    if (not data.get('include_blockout') or not data.get('enhanced_blockout')
            or data.get('held_prop_mode')!='AUTO' or data.get('motion_profile')!='SIMPLIFIED'
            or data.get('people_focus')!='ALL' or data.get('block_model')!='REFERENCE'
            or any(data.get('cast_signature') or ()) or len(data.get('shots',()))!=1):
        return
    shot=data['shots'][0]
    if (len(shot.get('actors',()))!=1 or shot['first']!=0 or shot['end']!=data['frames']
            or not 1.6*data['fps']<=data['frames']<=min(600,16*data['fps'])
            or min(data['width'],data['height'])<100 or shot.get('held_props')
            or any(shot.get(key) for key in ('stack_contact','contact_groups','mobile_support',
                    'grasp_segments','object_tracks','observed_solids','source_prop_observations',
                    'detail_view','acro_support','court_boundary','vehicle_observations'))):
        return
    sid=str(shot['id'])
    rows=[x for x in blockout.get('objects',[]) if str(x.get('shot_id'))==sid]
    if not any(x.get('source')=='converging_floor_seams' and x.get('name')=='Lanes' for x in rows):
        return
    reports=[x for x in blockout.get('reports',[]) if str(x.get('shot_id'))==sid]
    info=(reports[0].get('structures') or {}) if len(reports)==1 else {}
    if (info.get('kind')=='CONVERGING_FLOOR_SEAMS' and len(info.get('confirmations',()))>=3
            and len(info.get('offsets',()))>=3 and not info.get('display_row')):
        return shot


def discs(frame):
    import cv2
    h,w=frame.shape[:2]
    y0=round(h*.24)
    y1=round(h*.9)
    value=cv2.cvtColor(frame[y0:y1],cv2.COLOR_BGR2GRAY)
    q25,q75=np.percentile(value,[20,80])
    phase=np.linspace(0.,2.*np.pi,24,endpoint=False)
    basis=np.stack([np.cos(phase),np.sin(phase)],1)
    results=[]
    for threshold in np.linspace(q25+.16*(q75-q25),q25+.58*(q75-q25),3):
        mask=(value<threshold).astype(np.uint8)
        dist=cv2.distanceTransform(mask,cv2.DIST_L2,5)
        y,x=np.where((dist==cv2.dilate(dist,np.ones((7,7),np.uint8)))&(dist>=max(2.,h*.009))&(dist<.075*h))
        if not len(x):continue
        radius=dist[y,x]
        center=np.c_[x,y]
        inside=[]
        for scale in (.56,1.31):
            pts=np.rint(center[:,None]+basis[None]*radius[:,None,None]*scale).astype(int)
            inside.append(value[pts[:,:,1].clip(0,len(value)-1),pts[:,:,0].clip(0,w-1)].astype(float))
        diff=inside[1]-inside[0]
        # A shadow stripe can score on both sides of its long edges. Reject
        # unbroken dark diameters in several adjoining directions.
        ring=(diff>29.)
        support=ring.mean(1)
        through=(~ring[:,:12])&(~ring[:,12:])
        stripe=(through & np.roll(through,1,axis=1) & np.roll(through,-1,axis=1)).any(1)
        quality=support+.45*np.mean(np.clip(diff/128.,0.,1.),axis=1)
        for j in np.flatnonzero((~stripe)&(support>.56)&(quality>.77)):
            r=float(radius[j]);a=int(x[j]);b=int(y[j])+y0
            if min(a,b-y0,w-a,y1-b)<1.3*r:continue
            crop=frame[b-round(.52*r):b+round(.52*r)+1,a-round(.52*r):a+round(.52*r)+1]
            colour=np.median(crop,axis=(0,1))
            results.append([a,b,r,float(quality[j]),*colour])
    best=[]
    for item in sorted(results,key=lambda x:-x[3]):
        if all(np.linalg.norm(np.subtract(item[:2],q[:2]))>.8*max(item[2],q[2]) for q in best):
            best.append(item)
    return best[:25]

def series(candidates,pose,side,fps,shot):
    if __package__:
        from . import previs_prop_compact as compact
    else:
        import previs_prop_compact as compact
    wrist=pose[:,9+side]
    elbow=pose[:,7+side]
    lists=[]
    for i,items in enumerate(candidates):
        if min(wrist[i,2],elbow[i,2])<.55:continue
        arm=wrist[i,:2]-elbow[i,:2]
        l=np.linalg.norm(arm)
        for x,y,r,score,*color in items:
            if score<.98:continue
            v=np.array([x,y])-wrist[i,:2];z=np.linalg.norm(v)
            if l<2. or y<=wrist[i,1] or z<.70*r or z>3.65*r or z<.22*l or z>1.45*l:continue
            if v@arm<.18*z*l or not .17*l<r<1.1*l:continue
            if pose[i,11+side,2]>.55 and y<pose[i,11+side,1]-.5*r:continue
            lists.append(np.array([i,x,y,r,score,*color]))
    groups=[]
    for q in lists:
        best=(np.inf,None)
        for k,path in enumerate(groups):
            v=path[-1];dt=q[0]-v[0]
            r=max(q[3],v[3])
            if not 1<=dt<=.18*fps or abs(q[3]-v[3])>.37*r:continue
            color=np.linalg.norm(q[5:]-v[5:]);distance=np.linalg.norm(q[1:3]-v[1:3])/r
            if distance>.65*dt+.22 or color>68:continue
            cost=distance+.2*dt+color/85.
            if cost<best[0]:best=(cost,k)
        if best[1] is not None:groups[best[1]].append(q)
        else:groups.append([q])
    verified=[]
    for group in groups:
        if len(group)<.65*fps:continue
        group=np.asarray(group);t=group[:,0].astype(int)
        if np.ptp(t)<.8*fps or len(group)/np.ptp(t)<.6:continue
        motion=compact.follow(t,group[:,1:3],wrist[t,:2],2.*np.median(group[:,3]),shot,None,travel=1.4,minimum=max(6,round(.4*fps)))
        if motion is None:continue
        verified.append((group,motion))
    return verified

def release(hold,candidates,pose,side,fps):
    n=len(candidates)
    wrist=pose[:,9+side]
    last=int(hold[-1,0])
    radius=np.median(hold[-6:,3])
    tint=np.median(hold[-8:,5:],axis=0)
    track=[v for v in hold[-4:]]
    for i in range(last+1,n):
        a=track[-1];b=track[-3]
        dt=i-int(a[0])
        if dt>max(2,.13*fps):break
        speed=(a[1:3]-b[1:3])/(a[0]-b[0])
        choices=[]
        for x,y,r,score,*color in candidates[i]:
            dist=np.linalg.norm([x,y]-a[1:3]-speed*dt)
            delta=np.linalg.norm(np.array(color)-tint)
            if (score<.80 or r>1.20*radius or r<.28*radius or delta>69 or
                    not .60*a[3]<r<1.5*a[3] or dist>max(2.5,a[3])*(dt**.6)):
                continue
            cost=dist/max(2.5,a[3])+.45*delta/55.+.7*abs(r/a[3]-1)-.55*score
            choices.append((cost,[i,x,y,r,score,*color]))
        if choices:track.append(np.asarray(min(choices)[1]))
    rolling=np.array(track[4:])
    if len(rolling)<max(10,.65*fps):return
    t=rolling[:,0].astype(int)
    # Demand visible separation with the same wrist and motion away on the ground.
    gap=np.linalg.norm(rolling[:,1:3]-wrist[t,:2],axis=1)
    if ((gap>4*radius)&(wrist[t,2]>.55)).sum()<.18*fps:return
    if np.median(rolling[-5:,3])>.76*radius:return
    if np.median(rolling[-5:,2])>rolling[0,2]-2.0*radius:return
    return rolling


def _extend_far(rolling, gray):
    # Tiny moving silhouettes can lose the full outer ring against dark gutters.
    # Accept only a two-sided, fading continuation close to a measured local minimum.
    import cv2
    tail=rolling.tolist()
    if np.median(rolling[-5:,3])>.016*gray[0].shape[0]:
        return rolling
    for i in range(int(rolling[-1,0])+1,len(gray)):
        prev=tail[-1]
        speed=(np.array(prev[1:3])-tail[-4][1:3])/(prev[0]-tail[-4][0])
        x,y=np.rint(prev[1:3]+speed).astype(int)
        d=max(2,round(prev[3]))
        if min(x,y,gray[i].shape[0]-y,gray[i].shape[1]-x)<3*d+1:break
        patch=gray[i][y-3*d:y+3*d+1,x-3*d:x+3*d+1].astype(float)
        z=cv2.blur(patch,(3,3))
        u=np.arange(2*d,4*d+1)
        yy,xx=np.meshgrid(u,u,indexing='ij')
        value=z[yy,xx]
        contrast=np.minimum(z[yy,xx+2*d],z[yy,xx-2*d])-value
        contrast[abs(yy-3*d)>1]=-1
        quality=contrast-7*np.hypot(xx-3*d,yy-3*d)
        k=np.unravel_index(np.argmax(quality),quality.shape)
        if contrast[k]<36. or value[k]>87. or quality[k]<22.:break
        tail.append([i,float(x+xx[k]-3*d),float(y+yy[k]-3*d),prev[3],0.,*prev[5:]])
    return np.array(tail)


def collect(data,cancel):
    if not data.get('blockout'):return
    spec=json.loads(Path(data['blockout']).read_text('utf8'))
    shot=_scope(data,spec)
    if not shot or shot.get('lane_release'):return
    import cv2
    if __package__:
        from .previs_source_joints import observations
        from .previs_prop_observation import _images
    else:
        from previs_source_joints import observations
        from previs_prop_observation import _images
    actor=shot['actors'][0]
    w,h,fps=data['width'],data['height'],data['fps']
    pose=observations(shot,actor,(w,h),fps)
    n=data['frames']
    if pose is None or pose.shape!=(n,17,3):return
    scale=min(1.,320/h,540/w)
    pose=pose.copy()
    pose[:,:,:2]*=scale
    candidates=[]
    gray=[]
    for i,frame in _images(data,0,set(range(n)),cancel):
        if i!=len(candidates) or frame.shape[:2]!=(h,w):return
        im=cv2.resize(frame,None,fx=scale,fy=scale,interpolation=cv2.INTER_AREA) if scale<1. else frame
        gray.append(cv2.cvtColor(im,cv2.COLOR_BGR2GRAY))
        candidates.append(discs(im))
    if len(candidates)!=n:return
    found=[]
    for side in range(2):
        for held,info in series(candidates,pose,side,fps,shot):
            tail=release(held,candidates,pose,side,fps)
            if tail is None:continue
            tail=_extend_far(tail,gray)
            held[:,1:4]/=scale
            tail[:,1:4]/=scale
            found.append(dict(actor=str(actor['id']),side=side,method='lane_wrist_disc_and_release',
                              held=held.round(5).tolist(),tail=tail.round(5).tolist(),evidence=info))
    if len(found)==1:
        shot['lane_release']=found[0]
        return True

def _smooth(values,sigma):
    radius=round(4*sigma)
    x=np.arange(-radius,radius+1)
    weights=np.exp(-.5*(x/sigma)**2)
    weights/=weights.sum()
    return np.column_stack([np.convolve(np.pad(col,radius,mode='edge'),weights,mode='valid')
                            for col in np.asarray(values).T])


def _fit(loss,initial,lower,upper,robust=False):
    """Small damped least squares solves. Uses only the NumPy bundled with Blender."""
    x=np.array(initial,float)
    error=loss(x)
    def cost(e):
        return 2*np.sum(np.sqrt(1.+e*e)-1.) if robust else e@e
    best=cost(error)
    damping=1.
    directions=np.eye(len(x))*1.e-5
    for _ in range(18):
        jacobian=np.column_stack([(loss(x+d)-error)*1.e5 for d in directions])
        weight=(1./np.sqrt(1.+error**2)) if robust else np.ones_like(error)
        linear=jacobian.T*weight
        hessian=linear@jacobian
        gradient=linear@error
        for attempt in range(7):
            step=np.linalg.solve(hessian+damping*np.eye(len(x)),gradient)
            candidate=np.clip(x-step,lower,upper)
            new=loss(candidate)
            if cost(new)<best:
                if np.linalg.norm(x-candidate)<1.e-5:return candidate
                x,error,best=candidate,new,cost(new)
                damping=max(.01,.25*damping)
                break
            damping*=8.
        else:break
    return x

def unit(x):
    return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1.e-8)

def pixels(points,cam):
    p=points@cam[:,:3].T+cam[:,3]
    return p[...,:2]/p[...,2:]

def tilt(q,angle):
    basis=np.eye(3)
    basis[0,:2]=unit(q[:2,0])
    basis[1,:2]=[-basis[0,1],basis[0,0]]
    x,y,z=angle@basis[:2]
    a=np.linalg.norm(angle)
    if a<1.e-9:return np.eye(3)
    m=np.array([[0.,-z,y],[z,0.,-x],[-y,x,0.]])/a
    return np.eye(3)+m*np.sin(a)+(m@m)*(1.-np.cos(a))

def solve(state,hold,tail,side,level,fps):
    from . import previs_contact_gap as gap
    C,V,B,N,H,S,M=[state[k]for k in ('C','V','B','N','H','S','M')]
    names=N.tolist()
    src=S[:,0];B=B[:,0].astype(float)
    pivot=names.index('spine')
    frames=np.arange(int(hold[0,0]),int(hold[-1,0])+1)
    t1=frames[-1]
    template=gap._resources(Path(gap.__file__).parent)[1]
    labels=template['weights'].argmax(1)
    bones=B[:,[side,side+2,side+4]]
    handtip=(M[:,labels==18+side]-bones[:,2,None])@unit(bones[:,2]-bones[:,1])[:,:,None]
    extent=float(np.median(handtip[:,:,0].max(1)))
    focus=np.linalg.norm(np.cross(C[:,0,:3],C[:,2,:3]),axis=1)
    depth=np.einsum('ti,ti->t',C[:,2,:3],bones[:,2])+C[:,2,3]
    i=hold[:,0].astype(int)
    radius=np.median(hold[:,3]*depth[i]/focus[i])
    if not .065<radius<.127:return
    radius=max(.087,min(.123,radius*1.13))
    target=np.column_stack([np.interp(frames,hold[:,0],col)for col in hold[:,1:4].T])
    # Resolve direction from the measured rolling centres on the actual support.
    u=tail[:,0].astype(int)
    if (H[frames[0]:u[-1]+1].any() or np.any(np.diff(u)<=0)
            or np.any(np.diff(hold[:,0])<=0)):return
    rays=np.linalg.solve(C[u,:,:3],np.c_[tail[:,1:3],np.ones(len(u))][:,:,None])[:,:,0]
    if np.max(rays[:,2])>-.015:return
    slope=-rays[:,2]/np.linalg.norm(rays[:,:2],axis=1)
    if np.corrcoef(u,slope)[0,1]>-.86 or slope[-1]>.74*slope[0]:return
    floor=V[u,:3,3]+rays*((level+radius-V[u,2,3])/rays[:,2])[:,None]
    sample=(u-t1>.27*fps)&(u-t1<1.05*fps)
    if sample.sum()<.3*fps:return
    velocity=np.polyfit((u[sample]-t1)/fps,floor[sample],1)[0]
    speed=np.linalg.norm(velocity)
    forward=unit(velocity)
    if not 2.<speed<9. or abs(forward[2])>0.02:return
    release_at=B[t1,side+4]@forward+1.45*radius
    def pose(i,x):
        tr=tilt(V[i],x[:2]);ar=tilt(V[i],x[2:])
        shoulder,elbow,wrist=bones[i]
        a=(B[i,[0,1]]-B[i,pivot])@tr.T+B[i,pivot]
        e=a[side]+ar@(elbow-shoulder)
        w=a[side]+ar@(wrist-shoulder)
        b=w+unit(w-e)*(radius+extent)
        return tr,ar,np.vstack([a,e,w,b])
    angles=[]
    prev=np.zeros(4)
    for idx,i in enumerate(frames):
        expected=src[i,[5,6,7+side,9+side]]
        seen=(expected[:,2]>.5)
        def loss(x):
            tr,ar,points=pose(i,x)
            p=pixels(points,C[i])
            residual=(p[:4]-expected[:,:2])[seen]
            relative_depth=C[i,2,:3]@points[-1]+C[i,2,3]
            r=focus[i]*radius/max(.25,relative_depth)
            outward=unit(points[side]-points[1-side])
            side_clearance=(points[2:]-points[side])@outward
            penalty=np.minimum(0.,side_clearance-[.168,.18,.18])*420.
            phase=(t1-i)/fps
            w=max(0.,1-(phase/.19)**2)
            start=release_at-speed*phase+8*phase*phase
            constraint=w*185*(points[-1]@forward-start)
            return np.r_[constraint,penalty,residual.ravel(),(p[-1]-target[idx,:2])*2.3,(r-target[idx,2])*2.,
                          np.minimum(0.,points[-1,2]-level-radius)*300.,x*np.array([5.,4.,5.,6.]),
                          (x-prev)*18.]
        prev=_fit(loss,prev,[-.84,-.42,-.84,-.64],[.18,.45,.84,.64])
        angles.append(prev)
    angles=_smooth(angles,1.15)
    before=max(0,int(frames[0]-fps*.25))
    after=min(len(B),int(frames[-1]+fps*.50))
    ticks=np.arange(before,after)
    pad=np.column_stack([np.interp(ticks,frames,col)for col in angles.T])
    phase=np.clip(np.minimum(1+(ticks-frames[0])/max(1,frames[0]-before),1+(frames[-1]-ticks)/max(1,after-1-frames[-1])),0.,1.)
    pad*=((phase**2)*(3.-2.*phase))[:,None]
    tr,ar,p=map(np.array,zip(*[pose(i,x)for i,x in zip(ticks,pad)]))
    # Preserve the observed position of the opposite arm as the chest leans.
    peer=1-side
    peak=[]
    prev=np.zeros(2)
    for k,i in enumerate(ticks):
        shoulder,elbow,wrist=B[i,[peer,peer+2,peer+4]]
        chain=np.array([elbow,wrist])-shoulder
        outward=unit(shoulder-bones[i,0])
        reference=src[i,[7+peer,9+peer]]
        trust=reference[:,2]>.50
        ref=pixels(chain+shoulder,C[i])
        ref[trust]=reference[trust,:2]
        def loss(x):
            pts=chain@tilt(V[i],x).T
            predicted=pixels(p[k,peer]+pts,C[i])
            penalty=np.minimum(0.,pts@(tr[k]@outward)-np.array([.157,.185]))*550
            return np.r_[penalty,(predicted-ref).ravel(),x*6.,(x-prev)*14.]
        prev=_fit(loss,prev,-.7,.7)
        peak.append(prev)
    other=np.array([tilt(V[i],x)for i,x in zip(ticks,_smooth(peak,1.35)*phase[:,None])])
    T0=int(frames[0]-before)
    held=p[T0:T0+len(frames),-1]
    residual=np.array([pixels(z,C[i])-q[:2] for z,i,q in zip(held,frames,target)])
    held_error=np.linalg.norm(residual,axis=1)
    if np.mean(held_error)>.56*np.median(target[:,2]) or held_error.max()>1.1*target[:,2].max():return
    def flight(v,t):
        dt=(np.asarray(t)-t1)/fps
        path=held[-1]+dt[:,None]*v
        path[:,2]=np.maximum(level+radius,path[:,2]-4.905*dt**2)
        return path
    ground=tail[:,0].astype(int)
    init=(held[-1]-held[-4])*fps/3
    def miss(v):
        path=flight(v,ground)
        p=np.array([pixels(z,C[i]) for z,i in zip(path,ground)])
        return (p-tail[:,1:3])
    fitted=_fit(lambda v:np.r_[miss(v).ravel(),(v-init)*3.],velocity,
                [-10.,-10.,-1.5],[10.,10.,1.5],True)
    if fitted@forward<1. or np.linalg.norm(fitted-init)>3.2:return
    roll_error=np.linalg.norm(miss(fitted),axis=1)
    if np.median(roll_error)>.36*np.median(target[:,2]) or roll_error.max()>.9*np.max(target[:,2]):return
    tail_ticks=np.arange(t1+1,ground[-1]+1)
    trajectory=flight(fitted,tail_ticks)
    return dict(ticks=ticks,tr=tr,ar=ar,other=other,first=frames[0],last=t1,held=held,roll=trajectory,radius=radius,side=side,
                velocity=fitted,obs=hold,tail=tail,extent=extent,
                hold_error=float(np.mean(held_error)),roll_error=float(np.median(roll_error)))

def _state(context,cast,data,detections):
    from . import previs_contact_gap as gap
    from .previs_source_joints import observations
    camera,rig,shot,actor=cast[0]
    if (not rig or str(actor['id'])!=detections.get('actor') or rig.get('octap_custom_character')
            or rig.get('octap_block_preset')!='REFERENCE' or not rig.animation_data
            or not rig.animation_data.action or not camera):
        return
    names=[s+'_'+k for k in ('upper_arm','forearm','hand') for s in ('left','right')]+['spine']
    bones=[rig.pose.bones.get(k) for k in names]
    if any(not b or b.constraints or b.rotation_mode!='QUATERNION' for b in bones):return
    meshes=[o for o in rig.children_recursive if o.type=='MESH' and o.find_armature()==rig]
    if len(meshes)!=1:return
    mesh=meshes[0]
    size=len(gap._resources(Path(gap.__file__).parent)[1]['weights'])
    w,h=data['width'],data['height']
    src=observations(shot,actor,(w,h),data['fps'])
    if src is None:return
    cam,world,points,hidden,surface=[],[],[],[],[]
    for t in range(data['frames']):
        context.scene.frame_set(t+1)
        deps=context.evaluated_depsgraph_get()
        mat=np.array(camera.calc_matrix_camera(deps,x=w,y=h)@camera.matrix_world.inverted())
        cam.append([(mat[3]+mat[0])*w/2.,(mat[3]-mat[1])*h/2.,mat[3]])
        world.append(np.array(camera.matrix_world))
        points.append([[rig.matrix_world@b.head for b in bones]])
        hidden.append(rig.hide_render or mesh.hide_render)
        current=mesh.evaluated_get(deps)
        if len(current.data.vertices)!=size:return
        v=np.empty(size*3,np.float32)
        current.data.vertices.foreach_get('co',v)
        basis=np.array(current.matrix_world)
        surface.append(v.reshape(-1,3)@basis[:3,:3].T+basis[:3,3])
    return dict(C=np.array(cam),V=np.array(world),B=np.array(points),H=np.array(hidden),
                M=np.array(surface),N=np.array(names),S=src[:,None])


def _move(scene,rig,f):
    from .previs_sole_guard import _local_quaternions
    from .previs_finish_ground import _insert
    side=f['side']
    arm=rig.pose.bones[('left','right')[side]+'_upper_arm']
    peer=rig.pose.bones[('right','left')[side]+'_upper_arm']
    spine=rig.pose.bones['spine']
    samples=[]
    for i,T,A,U in zip(f['ticks'],f['tr'],f['ar'],f['other']):
        scene.frame_set(int(i)+1)
        values=[(b,next(_local_quaternions(rig,[b],[rot])))
                for b,rot in ((spine,T),(arm,T.T@A),(peer,T.T@U))]
        samples.append((int(i)+1,None,values))
    _insert(rig,samples,write_root=False)


def _safe(old,new,f):
    from . import previs_contact_gap as gap
    start,end,side=f['first'],f['last'],f['side']
    sel=slice(start,end+1)
    obs=old['S'][sel,0,5:11]
    camera=old['C'][sel]
    def error(state):
        p=state['B'][sel,0,:6]
        visible=np.array([pixels(row,c) for row,c in zip(p,camera)])
        return np.linalg.norm(visible-obs[:,:,:2],axis=2)
    before,after=error(old),error(new)
    seen=obs[:,:,2]>.55
    hand=np.s_[:,4+side]
    if (not seen[hand].any() or not np.isfinite(after).all()
            or after[seen].mean()>=before[seen].mean()
            or after[hand][seen[hand]].mean()>=before[hand][seen[hand]].mean()):return False
    wrist=new['B'][sel,0,4+side]
    elbow=new['B'][sel,0,2+side]
    tip=wrist+unit(wrist-elbow)*(f['extent']+f['radius'])
    if np.linalg.norm(tip-f['held'],axis=1).max()>.003:return False
    xyz=np.vstack((f['held'],f['roll']))
    template=gap._resources(Path(gap.__file__).parent)[1]
    centre,basis,width=gap._bounds(new['M'][start:start+len(xyz)],template)
    delta=np.einsum('tiac,tic->tia',basis,xyz[:,None]-centre)
    margin=np.linalg.norm(np.maximum(0.,abs(delta)-width),axis=2)-f['radius']
    return bool(margin.min()>=-.001)


def _extension(lane,limits,path,radius):
    # Allow only rolling on the same physical strip. Never crop at a guessed
    # depth. The whole release is rejected when the measured path runs sideways.
    xyz=(path-lane[:3,3])@lane[:3,:3]
    if (np.min(xyz[:,0])<limits[0,0]+radius or np.max(xyz[:,0])>limits[1,0]-radius
            or np.any(np.diff(xyz[:,1])<=0.) or np.min(xyz[:,1])<limits[0,1]
            or np.max(abs(xyz[:,2]-limits[1,2]-radius))>.001):return
    extend=max(0.,float(xyz[-1,1]+radius-limits[1,1]))
    if extend<=1.45*(limits[1,1]-limits[0,1]):return extend


def _support(objects,f,eye):
    surface,seams,roof,wall=objects
    lane=np.array(surface.matrix_world)
    bounds=np.array(surface.bound_box)
    limits=np.stack([bounds.min(0),bounds.max(0)])
    if not np.allclose(lane[2,:3],[0.,0.,1.]) or not np.allclose(lane[:3,:3].T@lane[:3,:3],np.eye(3),atol=1.e-5):return
    radius=f['radius']
    ground=lane[2,3]+limits[1,2]+radius
    roll=f['roll']
    touch=np.flatnonzero(abs(roll[:,2]-ground)<.0001)
    if len(touch)<5 or np.min(f['held'][:,2])<ground-.001:return
    extra=_extension(lane,limits,roll[touch[0]:],radius)
    if extra is None:return
    changes=[]
    if extra>.0:
        forward=lane[:3,1]
        # Stretch only the far edge of the generated, unshared strip.
        # The far wall and roof must stay joined, with no new objects.
        def world(obj):
            m=np.array(obj.matrix_world)
            return np.array([v.co for v in obj.data.vertices])@m[:3,:3].T+m[:3,3]
        def update(obj,xyz):
            inv=np.linalg.inv(np.array(obj.matrix_world))
            changes.append((obj,xyz@inv[:3,:3].T+inv[:3,3]))
        for obj in (surface,seams):
            pts=world(obj)
            end=(pts-lane[:3,3])@forward
            if abs(end.max()-limits[1,1])>.02:return
            pts[end>end.max()-.03]+=forward*extra
            update(obj,pts)
        border=world(wall)
        axis=unit(border[np.argmax(border[:,0])][:2]-border[np.argmin(border[:,0])][:2])
        normal=np.array([-axis[1],axis[0],0.])
        if normal@forward<0:normal=-normal
        if normal@forward<.85:return
        move=(roll[-1]@normal+radius-(border@normal).min())/(normal@forward)
        if move>.0:
            if move>extra+1.:return
            ceiling=world(roof)
            depth=ceiling@normal
            # Reproject the far corners from the same camera centre. Translating
            # the wall without widening it opens gaps when the camera pans.
            depth_to_wall=float((border.mean(0)-eye)@normal)
            if depth_to_wall<1.:return
            ratio=1.+(normal@forward)*move/depth_to_wall
            rear=depth>depth.max()-.04
            for pts,mask in ((ceiling,rear),(border,slice(None))):
                pts[mask,:2]=eye[:2]+ratio*(pts[mask,:2]-eye[:2])
            update(roof,ceiling)
            update(wall,border)
    return changes,int(touch[0]+f['last']+2),extra


def _ball(scene,sid,actor,f,end):
    import bpy,bmesh
    from . import previs_stage_scene as st
    from .compat import solid_material
    from .previs_scene import _visibility
    geo=bpy.data.meshes.new('观测球')
    obj=bpy.data.objects.new('地滚球',geo)
    try:
        bm=bmesh.new()
        try:
            bmesh.ops.create_uvsphere(bm,u_segments=24,v_segments=12,radius=float(f['radius']))
            bm.to_mesh(geo)
        finally:
            bm.free()
        color=np.maximum(.014,(np.median(f['obs'][:,5:8],axis=0)[::-1]/255.)**1.6)
        geo.materials.append(solid_material('手持球',(*color.tolist(),1.)))
        scene.collection.objects.link(obj)
        obj['octap_previs_shot_id']=sid
        obj['octap_blockout_shot']=sid
        obj['octap_stage_part']='ball'
        obj['octap_scene_part_kind']='ball'
        obj['octap_ball_ownership']=str(actor['id'])
        start=int(f['first'])+1
        _visibility([obj],start,int(end)+1)
        for i,xyz in enumerate(np.vstack((f['held'],f['roll']))):
            obj.location=xyz
            obj.keyframe_insert('location',frame=i+start,group='球路')
        for c in st._curves(obj):
            if c.data_path=='location':
                c.extrapolation='CONSTANT'
                for k in c.keyframe_points:k.interpolation='LINEAR'
        return obj
    except Exception:
        bpy.data.objects.remove(obj,do_unlink=True)
        if not geo.users:bpy.data.meshes.remove(geo)
        raise


def install(context,data,blockout,*,retake=None):
    """Assemble on an isolated action first. All original body keys survive a veto."""
    if retake:return
    shot=_scope(data,blockout)
    if not shot or not shot.get('lane_release'):return
    from . import previs_acceptance,previs_finish_ground,previs_finish_collision
    import bpy
    scene=context.scene
    sid=str(shot['id'])
    cast=previs_acceptance.current_cast(scene,data)
    if len(cast)!=1:return
    camera,rig,_,actor=cast[0]
    owned=[o for o in scene.objects if str(o.get('octap_blockout_shot'))==sid]
    labels=['Lanes','球道分隔','室内天花','室内远墙']
    objects=[next((o for o in owned if o.name.split('.')[0]==label),None) for label in labels]
    if (any(not o or o.type!='MESH' or o.data.users!=1 or o.data.shape_keys
            for o in objects) or any(o.get('octap_ball_ownership') for o in owned)):return
    plan=shot['lane_release']
    held=np.asarray(plan['held'],float)
    tail=np.asarray(plan['tail'],float)
    if (plan.get('method')!='lane_wrist_disc_and_release' or plan.get('side') not in (0,1)
            or held.ndim!=2 or tail.ndim!=2 or min(len(held),len(tail))<.6*data['fps']
            or held.shape[1]!=8 or tail.shape[1]!=8 or not np.isfinite(held).all() or not np.isfinite(tail).all()
            or held[0,0]<0 or tail[-1,0]>=data['frames'] or held[-1,0]>=tail[0,0]):return
    def contacts():
        result=previs_finish_collision.scan(context,cast,data)[sid]
        if not result.get('unmeasured'):
            return {(row['frame'],row.get('side')) for row in result['contacts']}
    frame,sub=scene.frame_current,scene.frame_subframe
    original=[]
    ball=None
    committed=False
    try:
        old=_state(context,cast,data,plan)
        if old is None:return
        lane=objects[0]
        level=lane.matrix_world[2][3]+max(c[2] for c in lane.bound_box)
        f=solve(old,held,tail,int(plan['side']),level,data['fps'])
        if f is None:return
        support=_support(objects,f,np.median(old['V'][:,:3,3],axis=0))
        if not support:return
        changes,landing,extra=support
        before=contacts()
        if before is None:return
        with previs_finish_ground._GroundActionTrials(scene,rig,rig.pose.bones) as trial:
            action=trial.copy(trial.original)
            trial.bind(action)
            _move(scene,rig,f)
            new=_state(context,cast,data,plan)
            if new is None or not _safe(old,new,f):return
            after=contacts()
            if after is None or after-before:return
            for obj,xyz in changes:
                mesh=obj.data
                buf=np.empty(len(mesh.vertices)*3,np.float32)
                mesh.vertices.foreach_get('co',buf)
                original.append((mesh,buf))
                mesh.vertices.foreach_set('co',xyz.astype(np.float32).ravel())
                mesh.update()
            ball=_ball(scene,sid,actor,f,shot['end'])
            trial.commit(action)
        committed=True
        return dict(shot=sid,actor=str(actor['id']),side=plan['side'],first=int(f['first'])+1,
                    last_held=int(f['last'])+1,landing=landing,last_observed=int(tail[-1,0])+1,
                    lane_extension_m=extra,radius_m=float(f['radius']),
                    mean_hold_px=f['hold_error'],median_roll_px=f['roll_error'])
    finally:
        if not committed:
            for mesh,buf in original:
                mesh.vertices.foreach_set('co',buf)
                mesh.update()
            if ball:
                geo=ball.data
                bpy.data.objects.remove(ball,do_unlink=True)
                if not geo.users:bpy.data.meshes.remove(geo)
        scene.frame_set(frame,subframe=sub)
