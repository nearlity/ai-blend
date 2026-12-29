"""Recover one observed low seated pose against a stationary stair tread.

The worker verifies video structure. The Blender phase keeps the hip axis and
both leg chains, checks a real loaded surface, and only then publishes the seat.
"""
import numpy as np

if __package__:
    from .previs_spectator_seat import _positions, _project


def _actor(data,shot):
    if (data.get('block_model')!='REFERENCE' or data.get('motion_profile')!='SIMPLIFIED'
            or data.get('held_prop_mode')!='AUTO' or data.get('people_focus')!='ALL'
            or any(data.get('cast_signature') or ()) or not 1<=len(shot.get('actors',()))<=2
            or any(shot.get(key) for key in ('object_tracks','contact_groups','held_props','mobile_support',
                   'fixed_support','vehicle_observations','hand_detail','detail_proxy','detail_view',
                   'stack_contact','acro_support','stage','verified_exit_framing'))):
        return
    roles=(shot.get('stage_roles') or {}).get('actors',())
    principal=[r for r in roles if r.get('role')=='principal']
    if (len(principal)!=1 or len(roles)!=len(shot['actors']) or
            any(r.get('role') not in ('principal','background') for r in roles)):
        return
    target=str(principal[0]['actor'])
    candidates=[a for a in shot['actors'] if str(a.get('id'))==target]
    if len(candidates)!=1:return
    actor=candidates[0]
    if (actor.get('kind') not in ('BASE_1','BASE_2') or len(actor.get('source_person_ids',()))!=1
            or any(actor.get(k) for k in ('hand_supports','seat_event','support','schematic','presence',
                                          'seated_profile','continuity_subject','raw_segments'))):
        return
    return actor


def _hint(hint):
    layout=hint.get('layout') or {}
    terms={str(item).strip().lower() for item in layout.get('landmarks',())}
    background=hint.get('background_motion') or ()
    return (layout.get('camera')=='static' and bool(terms&{'steps','stair','stairs','stairway','staircase','台阶','楼梯'})
            and any(r.get('posture')=='seated' for r in hint.get('subjects',()))
            and bool(background) and all(r.get('inliers',0)>=20 and abs(r.get('scale',0)-1.)<.01
                    and abs(r.get('roll_degrees',180))<.5 and np.linalg.norm(r.get('shift_xy',[1,1]))<.01
                    for r in background))


def collect(data,folder,cancel,retake=None):
    """Record a stable pair of image edges, never inferred from the caption alone."""
    if retake is not None:return []
    candidates=(data.get('scene_continuity') or {}).get('performance_candidates') or {}
    hints={str(r.get('shot')):r for r in candidates.get('shots',())}
    results=[]
    for shot in data.get('shots',()):
        shot.pop('step_seat',None)
        sid=str(shot['id'])
        actor=_actor(data,shot)
        if not actor or not _hint(hints.get(sid,{})):continue
        count=shot['end']-shot['first']
        fps=data['fps']
        if not .5*fps<=count<=min(8*fps,360):continue
        import cv2
        if __package__:
            from .previs_source_joints import observations
            from .previs_prop_observation import _images
        else:
            from previs_source_joints import observations
            from previs_prop_observation import _images
        size=(data['width'],data['height'])
        src=observations(shot,actor,size,fps)
        if src is None or src.shape!=(count,17,3):continue
        with np.load(actor['data'],allow_pickle=False) as pose:
            if not np.array_equal(pose['indices'],np.arange(count)):continue
        with np.load(shot['camera'],allow_pickle=False) as camera:
            views=camera['camera_to_world']
            if (not np.isfinite(views).all() or np.max(np.ptp(views,0))>.018):continue
            if 'intrinsics_frames' in camera:
                lenses=camera['intrinsics_frames'][:,0,0]
                if np.ptp(lenses)>.005*lenses[0]:continue
        side=_visible_side(src,size,fps)
        if side is None:continue
        # Sample across the entire shot; a bounded batch of decoded frames.
        ticks=np.unique(np.rint(np.linspace(0,count-1,min(32,count))).astype(int))
        def frames():
            for _,image in _images(data,shot['first'],set(ticks),cancel):
                if image.shape[:2]!=size[::-1]:return
                yield cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
        plan=estimate(frames(),src[ticks],side)
        if not plan:continue
        plan.update(side=side,actor=str(actor['id']),track=str(actor['source_person_ids'][0]),count=count)
        shot['step_seat']=plan
        results.append(dict(shot=sid,**plan))
    return results


def candidates(gray,hip,torso,sign,lsd):
    # Seek an edge continuing from below the hip towards the background,
    # then another parallel edge at least one riser below. No world scale.
    lines=lsd.detect(gray)[0]
    if lines is None:return []
    x,y,u,v=lines[:,0,:].T
    slope=(v-y)/np.where(abs(u-x)>1.,u-x,np.inf)
    height=y+slope*(hip[0]-x)
    lo=np.minimum((x-hip[0])*sign,(u-hip[0])*sign)
    hi=np.maximum((x-hip[0])*sign,(u-hip[0])*sign)
    keep=((hi-lo>.12*torso)&(lo<.53*torso)&(hi>.10*torso)&(abs(slope)<.32)
          &(height>hip[1]+.15*torso)&(height<hip[1]+.81*torso))
    arr=np.column_stack((height[keep],slope[keep],lo[keep],hi[keep]))
    result=[]
    for h,a,l,r in arr:
        if h>hip[1]+.43*torso or r<.15*torso:continue
        matched=(abs(arr[:,0]-h)<.027*torso)&(abs(arr[:,1]-a)<.07)
        if arr[matched,2].min()>.17*torso or arr[matched,3].max()<.29*torso:continue
        secondary=(arr[:,0]-h>.18*torso)&(arr[:,0]-h<.43*torso)&(abs(arr[:,1]-a)<.085)
        if not secondary.any():continue
        result.append([float(np.median(arr[matched,0])),float(np.median(arr[secondary,0])),float(np.median(arr[matched,1]))])
    return result


def detect(seq,src,side):
    import cv2
    lsd=cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD)
    hip=src[:,11+side]
    shoulder=src[:,5+side]
    knees=src[:,13+side]
    seen=(hip[:,2]>=.65)&(shoulder[:,2]>=.65)&(knees[:,2]>=.65)
    if seen.sum()<max(5.,.35*len(src)):return []
    torso=float(np.median(hip[seen,1]-shoulder[seen,1]))
    sign=np.sign(np.median(hip[seen,0]-knees[seen,0]))
    if not sign or torso<=0 or np.ptp(hip[seen,:2],axis=0).max()>.15*torso:return []
    anchor=np.median(hip[seen,:2],0)
    rows=[]
    count=0
    for i,im in enumerate(seq):
        count+=1
        res=candidates(im,anchor,torso,sign,lsd)
        if res:
            rows.append([i]+np.median(res,0).tolist())
    if count!=len(src) or len(rows)<.75*len(src):return []
    return rows



def estimate(seq,src,side):
    rows = detect(seq,src,side)
    if not rows:return
    lines=np.array(rows)[:,1:]
    mid=np.median(lines,axis=0)
    hip=src[:,11+side]
    seen=(hip[:,2]>=.65)&(src[:,5+side,2]>=.65)
    anchor = np.median(hip[seen,:2],0)
    size = np.median(hip[seen,1]-src[seen,5+side,1])
    if ((np.abs(lines-mid)[:,:2]>.055*size).any() or np.median(np.abs(lines-mid)[:,2])>.03):return
    return dict(anchor=anchor.tolist(),edge=mid.tolist(),torso=float(size),observations=len(lines))


def _visible_side(points, size, fps):
    # Deliberately require independent, co-visible evidence. An occluded hip
    # is not a standing leg and is not itself positive evidence of sitting.
    if (len(points) < .5*fps or not np.isfinite(points).all()): return
    wh=np.asarray(size)
    visible=(points[:,:,2]>=.65)&((points[:,:,:2]>0)&(points[:,:,:2]<wh)).all(2)
    head=visible[:,0]&visible[:,1:3].any(1)
    shoulder,hip,knee,ankle=[points[:,sl:sl+2,:2] for sl in [5,11,13,15]]
    torso=hip[:,:,1]-shoulder[:,:,1]
    reach=hip[:,:,0]-knee[:,:,0]
    face=hip[:,:,0]-points[:,0:1,0]
    stable=(head[:,None]&visible[:,5:7]&visible[:,11:13]&visible[:,13:15]&visible[:,15:17]
            &(torso>.22*wh[1])&(np.abs(reach)>.5*torso)&(face*reach>0)&(abs(face)>.3*torso)
            &(knee[:,:,1]<hip[:,:,1]-.16*torso)&(ankle[:,:,1]>knee[:,:,1]+.65*torso))
    side=int(np.argmax(stable.sum(0)))
    if stable[:,side].sum()<max(.22*fps,.35*len(points)):return
    if not (head&visible[:,5+side]&visible[:,13+side]&visible[:,15+side]).all():return
    if np.max(np.ptp(points[:,[0,5+side,13+side,15+side],:2],axis=0))>.06*wh[1]:return
    return side


def supported(points,measured,size,fps):
    if not np.isfinite(measured).all():return
    upper=measured[:,[4,5]]-measured[:,[1,2]]
    lower=measured[:,[4,5]]-measured[:,[7,8]]
    def norm(x):return np.linalg.norm(x,axis=-1).clip(1e-8)
    bend=180.-np.degrees(np.arccos(((upper*lower).sum(-1)/norm(upper)/norm(lower)).clip(-1.,1.)))
    if (not (bend>72.).all() or not (lower[:,:,2]/norm(lower)>.78).all()
            or np.max(np.ptp(measured[:,[1,2,4,5,7,8]],axis=0))>.045):return
    return _visible_side(points,size,fps)


def target(R,T,rest,R0,T0,rest0,P,source,size,fps):
    raw=_positions(R0,T0,rest0)
    side=supported(source,raw,size,fps)
    if side is None:return
    # Same hip-preserving pivot as fit_torso; no translation of the hip axis.
    prior=_positions(R,T,rest)
    pivot_world=prior[:,[1,2]].mean(1)
    aim=raw[:,15]-raw[:,[1,2]].mean(1)
    axis=R[:,0]@(rest[1]-rest[2])
    axis/=np.linalg.norm(axis,axis=1,keepdims=True).clip(1.e-8)
    current=prior[:,15]-pivot_world
    signed=(axis*np.cross(current,aim)).sum(1)
    linear=(current*aim).sum(1)-(current*axis).sum(1)*(aim*axis).sum(1)
    angle=np.arctan2(signed,linear)
    if np.ptp(angle)>.18 or not (np.abs(angle)<np.pi*.47).all():return
    pivot=(rest[1]+rest[2])*.5-rest[0]
    cross=np.cross(axis[:,None,:],np.eye(3)[None]).transpose(0,2,1)
    joints=[0,3,6,9,12,13,14]
    def score(x):
        uv=_project(P,x[:,[15,16,17,18,19,20,21]],size)
        if uv is None:return None,None
        ref=source[:,[0,5,6,7,8,9,10]]
        errors=np.linalg.norm(uv-ref[:,:,:2],axis=2)
        return np.sum(np.where(ref[:,:,2]>=.65,errors,0.),axis=1)/(ref[:,:,2]>=.65).sum(1),uv
    initial,puv=score(prior)
    if initial is None:return
    best=None
    for extra in np.deg2rad(np.arange(-10,13)):
        theta=(np.full_like(angle,np.median(angle)+extra)).clip(-np.pi*.45,np.pi*.45)
        c,s=np.cos(theta),np.sin(theta)
        delta=c[:,None,None]*np.eye(3)+s[:,None,None]*cross+(1.-c)[:,None,None]*axis[:,:,None]*axis[:,None,:]
        changed=R.copy()
        changed[:,joints]=delta[:,None]@R[:,joints]
        pinned=T+(R[:,0]-changed[:,0])@pivot
        q=_positions(changed,pinned,rest)
        after,uv=score(q)
        if after is None:continue
        if (np.max(np.abs(q[:,[1,2,4,5,7,8]]-prior[:,[1,2,4,5,7,8]]))>1e-6 or
                not (after<initial).all() or after.mean()>.7*initial.mean()):continue
        if best is None or after.mean()<best[0]:
            best=after.mean(),changed,pinned,dict(side=side,angles=np.degrees(theta),initial=initial,after=after,uv=uv,old=puv)
    return best


def bearing(R,T,geometry,P,level,size,evidence):
    if not evidence or np.ptp(level)>.001:return
    rest,verts,g=geometry
    q=_positions(R,T,rest)
    v=q[:,g]+(R[:,g]@(verts-rest[g])[None,:,:,None])[...,0]
    low=v[:,g==0]
    minimum=low[:,:,2].min(1)
    floor=float(np.median(level))
    top=float(minimum.min()-.001)
    if (np.ptp(minimum)>.011 or not .085<top-floor<.23 or
            not np.isfinite(v).all() or np.max(np.ptp(v[:,g==0],axis=0))>.07):return
    contact=low[low[:,:,2] <= top+.017]
    # Require the measured step rise to agree with the physical height of the
    # loaded pelvis above the floor. Leave a small margin for camera pitch.
    center=np.median(contact,axis=0)
    plane=np.stack([center,center])
    plane[:,2]=[top,floor]
    uv=_project(P,np.broadcast_to(plane,(len(P),2,3)),size)
    if uv is None:return
    rise=np.median(uv[:,1,1]-uv[:,0,1])
    front,lower,slope=evidence['edge']
    anchor=evidence['anchor'][0]
    torso=evidence['torso']
    if abs(rise/(lower-front)-1.)>.21 or np.ptp(uv[:,0],axis=0).max()>.05*torso:return
    # Local image derivatives of one horizontal world plane determine the
    # bearing angle. Signs are set by the camera, not by actor handedness.
    delta=np.vstack([np.zeros(3),.01*np.eye(3)[:2]])
    view=_project(P,np.broadcast_to(center+delta,(len(P),3,3)),size)
    if view is None:return
    jac=np.median(view[:,1:]-view[:,:1],axis=0)
    if abs(np.linalg.det(jac))<1.e-4:return
    across=np.linalg.solve(jac.T,[1.,slope])
    across/=np.linalg.norm(across)
    depth=np.array([-across[1],across[0]])
    if (depth@jac)[1]>0:depth*=-1
    if (across@jac)[0]<1.5:return
    base=contact[:,:2]@depth
    lo,hi=(contact[:,:2]@across).min()-.036,(contact[:,:2]@across).max()+.036
    near,far=base.min()-.036,max(base.min()+.22,base.max()+.05)
    # Project the near edge to cover the visible run on the far side of the hip.
    span=np.linspace(-1.5,1.5,151)+(lo+hi)*.5
    edge=span[:,None]*across+near*depth
    edge=np.column_stack((edge,np.full(len(span),top)))
    screen=_project(P,np.broadcast_to(edge,(len(P),len(edge),3)),size)
    if screen is None:return
    screen=np.median(screen,axis=0)
    sign=np.sign(anchor-np.median(uv[:,0,0]))
    if not sign or not (np.diff(screen[:,0])>0).all():return
    i=np.argmin(abs(screen[:,0]-anchor))
    j=np.argmin(abs(screen[:,0]-anchor-sign*.40*torso))
    if (abs(screen[i,0]-anchor)>.04*torso or abs(front-screen[i,1])>.34*torso or
            abs(screen[j,0]-anchor-sign*.40*torso)>.05*torso):return
    lo=min(lo,span[j]);hi=max(hi,span[j])
    if hi-lo>1.65 or far-near>.45:return
    pos=np.r_[(lo+hi)*.5*across+(near+far)*.5*depth,.5*(top+floor)]
    dimensions=np.array([hi-lo,far-near,top-floor])
    yaw=float(np.arctan2(across[1],across[0]))
    return dict(center=pos,size=dimensions,yaw=yaw,gap=minimum-top,step_px=screen[i,1],
                step_height_px=float(rise),top=top,front_corners=edge[[i,j]])


def adjust(R,T,rest,P,src,size,side):
    """Use one rigid rotation about the shoulder. Never change hinge motion."""
    observed=src[:,[5+side,7+side,9+side]]
    if ((observed[:,:,2]<.78).any() or not np.isfinite(observed).all() or
            np.max(np.ptp(observed[:,:,:2],axis=0))>.04*size[1]):return
    joints=[16+side,18+side,20+side]
    q=_positions(R,T,rest)[:,joints]
    delta=q[:,1:]-q[:,:1]
    def matrix(w):
        a=np.linalg.norm(w)
        if a<1e-7:return np.eye(3)
        axis=w/a
        return np.cos(a)*np.eye(3)+np.sin(a)*np.cross(axis,np.eye(3)).T+(1-np.cos(a))*np.outer(axis,axis)
    def score(w):
        uv=_project(P,delta@matrix(w).T+q[:,:1],size)
        return uv-observed[:,1:,:2] if uv is not None else np.full_like(observed[:,1:,:2],np.nan)
    w=np.zeros(3)
    stiffness=len(q)*(.28*size[1])**2
    before=score(w)
    for i in range(5):
        base=score(w)
        jac=np.stack([(score(w+d)-base).reshape(-1)*1000 for d in np.eye(3)*.001],axis=1)
        w+=np.linalg.solve(jac.T@jac+stiffness*np.eye(3),-jac.T@base.ravel()-stiffness*w)
    if not np.isfinite(w).all() or np.linalg.norm(w)>.25 or np.linalg.norm(w)<.03:return
    after=score(w)
    if np.any(np.linalg.norm(after,axis=2)>=np.linalg.norm(before,axis=2)):return
    changed=R.copy()
    changed[:,joints]=matrix(w)@R[:,joints]
    return changed,w


def _verify(context,rig,values,step,support):
    from mathutils.bvhtree import BVHTree
    from .agent_restore_animation import _ContactExposure
    mesh=values['meshes'][0][0]
    trunk=mesh.vertex_groups['hips'].index
    ids=[v.index for v in mesh.data.vertices if any(g.group==trunk and g.weight>.9 for g in v.groups)]
    if not ids or not support:return
    x,y,h=step['size']*.5
    c,s=np.cos(step['yaw']),np.sin(step['yaw'])
    basis=np.array([[c,s,0],[-s,c,0],[0,0,1]])
    verts=np.array([[u,v,z] for z in (-h,h) for u,v in ((-x,-y),(x,-y),(x,y),(-x,y))])@basis+step['center']
    if not np.allclose(values['floor'].at(verts[:4]),verts[:4,2],atol=.0005):return
    faces=[(3,2,1,0),(4,5,6,7)]+[(i,(i+1)%4,(i+1)%4+4,i+4)for i in range(4)]
    shape=BVHTree.FromPolygons(verts.tolist(),faces)
    for f in values['frames']:
        context.scene.frame_set(int(f))
        exposure=_ContactExposure(context)
        body=exposure.evaluated_surface(mesh)
        if not body:return
        low=np.asarray(body[1])[ids]
        contact=low[np.argmin(low[:,2])]
        gap=contact[2]-step['top']
        margin=(np.array([x,y])-np.abs(((contact-step['center'])@basis.T)[:2])).min()
        if not .0001<gap<.0125 or margin<.02:return
        for obj in exposure.visible:
            if obj==support:continue
            other=exposure.evaluated_surface(obj)
            if not other:continue
            if exposure.overlap(shape,other[0]):return
            if obj!=mesh and exposure.overlap(body[0],other[0]):return
    return True


def _pitch(P,step,evi,size):
    h=np.linalg.norm(P[:,1,:3],axis=1)
    if np.ptp(h)>.005*np.median(h):return
    focal=np.median(h)*.5*size[1]
    a=np.arctan((evi['edge'][0]-.5*size[1])/focal)-np.arctan((step['step_px']-.5*size[1])/focal)
    if not np.isfinite(a) or abs(a)>np.deg2rad(3.):return
    view=P.copy()
    view[:,1]=np.cos(a)*P[:,1]-np.sin(a)*h[:,None]*P[:,3]
    view[:,3]=np.cos(a)*P[:,3]+np.sin(a)/h[:,None]*P[:,1]
    return float(a),view


def _fit(context,entries,shot,actor,data):
    from . import base_bodies, previs_finish_ground as ground, previs_spectator_seat as sp
    from .previs_stage_scene import _new_piece
    from .previs_finish_collision import scan
    from .previs_finish_hinges import check
    from .compat import solid_material
    plan=shot['step_seat']
    active=[row for row in entries if str(row[3]['id'])==str(actor['id'])]
    if (len(active)!=1 or str(actor['id'])!=plan['actor'] or
            str(actor['source_person_ids'][0])!=plan['track'] or shot['end']-shot['first']!=plan['count']):return
    cam,rig,_,_=active[0]
    scene=context.scene
    size=data['width'],data['height']
    runs=sp._runs(active,shot,data)
    if not runs or len(runs[0][1])!=plan['count']:return
    values=ground._collect(context,cam,rig,shot,actor,data,{})
    if (not values or not values['floor'].surface or not values['present'].all()
            or values['constructed'].any() or values['gait'].any() or not values['ground_editable'].all()
            or not (values['angles']>70.).all() or not np.isfinite(values['foot_gap']).all()
            or np.min(values['foot_gap'])<-.003 or np.max(values['foot_gap'])>.023
            or np.max(values['foot_gap'].min(1))>.01):return
    source=values['source'][0]
    sampled=sp._sample(context,cam,runs,size)
    if not sampled:return
    R,T,P,geometry=sampled
    kind=int(actor['kind']=='BASE_2')
    rest0=base_bodies.data()['joints'][kind]@base_bodies.MODEL_TO_BODY
    with np.load(actor['data'],allow_pickle=False) as a:
        ans=target(R,T,geometry[0],a['world_rotations'],a['root_positions'],rest0,P,source,size,data['fps'])
    if not ans or ans[3]['side']!=plan['side']:return
    err,turn,root,info=ans
    frames=values['frames']
    step=bearing(turn,root,geometry,P,values['floor'].at(T),size,plan)
    if not step:return
    aim=_pitch(P,step,plan,size)
    if not aim:return
    pitch,view=aim
    arm=adjust(turn,root,geometry[0],view,source,size,plan['side'])
    sid=str(shot['id'])
    support=ground._ground_object(scene,sid)
    # A failed optional arm fit is discarded independently from the torso.
    for changed,rotation in ([arm] if arm is not None else [])+[(turn,None)]:
        with ground._GroundActionTrials(scene,rig,rig.pose.bones)as trial:
            trial.bind(trial.copy(trial.original))
            for f,r,t in zip(frames,changed,root):sp._write(scene,rig,[f],[r],t)
            post=ground._collect(context,cam,rig,shot,actor,data,{})
            if (not post or not np.allclose(post['legs'],values['legs'],atol=.00001,rtol=0)
                    or not _verify(context,rig,values,step,support)):continue
            hits=scan(context,entries,data,frames_by_shot={sid:frames})[sid]
            if (hits['contacts'] or hits['unmeasured']
                    or any(row.get('failed') for row in check(scene,active,data['fps'],repair=False))):continue
            piece=_new_piece(scene,shot,'台阶','stairs',step['center'],step['size'],
                             solid_material('台阶',(.22,.25,.28,1.)),yaw=step['yaw'])
            piece['octap_previs_seat_actor']=str(actor['id'])
            rig['octap_seated_contact_id']=piece.name
            trial.commit(trial.animation.action)
            return dict(shot=sid,actor=str(actor['id']),piece=piece.name,torso_fit_error_px=float(err),
                        turn_deg=float(np.median(info['angles'])),pitch_rad=pitch,
                        shoulder_deg=float(np.degrees(np.linalg.norm(rotation))) if rotation is not None else 0.)


def install(context,cast,data):
    """Call in the default fresh block assembly before the temporal checkpoint."""
    saved=context.scene.frame_current
    results=[]
    try:
        for shot in data.get('shots',()):
            if not shot.get('step_seat'):continue
            actor=_actor(data,shot)
            if not actor:continue
            entries=[r for r in cast if str(r[2]['id'])==str(shot['id'])]
            if len(entries)!=len(shot['actors']):continue
            row=_fit(context,entries,shot,actor,data)
            if row:results.append(row)
    finally:
        if context.scene.frame_current!=saved:context.scene.frame_set(saved)
    return results


def _framing(old,new,box,size):
    """Both visible height and overlap with the source box protect cropped actors."""
    if old is None or new is None or not np.isfinite(old).all() or not np.isfinite(new).all():return False
    a=np.asarray(box[:2]);b=np.asarray(box[2:])
    if np.any(b<=a):return False
    def dims(points):
        low=points.min(1).clip(0,size)
        high=points.max(1).clip(0,size)
        inter=np.maximum(0,np.minimum(high,b)-np.maximum(low,a)).prod(1)
        union=(high-low).prod(1)+(b-a).prod()-inter
        return low,high,inter/union
    lo,hi,score=dims(old)
    start,stop,better=dims(new)
    if (np.any(stop-start<.96*(hi-lo)) or np.min(better)<.35 or np.any(better+1.e-5<score)):return False
    return True


def _framing_trial(context,entries,row,size):
    from mathutils import Quaternion
    from . import previs_finish_ground as ground
    from .compat import action_curves
    from .agent_restore_animation import _ContactExposure
    scene=context.scene
    cam,_,shot,_=entries[0]
    if (any(r[0]!=cam for r in entries) or cam.parent or cam.constraints
            or cam.rotation_mode!='QUATERNION' or not cam.animation_data
            or cam.data.type!='PERSP' or cam.data.shift_y or cam.data.shift_x):return
    animation=cam.animation_data
    action=animation.action
    slot=animation.action_slot
    optics=cam.data.animation_data
    joint=optics is not None and optics.action==action and optics.action_slot!=slot
    if (not slot or not action or action.users!=1+int(joint) or animation.nla_tracks or animation.drivers
            or any(fc.modifiers or fc.mute for fc in action_curves(action))):return
    if any(marker.camera==cam and marker.frame!=shot['first']+1 for marker in scene.timeline_markers):return
    boxes={str(r['actor']):r.get('box')for r in shot['stage_roles']['actors']}
    changed=[rig for _,rig,_,a in entries if str(a['id'])==row['actor']]
    if (len(changed)!=1 or changed[0].get('octap_seated_contact_id')!=row['piece']
            or not scene.objects.get(row['piece'])):return
    pitch=row['pitch_rad']
    frames=list(range(shot['first']+1,shot['end']+1))
    delta=Quaternion((1.,0.,0.),pitch)
    meshes={}
    for _,rig,_,a in entries:
        key=str(a['id'])
        samples=list(ground._mesh_samples(rig))
        if key not in boxes or not boxes[key] or len(samples)!=1:return
        meshes[key]=samples[0][0]
    surfaces={key:[] for key in meshes}
    views=[]
    for frame in frames:
        scene.frame_set(frame)
        if scene.camera!=cam:return
        exposure=_ContactExposure(context)
        views.append(np.asarray(cam.calc_matrix_camera(exposure.graph,x=size[0],y=size[1])@cam.matrix_world.inverted()))
        for key,obj in meshes.items():
            body=exposure.evaluated_surface(obj)
            if obj not in exposure.visible or not body:return
            surfaces[key].append(np.asarray(body[1]))
    views=np.asarray(views)
    h=np.linalg.norm(views[:,1,:3],axis=1)
    revised=views.copy()
    revised[:,1]=np.cos(pitch)*views[:,1]-np.sin(pitch)*h[:,None]*views[:,3]
    revised[:,3]=np.cos(pitch)*views[:,3]+np.sin(pitch)/h[:,None]*views[:,1]
    spans=[]
    for key,points in surfaces.items():
        old=_project(views,np.asarray(points),size)
        new=_project(revised,np.asarray(points),size)
        if not _framing(old,new,boxes[key],size):return
        spans.append((new[:,:,0].min(1),new[:,:,0].max(1)))
    if len(spans)==2:
        (a,b),(c,d)=spans
        if not (np.all(b<c) or np.all(d<a)):return
    # Camera and lens may share a multi-slot action. Keep every channel, time
    # and interpolation mode, touching only this shot's dense quaternion keys.
    curves=[fc for fc in action_curves(action,slot,require_slot=True) if fc.data_path=='rotation_quaternion']
    if len(curves)!=4 or {fc.array_index for fc in curves}!=set(range(4)):return
    curves.sort(key=lambda fc:fc.array_index)
    times=[k.co.x for k in curves[0].keyframe_points]
    if not times or times[0]<frames[0]-.001 or times[-1]>frames[-1]+.001:return
    for fc in curves:
        if ([key.co.x for key in fc.keyframe_points]!=times or
                any(key.interpolation!='LINEAR' for key in fc.keyframe_points)):return
    original=[[key.co.y for key in fc.keyframe_points] for fc in curves]
    rotations=[Quaternion(q)@delta for q in zip(*original)]
    def write(values):
        for curve,channel in zip(curves,values):
            for key,value in zip(curve.keyframe_points,channel):key.co.y=value
            curve.update()
        action.update_tag()
    committed=False
    try:
        write([[rot[fc.array_index] for rot in rotations] for fc in curves])
        for frame,reference in zip(frames,revised):
            scene.frame_set(frame)
            graph=context.evaluated_depsgraph_get()
            loaded=np.asarray(cam.calc_matrix_camera(graph,x=size[0],y=size[1])@cam.matrix_world.inverted())
            if not np.allclose(loaded[[0,1,3]],reference[[0,1,3]],rtol=0.,atol=.00002):return
        committed=True
    finally:
        if not committed:write(original)
    return True


def frame_view(context,cast,data,results):
    """Apply a constant camera pitch only after editable curve publication."""
    saved=context.scene.frame_current
    try:
        for row in results:
            entries=[r for r in cast if str(r[2]['id'])==row['shot']]
            if not entries or len(entries)!=len(entries[0][2]['actors']):continue
            row['pitched']=bool(_framing_trial(context,entries,row,(data['width'],data['height'])))
    finally:
        if context.scene.frame_current!=saved:context.scene.frame_set(saved)
