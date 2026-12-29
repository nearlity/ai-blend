"""Recover a sustained two-ended lock from independently observed wrists and sleeve."""
from pathlib import Path

import numpy as np


def _smooth(points, width):
    from scipy.ndimage import gaussian_filter1d
    return gaussian_filter1d(points,width,axis=0,mode='nearest')


def _line(ticks,values,n):
    return np.stack([np.interp(np.arange(n),ticks,v) for v in np.asarray(values).T],axis=1)


def _cuff(image,far,anchor,width):
    import cv2
    y,cr,cb=cv2.split(cv2.cvtColor(image,cv2.COLOR_BGR2YCrCb))
    hsv=cv2.cvtColor(image,cv2.COLOR_BGR2HSV)
    # Require a compact warm foreground patch against a
    # long contrasting dark sleeve. Do not infer a hold from a pose alone.
    tone=np.median(y)
    skin=((cr>136)&(cb<120)&(y>max(42,tone))&(hsv[:,:,0]<21))
    dark=(y<tone*.68)&(cr<137)
    _,_,boxes,_=cv2.connectedComponentsWithStats(skin.astype('uint8'))
    choices=[]
    for x,v,w,h,area in boxes[1:]:
        if (not .39*width<w<1.12*width or not .20*width<h<1.75*width
                or not .14*width**2<area<.9*width**2 or v<.22*width):
            continue
        cx,cy=x+.50*w,v+min(.48*h,.36*width)
        if not (.50*width<cx-far[0]<2.1*width and 1.54*width<cx-anchor[0]<3.3*width):
            continue
        left=int(cx-.53*width)
        bottom=min(len(y),round(cy+.70*width))
        sample=dark[int(cy):bottom,max(0,int(anchor[0]+.73*width)):left]
        if sample.size<.21*width**2 or sample.mean()<.50:
            continue
        choices.append((cx,cy))
    if len(choices)==1:
        return choices[0]


def _evidence(frames,faces,obs,fps):
    n,h,w=frames.shape[:3]
    if faces.shape!=(2,n,4) or obs.shape!=(2,n,17,3) or not np.isfinite(faces).all():
        return
    near,far=faces
    width=np.median(near[:,2])
    sign=1 if np.median(far[:,0]-near[:,0])>0 else -1
    if sign<0:
        frames=frames[:,:,::-1]
        obs=obs.copy()
        obs[:,:,1:]=obs[:,:,1:].reshape(2,n,8,2,3)[:,:,:,::-1].reshape(2,n,16,3)
        obs[:,:,:,0]=w-obs[:,:,:,0]
        near,far=faces.copy()
        for face in (near,far):
            face[:,0]=w-face[:,0]
            face[:,3]*=-1
    if (not .23*h<width<.50*h or np.mean((far[:,0]-near[:,0])>1.05*width)<.70
            or not .57*width<np.median(far[:,2])<1.12*width
            or np.mean(near[:,1]-far[:,1]>.34*width)<.58):
        return
    wrist=obs[0,:,10]
    arm=obs[1,:,7]
    reliable=((wrist[:,2]>.5)&(wrist[:,0]-near[:,0]>.04*width)&(wrist[:,0]-near[:,0]<1.05*width)
              &(wrist[:,1]-near[:,1]>.45*width)&(wrist[:,1]-near[:,1]<1.65*width))
    outer=(arm[:,2]>.45)&(arm[:,0]>far[:,0]+width)
    if (reliable.mean()<.37 or outer.sum()<max(4,.24*fps)
            or np.mean(obs[:,:,13:,2]>.5)>.025 or np.mean(obs[0,:,9,2]>.48)>.26):
        return
    anchors=_line(np.flatnonzero(reliable),wrist[reliable,:2],n)
    found=[]
    for i,image in enumerate(frames):
        cue=_cuff(image,far[i],anchors[i],width)
        if cue:
            found.append([i,*cue])
    if len(found)<max(.42*n,.4*fps):
        return
    ticks,x,y=np.asarray(found).T
    if (ticks[0]>.18*fps or ticks[-1]<.52*n or np.max(np.diff(ticks))>.30*fps
            or np.ptp(x)>.75*width or y[-1]-np.median(y[:3])<.74*width
            or np.max(abs(np.diff(y)/np.diff(ticks)))>.61*width):
        return
    # Additional lower grip by the rear actor's free arm must have
    # its own wrist trajectory. Do not mirror a missing arm.
    extra=obs[1,:,9,:]
    live=extra[:,2]>.5
    touch=np.flatnonzero(live&(extra[:,1]>near[:,1]+.76*width)&(extra[:,0]<np.median(x)))
    if not live.any() or not len(touch):
        return
    initial=np.flatnonzero(live)[0]
    last=touch[0]
    if extra[initial,0]-extra[last,0]<width*.60:
        return
    # Trajectory after the sleeve exits: the lower face must approach
    # the upper face horizontally and recede. A stationary discussion,
    # mutual hug or a cut without a witnessed release has no such tail.
    end=int(ticks[-1])
    if (not .29*fps<n-end-1<.73*fps or near[-1,0]-near[end,0]<.50*width
            or near[-1,2]>.95*near[end,2] or last>end-.32*fps):
        return
    target=_smooth(_line(ticks,np.stack([x,y],1),n),.055*fps)
    return dict(near=near[:,:4].tolist(),far=far[:,:4].tolist(),grip=target.tolist(),
                width=float(width),hand=_smooth(anchors,.055*fps).tolist(),sign=sign,
                approach=int(last),start=int(initial),end=end,size=[w,h])


def observe(shot,data,cancel):
    if __package__:
        from . import previs_source_joints as joints
    else:
        import previs_source_joints as joints
    actors=shot.get('actors',())
    n=shot['end']-shot['first']
    fps=data['fps']
    if (len(actors)!=2 or not .82*fps<n<4*fps
            or any(shot.get(k) for k in ('held_props','grasp_segments','detail_view','contact_groups','vehicle_view'))
            or any(a.get('support') or a.get('presence') or a.get('schematic') for a in actors)
            or any((a.get('continuity_subject') or {}).get('kind')!='portrait_pair'
                   or a['continuity_subject'].get('confirmed',0)<max(.14*n,.19*fps)
                   or any(a['continuity_subject'].get(k) for k in ('overlap','sideways')) for a in actors)):
        return
    w,h=data['width'],data['height']
    if not 1.3<w/h<2.5 or n>192:
        return
    factor=w/384.
    faces=[]
    for a in actors:
        with np.load(a['continuity_subject']['path'],allow_pickle=False) as f:
            face=f['targets'][:,:4].astype(float)
            if len(face)!=n:
                return
            face[:,:3]/=factor
            faces.append(face)
    obs=np.stack([joints.observations(shot,a,(w,h),fps)for a in actors])
    obs[...,:2]/=factor
    import cv2
    folder=Path(shot['camera']).parents[1]
    cap=cv2.VideoCapture(str(folder/'input.mp4'),cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,1])
    frames=[]
    try:
        for i in range(n):
            if i%6==0:cancel()
            ok,im=cap.read()
            if not ok:return
            frames.append(cv2.resize(im,(384,round(h/factor)),interpolation=cv2.INTER_AREA))
    finally:
        cap.release()
    plans=[]
    frames=np.stack(frames)
    for order in ((0,1),(1,0)):
        plan=_evidence(frames,np.array(faces)[list(order)],obs[list(order)],fps)
        if plan:
            plans.append(dict(plan,holder=actors[order[0]]['id'],held=actors[order[1]]['id']))
    if len(plans)==1:return plans[0]


def collect(data,cancel,retake=None):
    if (data.get('block_model')!='REFERENCE' or any(data.get('cast_signature') or ())
            or data.get('motion_profile')!='SIMPLIFIED'):
        return
    for shot in data['shots']:
        if retake and str(shot['id'])!=str(retake):
            continue
        shot.pop('arm_lock',None)
        if shot.get('forearm_exchange') or shot.get('edge_reach'):
            continue
        try:
            evidence=observe(shot,data,cancel)
        except (ValueError,OSError,KeyError,IndexError):
            continue
        if evidence:
            shot['arm_lock']=evidence


def _unit(v):
    return v/max(np.linalg.norm(v),1.e-8)


def _axis(axis,reference):
    z=_unit(axis)
    x=_unit(np.cross(reference,z))
    return np.stack([x,np.cross(z,x),z],axis=1)


def _rotate(body,side,elbow,tip,reference):
    a,b=side+'upper_arm',side+'forearm'
    origin=body.point(a)
    forearm=tip-elbow
    for name,src,start,goal,up in (
            (a,body.rest[b]-body.rest[a],origin,elbow,forearm),
            (b,body.ends[b]-body.rest[b],elbow,tip,reference)):
        mat=_axis(goal-start,up)@_axis(src,np.array([0.,-1.,0.])).T
        body.parts[name]=mat
        body.shapes[name]=(body.skin[name]-body.rest[name])@mat.T+start


def _lengths(body,side):
    fore=side+'forearm'
    return (np.linalg.norm(body.rest[fore]-body.rest[side+'upper_arm']),
            np.linalg.norm(body.ends[fore]-body.rest[fore]))


def _arm(body,side,goal,bend,reference):
    origin=body.point(side+'upper_arm')
    delta=goal-origin
    a,b=_lengths(body,side)
    d=np.clip(np.linalg.norm(delta),abs(a-b)+.003,a+b-.001)
    axis=_unit(delta)
    along=(a*a-b*b+d*d)/(2*d)
    elbow=origin+along*axis+np.sqrt(max(0.,a*a-along*along))*_unit(bend-(bend@axis)*axis)
    _rotate(body,side,elbow,origin+d*axis,reference)


def _edges(points):
    u=points[[1,2,4]]-points[0]
    return u,np.cross(u,np.roll(u,1,axis=0))


def _gap(a,b):
    x,m=_edges(a)
    y,n=_edges(b)
    axes=np.vstack([m,n,np.cross(x[:,None],y[None,:]).reshape(-1,3)])
    axes=axes/np.maximum(1.e-10,np.linalg.norm(axes,axis=1))[:,None]
    p=a@axes.T
    q=b@axes.T
    return max((p.min(0)-q.max(0)).max(),(q.min(0)-p.max(0)).max())


def _close(body,side,target,pole,reference,normal,peers):
    # Choose a near-side solution using the measured limb lengths.
    def evaluate(distance):
        _arm(body,side,target+distance*normal,pole,reference)
        skin=body.shapes[side+'forearm']
        return min(_gap(skin,p) for p in peers)
    lo,hi=.05,.26
    for _ in range(9):
        v=(lo+hi)/2
        if evaluate(v)>.005:
            hi=v
        else:
            lo=v
    evaluate(hi)


def _depth(body,plan,focal):
    # Match head scale before solving a depth ambiguity. The proxy head
    # includes padding around the visible face.
    return .86*np.ptp(body.skin['head'][:,0])*focal/plan['width']


def _poses(bodies,plan,focal,fps,floor):
    from .previs_forearm_exchange import _plant
    holder,held=bodies
    w,h=plan['size']
    s=plan['sign']
    x=np.array([s,0.,0.])
    y=np.array([0.,1.,0.])
    z=np.array([0.,0.,1.])
    right,left=('right_','left_') if s>0 else ('left_','right_')
    end=plan['end']
    depth=_depth(holder,plan,focal)
    # Only a growing roll of the far face with a closing head separation
    # supports the back turn. Keep the ordinary release for a shallow lean.
    roll_delta=np.median(np.asarray(plan['far'])[:max(2,int(.14*fps)),3])-plan['far'][end][3]
    pivoting=roll_delta>.18 and plan['near'][-1][0]-plan['near'][end][0]>.82*plan['width']
    result=[[],[]]
    def ease(v):
        t=np.clip(v,0.,1.)
        return t*t*(3.-2.*t)
    def rot(angle):
        a,b=np.cos(angle),s*np.sin(angle)
        return np.array([[a,-b,0.],[b,a,0.],[0.,0.,1.]])
    def point(u,v,depth):
        return np.array([s*(u-w*.5)*depth/focal,depth,(h*.5-v)*depth/focal])
    def place(body,head,yaw,gaze):
        basis=rot(yaw)
        center=.5*(body.skin['head'].max(0)+body.skin['head'].min(0))-body.pivot
        body.place(head-basis@center,basis)
        body.parts['head']=rot(gaze)
        _plant(body,floor)
    for t,(near,far,wrist,cuff) in enumerate(zip(plan['near'],plan['far'],plan['hand'],plan['grip'])):
        # Only the missing depth and pole constraints are inferred. Arrival,
        # release, head positions, elbow cuff and opposite wrist come from
        # different measurements, parameterised in time and in camera space.
        turn=ease((t-end+.12*fps)/(len(plan['near'])-end-1+.12*fps))
        drop=ease((t-end+.24*fps)/(.52*fps))
        arrive=ease((t-plan['start'])/max(1,plan['approach']-plan['start']))
        head=point(*near[:2],depth+.31*turn+.125*ease((t-end+.23*fps)/(.24*fps))*(1-turn))
        place(holder,head,-.085+.06*turn,.33+.39*turn-near[3])
        holder.parts[right+'shoulder']=rot(.47+.12*drop)
        holder.parts[left+'shoulder']=rot(-.53)
        hidden=point(*far[:2],depth+.20-.43*turn)
        # Leave room for the second arm as the rear shoulder comes forward.
        hidden+=x*(.075+.12*turn+.43*turn*(1.-turn))
        place(held,hidden,1.13-.11*turn,.38+far[3])
        held.parts[left+'shoulder']=rot(.34+.58*turn)
        held.parts[right+'shoulder']=rot(1.30+.26*drop-.11*turn)
        start=held.point(right+'upper_arm')
        a,b=_lengths(held,right)
        elbow_target=point(*cuff,depth-.22)+.035*x+.22*drop*x-.15*turn*x-.015*drop*z-.105*drop*y-.26*turn*y
        elbow=start+a*_unit(elbow_target-start)
        tip_target=point(wrist[0]+turn*.51*plan['width'],wrist[1]-.51*plan['width']+.14*drop*plan['width'],depth-.20-.11*drop-.22*turn)
        # Keep the wrist attached through the observed downward drag.
        # Unlock the elbow first, then swing below the foreground arm.
        release=ease((t-end+.10*fps)/(.35*fps))
        swing=ease((t-end-.086*fps)/(.31*fps))*1.95
        ray=_unit(tip_target-elbow)
        tip=elbow+b*np.array([ray[0]*np.cos(swing)-s*ray[2]*np.sin(swing),ray[1],
                              s*ray[0]*np.sin(swing)+ray[2]*np.cos(swing)])
        _rotate(held,right,elbow,tip,y)
        for side,d,pole in ((right,.91,-.35*x-.46*z-.19*y),(left,.26,.48*x-.62*z-.47*y)):
            goal=elbow+(tip-elbow)*d
            _close(holder,side,goal,pole,x,-y,[held.shapes[right+'forearm'],held.shapes[right+'upper_arm']])
            leave=release if side==left else ease((t-end-.01*fps)/(.25*fps))
            if leave:
                grip=holder.shapes[side+'forearm'][::2].mean(0)
                rest=holder.point(side+'upper_arm')-.58*z-(.27-.10*turn)*y+(.04 if side==left else -.06)*x
                _arm(holder,side,grip+(rest-grip)*leave-(4*leave*(1.-leave))*.075*y,pole,x)
        # The second, later wrist goes to the opposite side of the near rod.
        free=held.point(left+'upper_arm')
        other=holder.shapes[left+'forearm']
        start_free=free+.35*x-.25*y-.08*z+drop*(-.09*x+.045*y-.44*z)
        start_free-=.070*ease((turn-.42)/.35)*(1.-ease((turn-.77)/.22))*x
        pole=.96*x+(.55-.73*drop)*z+(-.09+.61*drop)*y
        reach=other.mean(0)+.064*x-.045*z
        _close(held,left,reach,pole,x,y,[other])
        endpoint=held.shapes[left+'forearm'][::2].mean(0)
        close=arrive*(1-.88*ease((t-end+.36*fps)/(.38*fps)))
        _arm(held,left,start_free+(endpoint-start_free)*close,pole,x)
        # After disengagement close the lateral gap as a rigid whole.
        held.move(-(.134*x+.118*y)*ease((turn-.42)/.58))
        for out,body in zip(result,bodies):
            out.append(body.result())
        if not pivoting:
            continue
        # After the held wrist drops out of view, rotate the released
        # pose around the face track. Keep the plant solver's previous
        # basis local to its original heading.
        spin=ease((t-end-.062*fps)/(len(plan['near'])-1-end-.062*fps))
        hip,parts=result[1][-1]
        pivot=held.point('head')
        turn_body=rot(1.64*spin)
        swing_center=pivot+turn_body@(hip-pivot)
        swing_center+=(-.062*x-.14*y)*4*spin*(1-spin)+.047*x*spin+.047*x*ease((spin-.73)/.27)
        result[1][-1]=swing_center,{k:turn_body@r for k,r in parts.items()}
        # Recover the witnessed sideways lean as the taller profile turns.
        # Rotate the torso as a unit above the spine, without tipping either sole.
        angle=s*np.clip(far[3],-.35,.35)*4*turn*(1.-turn)*spin**.25
        c,v=np.cos(angle),np.sin(angle)
        lean=np.array([[c,0.,v],[0.,1.,0.],[-v,0.,c]])
        for name,r in result[1][-1][1].items():
            if name!='hips' and not name.endswith(('thigh','shin')):
                result[1][-1][1][name]=lean@r
        for role,obs in enumerate((near,far)):
            roll=np.clip(s*obs[3],-.16,.16)
            u,v=np.cos(roll),np.sin(roll)
            tilt=np.array([[u,0.,v],[0.,1.,0.],[-v,0.,u]])
            parts=result[role][-1][1]
            parts['head']=tilt@parts['head']
        rear=result[1][-1][1]
        rear['head']=rot(.88*spin)@rear['head']
        nod=np.clip((near[1]-plan['near'][end][1])/plan['width'],0.,.5)*spin*.55
        a,b=np.cos(nod),np.sin(nod)
        front=result[0][-1][1]
        front['head']=front['head']@np.array([[1.,0.,0.],[0.,a,-b],[0.,b,a]])
    return result

def _verify(scene,frames,meshes,plan,surface):
    """Inspect the installed sparse actions, including any interpolated frames."""
    import bpy
    from mathutils.bvhtree import BVHTree
    graph=bpy.context.evaluated_depsgraph_get()
    faces=[[p.vertices[:] for p in m.data.polygons] for m in meshes]
    right,left=('right_','left_') if plan['sign']>0 else ('left_','right_')
    arms=[]
    for mesh in meshes:
        groups=[]
        for k in (right,left):
            index=mesh.vertex_groups[k+'forearm'].index
            groups.append([v.index for v in mesh.data.vertices if any(g.group==index and g.weight>.90 for g in v.groups)])
        arms.append(groups)
    previous=None
    for i,frame in enumerate(frames):
        scene.frame_set(frame)
        trees=[]
        rods=[]
        for mesh,polygons,parts in zip(meshes,faces,arms):
            obj=mesh.evaluated_get(graph)
            if mesh.hide_render or len(obj.data.vertices)!=len(mesh.data.vertices):
                return False
            v=[obj.matrix_world@p.co for p in obj.data.vertices]
            trees.append(BVHTree.FromPolygons(v,polygons))
            xyz=np.asarray(v)
            foot=xyz[xyz[:,2].argmin()]
            level=surface.at(foot[None])[0]
            if not np.isfinite(level) or not -.001<foot[2]-level<.012:
                return False
            rods.append(xyz[parts])
        if trees[0].overlap(trees[1]):
            return False
        rods=np.stack(rods)
        if previous is not None and np.linalg.norm(rods-previous,axis=-1).max()>.265:
            return False
        previous=rods
        if i<plan['end']*.80:
            gaps=[_gap(piece,rods[1,0]) for piece in rods[0]]
            if min(gaps)<.0005 or max(gaps)>.022:
                return False
    return True


def _install(scene,cam,rigs,frames,plan,fps,blockout,clear):
    import bpy
    from contextlib import ExitStack
    from . import previs_acro_support as ac
    from .previs_finish_ground import _GroundActionTrials, _floor
    from .compat import action_curves
    scene.frame_set(frames[0])
    geom=[ac._geometry(r) for r in rigs]
    if not all(g and g[0].shoulder_fk for g in geom):
        return
    bodies,meshes=map(list,zip(*geom))
    if any(len(b.skin[side+'forearm'])!=8 for b in bodies for side in ('right_','left_')):
        return
    if (cam.type!='CAMERA' or cam.data.type!='PERSP' or cam.parent or cam.constraints
            or cam.data.shift_x or cam.data.shift_y):
        return
    matrix=np.array(cam.matrix_world)
    c=matrix[:3,3]
    orient=matrix[:3,[0,2,1]]*np.array([1.,-1.,1.])
    if not np.allclose(orient[:,2],[0.,0.,1.],atol=.002):
        return
    w,h=plan['size']
    graph=bpy.context.evaluated_depsgraph_get()
    focal=cam.calc_matrix_camera(graph,x=w,y=h)[0][0]*w*.5
    depth=_depth(bodies[0],plan,focal)
    if not .82<depth<1.14:
        return
    occupied=False
    for frame in frames:
        scene.frame_set(frame)
        occupied|=any(o not in meshes and o.type in {'MESH','CURVE','FONT','SURFACE'} and o.visible_get()
                      and o.get('octap_blockout_kind')!='HULL'
                      and not o.get('octap_set_asset','').endswith('/ground') for o in scene.objects)
        if (scene.camera!=cam or not np.allclose(np.array(cam.matrix_world),matrix,atol=.0001)
                or abs(cam.calc_matrix_camera(graph,x=w,y=h)[0][0]*w*.5-focal)>.01):
            return
    surface=_floor(scene,rigs[0].get('octap_previs_shot_id'),blockout)
    floor=surface.at(np.array([tuple(r.matrix_world@r.pose.bones['hips'].head)for r in rigs]))
    if not np.isfinite(floor).all() or np.ptp(floor)>.01:
        return
    relative=floor[0]-c[2]
    # A horizontal camera near eye level otherwise forces the upper head
    # far above a standing actor. Translate only a dedicated static camera
    # with a blank backdrop and real floor, never a shared set or lens.
    far=np.asarray(plan['far'])
    required=np.max((h*.5-far[:,1])/focal)*(depth+.20)
    height=bodies[1].skin['head'].mean(0)[2]-bodies[1].skin['left_shin'][:,2].min()
    shift=max(0.,required-relative-height)
    if shift:
        marks=[m.frame for m in scene.timeline_markers if m.camera==cam]
        if (shift>.29 or occupied or marks!=[frames[0]] or cam.users!=1
                or not cam.animation_data or not cam.animation_data.action or cam.animation_data.drivers):
            return
    with ExitStack() as stack:
        trials=[]
        for obj in [*rigs]+([cam] if shift else []):
            if not obj.animation_data or not obj.animation_data.action:
                return
            bones=list(obj.pose.bones) if obj.type=='ARMATURE' else []
            trial=stack.enter_context(_GroundActionTrials(scene,obj,bones))
            action=trial.copy(trial.original)
            trial.bind(action)
            trials.append((trial,action))
            if obj==cam:
                curves=[c for c in action_curves(action,obj.animation_data.action_slot)
                        if c.data_path=='location' and c.array_index==2]
                if len(curves)!=1:
                    return
                for p in curves[0].keyframe_points:
                    p.co.y-=shift
                curves[0].update()
                c[2]-=shift
        poses=_poses(bodies,plan,focal,fps,relative+shift)
        for rig,track in zip(rigs,poses):
            if len(track)!=len(frames) or not all(np.isfinite(hip).all() and
                    np.allclose(np.linalg.det(np.stack(list(parts.values()))),1.,atol=.001) for hip,parts in track):
                return
            keys=[(c+orient@hip,{k:orient@r for k,r in parts.items()}) for hip,parts in track]
            if not ac._bind(scene,rig,keys,frames,group='双人控臂'):
                return
        if not clear() or not _verify(scene,frames,meshes,plan,surface):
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
            plan=shot.get('arm_lock')
            if not plan or retake and str(shot['id'])!=str(retake):
                continue
            rows=[r for r in cast if r[2] is shot]
            rigs={r[3]['id']:r[1] for r in rows}
            if (len(rows)!=2 or set(rigs)!={plan['holder'],plan['held']}
                    or any(_locked(r) or r.parent or r.constraints
                           or r.get('octap_block_preset')!='REFERENCE' or r.get('octap_custom_character')
                           for r in rigs.values())):
                continue
            frames=list(range(shot['first']+1,shot['end']+1))
            def clear():
                report=previs_finish_collision.scan(bpy.context,rows,dict(data,shots=[shot])).get(str(shot['id']))
                return report and not report.get('contacts') and not report.get('unmeasured')
            if _install(scene,rows[0][0],[rigs[plan['holder']],rigs[plan['held']]],frames,plan,data['fps'],blockout,clear):
                changed.append(shot['id'])
    finally:
        scene.frame_set(initial)
    return changed
