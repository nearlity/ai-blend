"""One fixed seat for a witnessed sit/stand change in an otherwise empty set."""
import numpy as np

from . import previs_seated_contact as seated
from .previs_deck_contact import _positions


def _weights(indices,event):
    a,b=event['transition_range']
    t=np.clip((indices-a)/max(1,b-a),0.,1.)
    t=t if event['transition']=='sit' else 1.-t
    return t*t*(3.-2.*t)


def _interpolate(a,b,w):
    # Short arc between measured and supported poses, without Euler seams.
    m=a+(b-a)*w[:,None,None,None]
    u,_,v=np.linalg.svd(m)
    if (np.linalg.det(u@v)<0).any():
        return
    return u@v


def _low(rot,pos,rest,vertices,groups,parts):
    low=[]
    for j in parts:
        mesh=vertices[groups==j]-rest[j]
        if len(mesh):
            low.append(pos[:,j,2]+(rot[:,j,2]@mesh.T).min(axis=1))
    return np.stack(low,axis=1)


def _trunk_box(rotation,joints,body):
    # The mesh's bottom ring follows the hips, its top follows the chest.
    # A rigid pelvis box alone misses the forward lean during a sit-down.
    rest,vertices,groups=body
    trunk=vertices[groups==0]
    if len(trunk)<8 or np.ptp(trunk[:,1])<.25:
        return
    lo,hi=trunk.min(0),trunk.max(0)
    a,b=(lo+hi)/2,(lo+hi)/2
    a[1],b[1]=lo[1],hi[1]
    lower=joints[:,0]+rotation[:,0]@(a-rest[0])
    upper=joints[:,9]+rotation[:,9]@(b-rest[9])
    span=upper-lower
    height=np.linalg.norm(span,axis=1)
    if height.min()<.10:
        return
    y=span/height[:,None]
    z=np.cross(rotation[:,0,:,0],y)
    length=np.linalg.norm(z,axis=1)
    if length.min()<.2:
        return
    z/=length[:,None]
    axes=np.stack((np.cross(y,z),y,z),axis=2)
    half=np.broadcast_to((hi-lo)*.5,lower.shape).copy()
    half[:,1]=.5*height
    return .5*(lower+upper),axes,half


def _tilts(segment):
    # Small arcs around the fixed elbow. Preserve the reference block and
    # wrist length; vary forearm direction only, never roll about its axis.
    axis=segment/np.linalg.norm(segment)
    a=np.cross(axis,np.eye(3)[np.argmin(abs(axis))])
    a/=np.linalg.norm(a)
    b=np.cross(axis,a)
    azimuth=np.arange(24)*np.pi/12
    angle=np.r_[0.,np.repeat(np.radians(np.arange(2.,31.,2.)),len(azimuth))]
    uv=np.tile(azimuth,(len(angle)-1)//len(azimuth))
    unit=np.sin(uv[:,None])*a+np.cos(uv[:,None])*b
    vec=np.vstack((np.zeros(3),angle[1:,None]*unit))
    x,y,z=vec.T
    skew=np.zeros((len(vec),3,3))
    skew[:,0,1],skew[:,1,0]=-z,z
    skew[:,0,2],skew[:,2,0]=y,-y
    skew[:,1,2],skew[:,2,1]=-x,x
    rot=np.eye(3)+np.sinc(angle/np.pi)[:,None,None]*skew
    rot+=.5*np.sinc(angle/(2*np.pi))[:,None,None]**2*(skew@skew)
    return rot,vec


def _box_gap(cloud,center,basis,half):
    # A positive separation along any box normal proves clearance.
    p=(cloud-center)@basis
    return np.max(np.maximum(p.min(axis=-2),-p.max(axis=-2))-half,axis=-1)


def _arm_path(rotation,joints,body,cameras,spec,side,active,fps,original=None):
    rest,vertices,groups=body
    arm=18+side
    segment=rest[arm+2]-rest[arm]
    shell=vertices[groups==arm]-rest[arm]
    if len(shell)!=8 or np.linalg.norm(segment)<.05:
        return
    angles,vec=_tilts(segment)
    if original is not None:
        local=np.linalg.norm(vec,axis=1)<=np.radians(10.)+1.e-8
        angles,vec=angles[local],vec[local]
        along=segment/np.linalg.norm(segment)
    forward=spec['forward']
    up=np.array([0.,0.,1.])
    frame=np.column_stack((np.cross(up,forward),forward,up))
    center,reach,width=spec['center'],spec['reach'],spec['width']
    furniture=[(center-.043*up,frame,np.array([width,reach,.086])*.5),
               (center-.5*(reach+.07)*forward+.2*up,frame,np.array([width,.07,.57])*.5)]
    obstacles=[]
    for part in (1,2):
        local=vertices[groups==part]-rest[part]
        if len(local)<4:
            return
        axes=np.linalg.svd(local-local.mean(0),full_matrices=False)[2].T
        lo,hi=(local@axes).min(0),(local@axes).max(0)
        basis=rotation[:,part]@axes
        obstacles.append((joints[:,part]+basis@(.5*(lo+hi)),basis,.5*(hi-lo)))
    trunk=_trunk_box(rotation,joints,body)
    if original is not None and not trunk:
        return
    # Cost is in squared metres at wrist depth. Prefer depth-only corrections
    # along camera rays, and forbid large shifts of the image-space wrist.
    costs=np.full((len(joints),len(vec)),np.inf)
    costs[:,0]=0.
    for i in np.flatnonzero(active):
        elbow=joints[i,arm]
        rot=rotation[i,arm]@angles
        sleeve=elbow+shell@rot.transpose(0,2,1)
        leggap=np.minimum.reduce([_box_gap(sleeve,c[i],b[i],h) for c,b,h in obstacles])
        if trunk:
            anchor,basis,half=(row[i] for row in trunk)
            trunkgap=_box_gap(sleeve,anchor,basis,half)
            if original is not None:
                # The oblique sleeve may clear a chest corner along the
                # cross product of its long axis with a trunk edge.
                axes=np.cross((rot@along)[:,None,:],basis.T)
                axes/=np.maximum(np.linalg.norm(axes,axis=2,keepdims=True),1.e-8)
                support=(sleeve-anchor)@axes.transpose(0,2,1)
                edge=np.maximum(support.min(1),-support.max(1))-np.abs(axes@basis)@half
                edge[np.linalg.norm(axes,axis=2)<.99]=-np.inf
                trunkgap=np.maximum(trunkgap,edge.max(1))
                leg_ok=leggap>=min(leggap[0],.008)
            leggap=np.minimum(leggap,trunkgap)
        if leggap[0]>.13:
            continue
        seatgap=np.minimum.reduce([_box_gap(sleeve,*box) for box in furniture])
        wrist=elbow+rot@segment
        cam=(wrist-cameras[i,:3,3])@cameras[i,:3,:3]
        if np.any(cam[:,2]>-.1):
            continue
        uv=cam[:,:2]/-cam[:,2,None]
        shift=np.linalg.norm(uv-uv[0],axis=1)
        distance=np.linalg.norm(wrist-wrist[0],axis=1)
        cost=3.*(shift*cam[0,2])**2+.35*distance**2
        cost+=100.*np.maximum(.016-leggap,0.)**2
        if original is not None:
            # Retain the original image-space bound and angular envelope
            # in addition to the much smaller change from the first fit.
            raw=(elbow+original[i]@segment-cameras[i,:3,3])@cameras[i,:3,:3]
            if raw[2]>-.1:
                continue
            drift=np.linalg.norm(uv+raw[:2]/raw[2],axis=1)
            tilt=(rot@along)@(original[i]@along)
            reject=(drift>.033)|(shift>.010)|(tilt<np.cos(np.radians(30.)))|~leg_ok
            reject[0]=False
            cost[reject]=np.inf
        cost[(seatgap<min(seatgap[0],.008))|(shift>.033)]=np.inf
        costs[i]=cost
    if not np.any(costs[:,0]>.026):
        return
    # Choose a coherent path through neighbouring trials; never flip the
    # wrist around the thigh to save a single exposure.
    arc=np.linalg.norm(vec[:,None]-vec[None,:],axis=2)
    travel=(arc*np.linalg.norm(segment))**2*12.*(fps/30.)**2
    travel+=300.*np.maximum(0.,arc-np.radians(4)*30./fps)**2
    previous=np.zeros_like(costs,dtype=int)
    if original is not None:
        # Bound the combined correction across the two passes, including
        # the entry to and exit from the refined interval.
        directions=(original.transpose(0,2,1)@rotation[:,arm])@(angles@along).T
    for i in range(1,len(joints)):
        if original is not None and (active[i-1] or active[i]):
            step=2.-2.*directions[i-1].T@directions[i]
            bound=max(step[0,0],np.radians(4.)**2*(30./fps)**2)
            transition=np.where(step<=bound+1.e-8,travel,np.inf)
        else:
            transition=travel
        if np.isfinite(costs[i-1,1:]).any():
            options=costs[i-1,:,None]+transition
            previous[i]=options.argmin(0)
            costs[i]+=options.min(0)
        else:
            costs[i]+=costs[i-1,0]+transition[0]
    path=np.zeros(len(costs),dtype=int)
    path[-1]=costs[-1].argmin()
    for i in range(len(path)-1,0,-1):
        path[i-1]=previous[i,path[i]]
    initial=rotation[:,arm].copy()
    rotation[:,arm]=initial@angles[path]
    if original is None and trunk:
        # Refine only unresolved contact and its short easing interval.
        radius=max(1,round(.13*fps))
        local=np.zeros(len(joints),bool)
        for i in np.flatnonzero(active):
            sleeve=joints[i,arm]+shell@rotation[i,arm].T
            if _box_gap(sleeve,*(row[i] for row in trunk))<0.:
                local[max(0,i-radius):i+radius+1]=True
        if local.any():
            _arm_path(rotation,joints,body,cameras,spec,side,active&local,fps,initial)


def _clear_arms(out,joints,body,cameras,spec,indices,event,fps):
    if (cameras is None or np.shape(cameras)!=(len(out),4,4) or not np.isfinite(cameras).all()
            or not np.isfinite(out).all() or not np.isfinite(joints).all()):
        return
    first=min(event['first'],event['transition_range'][0])
    last=max(event['last'],event['transition_range'][1])
    fade=max(3,round(.4*fps))
    active=(indices>=first-fade)&(indices<=last+fade)
    for side in (0,1):
        _arm_path(out,joints,body,cameras,spec,side,active,fps)


def solve(body,indices,event,rot,roots,floor,fps,cameras=None,*,motion=None):
    rest,verts,groups=body
    w=_weights(indices,event)
    hold=(indices>=event['first'])&(indices<=event['last'])
    if hold.sum()<max(6,.25*fps) or (w==0).sum()<4:
        return
    facing=np.median(rot[hold,0,:,2],axis=0)
    facing[2]=0.
    if np.linalg.norm(facing)<.42:
        return
    facing/=np.linalg.norm(facing)
    up=np.array([0.,0.,1.])
    right=np.cross(up,facing)
    base=np.column_stack((right,up,facing))
    original=_positions(rot,roots,rest)
    anchor=np.median(roots[hold],axis=0)
    if np.percentile(np.linalg.norm(roots[hold,:2]-anchor[:2],axis=1),90)>.32:
        return
    # A front-on view foreshortens the distance from the cushion to
    # the standing ankle. Keep the front edge behind the stationary shin.
    standing=original[w==0,7:9]
    ankle_depth=float(np.percentile((standing-anchor)@facing,15))
    if ankle_depth<-.04:
        return
    anchor-=np.clip(.335-ankle_depth,0.,.22)*facing
    # Align the pelvic shell, keeping the upper trunk lean and hand animation.
    input_rot=rot.copy()
    input_rot[:,0]=base
    width,reach=.59,.425
    hinge=anchor-.50*reach*facing
    hinge[2]=floor+.405
    result=seated.fit(input_rot,roots,rest,verts,groups,hinge,facing,width,reach,floor,fps,
                      fixed_support=True,anchor_xy=anchor[:2])
    if result is None:
        return
    target,placed=result
    # Keep deliberately raised feet. The seat only owns the weight-bearing leg.
    measured=_low(rot,original,rest,verts,groups,(4,5))
    for side in range(2):
        raise_weight=np.clip((measured[:,side]-measured[:,1-side]-.045)/.11,0.,1.)
        ids=[1+side,4+side,7+side,10+side]
        mix=_interpolate(target[:,ids],rot[:,ids],raise_weight)
        if mix is None:
            return
        target[:,ids]=mix
    out=_interpolate(rot,target,w)
    if out is None:
        return
    out[w==0]=rot[w==0]
    moved=roots+(placed-roots)*w[:,None]
    joints=_positions(out,moved,rest)
    sole=_low(out,joints,rest,verts,groups,(4,5)).min(1)
    # Match the contact solver's clearance so a later interpolation pass
    # cannot bury a sole corner during the weight transfer.
    lift=floor+.004-sole
    use=w>0
    moved[use,2]+=lift[use]*np.minimum(1.,4*w[use])
    joints=_positions(out,moved,rest)
    # A foot may fold underneath a rising actor through monocular depth
    # ambiguity. Fit the approach to the measured stationary heel instead.
    for side in range(2):
        knee=4+side
        shin_mesh=verts[groups==knee]-rest[knee]
        clearance=(joints[:,knee]-anchor)@facing+((facing@out[:,knee])@shin_mesh.T).min(1)
        if np.min(clearance)<.185:
            correction=np.maximum(0.,.185-clearance)
            if np.max(correction)>.26:
                return
            kernel=np.hanning(2*max(3,round(.12*fps))+1)
            smoothed=np.convolve(correction,kernel/kernel.sum(),mode='same')
            offset=np.maximum(smoothed,correction)[:,None]*facing
            moved+=offset
            joints+=offset[:,None]
    # Fit the cushion to the lowest actual bearing point, including both
    # rigid thighs. Reject displaced subjects and geometrically implausible seats.
    load=_low(out,joints,rest,verts,groups,(0,1,2)).min(1)
    height=float(np.percentile(load[hold],5)-floor)
    if not .26<height<.60 or np.percentile(abs(load[hold]-floor-height),90)>.095:
        return
    delta=joints[:,15]-original[:,15]
    if np.percentile(np.linalg.norm(delta[hold],axis=1),90)>.43:
        return
    # Locate the backrest behind the spatial envelope of the lean, not
    # behind the first pelvis sample. Include the sweep of the elbows.
    rear=.20
    for part in (0,3,6,9,12,15,16,17,18,19):
        v=verts[groups==part]-rest[part]
        if len(v):
            distance=(joints[:,part]-anchor)@facing+((facing@out[:,part])@v.T).min(1)
            rear=max(rear,-float(distance.min())+.022)
    if rear>.72:
        return
    front=.14
    center=anchor+.5*(front-rear)*facing
    center[2]=floor+height-.006
    spec=dict(center=center,forward=facing,width=.36,reach=front+rear,height=height-.006)
    baseline=None
    if motion is not None:
        from . import previs_seated_motion
        from . import previs_seat_plant
        planted=previs_seat_plant.fit(body,out,moved,cameras,facing,w,fps,motion,
                                      floor,indices,event,spec)
        if planted is not None:
            return planted
        candidate=previs_seated_motion.restore(out,moved,body,cameras,facing,w,fps,motion)
        if candidate is not None:
            baseline,out=out,candidate
            joints=_positions(out,moved,rest)
    _clear_arms(out,joints,body,cameras,spec,indices,event,fps)
    if baseline is not None:
        previs_seated_motion.ease_swings(out,baseline,fps,w)
        previs_seated_motion.support_height(body,out,moved,spec,hold)
    return out,moved,spec


def _view_inputs(actor, count):
    from pathlib import Path
    from zipfile import BadZipFile
    try:
        with np.load(Path(actor['data']).with_name('seat-view.npz'),allow_pickle=False) as source:
            observed = source['observed']
            K = source['intrinsics']
            keep,standing = source['keep'],source['standing']
    except (OSError,ValueError,KeyError,TypeError,EOFError,BadZipFile):
        return
    if (observed.shape!=(count,8,2) or K.shape!=(count,3,3)
            or keep.shape!=(count,) or standing.shape!=(count,)
            or keep.dtype!=bool or standing.dtype!=bool or keep.mean()<.94
            or not np.isfinite(observed).all() or not np.isfinite(K).all()):
        return
    return observed,K,keep,standing


def calibrate_view(entry,shot,blockout,cameras,centre):
    """Compensate a camera gauge change once, preserving the settled root offset."""
    from . import previs_seat_view
    created,actor,indices,_,roots = entry
    rig = created['armature']
    detail = actor.get('seat_view') or {}
    if (detail.get('method')!='stationary_feet_and_floor_vanishing_lines'
            or not actor.get('seat_event') or rig.get('octap_block_preset')!='REFERENCE'
            or rig.get('octap_custom_character') or rig.get('octap_office_seated_support')
            or actor.get('support') or len(shot.get('actors',()))!=1
            or not np.array_equal(indices,np.arange(len(cameras)))
            or any(shot.get(k) for k in ('near_seats','fixed_support','hand_detail','vehicle_view','foot_contact_mode'))):
        return centre
    rows = [r for r in blockout.get('objects',()) if str(r.get('shot_id'))==str(shot['id'])]
    if any('seat_model' in r or (r.get('set_part') or {}).get('id') in ('furniture.chair','furniture.sofa')
           or r.get('name') in ('座椅','沙发','椅子') for r in rows):
        return centre
    planes = [r for r in rows if r.get('name')=='地面' and not any(r.get('rotation',()))]
    if len(planes)!=1 or _view_inputs(actor,len(indices)) is None:
        return centre
    floor = planes[0]['location'][2]+planes[0]['size'][2]*.5
    height = np.median(cameras[:,2,3])-centre-floor
    updated = previs_seat_view.mount(height,detail.get('eye',np.nan),centre,roots)
    if updated is None:
        return centre
    centre,positions = updated
    roots[:]=positions
    rig['octap_measured_seat_eye']=float(detail['eye'])
    return centre


def install(rig,actor,shot,blockout,indices,rot,roots,cameras,fps):
    if (rig.get('octap_block_preset')!='REFERENCE' or rig.get('octap_custom_character')
            or rig.get('octap_office_seated_support') or actor.get('support')
            or any(shot.get(k) for k in ('near_seats','fixed_support','hand_detail','vehicle_view','foot_contact_mode'))):
        return rot,roots
    rows=[r for r in blockout.get('objects',()) if str(r.get('shot_id'))==str(shot['id'])]
    if any('seat_model' in r or (r.get('set_part') or {}).get('id') in ('furniture.chair','furniture.sofa')
           or r.get('name') in ('座椅','沙发','椅子') for r in rows):
        return rot,roots
    planes=[r for r in rows if r.get('name')=='地面' and not any(r.get('rotation',()))]
    if len(planes)!=1:
        return rot,roots
    floor=planes[0]['location'][2]+planes[0]['size'][2]*.5
    event=actor['seat_event']
    body=seated._body(rig)
    from . import previs_seated_motion
    motion=previs_seated_motion.evidence(actor,shot,indices,cameras,fps)
    result=solve(body,indices,event,rot,roots,floor,fps,cameras,motion=motion)
    if result is None:
        return rot,roots
    rotations,positions,spec=result
    if actor.get('seat_view') and rig.get('octap_measured_seat_eye'):
        from . import previs_seat_view
        sampled=_view_inputs(actor,len(indices))
        if sampled is not None:
            observed,K,keep,standing=sampled
            corrected=previs_seat_view.plant(
                body,rotations,positions,_positions(rotations,positions,body[0]),
                spec['forward'],K,cameras,observed,keep,standing,_weights(indices,event),floor,fps)
            if corrected is not None:
                rotations,positions,diagnostic=corrected
                rig['octap_seat_fixed_feet']=True
                rig['octap_seat_stance_m']=diagnostic['distance']
    from .previs_stage_scene import _new_piece
    from .compat import solid_material
    scene=rig.users_scene[0]
    mat=solid_material('座面',(.22,.245,.275,1.))
    f=spec['forward']
    c=spec['center']
    yaw=float(np.arctan2(-f[0],f[1]))
    height=spec['height']
    width=spec['width']
    reach=spec['reach']
    pieces=[('座垫',c-[0,0,.043],(width,reach,.086)),
            ('座架',c-[0,0,.5*height+.043],(width-.11,reach-.08,height-.086)),
            ('靠背',c-.5*(reach+.07)*f+[0,0,.2],(width,.07,.57))]
    for name,loc,size in pieces:
        piece=_new_piece(scene,shot,name,'seat',loc,size,mat,yaw=yaw)
        piece['octap_previs_seat_actor']=str(actor['id'])
        if name=='座垫':
            # A rounded cushion edge leaves clearance for the descending
            # forearm without moving the wrist off its observed path.
            import bmesh
            mesh=bmesh.new()
            try:
                mesh.from_mesh(piece.data)
                bmesh.ops.bevel(mesh,geom=list(mesh.edges),offset=.028,segments=3,affect='EDGES')
                mesh.to_mesh(piece.data)
            finally:
                mesh.free()
            piece.data.update()
            rig['octap_seated_contact_id']=piece.name
    if spec.get('planted_approach'):
        rig['octap_planted_approach']=True
    rig['octap_sitting_transition']=event['transition']
    return rotations,positions
