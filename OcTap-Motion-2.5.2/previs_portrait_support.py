"""Preserve a measured close-up when the only ground datum comes from unseen toes."""
from pathlib import Path
import numpy as np


def _eligible(shot, actor, ticks, obs, size, fps):
    n = shot['end'] - shot['first']
    if (len(shot.get('actors', ())) != 1 or shot['actors'][0] is not actor
            or shot.get('framing_actor_count', 1) != 1 or obs is None
            or not fps <= n <= 12*fps or not np.array_equal(ticks, np.arange(n))
            or len(actor.get('source_person_ids', ())) != 1 or not actor.get('raw')
            or actor.get('kind') not in ('BASE_1','BASE_2') or 'ground_z' in shot
            or actor.get('height_scale',1.) != 1.):
        return False
    if any(actor.get(k) for k in ('presence','support','schematic','complete_partial','continuity_subject',
            'interaction_heads','hand_supports','seated_profile','seat_event','role_type','gesture_hands',
            'foreground_pass','occluded_faces','low_light_pose','low_light_gap','edge_profile',
            'short_face_alignment','confirmed_cropped_faces','inferred_partner_range')):
        return False
    if any(shot.get(k) for k in ('repeated_exposures','paired_head_framing','partials','hand_detail',
            'detail_proxy','held_props','contact_groups','gravity_orientation','object_tracks',
            'vehicle_observations','grasp_segments','near_seats','pavement_support','cabin_partition')):
        return False
    box, k = obs
    w,h = size
    if (box.shape != (n,4) or k.shape != (n,17,3) or not np.isfinite(k).all()
            or not np.isfinite(box).all() or np.any(box[:,3]<.90*h)
            or np.any(k[:,:5,2]<.70) or np.any(k[:,7:,2]>.40)
            or np.any(k[:,:5,:2]<0.) or np.any(k[:,:5,:2]>=size)):
        return False
    eyes = k[:,1:3,:2].mean(1)
    ears = k[:,3:5,:2].mean(1)
    a,b = (k[:,i,:2]-k[:,i+1,:2] for i in (1,3))
    io, span = (np.linalg.norm(v,axis=1) for v in (a,b))
    # Both eye and ear axes must agree. A missing eye, profile or genuinely
    # cropped eye line is not a measurement of the visible head.
    return bool(np.all((io>.12*h) & (io<.35*h) & (span>1.7*io) & (span<3.2*io)
                       & (a[:,0]>.5*io) & (np.sum(a*b,1)>.94*io*span)
                       & (eyes[:,1]-box[:,1]>.5*span) & (eyes[:,1]<.75*h)
                       & (np.linalg.norm(eyes-ears,axis=1)<.30*span)
                       & (k[:,0,1]>eyes[:,1])))


def _inferred_floor(actor, indices):
    """Only accept the exact unobserved toe fallback used in blockout_fit.fit."""
    from . import base_bodies, previs_deck_contact
    with np.load(Path(base_bodies.__file__).with_name('base-bodies.npz'), allow_pickle=False) as base:
        rest=base['joints'][int(actor['kind']=='BASE_2')]@base_bodies.MODEL_TO_BODY
    with np.load(actor['data'],allow_pickle=False) as src:
        if not np.array_equal(src['indices'],indices):
            return None
        pts=previs_deck_contact._positions(src['world_rotations'],src['root_positions'],rest)
    return float(np.percentile(pts[:,[10,11],2],8))-.04


def _surface(shot, blockout, expected, cams, ks, size):
    if expected is None or not np.isfinite(expected):
        return None
    sid = str(shot['id'])
    reports = [r for r in blockout.get('reports',()) if str(r.get('shot_id'))==sid]
    if (len(reports)!=1 or not reports[0].get('grounded') or any(reports[0].get(key) for key in (
            'raised_supports','entrance_door','ground_edge_coverage','cabin_context','semantic_model'))):
        return None
    rows=[r for r in blockout.get('objects',()) if str(r.get('shot_id'))==sid]
    floors=[r for r in rows if r.get('name')=='地面' and r.get('kind')=='BOX']
    if len(floors)!=1 or any(any(r.get('rotation',())) for r in rows):
        return None
    floor=floors[0]
    if abs(floor['location'][2]+.5*floor['size'][2]-expected)>1e-5:
        return None
    skirts=[]
    for r in rows:
        if r is floor:
            continue
        if (r.get('kind')!='HULL' or r.get('name')!='远景轮廓'
                or not np.allclose(r.get('size',()),[1.,1.,1.])):
            return None
        points=np.asarray(r['vertices'])+r['location']
        bottom=np.abs(points[:,2]-expected)<1e-4
        # Only extend the hidden lower edge of plain extrusions. Keep all
        # visible vertices in place and reject sloping bases or near geometry.
        if not bottom.any() or bottom.all() or np.any(points[:,2]<expected-1e-4):
            return None
        edges = [(i,j) for face in r['faces'] for i,j in zip(face,face[1:]+face[:1])]
        slopes = np.zeros_like(points)
        for i in np.flatnonzero(bottom):
            above={j if a==i else a for a,j in edges if a==i or j==i}
            upper=[j for j in above if not bottom[j]]
            if len(upper)!=1:
                return None
            edge=points[upper[0]]-points[i]
            if edge[2]<=0 or np.linalg.norm(edge[:2])>.15*edge[2]:
                return None
            slopes[i]=edge/edge[2]
        xyz=(points[bottom]-cams[:,None,:3,3])@cams[:,:3,:3]
        if (np.any(xyz[:,:,2]>-.1) or np.any(ks[:,None,1,2]+ks[:,None,1,1]*
                                               xyz[:,:,1]/xyz[:,:,2]<size[1])):
            return None
        skirts.append((r,slopes))
    return floor,skirts


def _unit(x):
    return x/np.maximum(1e-9,np.linalg.norm(x,axis=-1,keepdims=True))


def _smooth(x,radius):
    window=np.hanning(2*radius+3)[1:-1]
    window/=window.sum()
    return np.column_stack([np.convolve(np.pad(c,(radius,radius),mode='edge'),window,mode='valid') for c in x.T])


def _angle(a,b):
    return np.arccos(np.clip((np.sum(a*b,axis=(-2,-1))-1.)*.5,-1.,1.))


def _portrait(rest,verts,labels,rot,roots,kp,cams,ks,fps):
    from . import previs_deck_contact
    joints=previs_deck_contact._positions(rot,roots,rest)
    p=verts[labels==15]
    center=(p.min(0)+p.max(0))*.5
    head=joints[:,15]+rot[:,15]@(center-rest[15])
    eye,ear=[kp[:,i:i+2,:2].mean(1) for i in (1,3)]
    widths=np.column_stack([np.linalg.norm(kp[:,i,:2]-kp[:,i+1,:2],axis=1) for i in (1,3)])
    widths=_smooth(widths,max(1,round(.17*fps)))
    depth=-np.einsum('ti,ti->t',head-cams[:,:3,3],cams[:,:3,2])
    if np.min(depth)<=.30:
        return None
    # The distance to a crop edge varies with head roll. Keep the existing
    # depth scale but require independent agreement on its relative changes.
    estimates=np.median(depth[:,None]*widths/ks[:,0,0,None],0)/widths*ks[:,0,0,None]
    z=estimates.mean(1)
    if (np.any(np.abs(estimates[:,0]-estimates[:,1])>.10*z)
            or np.ptp(z)>.25*np.median(z) or np.ptp(depth/z)<.15
            or np.max(abs(depth/z-1.))>.55):
        return None
    mid=ear.copy()
    mid[:,1]-=.15*widths[:,0]
    radius=max(1,round(.12*fps))
    def ray(xy):
        q=(xy-ks[:,:2,2])/ks[:,[0,1],[0,1]]*[1.,-1.]
        return np.einsum('tij,tj->ti',cams[:,:3,:3],np.column_stack([q,-np.ones(len(q))]))
    relative=z[:,None]*ray(_smooth(mid,radius))
    observed=_smooth(eye,radius)
    visual=_unit(ray(observed))
    near=(relative*visual).sum(1)[:,None]*visual-relative
    # Intersect the eye ray with the front of the reference head band.
    band=.45*np.ptp(p,axis=0).mean()
    disc=band**2-(near**2).sum(1)
    if np.any(disc<.25*band**2):
        return None
    front=_unit(near-visual*np.sqrt(disc)[:,None])
    direction=_smooth(kp[:,1,:2]-kp[:,2,:2],radius)
    right=_unit(_unit(ray(observed+.5*direction))-_unit(ray(observed-.5*direction)))
    top=_unit(np.cross(front,right))
    revised=np.stack([_unit(np.cross(top,front)),top,front],axis=-1)
    if (np.any(_angle(revised,rot[:,12])>np.deg2rad(65.))
            or np.any(_angle(revised,rot[:,15])>np.deg2rad(75.))
            or np.any(_angle(revised[:-1],revised[1:])*fps>np.deg2rad(300.))):
        return None
    rot[:,15]=revised
    head=joints[:,15]+rot[:,15]@(center-rest[15])
    return roots+(cams[:,:3,3]+relative-head)


def _up(side,forward,pitch):
    axis=np.array([0.,0.,1.])*np.cos(pitch)[...,None]+forward*np.sin(pitch)[...,None]
    return np.stack((np.broadcast_to(side,axis.shape),axis,np.cross(side,axis)),axis=-1)


def _frame(side,axis):
    return np.stack((side,-axis,np.cross(side,-axis)),axis=-1)


def _stance(rest,verts,labels,rot,roots,fps):
    """Keep the upper chest sample and solve two unseen legs on stationary ankle targets."""
    side=np.r_[_unit(np.median(rot[:,0,:2,0],axis=0)),0.]
    if np.min(rot[:,0,:,0]@side)<.65 or np.min(rot[:,6,2,1])<.60:
        return None
    forward=np.cross(side,[0.,0.,1.])
    middle=.5*(rest[1]+rest[2])
    upper=roots+rot[:,0]@(rest[3]-rest[0])+rot[:,3]@(rest[6]-rest[3])
    reference=np.arctan2(rot[:,3,:,1]@forward,rot[:,3,2,1])
    posture=np.clip(reference,0.,np.pi/3)
    u=upper-_up(side,forward,posture)@(rest[6]-middle)
    first=rest[4]-rest[1]
    last=rest[7]-rest[4]
    a,b=np.linalg.norm(first),np.linalg.norm(last)
    flexion=np.deg2rad(7.)
    reach=np.sqrt(a*a+b*b+2*a*b*np.cos(flexion))
    crease=np.arcsin(b*np.sin(flexion)/reach)
    old_right=np.array([1.,0.,0.])
    rest_shin=_frame(old_right,_unit(last)).T
    rest_thigh=_frame(old_right,_unit(first)).T
    shoe=verts[labels==4]-rest[4]
    station=u[:,:2].mean(0)+np.linalg.norm(rest[1]-middle)*forward[:2]
    def evaluate(alpha):
        pose=_up(side,forward,alpha)
        hips=upper-pose@(rest[6]-middle)
        d=(station-hips[...,:2])/reach
        fall=np.sqrt(np.maximum(0.,1.-np.sum(d*d,axis=-1)))
        axis=np.concatenate([d,-fall[...,None]],axis=-1)
        right=_unit(np.cross(forward,axis))
        pole=np.cross(axis,right)
        thigh=axis*np.cos(crease)+pole*np.sin(crease)
        shin=axis*np.cos(flexion-crease)-pole*np.sin(flexion-crease)
        l0=_frame(right,thigh)@rest_thigh
        l1=_frame(right,shin)@rest_shin
        floor=hips[...,2]+a*thigh[...,2]+np.min(l1[...,2,:]@shoe.T,axis=-1)
        return floor,pose,l0,l1,fall
    val=evaluate(posture)[0]
    level=(val.min()+val.max())*.5
    # Vary the hidden waist pitch within a small arc. Any residual support
    # error must fit inside the face reprojection budget.
    angles=posture[:,None]+np.linspace(-.30,.30,51)
    sampled=evaluate(angles.T)[0]
    costs=np.square(sampled-level)+np.square(.02*reach*(angles.T-posture))
    key=np.argmin(costs,axis=0)
    angle=angles[np.arange(len(angles)),key]
    angle=_smooth(angle[:,None],max(1,round(.08*fps)))[:,0]
    h,pose,l0,l1,fall=evaluate(angle)
    if (np.min(fall)<np.cos(np.radians(18.)) or np.max(abs(h-level))>.035*reach
            or np.max(abs(np.diff(angle)))*fps>np.deg2rad(120.)
            or np.max(_angle(pose,rot[:,6]))>np.deg2rad(55.)):
        return None
    rot[:,0]=rot[:,3]=pose
    rot[:,1]=rot[:,2]=l0
    for j in (4,5,7,8,10,11):
        rot[:,j]=l1
    origin=upper-pose@(rest[6]-rest[0])
    origin[:,2]+=level-h
    return origin,level-.004

def _verified(rest,verts,labels,original,roots,rot,t,old,new,floor,cams,ks,kp,size,fps):
    """Both shoe shells must fit the same support, with the new stance entirely out of view."""
    from . import previs_deck_contact
    if (not np.isfinite(rot).all() or not np.isfinite(t).all() or not old-.35<new<old-.04
            or np.max(np.abs(np.linalg.det(rot)-1.))>1e-3):
        return False
    before=previs_deck_contact._positions(original,roots,rest)
    after=previs_deck_contact._positions(rot,t,rest)
    def pixels(v):
        xyz=np.einsum('tvi,tij->tvj',v-cams[:,None,:3,3],cams[:,:3,:3])
        if np.any(xyz[:,:,2]>=-.05):
            return None
        return (xyz[:,:,:2]/xyz[:,:,2:])*[-1.,1.]*ks[:,None,[0,1],[0,1]]+ks[:,None,:2,2]
    def part(j):
        v=verts[labels==j]-rest[j]
        return (before[:,j,None]+v@original[:,j].transpose(0,2,1),
                after[:,j,None]+v@rot[:,j].transpose(0,2,1))
    feet=[]
    for j in (0,1,2,4,5):
        old_pos,pos=part(j)
        for v in (old_pos,pos):
            xy=pixels(v)
            if xy is None or np.any(xy[:,:,1]<size[1]):
                return False
        if j in (4,5):
            feet.append(old_pos[:,:,2].min(1))
            margin=np.asarray(floor['size'])[:2]*.5-abs(pos[:,:,:2]-np.asarray(floor['location'])[:2])
            gap=pos[:,:,2].min(1)-new
            if np.any(margin<.01) or np.any((gap<0.)|(gap>.01)):
                return False
    # No need to revise a valid support. At least one foot must be buried
    # persistently with the original facial alignment.
    if np.median(old-np.min(feet,axis=0))<.08:
        return False
    p=verts[labels==15]
    band=(p.min(0)+p.max(0))*.5-rest[15]+[0.,0.,.45*np.ptp(p,axis=0).mean()]
    marker=[]
    for joints,R in ((before,original),(after,rot)):
        xy=pixels((joints[:,15]+R[:,15]@band)[:,None])
        if xy is None:
            return False
        marker.append(xy[:,0])
    eye=kp[:,1:3,:2].mean(1)
    span=np.linalg.norm(kp[:,1,:2]-kp[:,2,:2],axis=1)
    errors=[np.linalg.norm(m-eye,axis=1)/span for m in marker]
    if (np.max(errors[1])>.40 or np.median(errors[1])>=np.median(errors[0])
            or np.max(np.linalg.norm(np.diff(marker[1],axis=0),axis=1))
               >np.max(np.linalg.norm(np.diff(eye,axis=0),axis=1))+.05*np.min(span)):
        return False
    return True


def apply(shot,blockout,actor,rig,ticks,rot,roots,cams,ks,size,fps,obs):
    """Called after body shape calibration and before performance guards on a fresh independent shot."""
    from . import base_bodies as bb
    if (not blockout or rig.get('octap_block_preset')!='REFERENCE' or rig.get('octap_custom_character')
            or not _eligible(shot,actor,ticks,obs,size,fps) or np.ptp(cams[:,:3,3],axis=0).max()>.01
            or np.min(cams[:,2,1])<.90 or np.any(~np.isfinite(ks)) or np.any(~np.isfinite(cams))):
        return rot,roots
    try:
        old=_inferred_floor(actor,ticks)
        support=_surface(shot,blockout,old,cams,ks,size)
        if not support:
            return rot,roots
        floor,skirts=support
        mesh=next(k for k in rig.children if k.type=='MESH')
        groups=[g.name for g in mesh.vertex_groups]
        labels=np.array([bb.NAMES.index(groups[max(v.groups,key=lambda g:g.weight).group]) for v in mesh.data.vertices])
        if not {0,1,2,4,5,15}.issubset(labels):
            return rot,roots
        rest=np.array([rig.data.bones[n].head_local[:] for n in bb.NAMES])@bb.MODEL_TO_BODY
        verts=np.array([v.co[:] for v in mesh.data.vertices])@bb.MODEL_TO_BODY
        revised=rot.copy()
        aligned=_portrait(rest,verts,labels,revised,roots,obs[1],cams,ks,fps)
        if aligned is None:
            return rot,roots
        result=_stance(rest,verts,labels,revised,aligned,fps)
        if result is None:
            return rot,roots
        fitted,top=result
        if not _verified(rest,verts,labels,rot,roots,revised,fitted,old,top,floor,cams,ks,obs[1],size,fps):
            return rot,roots
        delta=top-old
        extensions=[(row,(np.asarray(row['vertices'])+slopes*delta).tolist()) for row,slopes in skirts]
    except (ValueError,KeyError,IndexError,TypeError,OSError,StopIteration,FloatingPointError):
        return rot,roots
    # Commit only this shot's placement and the buried base of its backdrop.
    # Keep shared identifiers, cameras, source tracks and visible hull edges.
    floor['location']=[*floor['location'][:2],float(floor['location'][2]+delta)]
    for row,v in extensions:
        row['vertices']=v
    rig['octap_derived_portrait_support_m']=float(delta)
    if floor.get('set_asset'):
        rig['octap_derived_portrait_ground']=floor['set_asset']
    return revised,fitted

def shared_ground(scene,shot_id,asset):
    """Resolve only an active, explicitly shared generated floor for this particular shot."""
    import json
    if not isinstance(asset,str) or not asset.endswith('/ground'):
        return None
    matches=[]
    for obj in scene.objects:
        if (obj.type!='MESH' or obj.hide_render or obj.get('octap_set_asset')!=asset
                or not obj.get('octap_set_views') or obj.get('octap_detail_floor')):
            continue
        try:
            views=json.loads(obj['octap_set_views'])
        except (TypeError, ValueError):
            return None
        if isinstance(views,list) and str(shot_id) in views:
            matches.append(obj)
    return matches[0] if len(matches)==1 else None
