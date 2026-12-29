"""Recover a moving sole pressing into a stationary shoe across a cropped view."""
from typing import NamedTuple

import numpy as np

from .previs_detail_back import _rotation
from .previs_detail_hand import _rig_points, _unit


class _ToeRoll(NamedTuple):
    sign: int
    press: np.ndarray
    lift: np.ndarray


def _interval(track, first, end):
    return track['contours'][first-track['start']:end-track['start']]


def _pair(fixed, moving, first, end):
    if np.mean(abs(fixed['color']-moving['color']))<75:
        return
    base,step=(_interval(tr,first,end) for tr in (fixed,moving))
    low,high=base.min(1),base.max(1)
    left,right=step.min(1),step.max(1)
    if len(base)<5 or np.median(high[:,0]-low[:,0])<.24:
        return
    # The far edge of the planted shoe remains in view when its toe is covered.
    sign=1 if np.median(left[:,0]+right[:,0])<np.median(low[:,0]+high[:,0]) else -1
    stable=(high if sign>0 else low)[:,0]
    if np.ptp(np.percentile(stable,[10,90]))>.085:
        return
    lead=(right if sign>0 else left)[:,0]*sign
    trailing=(left if sign>0 else right)[:,0]*sign
    if (np.median(trailing[:3])>-.90+(1 if sign>0 else 0)
            or np.median(lead[-4:])-lead[0]<.115):
        return
    anchor=(low if sign>0 else high)[:,0]*sign
    toe=np.percentile(anchor,12)
    width=np.median(stable*sign)-toe
    crossed=lead-toe
    lower=right[:,1]-high[:,1]
    touch=(crossed>width*.14)&(lower>-.16)&(lower<.16)
    if np.mean(touch)<.44 or not touch[-4:].any():
        return
    def smooth(x):
        a=np.pad(x,(2,2),mode='edge')
        return np.convolve(a,np.array([1,2,3,2,1])/9,'valid')
    # Infer elevation and in-plane entry independently. Retain the approach
    # even if the first detector box already covers the stationary toe.
    press=np.clip(smooth(crossed)/(width*.22),0.,1.)
    lift=np.clip(smooth(-lower)-.035,0.,.45)

    # A low heel does not imply a flat sole. Follow the exposed edge of the
    # leading toe even when a second shoe temporarily widens the rear box.
    if step.shape[1]>=12:
        edge=lead[:,None]-sign*step[:,:,0]
        zone=edge<np.minimum(.085,.10*(lead-trailing))[:,None]
        y=np.max(np.where(zone,step[:,:,1],-1.),axis=1)
        foot=np.median(high[:,1])
        gap=smooth(foot-y)-.045
        if gap.max()-np.median(gap[-3:])>.14 and np.all(y>=0):
            clearance=np.clip(crossed/(width*.58),0.,1.)
            reach=np.clip((lead-lead[0])/max(.08,np.percentile(lead,85)-lead[0]),0.,1.)
            press=smooth(.52*clearance+.48*reach)
            if np.max(np.maximum.accumulate(lead)-lead)<.055:
                press=np.maximum.accumulate(press)
            lift=np.maximum(lift,np.clip(gap,0.,.51)+.80*lift)
            return _ToeRoll(sign,press,lift)
    return sign,press,lift


def order(groups, first, end):
    if len(groups)!=2:
        return
    matches=[]
    for index,group in enumerate(groups):
        if len(group)!=1:continue
        for fixed in groups[1-index]:
            result=_pair(fixed,group[0],first,end)
            if result is not None:
                matches.append((index,fixed,result))
    if len(matches)==1:
        index,fixed,plan=matches[0]
        if index==0:groups.reverse()
        return fixed,plan


def geometry(made,side):
    rest,vertices,weights=_rig_points(made)
    block=vertices[weights[:,4+side]>.9]
    if len(block)<6:return
    return rest,block,side


def _block(r,root,geo):
    rest,block,s=geo
    hip=root+r[0]@(rest[1+s]-rest[0])
    knee=hip+r[1+s]@(rest[4+s]-rest[1+s])
    return knee+(block-rest[4+s])@r[4+s].T


def _seat(plant,step,sign,span,mid,load):
    # A common separating plane through two actual skinned blocks keeps the
    # near leg readable without interpenetrating the planted one.
    normal=_unit(np.array([-.45*sign,0.,1.]))
    base=plant[plant[:,1]<plant[:,1].min()+.055]
    sole=step[step[:,1]<step[:,1].min()+.13]
    margin=max(plant@normal)-min(step@normal)+.003
    # The nearest visible corner on the moving block is not necessarily
    # the contact vertex. Match the overlap in the actual perspective.
    def screen(points):
        return (points[:,:2]/-points[:,2:]-mid[:2])/span
    uv=screen(base)
    edge=min(uv[:,0]*sign)+(.40*load-.30*(1-load))*np.ptp(uv[:,0])
    # Solve both the projection and the separating plane exactly. Stepping
    # along a discrete search grid would introduce visible sub-frame jumps.
    focal_x=edge*span[0]+sign*mid[0]
    depth=-sole[:,2]-margin/normal[2]
    slope=-normal[0]*sign/normal[2]
    step_x=min((focal_x*depth-sign*sole[:,0])/max(.1,1+slope*focal_x))
    step_x=min(step_x,(min(depth)-.125)/slope)
    z=depth-slope*step_x
    target=uv[:,1].min()+.096
    vertical=np.max((mid[1]+target*span[1])*z-sole[:,1])
    return np.array([sign*step_x,vertical,margin/normal[2]+slope*step_x])


def _rings(geo):
    # The reference calf ends in a flared cap; using its convex hull
    # across the narrow ankle would leave a visible gap at contact.
    points=geo[1]
    if points.shape!=(12,3) or not np.isfinite(points).all():return
    groups=np.argsort(points[:,1]).reshape(3,4)
    if np.ptp(points[groups,1],axis=1).max()>.022 or np.min(np.diff(points[groups,1].mean(1)))<.025:return
    rings=[]
    for ids in groups:
        u=points[ids]-points[ids].mean(0)
        rings.append(ids[np.argsort(np.arctan2(u[:,2],u[:,0]))])
    return np.stack([np.concatenate(rings[:2]),np.concatenate(rings[1:])])


def _axes(p):
    # Two nearly rectangular rings per section. Include the edge/edge
    # axes as the closest points need not lie at a vertex.
    a,b=p[:4],p[4:]
    x,y=np.roll(a,-1,axis=0)-a,np.roll(b,-1,axis=0)-b
    edges=np.vstack([x,y,b-a])
    normals=np.vstack([np.cross(x,b-a),np.cross(y,b-a),np.cross(x[0],x[1]),np.cross(y[0],y[1])])
    return edges,normals


def _entry(body,shoe,ray):
    # Slide the near shoe along its viewing ray. First contact is the
    # first common interval on all separating axes, not a sampled depth.
    base,faces=_axes(body)
    step,other=_axes(shoe)
    n=np.vstack([faces,other,np.cross(base[:,None],step[None]).reshape(-1,3)])
    norm=np.linalg.norm(n,axis=1)
    n=n[norm>1.e-9]/norm[norm>1.e-9,None]
    rate=n@ray
    n[rate<0]*=-1.
    rate=abs(rate)
    support=body@n.T
    moving=shoe@n.T
    # Leave a small tolerance for the final sparse FK interpolation.
    margin=.0018
    entry=support.max(0)-moving.min(0)+margin
    leave=support.min(0)-moving.max(0)-margin
    if np.any((rate<1.e-7)&((entry<0)|(leave>0))):
        return -np.inf
    ok=rate>=1.e-7
    if not ok.any():return -np.inf
    bound=np.min(entry[ok]/rate[ok])
    return bound if bound>=np.max(leave[ok]/rate[ok]) else -np.inf


def _edge(plants,views,indices,plan):
    # Suppress frame-level shoe-box jitter only for the leading edge.
    # Both the support transform and the contact surface stay untouched.
    sign,press,lift=plan
    uv=[]
    for points,(_,span,mid) in zip(plants,views):
        base=points[indices]
        uv.append((base[:,0]/-base[:,2]-mid[0])/span[0])
    x=np.asarray(uv)*sign
    progress=.88*press-.51*(1.-press)-1.55*lift*press*(1.-press)
    edge=x.min(1)+progress*np.ptp(x,axis=1)
    smooth=np.convolve(np.pad(edge,2,mode='edge'),[1,2,3,2,1],'valid')/9.
    return np.clip(smooth,edge-.022,edge+.022)


def _contact(plant,step,sign,span,mid,load,lift,rings,edge):
    a,b=rings
    footprint=plant[a[0,:4]]
    tip=step[b[0,:4]]
    uv=(footprint[:,:2]/-footprint[:,2:]-mid[:2])/span
    x=edge*span[0]+sign*mid[0]
    y=(uv[:,1].min()+.024+.086*lift+.75*max(0.,lift-.41))*span[1]+mid[1]
    # All translations on this ray preserve the leading x and lowest y.
    delta=np.array([sign*np.min(-x*tip[:,2]-sign*tip[:,0]),
                    np.max(-y*tip[:,2]-tip[:,1]),0.])
    ray=np.array([-sign*x,-y,1.])
    start=_seat(plant,step,sign,span,mid,load)[2]
    contact=max(_entry(s,v,ray) for s in plant[a] for v in (step+delta)[b])
    fade=np.clip((load-.42)/.24,0.,1.)*np.clip((.66-lift)/.36,0.,1.)
    depth=start if not np.isfinite(contact) else contact+(1.-fade)*max(.012,start-contact)
    target=delta+ray*depth
    if (step[b[0]]+target)[:,2].max()<-.125:
        return target


def _roll(support,visitor,plan,views):
    geo,rot,root=support
    other,twist,offset=visitor
    rings=_rings(geo),_rings(other)
    if any(r is None for r in rings):return
    sign,press,lift=plan
    plants=[(_block(rot[t],root[t],geo)-world[:3,3])@world[:3,:3]
            for t,(world,_,_) in enumerate(views)]
    if np.max(np.asarray(plants)[:,:,2])>=-.125:return
    edges=_edge(plants,views,rings[0][0,:4],plan)
    # Face the oncoming cap toward the planted toe. Use a single bearing
    # throughout the roll, even if the camera moves during the close-up.
    normal=np.median([world[:3,:3].T@r[4+geo[2],:,2]
                      for r,(world,_,_) in zip(rot,views)],axis=0)
    yaw=np.clip(np.degrees(np.arctan2(normal[0],normal[2]))+sign*12.,-12.,12.)
    side=other[2]
    joints=[4+side,7+side,10+side]
    trial=twist.copy()
    roots=offset.copy()
    for t,(world,span,mid) in enumerate(views):
        camera=world[:3,:3]
        incline=sign*(5+min(25,80*lift[t]))
        trial[t,joints]=camera@_rotation(2,incline)@_rotation(0,-9)@_rotation(1,yaw)
        foot=(_block(trial[t],roots[t],other)-world[:3,3])@camera
        delta=_contact(plants[t],foot,sign,span,mid,press[t],lift[t],rings,edges[t])
        if delta is None:return
        roots[t]+=camera@delta
    twist[:]=trial
    offset[:]=roots
    return True


def fit(support, visitor, plan, views):
    geo,rot,root=support
    other,twist,offset=visitor
    if geo is None or other is None:return
    if isinstance(plan,_ToeRoll) and _roll(support,visitor,plan,views):return
    sign,press,lift=plan
    side=other[2]
    for t,(world,span,mid) in enumerate(views):
        camera=world[:3,:3]
        plant=(_block(rot[t],root[t],geo)-world[:3,3])@camera
        # Tilt toward the observed leading edge. The upper leg stays outside
        # the frame. No helper meshes, rigid-body edits or added joints.
        incline=sign*(18+min(20,50*lift[t])+9*(1-press[t]))
        lower=camera@_rotation(2,incline)@_rotation(0,9)
        twist[t,[4+side,7+side,10+side]]=lower
        foot=(_block(twist[t],offset[t],other)-world[:3,3])@camera
        delta=_seat(plant,foot,sign,span,mid,press[t])
        delta[1]+=lift[t]*abs(np.median(plant[:,2]))*span[1]
        offset[t]+=camera@delta
