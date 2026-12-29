"""Measure a seated player independently of other people in the shot.

Image measurements use a moving torso coordinate frame. A camera pan or a
reach out of the sound box must not be mistaken for motion of the neck.
"""
import re

import numpy as np


def _semantic(info):
    subjects = info.get('subjects') or ()
    text = ' '.join(str(v) for v in (subjects, info.get('held_items'), info.get('entities')))
    if not re.search(r'\b(?:guitars?|ukuleles?)\b|吉他|尤克里里', text, re.I):
        return False
    return any(s.get('posture') in ('seated','sitting','坐姿')
               and re.search(r'play|strum|pluck|弹|拨弦',str(s.get('actions')),re.I)
               for s in subjects)


def _coordinates(pose, fps):
    """Infer the picking side from elbow elevation and stroke variance."""
    valid = pose[:,[0,5,6,7,8,9,10,11,12],2].min(1)>.38
    if valid.mean()<.84 or not np.isfinite(pose).all():
        return
    t = np.arange(len(pose))
    points = np.zeros(pose.shape[:2]+(2,))
    for j in range(17):
        keep = pose[:,j,2]>.38
        if keep.any():
            for k in range(2):
                points[:,j,k] = np.interp(t,t[keep],pose[keep,j,k])
    center = points[:,5:7].mean(1)
    span = (points[:,11:13].mean(1)-center)[:,1]
    scale = np.median(span)
    if scale<=0 or np.quantile(abs(span-scale),.9)>.28*scale:
        return
    norm = (points-center[:,None,:])/scale
    # The elbow over the wide bout is higher, the opposite wrist is under the neck.
    difference = np.median(norm[:,7,1]-norm[:,8,1])
    side = int(difference<0)
    grip,strike = norm[:,9+side],norm[:,10-side]
    width = grip[:,0]-strike[:,0]
    sign = int(np.sign(np.median(width)))
    if (abs(difference)<.16 or np.mean((width*sign>.55)&(width*sign<1.85))<.85
            or np.mean((norm[:,5,0]-norm[:,6,0])>.28)<.85
            or np.ptp(np.quantile(strike[:,1],[.05,.95]))<.085
            or sign!=1-2*side):
        return
    return norm,center,scale,sign,side


def _crossing(pose,uv):
    """A raised knee alone cannot establish which ankle crossed the other leg."""
    for index in (0,1):
        known = pose[:,[13,14,15+index],2].min(1)>.38
        knee = uv[:,13+index]
        other = uv[:,14-index]
        ankle = uv[:,15+index]
        sign = 1-2*index
        cross = ((other[:,1]-knee[:,1]>.22)&((knee[:,0]-other[:,0])*sign>.085)
                 & ((ankle[:,0]-other[:,0])*sign<-.10)&(ankle[:,1]>knee[:,1]+.22))
        if (known&cross).mean()>.5:
            return sign
    return 0


def _trace(images, pose, fps, cancel, bar, smooth):
    import cv2
    coords = _coordinates(pose,fps)
    if coords is None:
        return
    uv,center,span,sign,side = coords
    grip,strike = uv[:,9+side],uv[:,10-side]
    # A returning wrist and its extension over the bout constrain the hole.
    # Reject reaches to a distant support from the center estimate.
    home = sign*strike[:,0]>=np.quantile(sign*strike[:,0],.35)
    wrist = np.median(sign*strike[home,0])
    hole = np.clip(wrist+.27,-.72,-.17)
    bars,patches = [],[]
    grid_y,grid_x = np.mgrid[-.12:1.22:72j,-.72:.64:72j].astype('float32')
    n = len(pose)
    step = max(1,round(fps/9))
    for t,frame in images:
        cancel()
        if t%step==0 or t==n-1:
            # Mirror the angular prior for the opposite fretting hand.
            at = center[t]+span*(grip[t]-[0.,.25])
            hit = bar(frame,span,at,-.28*sign,.30)
            if hit and hit[0]>.32:
                score,y,slope = hit
                local = (y-center[t,1])/span+slope*(hole*sign-grip[t,0])
                if .14<local<.84:
                    bars.append([t,local,-sign*slope,score])
        gray = cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
        patches.append(cv2.remap(gray,center[t,0]+(wrist+grid_x)*sign*span,
                                 center[t,1]+grid_y*span,cv2.INTER_LINEAR))
    if len(patches)!=n or len(bars)<max(4,.30*n/step):
        return
    t,height,tilt,quality = np.array(bars).T
    good = (abs(tilt-np.median(tilt))<.19)&(abs(height-np.median(height))<.15)
    if good.mean()<.54 or np.ptp(t[good])<.68*n:
        return
    samples = np.arange(n)
    def curve(values):
        return smooth(np.interp(samples,t[good],values[good]),.19*fps)
    # Stable slant and inferred body center use neck edges, never a moving wrist.
    angle = np.arctan(.60*curve(tilt)+.40*np.median(tilt[good]))
    y = .52*curve(height)+.48*np.median(height[good])
    # Recover the rapid part of a strum lost by the temporally filtered
    # detector. Accumulate changes only in the local forearm end region.
    patches = np.asarray(patches,np.float32)
    change = np.abs(patches-np.median(patches,axis=0))
    vertical = grid_y-strike[:,1,None,None]
    horizontal = grid_x+wrist-sign*strike[:,0,None,None]
    window = np.exp(-((horizontal-.095)/.17)**2-((vertical-.08)/.245)**2)
    weights = window*change
    residual = (weights*vertical).sum((1,2))/np.maximum(.01,weights.sum((1,2)))
    motion = residual-smooth(residual,.18*fps)
    stroke = strike[:,1]+np.clip(motion*1.6,-.21,.21)
    outward = wrist-strike[:,0]*sign
    # A downward stroke is not a reach unless the forearm also moves
    # laterally beyond its normal picking range.
    reach = np.clip(np.minimum((outward-.055)/.13,
                    (strike[:,1]-np.median(strike[home,1])-.11)/.19),0.,1.)
    reach = smooth(reach,.055*fps)
    low,high = np.quantile(stroke[home],[.2,.8])
    strum = np.clip(stroke-.5*(low+high),-.19,.19)
    grip_x = np.clip((grip[:,0]*sign-hole)/np.cos(angle),.41,1.20)
    nose = uv[:,0]
    ears = uv[:,3:5].mean(1)
    gaze = (nose[:,0]-ears[:,0])/np.maximum(.24,np.abs(uv[:,3,0]-uv[:,4,0]))
    anchors = np.column_stack([smooth(axis,.07*fps) for axis in
                               (center[:,0],center[:,1],uv[:,1:3,1].mean(1),gaze,nose[:,1],
                                y,angle,grip_x)] + [strum,reach,outward])
    # In a mirrored take the wrist and elbow identifiers swap together.
    # Normalize the elbow poles by the actor's own shoulder span so that
    # a pan or change of crop does not pull the arms apart.
    shoulder_span = np.median(uv[:,5,0]-uv[:,6,0])
    poles = np.column_stack([smooth(axis,.085*fps) for joint in (7+side,8-side)
                             for axis in (uv[:,joint,0]*sign,uv[:,joint,1])])/shoulder_span
    return dict(elbows=poles.round(5).tolist(),sign=sign,side=side,span=round(float(span),4),hole=round(float(hole),4),
                crossed=_crossing(pose,uv),anchors=anchors.round(5).tolist(),
                evidence=dict(neck_samples=int(good.sum()),quality=round(float(np.median(quality[good])),3),
                              strikes=int(np.count_nonzero(np.diff(np.sign(strum))))))


def _guest(shot,row,actors,info,size,fps,observations):
    if not re.search(r'sitting|seated|坐',str([s for s in info.get('subjects',())
                    if not re.search(r'guitar|吉他',str(s),re.I)]),re.I):
        return
    uv = observations(shot,actors[row['segment']],size,fps)
    good = uv[:,[0,5,6,11,12],2].min(1)>.36
    if good.sum()<.36*len(uv):
        return
    shoulder = uv[good,5:7,:2].mean(1)
    hips = uv[good,11:13,:2].mean(1)
    span = np.median(hips[:,1]-shoulder[:,1])
    if not .035*size[1]<span<.22*size[1]:
        return
    return dict(segment=row['segment'],span=float(span),face=np.median(uv[good,0,:2],0).tolist(),
                sample=int(np.median(np.flatnonzero(good))))


def prepare(data,shot,info,cancel,bar,smooth):
    if (not _semantic(info) or shot.get('held_props') or data.get('held_prop_mode','AUTO')!='AUTO'
            or any(data.get('cast_signature') or ()) or data.get('motion_profile')!='SIMPLIFIED'
            or data.get('block_model')!='REFERENCE'):
        return False
    roles = (shot.get('stage_roles') or {}).get('actors') or ()
    actors = shot.get('actors') or ()
    if len(roles)!=len(actors) or sum(r['role']=='principal' for r in roles)!=1:
        return False
    row = next(r for r in roles if r['role']=='principal')
    actor = actors[row['segment']]
    first,end = shot['first'],shot['end']
    fps = data['fps']
    if (row['first']!=first+1 or row['last']!=end or (end-first)<.72*fps
            or actor.get('schematic') or not data.get('source')):
        return False
    if __package__:
        from .previs_prop_observation import _images
        from .previs_source_joints import observations
    else:
        from previs_prop_observation import _images
        from previs_source_joints import observations
    size = (data['width'],data['height'])
    pose = observations(shot,actor,size,fps)
    plan = _trace(_images(data,first,set(range(end-first)),cancel),pose,fps,cancel,bar,smooth)
    if not plan:
        return False
    guests = []
    for r in roles:
        if r is row:
            continue
        if r['role']!='background':
            return False
        guest = _guest(shot,r,actors,info,size,fps,observations)
        if guest is None:
            return False
        guests.append(guest)
    plan.update(kind='seated_strings',actor=str(actor['id']),segment=row['segment'],guests=guests,
                shot=str(shot['id']),table=bool(re.search(r'\b(?:table|desk)\b|桌',str(info),re.I)),
                laptop=bool(re.search(r'laptop|笔记本电脑',str(info),re.I)))
    reaching = np.asarray(plan['anchors'])[:,9]>=.70
    edges = np.flatnonzero(np.diff(np.r_[False,reaching,False])).reshape(-1,2)
    plan['reaches'] = [[first+int(a)+1,first+int(b)] for a,b in edges
                       if plan['table'] and b-a>=.10*fps]
    shot['string_instrument'] = plan
    return True
