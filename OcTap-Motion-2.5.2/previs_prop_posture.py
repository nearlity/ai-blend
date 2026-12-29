
"""Camera-aware postures for generated, cropped prop carriers. Source data only in the worker."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np


def _candidates(shot):
    for row in shot.get('held_props', ()):
        if (row.get('status','accepted')=='accepted' and row.get('kind')=='umbrella'
                and row.get('confidence',0.)>=.7 and row.get('first')==shot['first']+1
                and row.get('last')==shot['end'] and len(row.get('face',()))>=4
                and len(row.get('keys',()))>=4):
            yield row


def _still(row, pose, height):
    """Do not freeze a walker on occlusion alone. Require stable shoulders and grip."""
    hidden = set(row.get('evidence',{}).get('face_inferred',()))
    if len(hidden)<.85*len(row['face']) or row.get('hips') or pose is None or len(pose)<4:
        return False
    keys = np.asarray(row['keys'],float)
    scale = np.median(keys[:,5])
    if scale<.4*height or np.median(keys[:,6])>=0 or np.ptp(keys[:,5])>.11*scale:
        return False
    if np.max(np.ptp(keys[:,1:5],axis=0))>.1*scale:
        return False
    upper = np.min(pose[:,5:7,2],axis=1)>.19
    if np.mean(upper)<.45 or np.mean(pose[:,13:17,2].max(axis=1)>.35)>.12:
        return False
    shoulders = pose[upper,5:7,:2].mean(axis=1)
    return bool(np.max(np.ptp(np.percentile(shoulders,[10,90],axis=0),axis=0)) < .14*scale)


def _bearings(data, shot, row, cancel):
    if __package__:
        from . import previs_dim_faces as faces, previs_prop_observation as obs
    else:
        import previs_dim_faces as faces, previs_prop_observation as obs
    rate = float(data['fps'])
    first = row['first']
    anchors = {int(f)-first:np.array([x,y]) for f,x,y in row['face'] if first<=f<first+.90*rate}
    if len(anchors)<4:
        return []
    try:
        model = faces._face_detector()
    except (OSError,faces.cv2.error):
        return []
    samples = []
    for i,im in obs._images(data,shot['first'],set(anchors),cancel):
        cancel()
        try:
            hits = [p for p in faces._detect(model,im) if p[5]>.80 and p[2]>.045*im.shape[0]
                    and np.linalg.norm(p[:2]-anchors[i])<p[2]*.53]
        except faces.cv2.error:
            return []
        if len(hits)==1:
            p = hits[0]
            samples.append([i+first,round(float(p[4]),4),round(float(p[5]),4)])
    if (len(samples)<4 or samples[0][0]!=first or samples[-1][0]<first+.45*rate
            or np.max(np.diff(np.asarray(samples)[:,0]))>.23*rate):
        return []
    return samples


def _picture_bottom(data, shot, images, cancel):
    """Measure a stable lower matte once per shot, in the pose coordinate system."""
    if __package__:
        from .previs_standard_observe import content_bounds
    else:
        from previs_standard_observe import content_bounds
    height = data['height']
    end = min(shot['end']-shot['first']-1, round(data['fps']*.30))
    bounds = []
    for _,image in images(data,shot['first'],{0,end//2,end},cancel):
        _,bottom = content_bounds(image)
        # A dark scene or a fading shot is not a persistent black bar.
        if bottom < len(image) and np.mean(image[bottom:] > 18) < .01:
            bounds.append(height*bottom/len(image))
    if len(bounds)>=2 and np.ptp(bounds)<=max(2.,height*.008):
        return float(np.median(bounds))
    return height


def _scale_witness(pose, row, height, rate):
    """An open canopy changes projected width as it pitches. Check against the torso."""
    if __package__:
        from .previs_prop_fit import observe, smooth
    else:
        from previs_prop_fit import observe, smooth
    n = len(pose)
    if n != row['last']-row['first']+1 or n < rate*.8:
        return []
    left,right = pose[:,5],pose[:,6]
    span = left[:,0]-right[:,0]
    drop = (left[:,1]+right[:,1])*.5-pose[:,0,1]
    good = ((np.min(pose[:,[0,5,6],2],axis=1)>.58) & (span>.185*height)
            & (abs(left[:,1]-right[:,1])<.24*span) & (drop>.23*span) & (drop<.88*span))
    if good.mean()<.8:
        return []
    t = np.arange(n)
    width = smooth(np.interp(t,t[good],span[good]),.12*rate)
    if np.percentile(width,90)>1.22*np.percentile(width,10):
        return []
    frames = row['first']+t
    diameter = observe(row['keys'],frames)[:,4]
    ratio = diameter/width
    baseline = np.percentile(ratio[good],25)
    if np.percentile(ratio[good],90)<baseline*1.065:
        return []
    amount = smooth(good.astype(float),.08*rate)
    stride = max(1,round(.10*rate))
    return [[int(frames[i]),round(float(width[i]*baseline),3),round(float(amount[i]),3)]
            for i in sorted(set(range(0,n,stride))|{n-1})]


def reframe_diameter(row, frames, diameter, rate):
    """Only affect depth. Keep measured grip and canopy geometry in image coordinates."""
    if __package__:
        from .previs_prop_fit import observe, smooth
    else:
        from previs_prop_fit import observe, smooth
    result = np.array(diameter,dtype=float,copy=True)
    anchors = row.get('posture',{}).get('scale_witness')
    if anchors:
        limit, weight = observe(anchors,frames).T
        # Do not widen an already distant view and reveal a cropped hand.
        excess = np.maximum(0.,result-np.maximum(limit,np.median(result)))*weight
        result -= np.minimum(np.minimum(result*.09,excess),smooth(excess,.08*rate))
    return result


def _face_motion(pose, row, height, rate):
    """Resolve short glances in the eye/ear frame, independent of the carrier's translation."""
    if __package__:
        from .previs_prop_fit import smooth, sparse
    else:
        from previs_prop_fit import smooth, sparse
    n = len(pose)
    if (n!=row['last']-row['first']+1 or n<max(8,.4*rate)
            or row.get('evidence',{}).get('face_inferred')):
        return []
    nose,left,right,ear_l,ear_r = pose[:,:5,:2].transpose(1,0,2)
    ears, eyes = ear_l-ear_r, left-right
    span = np.maximum(1.,np.linalg.norm(ears,axis=1))
    gap = np.linalg.norm(eyes,axis=1)
    roll = np.arctan2(ears[:,1],ears[:,0])
    eye_roll = np.arctan2(eyes[:,1],eyes[:,0])
    good = ((pose[:,:5,2].min(1)>.68) & (span>.062*height) & (gap>.29*span)
            & (gap<.61*span) & (abs(roll)<.52) & (abs(eye_roll-roll)<.2))
    # Never drive a profile, nor interpolate across a face disappearing behind a canopy.
    ticks = np.flatnonzero(good)
    if (len(ticks)<.9*n or ticks[0]!=0 or ticks[-1]!=n-1
            or np.max(np.diff(ticks))>max(2,.12*rate)):
        return []
    rightward = ears/span[:,None]
    downward = rightward[:,::-1]*[-1.,1.]
    origin = (ear_l+ear_r)*.5
    yaw = np.sum((nose-origin)*rightward,axis=1)/span
    # Use both eyes and the nose so that a single dropped landmark cannot cause a nod.
    dip = np.sum(((left+right)*.25+nose*.5-origin)*downward,axis=1)/span
    dip -= np.median(dip[good])
    samples = np.column_stack((yaw,dip,(roll+eye_roll)*.5))
    raw = np.column_stack([np.interp(np.arange(n),ticks,c[ticks]) for c in samples.T])
    raw = np.median(np.stack((raw,np.vstack((raw[0],raw[:-1])),np.vstack((raw[1:],raw[-1])))),axis=0)
    angles = smooth(raw,rate*.036)
    lo,hi = np.percentile(angles[:,0],[5,95])
    if lo>-.04 or hi<.04 or hi-lo<.16 or max(abs(lo),abs(hi))>.36:
        return []
    limits = [.62,.20,.38]
    angles = np.clip(angles*[2.15,2.35,1.],np.negative(limits),limits)
    return [[int(row['first']+i),*np.round(angles[i],5).tolist()] for i in sparse(angles,.012)]


def _turn_evidence(pose, row, other, posture, rate):
    """Distinguish a visible look back from a profile walk or an occluded face."""
    if __package__:
        from .previs_prop_fit import smooth, sparse
    else:
        from previs_prop_fit import smooth, sparse
    n = len(pose)
    if (n!=row['last']-row['first']+1 or n<max(10,.55*rate) or not np.isfinite(pose[:,:7]).all()
            or row.get('evidence',{}).get('face_inferred')):
        return []
    nose,left,right,ear_l,ear_r = pose[:,:5,:2].transpose(1,0,2)
    eyes = (left+right)*.5
    ears = (ear_l+ear_r)*.5
    gap = np.linalg.norm(left-right,axis=1)
    span = np.linalg.norm(ear_l-ear_r,axis=1)
    roll = np.arctan2(left[:,1]-right[:,1],left[:,0]-right[:,0])
    # The hidden ear may collapse onto its visible counterpart in profile.
    # Require the nose and both eyes as well as the near ear throughout.
    good = ((pose[:,:3,2].min(1)>.74) & (pose[:,3:5,2].max(1)>.76)
            & (gap>3.) & (abs(roll)<.52))
    if other is None:
        # Keep a level, steady eyeline on measured frontal close-ups.
        if (not posture.get('face_turn') or np.mean(good & (span>32) & (gap>.31*span)
                & (abs(nose[:,0]-ears[:,0])<.19*span))<.95):
            return []
        yaw = (nose[:,0]-ears[:,0])/np.maximum(span,1.)*1.65
        chest,weight = np.zeros(n),np.ones(n)
    else:
        # Angle in the subject's local viewing ray. A stable eye spacing
        # alone cannot disambiguate a small frontal face from a profile.
        yaw = np.arctan2(2.*(nose-eyes)[:,0]+1.5*(eyes-ears)[:,0],gap)
        yaw = smooth(yaw,rate*.058)
        width = np.linalg.norm(pose[:,5,:2]-pose[:,6,:2],axis=1)
        good &= pose[:,5:7,2].min(1)>.6
        window = min(n,max(8,round(rate*1.6)))
        edge = max(3,round(rate*.13))
        start,end = np.median(yaw[-window:-window+edge]),np.median(yaw[-edge:])
        side = np.sign(np.median(np.asarray(other['face'])[-3:,1])-np.median(nose[-edge:,0]))
        if (not good[-window:].all()
                or np.max(abs(np.diff(yaw[-window:])))>.38):
            return []
        weight = np.zeros(n)
        weight[-window:] = 1.
        if (posture.get('standing',{}).get('whole') and abs(start)>1. and abs(end)<.48 and (end-start)*side>.85
                and np.median(width[-edge:])>1.42*np.median(width[-window:-window+edge])
                and np.median(np.asarray(other['keys'])[:,5])>1.4*np.median(np.asarray(row['keys'])[:,5])):
            # The feet remain planted. As the shoulder line opens up, allow
            # chest rotation to trail the head, leaving hips and legs alone.
            opening = smooth(width,rate*.094)
            low,high = np.median(opening[-window:-window+edge]),np.median(opening[-edge:])
            if high<1.2*low or high-low<1.:
                return []
            chest = side*.83*np.clip((opening-low)/(high-low),0.,1.)
            progress = np.clip((yaw-start)/(end-start),0.,1.)
            # The disappearing far eye biases the early estimate towards
            # profile. Once both eyes return, ease towards the near partner.
            blend = progress**.86
            yaw = yaw*(1.-blend)+side*.24*blend
        elif (posture.get('profile') and end*side>1.2 and abs(start)<.76
                and np.median(gap[-edge:])<.72*np.median(gap[-window:-window+edge])):
            # A glance over the shoulder can lead the torso by most of a
            # quarter turn. Don't rotate the planted base along with it.
            # Take only the final continuous sweep. Earlier small glances
            # stay on the incoming action, free of profile landmark noise.
            onset = np.flatnonzero(yaw*side<.78)[-1]
            window = min(window,n-onset+round(rate*.31))
            weight[:-window] = 0.
            yaw = smooth(yaw,.055*rate)
            chest = side*.27*smooth(np.clip((yaw*side-.32)/1.03,0.,1.),rate*.075)
        elif (posture.get('standing') and posture.get('profile') and abs(end)>1.2
                and np.min(abs(yaw[-window:]))>1.1):
            # Carry a continuous, measured side view through the stop. This
            # may begin well before the feet come to rest.
            breaks = np.flatnonzero(~good | (np.sign(end)*yaw<1.06))
            window = n-int(breaks[-1])-1 if len(breaks) else n
            weight[-window:] = 1.
            chest = np.zeros(n)
            yaw = np.clip(yaw,-1.16,1.16)
        else:
            return []
        if window<n:
            weight[-window:] *= np.clip(np.arange(window)/(.34*rate),0.,1.)
    dip = np.clip((nose[:,1]-ears[:,1])/np.maximum(1.,span)*.56,-.12,.12)
    yaw = np.clip(yaw,-1.36,1.36)
    profile = np.clip((abs(yaw)-.65)/.55,0.,1.)
    values = smooth(np.column_stack((yaw,dip*(1.-profile),roll*(1.-profile),chest,weight)),rate*.047)
    start = np.flatnonzero(values[:,4]>.001)[0]
    values = values[max(0,start-1):]
    return [[int(row['last']+1-len(values)+i),*np.round(values[i],5).tolist()]
            for i in sparse(values,.016)]


def _back_evidence(pose,row,evidence,rate):
    """Use signed shoulder order to tell a back view from a side view."""
    if len(row['hands'])!=2 or len(pose)!=row['last']-row['first']+1 or len(pose)<.7*rate:
        return []
    if __package__:
        from .previs_prop_fit import smooth, sparse, observe
    else:
        from previs_prop_fit import smooth, sparse, observe
    width = pose[:,5,0]-pose[:,6,0]
    conf = pose[:,5:7,2].min(1)
    frames = np.arange(row['first'],row['last']+1)
    keys = observe(row['keys'],frames)
    face = observe(row['face'],frames)
    dx = (keys[:,0]-face[:,0])/np.maximum(1.,keys[:,4])
    if evidence.get('covered_stance'):
        # No face: require a stationary, externally seen canopy and two
        # converging wrists on the same side of the inferred head.
        side = np.sign(np.median(dx))
        if (np.mean((conf>.19)&(width<-.08*keys[:,4])&(side*dx>.08)&(keys[:,5]<-15.))<.80
                or np.mean(abs(pose[:,9,0]-pose[:,10,0])<.11*keys[:,4])<.8):
            return []
        yaw = side*float(np.clip(np.pi-np.arcsin(np.clip(np.median(abs(dx))/.18,.46,.92)),2.1,2.64))
        return [[int(f),yaw,1.] for f in (frames[0],frames[-1])]
    if not evidence.get('face_turn') or row.get('evidence',{}).get('face_inferred'):
        return []
    count = max(3,round(.16*rate))
    span = np.percentile(width,90)
    side = np.sign(np.median(dx[:count]))
    if (span<.15*np.median(keys[:,4]) or np.median(side*dx[:count])<.04
            or np.median(width[:count])>-.22*span or np.median(width[-count:])<.72*span
            or np.mean(conf>.56)<.90 or np.min(conf[:count])<.54):
        return []
    opened = np.flatnonzero(width>.67*span)
    if not len(opened) or opened[0]>rate*1.4:
        return []
    width = smooth(width,rate*.09)/span
    weight = np.clip((.67-np.maximum.accumulate(width))/.72,0.,1.)
    yaw = side*np.arccos(np.clip(width*1.3,-.57,1.))
    values = np.column_stack((yaw,weight))
    return [[int(frames[i]),*np.round(values[i],5).tolist()] for i in sparse(values,.018)]


def _profile_gaze(pose,row,evidence,rate):
    """Estimate elevation from the visible ear and nose during a sustained profile."""
    if __package__:
        from .previs_prop_fit import smooth, sparse
    else:
        from previs_prop_fit import smooth, sparse
    if not evidence.get('profile') or len(pose)!=row['last']-row['first']+1:
        return []
    sign = np.zeros(len(pose))
    for f,side in evidence['profile']:
        sign[f-row['first']] = side
    index = np.arange(len(pose))
    nose = pose[:,0]
    ear = pose[index,np.where(sign>0,4,3)]
    eye = pose[index,np.where(sign>0,2,1)]
    width = (nose[:,0]-ear[:,0])*sign
    good = (width>28.) & (np.minimum.reduce([nose[:,2],eye[:,2],ear[:,2]])>.76)
    ratio = (nose[:,1]-ear[:,1])/np.maximum(width,1.)
    if good.sum()<.53*rate or np.ptp(ratio[good])<.057:
        return []
    dip = np.clip(ratio-.105,-.22,.25)
    values = smooth(np.column_stack((sign*1.13,dip))*good[:,None],rate*.12)
    weight = smooth(good.astype(float),rate*.12)
    values = np.column_stack((values/np.maximum(.01,weight[:,None]),np.clip(weight,0.,1.)))
    return [[int(row['first']+i),*np.round(values[i],5).tolist()] for i in sparse(values,.01)]


def _lift_profile(scene,rig,camera,row):
    from mathutils import Quaternion
    from .previs_carry_pose import _ready
    from .previs_prop_fit import observe
    if not rig.get('octap_generated_custom_cast') or not _ready(rig,['head']):
        return False
    frames = list(range(row['first'],row['last']+1))
    values = observe(row['posture']['profile_gaze'],frames)
    head = rig.pose.bones['head']
    target = []
    for f,(yaw,dip,w) in zip(frames,values):
        scene.frame_set(f)
        view = camera.matrix_world.to_quaternion() @ Quaternion((1.,0.,0.),-math.pi/2)
        goal = view @ Quaternion((0.,0.,1.),float(yaw)) @ Quaternion((1.,0.,0.),float(dip))
        target.append(head.rotation_quaternion.slerp(_local(head,goal,rig),.87*float(w)))
    return _record(rig,head,frames,target)


def _stride_peaks(pose,row,height,rate):
    """Infer only cadence, from independent cycles of shoulders and face."""
    if __package__:
        from .previs_prop_fit import smooth
    else:
        from previs_prop_fit import smooth
    if (len(pose)<2.*rate or len(pose)!=row['last']-row['first']+1
            or np.mean(pose[:,13:,2].max(1)>.32)>.05
            or np.mean(pose[:,[0,5,6],2].min(1)>.72)<.9):
        return []
    y = np.column_stack([pose[:,0,1],pose[:,5:7,1].mean(1)])
    delta = smooth(y,.046*rate)-smooth(y,.22*rate)
    if np.min(delta.std(0))<.006*height or np.corrcoef(delta.T)[0,1]<.81:
        return []
    y = delta.mean(1)
    peaks = np.flatnonzero((y[1:-1]>y[:-2]) & (y[1:-1]>=y[2:]) & (y[1:-1]>.005*height))+1
    spacing = np.diff(peaks)
    if (len(peaks)<4 or spacing.min()<.34*rate or spacing.max()>.86*rate
            or spacing.std()>.17*spacing.mean() or max(peaks[0],len(y)-peaks[-1])>rate*.86):
        return []
    return (peaks+row['first']).tolist()


def prepare(data,folder,cancel,retake=None):
    """Worker only. Save small, shot-local observations so reopening needs no source or detector."""
    if data.get('held_prop_mode','AUTO')!='AUTO':
        return []
    result = []
    for shot in data.get('shots',()):
        if retake is not None and str(shot['id'])!=str(retake):
            continue
        bottom = None
        for row in _candidates(shot):
            cancel()
            row.pop('posture',None)
            evidence = {}
            if __package__:
                from . import previs_carry_pose as carry, previs_prop_observation as observations
                from . import previs_canopy_roll
            else:
                import previs_carry_pose as carry, previs_prop_observation as observations
                import previs_canopy_roll
            custom = any(data.get('cast_signature') or ())
            observed_pair = (data.get('block_model') == 'REFERENCE'
                             and data.get('motion_profile') == 'SIMPLIFIED'
                             and len(shot.get('actors',())) == 2
                             and len(list(_candidates(shot))) == 2
                             and not row.get('evidence',{}).get('face_inferred')
                             and np.percentile([k[6] for k in row['keys']],10)>12.)
            if (custom and len(list(_candidates(shot)))>1) or observed_pair:
                if __package__:
                    from . import previs_prop_fit as fit
                else:
                    import previs_prop_fit as fit
                shaft = previs_canopy_roll._shafts(data,shot,row,cancel,observations,fit)
                if shaft:
                    evidence['shaft_slope'] = shaft
                    if observed_pair and not custom:
                        evidence['paired_shaft'] = True
            roll = previs_canopy_roll.observe(data,shot,row,cancel)
            if roll:
                evidence['canopy_roll'] = roll
            source=Path(folder)/f"shot-{int(shot['id']):02d}"
            people=observations._people(shot,source,(data['width'],data['height']))
            actor=next((a for a in people if a['actor']==str(row['actor']) and a['segment']==row.get('segment')),None)
            if actor is not None:
                if bottom is None and len(row['hands'])==1:
                    bottom = _picture_bottom(data,shot,observations._images,cancel)
                evidence.update(carry.observe(actor['pose'],row,float(data['fps']),bottom=bottom))
                if len(shot.get('actors',()))>1 and not evidence.get('profile'):
                    motion = _face_motion(actor['pose'],row,data['height'],float(data['fps']))
                    if motion:
                        evidence['face_motion'] = motion
                scale = _scale_witness(actor['pose'],row,data['height'],float(data['fps']))
                if scale:
                    evidence['scale_witness'] = scale
            if len(shot.get('actors',()))==1 and not row.get('evidence',{}).get('face_inferred'):
                bearings = _bearings(data,shot,row,cancel)
                if bearings:
                    evidence['face_turn'] = bearings
            if actor is not None:
                peers = [r for r in _candidates(shot) if r['actor']!=row['actor']]
                if len(shot.get('actors',()))==1 or len(peers)==1:
                    keys = _turn_evidence(actor['pose'],row,peers[0] if peers else None,evidence,float(data['fps']))
                    if keys:
                        evidence['turn_keys'] = keys
            tracks = row.get('tracks') or ()
            if len(tracks)==1 and str(tracks[0]).isdecimal() and not row.get('hips'):
                src = Path(folder)/f"shot-{int(shot['id']):02d}"/f"person-{tracks[0]}-source-pose.npz"
                try:
                    with np.load(src,allow_pickle=False) as archive:
                        pose = archive['keypoints']
                except (OSError,ValueError,KeyError,EOFError):
                    pose = None
                if pose is not None and pose.ndim==3 and pose.shape[1:]==(17,3) and _still(row,pose,data['height']):
                    evidence['covered_stance'] = True
            if actor is not None:
                back = _back_evidence(actor['pose'],row,evidence,float(data['fps']))
                if back:
                    evidence['back_yaw'] = back
                if custom and evidence.get('shaft_slope') and not evidence.get('standing'):
                    gaze = _profile_gaze(actor['pose'],row,evidence,float(data['fps']))
                    if gaze:
                        evidence['profile_gaze'] = gaze
                    peaks = _stride_peaks(actor['pose'],row,data['height'],float(data['fps']))
                    if peaks:
                        evidence['stride_peaks'] = peaks
            if evidence:
                row['posture'] = evidence
                result.append(dict(shot=shot['id'],actor=row['actor'],evidence=evidence))
    return result


def _curves(rig, bone):
    from .compat import action_curves
    anim = rig.animation_data
    path = bone.path_from_id('rotation_quaternion')
    return sorted((c for c in action_curves(anim.action,anim.action_slot) if c.data_path==path),
                  key=lambda c:c.array_index)


def _record(rig, bone, frames, values):
    from .previs_prop_fit import sparse
    curves = _curves(rig,bone)
    if len(curves)!=4:
        return False
    for left,right in zip(values,values[1:]):
        right.make_compatible(left)
    keys = sparse(values,.003)
    for c in curves:
        for point in reversed(list(c.keyframe_points)):
            if frames[0]<=point.co.x<=frames[-1]:
                c.keyframe_points.remove(point,fast=True)
        for idx in keys:
            k = c.keyframe_points.insert(float(frames[idx]),float(values[idx][c.array_index]),options={'FAST'})
            k.interpolation = 'LINEAR'
        c.update()
    return True


def _local(bone, world, rig):
    desired = rig.matrix_world.to_quaternion().inverted() @ world
    target = desired.to_matrix().to_4x4() @ bone.bone.matrix_local
    target.translation = bone.matrix.translation
    basis = bone.bone.convert_local_to_pose(target,bone.bone.matrix_local,invert=True,
            parent_matrix=bone.parent.matrix,parent_matrix_local=bone.parent.bone.matrix_local)
    return basis.to_quaternion()


def _look(scene,rig,camera,bearings):
    from mathutils import Quaternion
    from .previs_prop_fit import smooth
    f,y,_ = np.asarray(bearings,float).T
    if np.max(np.abs(y[:3]))>.41 or np.ptp(y[:3])>.25:
        return False
    frames = list(range(int(f[0]),int(f[-1])+1))
    angle = np.interp(frames,f,smooth(y,.70))*1.52
    head = rig.pose.bones['head']
    if head.rotation_mode!='QUATERNION' or head.constraints:
        return False
    target,delta = [],[]
    for i,t in enumerate(frames):
        scene.frame_set(t)
        view = camera.matrix_world.to_quaternion() @ Quaternion((1.,0.,0.),-math.pi/2)
        q = _local(head,view @ Quaternion((0.,0.,1.),float(angle[i])),rig)
        current = head.rotation_quaternion.copy()
        delta.append(math.degrees(2*math.acos(min(1.,abs(current.dot(q))))))
        fade = float(np.clip((len(frames)-1-i)/(.43*len(frames)),0.,1.))
        target.append(current.slerp(q,.96*fade*fade*(3.-2.*fade)))
    # Correct a trailing response only when the existing head is already catching up.
    if np.median(delta[:3])<32 or np.median(delta[-4:])>26:
        return False
    return _record(rig,head,frames,target)


def _glance(scene,rig,camera,row):
    from mathutils import Quaternion, Vector
    from .previs_prop_fit import observe
    from .previs_carry_pose import _ready
    if not _ready(rig,['head']):
        return False
    head = rig.pose.bones['head']
    frames = list(range(row['first'],row['last']+1))
    angles = observe(row['posture']['face_motion'],frames)
    target = []
    for f,(yaw,dip,roll) in zip(frames,angles):
        scene.frame_set(f)
        cm = camera.matrix_world
        aim = cm.to_quaternion()
        # Looking straight at the lens is not parallel to the optical axis at the frame edge.
        if camera.data.type=='PERSP':
            ray = cm.translation - (rig.matrix_world @ head.matrix).translation
            aim = (aim @ Vector((0.,0.,1.))).rotation_difference(ray) @ aim
        view = aim @ Quaternion((0.,0.,1.),-float(roll)) @ Quaternion((1.,0.,0.),-math.pi/2)
        world = view @ Quaternion((0.,0.,1.),float(yaw)) @ Quaternion((1.,0.,0.),float(dip))
        current = head.rotation_quaternion.copy()
        q = _local(head,world,rig)
        if abs(current.dot(q))<.78:
            return False
        target.append(current.slerp(q,.91))
    return _record(rig,head,frames,target)


def _turn(scene,rig,camera,row,width):
    from mathutils import Quaternion, Vector
    from .previs_prop_fit import observe
    from .previs_carry_pose import _ready
    if rig.get('octap_generated_custom_cast') or not _ready(rig,['head','chest']):
        return False
    keys = row['posture']['turn_keys']
    frames = list(range(keys[0][0],keys[-1][0]+1))
    angles = observe(keys,frames)
    chest,head = (rig.pose.bones[name] for name in ('chest','head'))
    if np.any(angles[:,3]):
        target = []
        for f,(_,_,_,turn,w) in zip(frames,angles):
            scene.frame_set(f)
            world = (rig.matrix_world @ chest.matrix @ chest.bone.matrix_local.inverted()).to_quaternion()
            axis = camera.matrix_world.to_quaternion() @ Vector((0.,1.,0.))
            if len(row['hands'])==2 and row['posture'].get('profile'):
                # The incoming walk already turns the pelvis. Let the head
                # lead, without adding the same turn again to the grip.
                front = camera.matrix_world.to_quaternion().inverted() @ world @ Vector((0.,-1.,0.))
                turn = np.clip(.62*turn-math.atan2(front.x,front.z),-.49,.49)
            target.append(_local(chest,Quaternion(axis,float(turn*w)) @ world,rig))
        _record(rig,chest,frames,target)
    # Evaluate the head in the already corrected parent frame, so that a
    # shoulder turn never gets added twice to the gaze.
    target = []
    face = observe(row['face'],frames)
    for f,(yaw,dip,roll,_,w),x in zip(frames,angles,face[:,0]):
        scene.frame_set(f)
        cm = camera.matrix_world
        aim = cm.to_quaternion()
        if camera.data.type=='PERSP':
            # Carrier translation is applied after this pass. Use the observed
            # ray instead of the temporary, unframed rig location.
            focal = width*camera.data.lens/camera.data.sensor_width
            yaw += math.atan2(width*(.5-camera.data.shift_x)-x,focal)
        view = aim @ Quaternion((0.,0.,1.),-float(roll)) @ Quaternion((1.,0.,0.),-math.pi/2)
        goal = view @ Quaternion((0.,0.,1.),float(yaw)) @ Quaternion((1.,0.,0.),float(dip))
        target.append(head.rotation_quaternion.slerp(_local(head,goal,rig),float(np.clip(w,0.,1.))))
    return _record(rig,head,frames,target)


def _back_turn(scene,rig,camera,row):
    from mathutils import Quaternion, Vector
    from .previs_carry_pose import _ready
    from .previs_prop_fit import observe
    if rig.get('octap_generated_custom_cast') or not _ready(rig,['hips','chest','head']):
        return False
    hips,chest,head = [rig.pose.bones[name] for name in ('hips','chest','head')]
    if not hips.parent:
        return False
    ev = row['posture']
    frames = list(range(row['first'],row['last']+1))
    keys = observe(ev['back_yaw'],frames)
    base,gaze = [],[]
    for f,(yaw,w) in zip(frames,keys):
        scene.frame_set(f)
        def world(b):
            return (rig.matrix_world @ b.matrix @ b.bone.matrix_local.inverted()).to_quaternion()
        cam = camera.matrix_world.to_quaternion()
        front = cam.inverted() @ world(chest) @ Vector((0.,-1.,0.))
        delta = float((yaw-math.atan2(front.x,front.z)+math.pi)%(2.*math.pi)-math.pi)
        # Keep the legs in their existing floor plane, including the feet.
        root = Quaternion((0.,0.,1.),float(w*delta)) @ world(hips)
        base.append(_local(hips,root,rig))
        if ev.get('covered_stance'):
            view = cam @ Quaternion((1.,0.,0.),-math.pi/2)
            gaze.append(view @ Quaternion((0.,0.,1.),.9*float(yaw)))
        else:
            gaze.append(world(head))
    if not _record(rig,hips,frames,base):
        return False
    target = []
    for f,goal in zip(frames,gaze):
        scene.frame_set(f)
        target.append(_local(head,goal,rig))
    return _record(rig,head,frames,target)


def _walk_crop(scene,rig,row):
    """Alternate the legs only when an imported carrier has no visible or keyed stride."""
    from mathutils import Quaternion, Vector
    from .previs_carry_pose import _ready
    names = [s+k for s in ('left','right') for k in ('_thigh','_shin','_foot')]
    if not rig.get('octap_generated_custom_cast') or not _ready(rig,names):
        return False
    bones = [rig.pose.bones[name] for name in names]
    frames = np.arange(row['first'],row['last']+1)
    peaks = row['posture']['stride_peaks']
    dt = np.median(np.diff(peaks))
    phase = np.interp(frames,[peaks[0]-dt,*peaks,peaks[-1]+dt],np.arange(-1,len(peaks)+1))*np.pi
    values = [[] for _ in bones]
    original = []
    for f,t in zip(frames,phase):
        scene.frame_set(int(f))
        original.append([bones[j].rotation_quaternion.copy() for j in (0,3)])
        for j,bone in enumerate(bones):
            # A shoulder low corresponds to double support. The shin folds
            # through swing, returning before the next heel contact.
            k = t+np.pi*(j//3)
            flex = max(0.,-math.sin(k))**2
            thigh = -.225*math.cos(k)-.105*flex
            shin = .34*flex
            angle = (thigh,shin,-thigh-shin)[j%3]
            axis = bone.bone.matrix_local.to_quaternion().inverted() @ Vector((1.,0.,0.))
            values[j].append(bone.rotation_quaternion @ Quaternion(axis,angle))
    if min(abs(a.dot(b)) for pose in original for a,b in zip(pose,original[0]))<.986:
        return False
    return all(_record(rig,b,frames,v) for b,v in zip(bones,values))


def _stance(scene,rig,row):
    """When both knees disappear, carry the most upright coherent stance through the occlusion."""
    names = [side+part for side in ('left','right') for part in ('_thigh','_shin','_foot')]
    bones = [rig.pose.bones.get(n) for n in names]
    if any(not b or b.rotation_mode!='QUATERNION' or b.constraints or len(_curves(rig,b))!=4 for b in bones):
        return False
    frames = list(range(row['first'],row['last']+1))
    poses,weights = [],[]
    for f in frames:
        scene.frame_set(f)
        poses.append([b.rotation_quaternion.copy() for b in bones])
        vertical = rig.matrix_world.to_quaternion()
        weights.append(sum((vertical @ (b.tail-b.head)).xy.length_squared for b in bones if b.name.endswith(('_thigh','_shin'))))
    jumps = [min(abs(a[j].dot(b[j])) for j in (0,3)) for a,b in zip(poses,poses[1:])]
    if not jumps or min(jumps)>.9988:
        return False
    index = int(np.argmin(weights))
    return all(_record(rig,b,frames,[poses[index][j].copy() for _ in frames]) for j,b in enumerate(bones))


def _floor_shadows(scene):
    # Very wide floor slabs can extrude their Workbench shadow volumes through the frustum.
    # Actors, props, cars and foreground sets must continue to cast shadows.
    count = 0
    for o in scene.objects:
        if (o.type=='MESH' and str(o.get('octap_set_asset','')).endswith('/ground')
                and not o.library and not o.override_library and len(o.users_scene)==1
                and len(o.data.vertices)<=8 and o.display.show_shadows):
            o.display.show_shadows = False
            count += 1
    return count


def _readable_profile(scene, data, shot, rig, camera):
    """Keep the block face readable only for a measured side view, never for a back view."""
    from mathutils import Vector
    from .previs_prop_fit import smooth
    from .previs_source_joints import observations
    rate = data['fps']
    frames = list(range(shot['first']+1, shot['end']+1))
    points = np.asarray(observations(shot,shot['actors'][0],(data['width'],data['height']),rate))
    if points.shape != (len(frames),17,3) or not np.isfinite(points).all():
        return False
    nose = points[:,0]
    ears = points[:,3:5]
    ear = ears[np.arange(len(frames)),np.argmax(ears[:,:,2],axis=1)]
    eyes = points[:,1:3]
    delta = nose[:,:2]-ear[:,:2]
    span = np.abs(delta[:,0])
    confidence = ((nose[:,2]>.60) & (ear[:,2]>.55) & (eyes[:,:,2].min(1)>.48)
                  & (span>.018*data['width']) & (np.abs(eyes[:,1,0]-eyes[:,0,0])<.42*span)
                  & ((ears[:,:,2].min(1)<.40) | (np.abs(ears[:,1,0]-ears[:,0,0])<.48*span)))
    if confidence.sum() < .4*rate:
        return False
    head = rig.pose.bones['head']
    if head.constraints or not rig.get('octap_previs_head_center'):
        return False
    # Weight gradually at profile turns. The camera may be above or beside
    # the body, so use the sightline at the head rather than the optical axis.
    evidence = smooth(np.sign(delta[:,0])*confidence,rate*.29)
    valid = np.flatnonzero(confidence)
    if len(frames)-valid[-1] < .35*rate:
        evidence[valid[-1]:] = evidence[valid[-1]]
    target = []
    for frame,side in zip(frames,evidence):
        scene.frame_set(frame)
        world = rig.matrix_world @ head.matrix @ head.bone.matrix_local.inverted()
        face = world.to_quaternion() @ Vector((0.,-1.,0.))
        sight = (camera.matrix_world.translation-world@Vector(rig['octap_previs_head_center'])).normalized()
        amount = face.dot(sight)
        lateral = face.dot(camera.matrix_world.col[0].xyz)
        weight = min(1.,max(0.,(lateral*side-.20)/.48))
        if weight and -.54 < amount < .55:
            tangent = (face-sight*amount).normalized()
            readable = tangent*math.sqrt(1.-.55**2)+sight*.55
            goal = face.rotation_difference(readable) @ world.to_quaternion()
            weight *= min(1.,(amount+.54)/.16)
            target.append(head.rotation_quaternion.slerp(_local(head,goal,rig),weight))
        else:
            target.append(head.rotation_quaternion.copy())
    return _record(rig,head,frames,target)


def install(scene,data,retake=None):
    from . import previs_prop_scene as props
    from . import previs_prop_framing, previs_prop_walk
    if data.get('held_prop_mode','AUTO')!='AUTO':
        return []
    current,sub = scene.frame_current,scene.frame_subframe
    result = []
    try:
        for shot in data.get('shots',()):
            if retake is not None and str(shot['id'])!=str(retake):
                continue
            rows = list(_candidates(shot))
            portrait = None
            if (retake is None and data.get('motion_profile')=='SIMPLIFIED'
                    and data.get('block_model')=='REFERENCE' and not any(data.get('cast_signature') or ())):
                portrait = previs_prop_framing._observed_portrait(shot)
            if not rows and portrait is None:
                continue
            try:
                camera = props._camera(scene,shot)
                pairs = [(row,props._carrier(scene,shot,row)) for row in (rows or [portrait])]
            except ValueError:
                continue
            if any(rig.parent or rig.constraints or not rig.animation_data or not rig.animation_data.action
                   for row,rig in pairs):
                continue
            changes = dict(shot=shot['id'],floors=0,stance=[],turn=[],height=None)
            if portrait is not None:
                subject = pairs[0][1]
                if (not props._locked(subject) and scene.get('octap_previs_transaction')
                        and not subject.animation_data.action.get('octap_local_edits')
                        and _readable_profile(scene,data,shot,subject,camera)):
                    changes['profile'] = portrait['actor']
                walk = previs_prop_walk.install(scene,data,shot,portrait,subject)
                if walk:
                    changes['walk'] = walk
            # The carrier can remain visible after the prop exits. Keep the
            # full-shot requirement for grip, stance and camera calibration.
            if not rows:
                if 'walk' in changes or 'profile' in changes:
                    result.append(changes)
                continue
            changes['floors'] = _floor_shadows(scene)
            for row,rig in pairs:
                from . import previs_carry_pose as carry
                carry.install(scene,rig,camera,row,data['fps'])
                evidence = row.get('posture',{})
                if evidence.get('covered_stance') and _stance(scene,rig,row):
                    changes['stance'].append(row['actor'])
                if evidence.get('stride_peaks') and _walk_crop(scene,rig,row):
                    changes['stance'].append(row['actor'])
                if evidence.get('turn_keys') and _turn(scene,rig,camera,row,data['width']):
                    changes['turn'].append(row['actor'])
                elif evidence.get('face_turn') and _look(scene,rig,camera,evidence['face_turn']):
                    changes['turn'].append(row['actor'])
                elif evidence.get('face_motion') and _glance(scene,rig,camera,row):
                    changes['turn'].append(row['actor'])
                if evidence.get('profile_gaze') and _lift_profile(scene,rig,camera,row):
                    changes['turn'].append(row['actor'])
                if evidence.get('back_yaw') and _back_turn(scene,rig,camera,row):
                    if row['actor'] not in changes['turn']:
                        changes['turn'].append(row['actor'])
            changes['height'] = _calibrate(scene,data,shot,camera,pairs)
            result.append(changes)
    finally:
        scene.frame_set(current,subframe=sub)
    return result


def _height_solution(values):
    """Fit one camera height and horizon to near + far floor witnesses in the same view."""
    data = np.asarray(values,float)
    missed,lever,seen = data.T
    if len(missed)<6 or not np.isfinite(data).all():
        return None
    anchored = seen>.5
    if not np.any(anchored):
        if np.ptp(missed)>.14:
            return None
        return float(np.median(missed)),0.
    if np.all(anchored) or np.sum(anchored)<3:
        return None
    near = ~anchored
    # Choose distinctly separated depths, never extrapolate from two neighbours.
    near_distance = np.median(lever[near])
    far_distance = np.median(lever[anchored])
    if far_distance<near_distance*1.34:
        return None
    b = float((np.median(missed[anchored])-np.median(missed[near]))/(far_distance-near_distance))
    a = float(np.median(missed[anchored]-b*lever[anchored]))
    if abs(a)>.68 or abs(b)>.17 or np.percentile(np.abs(missed[anchored]-a-b*lever[anchored]),90)>.12:
        return None
    return a,b


def _calibrate(scene, data, shot, camera, pairs):
    from mathutils import Vector
    from . import previs_prop_fit as fit, previs_prop_scene as props
    from .compat import action_curves
    if (len(pairs)!=len(shot.get('actors',())) or len(pairs)!=len(shot['held_props'])
            or camera.parent or camera.constraints or camera.library or camera.data.users!=1
            or camera.get('octap_prop_support') or camera.lock_location[2]):
        return
    zcurve = None
    for obj,path in ((camera,'delta_location'),(camera.data,'shift_y')):
        anim = obj.animation_data
        if not anim or not anim.action:
            continue
        for c in action_curves(anim.action,anim.action_slot):
            if c.data_path!=path:
                continue
            if path=='shift_y':
                return
            if c.array_index==2:
                if not camera.get('octap_prop_framing'):
                    return
                zcurve = c
    frames = np.unique(np.linspace(shot['first']+1,shot['end'],25).astype(int))
    scene.frame_set(int(frames[0]))
    if not any(o.type=='MESH' and not o.hide_render and str(o.get('octap_set_asset','')).endswith('/ground')
               for o in scene.objects):
        return
    props._align(scene,data,shot)
    width,height = data['width'],data['height']
    cam = camera.data
    values = []
    for row,rig in pairs:
        head = rig.pose.bones['head']
        center = head.bone.matrix_local.inverted() @ Vector(rig.get('octap_previs_head_center',head.bone.head_local))
        face = fit.observe(row['face'],frames)
        obs = fit.observe(row['keys'],frames)
        for i,f in enumerate(frames):
            scene.frame_set(int(f))
            cm = camera.matrix_world
            if rig.hide_render or cm[2][1]<.94:
                return
            pos = rig.matrix_world @ head.matrix @ center
            scale = width*cam.lens/cam.sensor_width
            lens = np.array([[scale,width*(.5-cam.shift_x),height*.5+width*cam.shift_y]])
            depth = fit.metric_scale(np.array([-(cm.inverted()@pos).z]),obs[i:i+1,4],lens,obs[i,5]<-24.)[0]
            y = face[i,1]-.018*obs[i,4]
            goal = cm @ Vector(fit.ray(np.array([[face[i,0],y]]),lens)[0]*depth)
            visible = (y+1.54*scale/depth<height*.96)
            values.append((pos.z+props._support(scene,rig)-goal.z,cm[2][1]*width*depth/scale,visible))
    solved = _height_solution(values)
    if not solved:
        return
    dz,ds = solved
    if abs(dz)<.025 or abs(dz)>.68 or abs(cam.shift_y+ds)>.27:
        return
    camera['octap_prop_support'] = [camera.delta_location.z,cam.shift_y]
    cam.shift_y += ds
    if zcurve is not None:
        for p in zcurve.keyframe_points:
            p.co.y += dz
            p.handle_left.y += dz
            p.handle_right.y += dz
        zcurve.update()
    else:
        camera.delta_location.z += dz
    return [round(dz,4),round(ds,4)]


def constrain(movement, points, camera, lens, row, height, rate, support):
    """Use world support only if consistent with the measured framing of the face."""
    if abs(support)<1.e-6:
        return movement
    depth = -points[:,4,2]-np.einsum('ni,ni->n',camera[:,:3,2],movement)
    if np.min(depth)<.2:
        return movement
    scale = lens[:,0]/depth
    z = support - movement[:,2]
    covered = row.get('posture',{}).get('covered_stance')
    if covered:
        # The held local leg pose is static. Cancel any spurious world-height
        # change of its pelvis while leaving head and shoulder motion intact.
        hips = np.einsum('ni,ni->n',camera[:,2,:3],points[:,6])+camera[:,2,3]
        z += hips[-1]-hips
        if np.max(np.abs(z)*scale)>.065*height:
            return movement
    else:
        # Do not force a distant, cropped ankle to move the whole composition.
        face_y = lens[:,2]-(points[:,4,1]+np.einsum('ni,ni->n',camera[:,:3,1],movement))*scale
        amount = np.clip((1.20-(face_y+scale*1.54)/height)/.15,0.,1.)
        z = np.clip(z,-.042*height/scale,.042*height/scale)*amount
    result = movement.copy()
    result[:,2] += z
    planted=row.get('posture',{}).get('standing')
    if planted and np.isfinite(result).all():
        # A moving shot should move past the planted pair. Pin the support
        # in world space instead of letting a changing estimated radius drag the feet.
        hips=np.einsum('nij,nj->ni',camera[:,:3,:3],points[:,6])+camera[:,:3,3]
        trail=hips+result
        index=planted['start']-row['first']
        if planted['whole']:
            index=0
        anchor=np.median(trail[max(index,len(trail)-round(.47*rate)):],axis=0)
        anchor[2]=hips[-1,2]+support
        jump=np.linalg.norm(trail[index:]-anchor,axis=1)
        if np.percentile(jump,90) < .64:
            x=np.arange(len(trail))-index
            weight=np.ones(len(trail)) if planted['whole'] else np.clip(x/(.65*rate),0.,1.)
            result+=(anchor-trail)*(weight*weight*(3.-2.*weight))[:,None]
    return result
