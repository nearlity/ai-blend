"""Recover support and visibility only where a stock actor loses limb evidence."""
import json
from pathlib import Path

import numpy as np

from .previs_deck_contact import _positions, _rotate, _smooth, clearance
from .previs_floor_contact import _runs


def _ease(x):
    t = np.clip(x,0.,1.)
    return t*t*(3.-2.*t)


def _unit(x):
    return x/max(1.e-8,np.linalg.norm(x))


def _aim(r, src, target, weight):
    a = r @ src
    angle = np.arccos(np.clip(_unit(a) @ _unit(target),-1.,1.))
    return _rotate(a,target,weight*angle)


def _relax(row, rest, side, gain, clearance=.21):
    upper, fore, hand = 16+side,18+side,20+side
    outside = row[9] @ (rest[upper]-rest[17-side])
    outside[2] = 0.
    forward = row[9,:,2].copy()
    forward[2]=0.
    for a,b,reach in ((upper,fore,-.05),(fore,hand,.16)):
        # Small elbow bend and space for the rigid cuff against the torso.
        target = np.array([0.,0.,-1.])+clearance*_unit(outside)+reach*_unit(forward)
        change = _aim(row[a],rest[b]-rest[a],target,gain)
        row[a]=change @ row[a]
        if a==fore:
            row[[hand,22+side]]=change @ row[[hand,22+side]]


def edge_exit(boxes, source, fps):
    """Find a clipped departing track using the visible trailing edge."""
    count=len(boxes)
    if count<max(8,round(.35*fps)):return None
    end=count-1
    while end>0 and not np.isfinite(boxes[end]).all():end-=1
    if end<count-max(2,round(.12*fps)):return None
    left,top,right,bottom,_=boxes[end]
    if bottom<.94 or bottom-top<.48 or right-left>.59:return None
    for side in (-1,1):
        edge=boxes[:,0] if side<0 else 1.-boxes[:,2]
        trail=boxes[:,2] if side<0 else 1.-boxes[:,0]
        at=np.arange(count)
        clipped=(edge<.04)&(at>end-max(6,round(.38*fps)))
        hits=np.flatnonzero(clipped)
        if len(hits)<3 or hits[-1]<end-1 or (boxes[hits,4]>.5).sum()<2:continue
        start=int(hits[0])
        if start<3:continue
        before=trail[max(0,start-round(.25*fps)):start+1]
        if not np.isfinite(before).all() or np.median(before)-trail[end]<.15:continue
        if np.mean(source[start:end+1,11:17,2]>.5)>.25:continue
        if np.mean(source[max(start,end-2):end+1,5:11,2]>.55)>.45:continue
        return start,side
    return None


def cropped_exit(boxes, source, width, fps):
    """An upper body can walk behind a foreground ledge without reaching the floor."""
    n = len(boxes)
    if n < max(12, round(.7*fps)) or width <= 0:
        return None
    face = source[:, :5]
    visible = (face[...,2] >= .65) & np.isfinite(face).all(2)
    ticks = np.flatnonzero(visible.sum(1) >= 2)
    if len(ticks) < 6 or not 1 <= n - ticks[-1] <= .55*fps:
        return None
    x = np.array([np.median(face[i,visible[i],0])/width for i in ticks])
    side = -1 if x[-1] < .5 else 1
    distance = x if side < 0 else 1 - x
    window = distance[ticks >= ticks[-1] - round(.7*fps)]
    if (len(window) < max(6,.35*fps) or window[-1] > .085
            or window[0] - window[-1] < .13 or np.mean(np.diff(window) < .004) < .76):
        return None
    front = boxes[:,0] if side < 0 else 1 - boxes[:,2]
    back = boxes[:,2] if side < 0 else 1 - boxes[:,0]
    # A stationary crop, a turn back, or a detector dropout is not a departure.
    hits = np.flatnonzero((front < .025) & (boxes[:,4] > .5) &
                          (np.arange(n) >= n-round(.75*fps)))
    if (len(hits) < max(4,.16*fps) or hits[-1] != n-1 or np.diff(hits).max() > 2
            or back[-1] > .095 or back[hits[0]]-back[-1] < .09
            or np.mean(np.diff(back[hits]) <= .003) < .8
            or np.median(boxes[hits,3]-boxes[hits,1]) < .35
            or np.any(source[hits,15:17,2] > .6)
            or np.any(source[-max(2,round(.08*fps)):,5:13,2] > .65)):
        return None
    return int(hits[0]), side, ticks, x


def _follow_crossing(r, roots, rest, cams, ks, size, fps, departure, src):
    """Follow a moving head across a detection gap, preserving the camera and depth."""
    start, side, ticks, x = departure
    ends = np.flatnonzero((np.diff(ticks) > .16*fps) & (np.diff(ticks) < fps))
    if not len(ends):
        return
    j = ends[-1]
    left,right = ticks[j:j+2]
    if right > start - .2*fps or not .045 < side*(x[j+1]-x[j]) < .38:
        return
    first = max(0, left - round(.23*fps))
    target = _smooth(np.interp(np.arange(len(roots)), ticks, x), max(1,round(.1*fps)))
    # A loose sleeve can produce two wrist locations but no coherent elbow.
    # Keep a witnessed gesture, otherwise limit unsupported reaches on a walk.
    for arm in (0,1):
        limb = src[right:start, [5+arm,7+arm,9+arm]]
        if (np.mean((limb[...,2] > .6).all(1)) > .20 or
                np.any((limb[:,2,2] > .7) & (limb[:,0,2] > .6)
                       & (limb[:,2,1] < limb[:,0,1]))):
            continue
        for i in range(left,start):
            gain = _ease((i-left)/max(1,right-left)) * _ease((start-i)/max(1,.27*fps))
            _relax(r[i],rest,arm,.78*gain)
    head = _positions(r, roots, rest)[:,15]
    for i in range(first, start+1):
        v = head[i] - cams[i,:3,3]
        depth = -v @ cams[i,:3,2]
        axis = cams[i,:3,0]
        if depth < .45 or abs(axis[2]) > .1 or ks[i,0,0] < 1:
            continue
        delta = (target[i]*size[0]-ks[i,0,2])*depth/ks[i,0,0] - v @ axis
        gain = _ease((i-first)/max(1,left-first))
        roots[i] += _unit(axis*[1,1,0]) * np.clip(delta,-.42,.42) * gain


def _exit_pose(r, roots, rest, cams, ks, size, fps, start, direction, *, margin=.39):
    pivot=max(1,start-max(2,round(.1*fps)))
    before=max(0,pivot-max(3,round(.18*fps)))
    end=len(roots)-1
    if end<=pivot:return
    forward=_unit(np.median(r[before:pivot+1,9,:,2],axis=0)*[1,1,0])
    if np.linalg.norm(forward)<.5:return
    up=np.array([0.,0.,1.])
    upright=np.column_stack((np.cross(up,forward),up,forward))
    # Retain gait phase, but do not infer a tumble from a disappearing crop.
    from mathutils import Matrix
    goal=Matrix(upright.tolist()).to_quaternion()
    z=np.median(roots[before:pivot+1,2])
    velocity=np.median(np.diff(roots[before:pivot+1],axis=0),axis=0)
    velocity[2]=0.
    velocity*=min(1.,2.6/fps/max(1.e-6,np.linalg.norm(velocity)))
    start_root=roots[pivot].copy()
    origin=cams[pivot,:3,3]
    start_depth=max(.45,(origin-start_root)@cams[pivot,:3,2])
    start_x=ks[pivot,0,2]+ks[pivot,0,0]*((start_root-origin)@cams[pivot,:3,0])/start_depth
    # Aim for clearance of the projected shoulder and relaxed forearm at the edge.
    x_end=(size[0] if direction>0 else 0.)+direction*margin*ks[end,0,0]/start_depth
    for i in range(before,end+1):
        gain=_ease((i-before)/max(1,start-before))
        for j in (0,3,6,9,12,13,14,15):
            prior=Matrix(r[i,j].tolist()).to_quaternion()
            r[i,j]=prior.slerp(goal,float(gain)).to_matrix()
        for side in (0,1):_relax(r[i],rest,side,gain)
        if i<=pivot:continue
        progress=(i-pivot)/(end-pivot)
        location=start_root+velocity*(i-pivot)
        location[2]=z
        screen_x=start_x+progress*(x_end-start_x)
        eye=cams[i,:3,3]
        right=cams[i,:3,0]
        depth=max(.45,(eye-location)@cams[i,:3,2])
        required=(screen_x-ks[i,0,2])*depth/ks[i,0,0]
        location+=_unit(right*[1,1,0])*(required-(location-eye)@right)
        roots[i]+=float(_ease((i-pivot)/max(1,start-pivot)))*(location-roots[i])


def released_hands(boxes,source,size,fps,side):
    """An observed extension disappears below the crop while its shoulder stays."""
    h=size[1]
    count=len(boxes)
    hold=np.zeros(count)
    if count<max(8,round(.5*fps)):return hold
    shoulder,elbow,wrist=source[:,[5+side,7+side,9+side]].transpose(1,0,2)
    low=(boxes[:,3]>.935)&(boxes[:,3]-boxes[:,1]>.54)
    shoulder_ok=(shoulder[:,2]>=.5)&(shoulder[:,1]>.54*h)
    seen=wrist[:,2]>=.60
    # An isolated wrist on the crop boundary is not evidence of a new lift.
    for a,b in _runs(seen):
        if b-a<max(2,round(.07*fps)) and (wrist[a:b,1]>.88*h).all() and (elbow[a:b,2]<.55).all():
            seen[a:b]=False
    extended=seen & low & shoulder_ok & (wrist[:,1]>.77*h) & (np.abs(wrist[:,0]-shoulder[:,0])>.22*h)
    missing=(~seen)&low
    for a,b in _runs(missing):
        if b-a<round(.30*fps) or a<2:continue
        early=extended[max(0,a-round(.45*fps)):a]
        if not early[-min(3,len(early)):].any() or early.sum()<2:continue
        if np.mean(shoulder_ok[a:b])<.55:continue
        # Do not lower a hand hidden by a raised, clearly visible elbow.
        if np.mean((elbow[a:b,2]>.55)&(elbow[a:b,1]<.80*h))>.2:continue
        steps=np.arange(a,b)
        phase=_ease((steps-a+1)/max(3,round(.23*fps)))
        if b<count:phase*=_ease((b-steps)/max(3,round(.17*fps)))
        hold[a:b]=phase
    return hold


def _gesture_windows(source,boxes,size,fps,side):
    """Keep sustained, measured gestures in a cropped shot. Never promote a lone edge detection."""
    h=size[1]
    shoulder,elbow,wrist=source[:,[5+side,7+side,9+side]].transpose(1,0,2)
    face=np.sum(source[:,:5,2]>=.65,axis=1)>=2
    crop=(boxes[:,3]>.91)&(boxes[:,3]-boxes[:,1]>.5)
    seen=(shoulder[:,2]>=.6)&(wrist[:,2]>=.63)&crop&face
    seen &= (wrist[:,0]>=0)&(wrist[:,0]<size[0])&(wrist[:,1]>=0)&(wrist[:,1]<h)
    active=seen.copy()
    for a,b in _runs(~seen):
        if a and b<len(seen) and b-a<=round(.10*fps):
            active[a:b]=True
    for a,b in _runs(active):
        rows=np.flatnonzero(seen[a:b])+a
        minimum=max(3,round(.16*fps))
        if len(rows)<minimum:continue
        delta=wrist[:,1]-shoulder[:,1]
        raised=(delta<.08*h)&(elbow[:,2]>.6)&(elbow[:,1]-wrist[:,1]>.10*h)
        extended=(shoulder[:,1]>.52*h)&(delta<.34*h)&(np.abs(wrist[:,0]-shoulder[:,0])>.27*h)
        if raised[rows].sum()>=minimum:
            # A later normal arm swing belongs to the original gait.
            last=rows[raised[rows]][-1]
            b=min(b,last+1)
            rows=rows[rows<b]
            yield a,b,rows,True
        elif extended[rows].sum()>=minimum:
            yield a,b,rows,False


def _gesture_chain(start,camera,k,delta,upper,lower,outside,close):
    """Unproject a shoulder-relative target, using flexion and the side of the chest to choose depth."""
    right,up,toward=camera[:3,:3].T
    origin=camera[:3,3]
    depth=(origin-start)@toward
    if depth<.25 or min(k[0,0],k[1,1])<1.:return None
    length=upper+lower
    screen=right*delta[0]/k[0,0]-up*delta[1]/k[1,1]
    reach=np.linalg.norm(screen)*depth/length
    # A foreshortened hand needs real clearance in front of the ribcage.
    forward=(.36 if close else .82)*length*np.sqrt(max(.02,1.-min(1.,reach)**2))
    ray=(start-origin)/depth+screen
    line=ray*(depth-forward)-(start-origin)
    norm=np.linalg.norm(line)
    if norm<1e-6:return None
    axis=line/norm
    distance=np.clip(norm,.36*length,.965*length)
    along=(upper**2-lower**2+distance**2)/(2*distance)
    pole=-up+(.49 if close else 1.65)*outside-.16*toward
    bend=_unit(pole-axis*(axis@pole))
    if np.linalg.norm(bend)<.9:return None
    mid=axis*along+bend*np.sqrt(max(0.,upper**2-along**2))
    return mid,axis*distance-mid


def _visible_gestures(r,roots,rest,cameras,ks,source,boxes,size,fps,indices,releases):
    """Preserve source-clock holds, ease at lost wrists, leave a verified walk-out to its own solver."""
    joints=_positions(r,roots,rest)
    events=[]
    for side in (0,1):
        a,b,c,d=16+side,18+side,20+side,22+side
        upper,lower=rest[b]-rest[a],rest[c]-rest[b]
        shoulder,wrist=source[:,5+side],source[:,9+side]
        strength=np.zeros(len(r))
        for first,end,rows,close in _gesture_windows(source,boxes,size,fps,side):
            if np.any(np.diff(indices[first:end])!=1):continue
            lead=max(2,round(.17*fps))
            tail=max(3,round(.21*fps))
            start=max(0,first-lead)
            stop=min(len(r),end+tail)
            times=np.arange(start,stop)
            delta=wrist[rows,:2]-shoulder[rows,:2]
            if close:
                view=joints[rows,a]-cameras[rows,:3,3]
                z=-np.sum(view*cameras[rows,:3,2],axis=1)
                sx=ks[rows,0,2]+ks[rows,0,0]*np.sum(view*cameras[rows,:3,0],axis=1)/np.maximum(.25,z)
                delta[:,0]+=.85*(shoulder[rows,0]-sx)
                # Allow for the raised cuff being closer to the lens than the face.
                delta[:,1]-=_ease((.14*size[1]-delta[:,1])/(.10*size[1]))*.04*size[1]
            other=source[rows,10-side]
            lower_other=close and np.mean((other[:,2]>.6)&(other[:,1]-wrist[rows,1]>.14*size[1]))>.5
            # Detector wrists on the lower crop lose the hand's full thickness.
            if not close:
                delta[:,1]-=np.maximum(0.,wrist[rows,1]-.91*size[1])*.75
            offsets=np.column_stack([_smooth(np.interp(times,rows,col),max(1,round(.06*fps))) for col in delta.T])
            for i,offset in zip(times,offsets):
                gain=float(_ease((i-first+lead)/lead)*_ease((end+tail-i)/tail))
                if i>=end and releases[side][i]>.99:continue
                if gain<=0:continue
                points=joints[i]
                outside=_unit(points[a]-points[17-side])
                targets=_gesture_chain(points[a],cameras[i],ks[i],offset,
                                       np.linalg.norm(upper),np.linalg.norm(lower),outside,close)
                if targets is None:continue
                r[i,a]=_aim(r[i,a],upper,targets[0],gain)@r[i,a]
                turn=_aim(r[i,b],lower,targets[1],gain)
                r[i,[b,c,d]]=turn@r[i,[b,c,d]]
                strength[i]=gain
                if lower_other:
                    # A side-on solve can lift the distant arm instead. A confidently
                    # low opposite wrist is positive evidence against that duplicate.
                    _relax(r[i],rest,1-side,gain,clearance=.46)
            events.append([int(indices[first]),int(indices[end-1]),side,'raised' if close else 'extended'])
        if strength.any():
            _prone_bend_planes(r,rest,strength,arm_side=side)
    return events



def prone_strength(boxes,r,fps,indices,shot,observations,aspect=1.):
    """Require a low, flattened silhouette as well as a fall or torso evidence."""
    w=boxes[:,2]-boxes[:,0]
    h=boxes[:,3]-boxes[:,1]
    visible=np.isfinite(w)&(w>.07)&(h>.07)
    flat=visible & (boxes[:,4]>.5) & (w*aspect>1.05*h)&(boxes[:,1]>.40)&(boxes[:,3]>.68)
    if not flat.any():return np.zeros(len(w))
    center=(boxes[:,2]+boxes[:,0])*.5
    vote=np.zeros(len(w),bool)
    for obs in observations:
        near=abs(indices+shot['first']+1-int(obs.get('frame',-1000)))<fps*2.15
        for person in obs.get('people',()):
            if person.get('posture')!='lying':continue
            x={'left':.2,'right':.8,'middle':.5}.get(person.get('position'))
            if x is not None:vote|=near & (abs(center-x)<.27)
    evidence=flat & ((r[:,0,2,1]<.43)|vote)
    # A tracker can lose the body in the middle of a roll.
    for a,b in _runs(~evidence):
        if a>0 and b<len(w) and b-a<=fps and not np.any(visible[a:b] & ((h[a:b]>1.3*w[a:b]*aspect)|(boxes[a:b,1]<.40))):
            evidence[a:b]=True
    for a,b in _runs(evidence):
        if b-a<max(4,.24*fps) or (not vote[a:b].any() and not np.any(r[a:b,0,2,1]<.18)):
            evidence[a:b]=False
    return _ease(_smooth(evidence.astype(float),max(2,round(.16*fps))))


def _fall_window(points, boxes, rotations, fps, size):
    """Find the floor phase after a witnessed collapse in a merged silhouette."""
    width,height = size
    seen = (np.isfinite(points).all(axis=2) & (points[:,:,2]>=.58)
            & (points[:,:,0]>=0.) & (points[:,:,0]<width)
            & (points[:,:,1]>=0.) & (points[:,:,1]<height))

    def center(i):
        valid = seen[:,i:i+2]
        total = np.where(valid[:,:,None],points[:,i:i+2,:2],0.).sum(1)
        return total/np.maximum(valid.sum(1,keepdims=True),1)

    shoulder,hip = center(5),center(11)
    torso = shoulder-hip
    lower = seen[:,13:17] & (points[:,13:17,1]>.58*height)
    spread = abs(points[:,13:17,0]-shoulder[:,0,None])>.25*height
    low = ((shoulder[:,1]>.47*height) & (hip[:,1]>.53*height)
           & (abs(torso[:,0])>.12*height) & (abs(torso[:,1])<.7*abs(torso[:,0]))
           & np.any(lower & spread,axis=1) & (boxes[:,4]>.5))
    for start,end in _runs(low):
        if end-start<max(3,.12*fps):
            low[start:end] = False

    # The shoulder-to-hip line, the bent root and the low box must
    # agree on impact. A broad box alone can contain two standing people.
    up = rotations[:,0,2,1]
    landed = low & (abs(up)<.22) & (boxes[:,1]>.4) & (boxes[:,3]>.68)
    active = np.zeros(len(boxes),bool)
    previous = None
    for start,end in _runs(low):
        prior = up[max(0,start-round(fps)):start]
        if np.any(landed[start:end]) and np.any(prior>.6):
            active[start:end] = True
        elif previous is not None and start-previous<=.6*fps:
            # Fill a dropout or sudden switch to a higher torso only if
            # both ends agree. A continuous rise or direction change ends it.
            between = shoulder[previous:start,1]
            if (torso[previous-1,0]*torso[start,0]>0.
                    and np.all((between==0.) | (between<.4*height))
                    and abs(hip[start,0]-hip[previous-1,0])<.32*width):
                active[previous:end] = True
        if active[start]:
            previous = end
    return active,active & ~low


def _bridge_grounded(r, roots, source, gaps):
    # Discard an implausible jump to an upright bystander in a gap
    # between observed floor poses. Never extrapolate over a release.
    for start,end in _runs(gaps):
        if not start or end==len(gaps):
            continue
        t = np.arange(1,end-start+1)/(end-start+1)
        weights = t[:,None,None,None]
        u,_,v = np.linalg.svd((1.-weights)*r[start-1]+weights*r[end])
        u[...,:,-1] *= np.linalg.det(u@v)[...,None]
        r[start:end] = u@v
        roots[start:end] = (1.-t[:,None])*roots[start-1]+t[:,None]*roots[end]
        # Keep an elevated extremity only when both anchors witness one.
        # These local hints do not change any source observations.
        source[start:end] = 0.
        for side in (0,1):
            hip = source[[start-1,end],11+side]
            for distal in (9+side,15+side):
                tip = source[[start-1,end],distal]
                if np.all((tip[:,2]>.65) & (hip[:,2]>.6) & (tip[:,1]<hip[:,1])):
                    source[start:end,[11+side,distal]] = source[start-1,[11+side,distal]]


def _limit_fold(r, rest, excluded=None):
    # Preserve the incoming swing plane. A nearly folded limb has no
    # endpoint-preserving two-link solution within the allowed flexion range.
    # Distribute the smallest opening about the hinge across both segments.
    counter=0
    for side in (0,1):
        for proximal,mid,distal,extra in ((1,4,7,10),(16,18,20,22)):
            a,b,c,d=[i+side for i in (proximal,mid,distal,extra)]
            upper=r[:,a]@(rest[b]-rest[a])
            lower=r[:,b]@(rest[c]-rest[b])
            dot=np.einsum('ij,ij->i',upper,lower)
            scale=np.linalg.norm(upper,axis=1)*np.linalg.norm(lower,axis=1)
            angles=np.arccos(np.clip(dot/np.maximum(1.e-8,scale),-1.,1.))
            for i in np.flatnonzero(angles>np.radians(147.)):
                if excluded is not None and excluded[i]:continue
                excess=angles[i]-np.radians(145.)
                first=_rotate(upper[i],lower[i],excess*.5)
                second=_rotate(lower[i],upper[i],excess*.5)
                r[i,a]=first@r[i,a]
                r[i,[b,c,d]]=second@r[i,[b,c,d]]
                counter+=1
    return counter


def _prone_bend_planes(r, rest, strength, *, arm_side=None):
    # When a silhouette gives only the planar direction of the limb, rolling
    # the proximal link is underconstrained. Match its normal to the flexion
    # plane while preserving the elbow/knee, wrist/ankle and distal rotations.
    from .previs_finish_hinges import readings
    forward=_unit(np.cross(np.array([0.,1.,0.]),rest[2]-rest[1]))
    for side in (0,1):
        for first,middle,last,sign in ((1,4,7,-1.),(16,18,20,1.)):
            if arm_side is not None and (first!=16 or arm_side!=side):continue
            a,b,c=[i+side for i in (first,middle,last)]
            upper=r[:,a]@(rest[b]-rest[a])
            lower=r[:,b]@(rest[c]-rest[b])
            normal=r[:,a]@forward
            points=np.stack([np.zeros_like(upper),upper,upper+lower],axis=1)
            angle,invalid=readings(points,normal,sign)
            # Keep the same elbow plane across the whole measured swing. Fixing only
            # individual wrong samples would introduce a roll snap at the boundary.
            active=invalid if arm_side is None else angle>10.
            for i in np.flatnonzero(active & (strength>.025)):
                axis=_unit(upper[i])
                source=_unit(normal[i]-axis*(axis@normal[i]))
                target=sign*_unit(lower[i]-axis*(axis@lower[i]))
                if min(np.linalg.norm(source),np.linalg.norm(target))<.8:continue
                twist=np.arctan2(axis@np.cross(source,target),source@target)
                # Distribute reverse-bend corrections continuously near a
                # start or release, with no rotation outside the prone range.
                twist*=float(_ease(strength[i]/.42))
                x,y,z=axis
                skew=np.array([[0.,-z,y],[z,0.,-x],[-y,x,0.]])
                turn=np.eye(3)+np.sin(twist)*skew+(1.-np.cos(twist))*(skew@skew)
                r[i,a]=turn@r[i,a]

def _floor_arm_angles(source, r, active, gaps, cameras, fps, grip_side=None):
    """Keep the arm under a rolled torso outside its silhouette while it unfolds."""
    angles = {}
    for start,end in _runs(active):
        rows = slice(start,end)
        lateral = np.cross([0.,0.,1.],r[rows,0,:,1])
        roll = r[rows,9,:,0]
        facing = np.sign(np.median((lateral*roll).sum(1)))
        for side,sign in enumerate((1.,-1.)):
            shoulder,elbow,wrist = (source[rows,i+side] for i in (5,7,9))
            arm = wrist[:,:2]-shoulder[:,:2]
            reach = np.linalg.norm(arm,axis=1)
            seen = ((shoulder[:,2]>.6) & (elbow[:,2]>.56) & (wrist[:,2]>.58) & (reach>1.))
            seen &= ~gaps[rows]
            if np.median(roll[:,2])*sign>.45:
                # The upper arm can remain raised during a pin. Derive its
                # direction from the observed shoulder-elbow-wrist chain.
                rising = seen & (wrist[:,1]<shoulder[:,1]-.7*reach) & (elbow[:,1]<shoulder[:,1])
                anchors = np.flatnonzero(rising)
                if len(anchors)>=max(4,.18*fps):
                    pitch = np.arctan2(-arm[rising,1],arm[rising,0])
                    pitch = np.interp(np.arange(end-start),anchors,pitch)
                    pitch = _smooth(pitch,max(1,round(.1*fps)))
                    for j in range(end-start):
                        distance = np.min(abs(anchors-j))
                        if side==grip_side and gaps[start+j] and anchors[0]<j<anchors[-1] and distance<.32*fps:
                            angles[start+j,side] = pitch[j],0.,1.
                        elif distance<.35*fps and (not seen[j] or rising[j]):
                            weight = _ease(2.-distance/(.175*fps))
                            angles[start+j,side] = pitch[j],0.,weight
                continue
            if not facing or np.median(roll[:,2])*sign>-.45:
                continue
            heading = np.sign((r[rows,0,:,1]*cameras[rows,:3,0]).sum(1))
            forward = heading*arm[:,0]
            if (seen & (forward>.7*reach)).sum()<.18*fps:
                continue
            turn = np.arccos(np.clip(forward/np.maximum(1.,reach),-.65,.99))
            values = np.interp(np.arange(end-start),np.flatnonzero(seen),turn[seen])
            values = _smooth(values,max(1,round(.10*fps)))
            fade = max(1,round(.12*fps))
            for i in range(max(0,start-fade),min(len(r),end+fade)):
                angles[i,side] = values[min(len(values)-1,max(0,i-start))],sign*facing,1.
    return angles


def _impact_leg_angles(source, active, gaps, fps):
    """Restore a visible swinging leg at impact, including its observed descent."""
    angles = {}
    for start,end in _runs(active):
        first = max(0,start-round(.30*fps))
        last = min(end,start+round(.25*fps))
        limb = source[first:last]
        for side in (0,1):
            hip,knee,ankle = (limb[:,i+side] for i in (11,13,15))
            other = limb[:,16-side]
            clear = (np.minimum.reduce([hip[:,2],knee[:,2],ankle[:,2],other[:,2]])>.60)
            clear &= ~gaps[first:last]
            rise = hip[:,1]-ankle[:,1]
            run = ankle[:,0]-hip[:,0]
            reach = np.maximum(1.,np.hypot(run,rise))
            lifted = (clear & (rise>.38*reach) & (knee[:,1]<hip[:,1]) &
                      (other[:,1]-ankle[:,1]>.50*reach))
            support = np.flatnonzero(lifted)
            if len(support)<max(3,.12*fps) or np.max(np.diff(support))>2:
                continue
            direction = np.sign(np.median(run[support]))
            if not direction:
                continue
            pitch = np.arctan2(np.maximum(rise,0.),np.maximum(abs(run),1.))
            span = max(2,round(.12*fps))
            stop = min(last-first,support[-1]+span+1)
            for i in range(support[0],stop):
                if not clear[i] or run[i]*direction<=0.:
                    continue
                angle = np.clip(pitch[i],0.,1.05)
                weight = _ease(1.-max(0,i-support[-1])/span)
                angles[first+i,side] = angle,direction,weight
    return angles


def _settle_prone(r,roots,rest,strength,faces,rig,actor,source,*,arms=None,cameras=None,legs=None):
    from .previs_floor_contact import _contact_points
    from .previs_height import rig_scale
    active=np.flatnonzero(strength>.001)
    if not len(active) or not faces:return
    for i in active:
        row=r[i]
        gain=strength[i]
        axis=row[0,:,1].copy()
        across=_unit(axis*[1.,1.,0.])
        if np.linalg.norm(across)<.5:continue
        if arms and any((i,side) in arms for side in (0,1)):
            screen = _unit(cameras[i,:3,0]*[1.,1.,0.])
            across = _unit(.2*across+.8*np.sign(screen@across)*screen)
        # Preserve roll around the long body axis and the screen heading.
        change=_aim(row[0],np.array([0.,1.,0.]),across+[0.,0.,.075],gain)
        row[:]=change@row
        for j in (3,6,9,12,13,14,15):
            row[j]=_aim(row[j],np.array([0.,1.,0.]),across+[0.,0.,.075],gain)@row[j]
        for side in (0,1):
            # Preserve planar flexion. A raised, witnessed extremity can remain free.
            for a,b,sign,distal in ((1,4,-1,15),(4,7,-1,15),(16,18,1,9),(18,20,1,9)):
                j=a+side
                src=rest[b+side]-rest[j]
                vec=row[j]@src
                direction=vec*[1,1,0]
                if np.linalg.norm(direction)<.2*np.linalg.norm(vec):
                    direction=sign*across+.18*row[0,:,0]*(1-2*side)
                seen=source[i,distal+side,2]>.65
                elevated=seen and source[i,distal+side,1]<source[i,11+side,1] and source[i,11+side,2]>.6
                slope=np.clip(vec[2]/max(1.e-5,np.linalg.norm(vec)),-.048,.65 if elevated else .10)
                target=_unit(direction)+[0,0,slope]
                if a in (1,4) and legs and (i,side) in legs:
                    angle,direction,weight = legs[i,side]
                    angle += .10 if a==1 else -.10
                    view = _unit(cameras[i,:3,0]*[1.,1.,0.])
                    swing = direction*np.cos(angle)*view+[0.,0.,np.sin(angle)]
                    target = (1.-weight)*_unit(target)+weight*swing
                if a in (16,18) and arms and (i,side) in arms:
                    angle,sign_arm,weight = arms[i,side]
                    if sign_arm:
                        angle += .16 if a==16 else -.16
                        target = np.cos(angle)*across+sign_arm*np.sin(angle)*np.cross([0.,0.,1.],across)+[0.,0.,slope]
                    else:
                        angle += -.14 if a==16 else .14
                        raised = np.cos(angle)*screen+[0.,0.,np.sin(angle)]
                        target = (1.-weight)*_unit(target)+weight*raised
                change=_aim(row[j],src,target,gain)
                row[j]=change@row[j]
                if a in (4,18):
                    children=[b+side,b+side+(3 if a==4 else 2)]
                    row[children]=change@row[children]
    _limit_fold(r,rest,strength<=.001)
    _prone_bend_planes(r,rest,strength)

    def samples():
        return _contact_points(actor['kind'],r[active],roots[active],rig['octap_block_preset'],
                               height_scale=rig_scale(rig),with_joints=True)

    # Give the torso support, including when one limb was reconstructed below
    # the chest. Rotate the chain, keeping both segment lengths unchanged.
    # Evaluate actual hard-shell vertices again before moving the root.
    for _ in range(2):
        points,joints,labels=samples()
        body=clearance(points[:,np.isin(labels,[0,3,6,9])],faces)
        changed=False
        for side in (0,1):
            for first,middle,last,extra in ((1,4,7,10),(16,18,20,22)):
                ids=[n+side for n in (first,middle,last,extra)]
                arm=clearance(points[:,np.isin(labels,ids)],faces)
                for k in np.flatnonzero(np.isfinite(body)&np.isfinite(arm)&(body>arm+.015)):
                    delta=min(.22,body[k]-arm[k]+.005)
                    i=active[k]
                    row=r[i]
                    # Elevate the entire chain around its proximal joint.
                    anchor=joints[k,ids[0]]
                    src=points[k,np.isin(labels,ids)]
                    tip=src[np.argmin(src[:,2])]-anchor
                    desired=tip.copy()
                    desired[2]+=delta
                    rot=_rotate(tip,desired,.48*strength[i])
                    row[ids]=rot@row[ids]
                    changed=True
        if not changed:break
    if arms:
        _prone_bend_planes(r,rest,strength)
    points,_,labels=samples()
    gap=clearance(points,faces)
    ok=np.isfinite(gap)
    weight = strength[active[ok]]
    if arms:
        weight = np.where(gap[ok]<0.,weight**.5,weight)
    roots[active[ok],2]-=(gap[ok]-.002)*weight


def apply(rig,actor,shot,data,indices,rotations,roots,rest,cameras,intrinsics,blockout):
    from . import previs_collision_group, previs_source_joints, previs_floor_contact
    from .people_contact_groups import construction_intervals
    if (rig.get('octap_block_preset')!='REFERENCE' or actor.get('schematic') or
            actor.get('seated_profile') or actor.get('support') or len(indices)<6
            or actor.get('role_type') or construction_intervals(shot,actor)):
        return rotations,roots
    rate=data['fps']
    size=(data['width'],data['height'])
    boxes=previs_collision_group.source_boxes(shot,{'self':actor},rate).get('self')
    if boxes is None or indices.min()<0 or indices.max()>=len(boxes):return rotations,roots
    boxes=boxes[indices]
    if not np.any(boxes[:,3]>.68):return rotations,roots
    folder=Path(shot['camera']).parent.parent
    try:
        observations=json.loads((folder/'job.json').read_bytes()).get('world_cast',{}).get('temporal_observations',())
    except (OSError,ValueError):
        observations=()
    src=previs_source_joints.observations(shot,actor,size,rate)[indices]
    exit_info=edge_exit(boxes,src,rate) if indices[-1]<shot['end']-shot['first']-1 else None
    r=rotations.copy()
    out=roots.copy()
    record={}
    if (not exit_info and indices[-1] < shot['end']-shot['first']-1
            and not (actor.get('hand_supports') or shot.get('held_props') or shot.get('contact_groups'))
            and np.all(np.diff(indices)==1)):
        departure = cropped_exit(boxes,src,size[0],rate)
        if departure:
            exit_info = departure[:2]
            if len(actor.get('source_person_ids',())) > 1 and actor.get('gap_frames'):
                _follow_crossing(r,out,rest,cameras[indices],intrinsics[indices],size,rate,departure,src)
            record['cropped_exit'] = True
    if exit_info:
        first,direction=exit_info
        _exit_pose(r,out,rest,cameras[indices],intrinsics[indices],size,rate,first,direction,
                   margin=.56 if record.get('cropped_exit') else .39)
        record['walk_exit']=[int(indices[first]),int(indices[-1]),int(direction)]
    else:
        framing=shot.get('verified_exit_framing') or {}
        following=framing.get('rear')==actor['id']
        releases=[]
        for side in (0,1):
            hold=released_hands(boxes,src,size,rate,side)
            releases.append(hold)
            for i in np.flatnonzero(hold):
                _relax(r[i],rest,side,hold[i],clearance=.46 if following else .21)
            if hold.any():
                record['release_'+str(side)]=indices[hold>0].tolist()
        if following:
            events=_visible_gestures(r,out,rest,cameras[indices],intrinsics[indices],src,boxes,size,rate,indices,releases)
            if events:record['visible_gestures']=events
    folds=_limit_fold(r,rest)
    if folds:record['fold_limits']=folds
    if blockout and not exit_info:
        strength=prone_strength(boxes,r,rate,indices,shot,observations,size[0]/max(1,size[1]))
        fall,gaps = _fall_window(src,boxes,r,rate,size) if np.all(np.diff(indices)==1) else (np.zeros(len(indices),bool),)*2
        if fall.any():
            landing = fall.copy()
            for start,end in _runs(fall):
                for i in range(start-1,max(-1,start-1-round(.12*rate)),-1):
                    if abs(r[i,0,2,1])>.28:
                        break
                    landing[i] = True
            strength=np.maximum(strength,_ease(_smooth(landing.astype(float),max(2,round(.12*rate)))))
        if strength.any():
            faces=previs_floor_contact.ground_faces(blockout,shot['id'])
            if faces:
                observed, grip = src, None
                if fall.any():
                    from .previs_fall_contact import impact_evidence
                    observed, grip = impact_evidence(shot,actor,size,rate,src,indices,fall)
                hints = _floor_arm_angles(observed,r,fall,gaps,cameras[indices],rate,grip)
                if gaps.any():
                    src = src.copy()
                    _bridge_grounded(r,out,src,gaps)
                    record['fall_occlusion'] = indices[gaps].tolist()
                legs = _impact_leg_angles(observed,fall,gaps,rate) if grip is not None else None
                _settle_prone(r,out,rest,strength,faces,rig,actor,src,arms=hints,cameras=cameras[indices],legs=legs)
                record['grounded_body']=indices[strength>.5].tolist()
    if record:
        rig['octap_performance_guard']=json.dumps(dict(clock='shot_exposure_zero_based',**record))
    return r,out
