"""Validate a compact coloured object near a hand even if its label is unreliable."""

import cv2
import numpy as np


def regions(image,scale,h,spots):
    hsv = cv2.cvtColor(image,cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv,(0,80,82),(179,255,255))
    for x,y,bw,bh,area in spots(mask,scale,20,3):
        if not (.021*h<max(bw,bh)<.132*h and .46*bh<bw<2.35*bh and area>.33*bw*bh):
            continue
        r = max(1,round(.20*min(bw,bh)*scale))
        u,v = round(x*scale),round(y*scale)
        patch = hsv[v-r:v+r+1,u-r:u+r+1]
        if not patch.size or np.median(patch[:,:,1])<79:
            continue
        yield 'round',(x,y,bw,bh,area,float(np.median(patch[:,:,0])))


def _distinct(times, shot):
    repeated = set(shot.get('repeated_exposures') or ())
    seen = set()
    keep = []
    for k, frame in enumerate(times):
        while frame > 0 and frame in repeated:
            frame -= 1
        if frame not in seen:
            keep.append(k)
            seen.add(frame)
    return keep


def follow(times, points, palm, scale, shot, camera, *, travel, minimum):
    """Verify directed travel with the same hand on distinct source exposures."""
    keep = _distinct(times,shot)
    if len(keep) < minimum:
        return None
    times = times[keep]
    points = points[keep]
    palm = palm[keep]
    compensated = False
    # Keep disconnected camera estimates separate. Do not assume a zero
    # displacement across a cut, a zoom or an unobserved transition.
    if camera and all(i in camera for i in times) and camera[times[0]][0] == camera[times[-1]][0]:
        pan = np.array([camera[i][1] for i in times])
        points = points - pan
        palm = palm - pan
        compensated = True
    if np.ptp(points,axis=0).max() < travel*scale:
        return None
    # Compare well-separated positions, allowing a long pause or a reversal.
    # Pairing across the excursion avoids treating subpixel jitter as velocity.
    indices = np.unique(np.linspace(0, len(times)-1, min(20,len(times))).round().astype(int))
    a,b = np.triu_indices(len(indices),1)
    a,b = indices[a],indices[b]
    delta = points[b]-points[a]
    hand = palm[b]-palm[a]
    distance = np.linalg.norm(delta,axis=1)
    moving = distance >= max(.5*travel*scale, .55*np.percentile(distance,90))
    if moving.sum() < 2:
        return None
    aligned = (np.sum(hand*delta,axis=1) > .25*distance**2)
    aligned &= np.linalg.norm(hand-delta,axis=1) < np.maximum(.25*scale,.68*distance)
    support = aligned[moving].mean()
    if support < .56:
        return None
    return dict(distinct=len(keep), background_compensated=compensated,
                motion_agreement=round(float(support),3))


def select(chains,hands,hint,shot,package,smooth,prop,fps,spots,camera=None):
    winners = []
    for arr in chains:
        if len(arr)<max(6,.32*fps) or np.ptp(arr[:,0])<.48*fps:
            continue
        t = arr[:,0].astype(int)
        if len(_distinct(t,shot)) < max(6,.32*fps):
            continue
        xy = arr[:,1:3]
        size = (arr[:,3]+arr[:,4])*.5
        hue = arr[:,6]
        hue_motion = np.minimum(abs(np.diff(hue)),180-abs(np.diff(hue)))
        if np.percentile(hue_motion,82)>12 or np.std(size)>.39*np.mean(size):
            continue
        for hand in hands:
            if hint.get('hand') in ('left','right') and hint['hand']!=hand['side']:
                continue
            person = hand['person']
            if (hint['side']=='left' and person['x']>.65) or (hint['side']=='right' and person['x']<.35):
                continue
            reach = hand['reach'][t]
            rel = xy-hand['wrist'][t]
            off = np.linalg.norm(xy-hand['palm'][t],axis=1)/reach
            viable = ((off<.82)&(hand['quality'][t]>.5)&(size>.068*reach)&(size<.76*reach)
                      &(np.sum(rel*hand['direction'][t],axis=1)>0))
            if viable.mean()<.68 or np.median(off)>.46:
                continue
            k = np.where(viable)[0]
            if len(k)<6 or np.max(np.diff(t[k]))>.31*fps:
                continue
            motion = follow(t[k],xy[k],hand['palm'][t[k]],np.median(size[k]),shot,camera,
                            travel=1.4,minimum=6)
            if not motion:
                continue
            score = motion['distinct']/(1.+np.median(off))
            winners.append((score,hand,t[k],xy[k],size[k],np.median(hue[k])))
    if not winners:
        return []
    winners.sort(key=lambda x:-x[0])
    if (len(winners)>1 and winners[1][0]>.89*winners[0][0]
            and winners[0][1] is not winners[1][1]):
        return []
    _,hand,t,xy,d,hue = winners[0]
    # A hand closing around the item may hide its saturated core. Reconnect
    # only a matching colour, size and palm, never a detached object in flight.
    by_time = {int(f):(p,s) for f,p,s in zip(t,xy,d)}
    size = np.median(d)
    for f,items in spots.items():
        if f in by_time or hand['quality'][f]<.46:
            continue
        reach = hand['reach'][f]
        center = hand['palm'][f]
        for u,v,w,h,area,tint in sorted(items,key=lambda a: np.linalg.norm(center-a[:2])):
            delta = abs(hue-tint)
            if min(delta,180-delta)>12 or not .44*size<.5*(w+h)<size*1.93:
                continue
            point = np.array([u,v])
            if np.linalg.norm(center-point)<.30*reach and np.dot(point-hand['wrist'][f],hand['direction'][f])>0:
                by_time[f] = point,.5*(w+h)
                break
    times = np.array(sorted(by_time))
    keep = next(g for g in np.split(times,np.where(np.diff(times)>max(.80*fps,3))[0]+1)if t[0] in g)
    t = keep.astype(int)
    xy = np.asarray([by_time[f][0]for f in t])
    d = np.array([by_time[f][1]for f in t])
    motion = follow(t,xy,hand['palm'][t],np.median(d),shot,camera,
                    travel=1.4,minimum=6)
    if not motion:
        return []
    label = min(((0,'red'),(9,'orange'),(25,'yellow'),(61,'green'),(112,'blue'),(144,'purple'),(179,'red')),
                key=lambda p:abs(p[0]-hue))[1]
    pts = smooth(xy)
    width = np.clip(1.34*d,.90*np.median(d),1.86*np.median(d))
    grip = pts+np.c_[np.zeros(len(t)),.39*width]
    tip = pts-np.c_[np.zeros(len(t)),.5*width]
    return [prop(shot,hand,dict(hint,color=label,travel=motion),t,grip,tip,width,'compact_chroma_motion',package)]
