"""Locked-off performances with seated accompanists behind a moving lead."""
from collections import defaultdict
import re

import numpy as np


def _ensemble(info):
    descriptions = ' '.join(str(item.get('description','')) for item in info.get('entities',())).lower()
    stationary = info.get('background_motion') or []
    seated = sum(sum(p.get('posture')=='seated' for p in row.get('people',()))>=2
                 for row in info.get('temporal_observations',()))
    strings = (seated>=2 and bool(re.search(r'\bviolin\b|小提琴',descriptions))
            and bool(re.search(r'\bguitar\b|吉他',descriptions))
            and bool(re.search(r'\bdanc\w*|舞',descriptions)))
    locked = len(stationary)>=2 and all(item.get('inliers',0)>=28
                    and np.linalg.norm(item.get('shift_xy',[1.,1.]))<.012
                    and abs(item.get('scale',0)-1.)<.016
                    and abs(item.get('roll_degrees',5))<.6 for item in stationary)
    return locked,strings


def _runs(mask):
    edges = np.flatnonzero(np.diff(np.r_[False,mask,False].astype(int)))
    return list(zip(edges[::2].tolist(),edges[1::2].tolist()))


def _gaps(clips,start,end):
    """Test independently visible upper body, instrument and seat detail.

    Reject empty-scene matches and long unsupported holes. Only interpolate
    between observations of the same identity, never across a shot boundary.
    """
    if min(clips.shape[1:3])<12 or start<2 or end+1>=len(clips):
        return False
    left = np.median(clips[max(0,start-5):start],axis=0)
    right = np.median(clips[end:end+5],axis=0)
    stable = np.max(np.abs(left-right),axis=2)<24
    # Keep only high-contrast appearance witnesses, excluding flat ground.
    import cv2
    gray = cv2.cvtColor(left.astype(np.uint8),cv2.COLOR_BGR2GRAY)
    edge = cv2.morphologyEx(gray,cv2.MORPH_GRADIENT,np.ones((3,3),np.uint8))>22
    stable &= edge
    if stable.mean()<.085:
        return False
    h = stable.shape[0]
    check = []
    for image in clips[start:end]:
        same = (np.max(np.abs(image-left),axis=2)<29)&stable
        zones = [same[int(lo*h):int(hi*h)].mean() for lo,hi in
                 ((.03,.30),(.30,.67),(.67,.97))]
        check.append(zones[1]>.045 and max(zones[0],zones[2])>.08)
    return np.mean(check)>.82 and max((b-a for a,b in _runs(np.logical_not(check))),default=0)<.16*len(check)+1


def _player(rows,joints,first,n,fps):
    from scipy.ndimage import gaussian_filter1d
    rows = sorted(rows,key=lambda item:item['first'])
    if any(r['last']<r['first'] for r in rows):
        return
    if (rows[0]['first']!=first or rows[-1]['last']!=first+n-1 or
            any(a['last']>=b['first'] for a,b in zip(rows,rows[1:]))):
        return
    pts = np.zeros((n,17,3))
    runs,gaps = [],[]
    for j,row in enumerate(rows):
        a,b = row['first']-first,row['last']-first+1
        nxt = rows[j+1]['first']-first if j+1<len(rows) else n
        pts[a:b] = joints[row['segment']][a:b]
        runs.append([row['segment'],a,nxt])
        if nxt>b:
            gaps.append([b,nxt])
    seen = np.flatnonzero((pts[:,0,2]>.55)&(np.min(pts[:,5:7,2],axis=1)>.52))
    legs = np.flatnonzero(np.min(pts[:,13:17,2],axis=1)>.55)
    if len(seen)<max(n*.26,fps*.55) or len(legs)<n*.2:
        return
    box = np.median([r['box'] for r in rows],axis=0)
    span = box[3]-box[1]
    face = np.median(pts[seen,0,:2],axis=0)
    soles = pts[legs,15:17,:2].mean(1)
    if (span<=0 or np.linalg.norm(np.std(soles,axis=0))>.085*span
            or np.linalg.norm(np.std(pts[seen,0,:2],axis=0))>.082*span):
        return
    shoulders = pts[seen,5:7,:2].mean(1)
    shoulder = np.median(shoulders,axis=0)
    hip = np.median(pts[legs,11:13,:2].mean(1),axis=0)
    knee = np.median(pts[legs,13:15,:2].mean(1),axis=0)
    if (abs(hip[1]-knee[1])>.16*span or hip[1]-shoulder[1]<.17*span
            or np.median(soles[:,1])-knee[1]<.15*span):
        return
    for _,a,b in runs:
        if np.count_nonzero((seen>=a)&(seen<b))<3:
            return
    result = dict(actor=rows[0]['actor'],runs=runs,gaps=gaps,box=box.tolist(),span=round(float(span),3),
                  head=face.round(2).tolist(),shoulder=shoulder.round(2).tolist(),
                  foot=np.median(soles,axis=0).round(2).tolist())
    reach = []
    motion = []
    for k in (9,10):
        ids = np.flatnonzero(pts[:,k,2]>.56)
        if len(ids)<n*.14:
            return result
        reach.append(np.median(pts[ids,k,0]-shoulder[0])/span)
        values = np.interp(np.arange(n),ids,pts[ids,k,1])
        values = gaussian_filter1d(values,max(.9,.037*fps))
        motion.append((values-np.median(values))/span)
    if reach[0]-reach[1]>=.21:
        result.update(reach=round(float(reach[0]),3),stroke=np.asarray(motion[1]).round(4).tolist())
    return result


def _dance(pts,span,fps):
    """Independent pose witnesses for an airborne foot and converging wrists."""
    from scipy.ndimage import median_filter,gaussian_filter1d
    feet = pts[:,15:17]
    steps = []
    for k in range(2):
        support = feet[:,1-k,:2]
        lift = (support[:,1]-feet[:,k,1])/span
        mark = (lift>.069)&(feet[:,k,2]>.44)&(feet[:,1-k,2]>.62)
        for a,b in _runs(median_filter(mark.astype(int),3)>0):
            if b-a<max(3,fps*.09) or np.linalg.norm(np.ptp(support[a:b],axis=0))>.095*span:
                continue
            lo,hi = max(0,a-2),min(len(pts),b+2)
            values = np.column_stack([feet[lo:hi,k,0],np.maximum(0.,lift[lo:hi]),
                                      pts[lo:hi,13+k,0],support[lo:hi,0]])
            smooth = gaussian_filter1d(median_filter(values,size=(3,1)),.76,axis=0,mode='nearest')
            steps.append(dict(side=k,first=lo,values=smooth.round(4).tolist()))
    hands = pts[:,9:11]
    distance = np.linalg.norm(hands[:,0,:2]-hands[:,1,:2],axis=1)/span
    contact = (distance<.055)&(np.min(hands[:,:,2],axis=1)>.78)
    claps = []
    for a,b in _runs(contact):
        lo,hi = max(0,a-round(.18*fps)),min(len(pts),b+round(.18*fps))
        if (b-a<2 or b-a>fps*.24 or not a or b>=len(pts) or
                max(distance[lo:a],default=0.)<.12 or max(distance[b:hi],default=0.)<.12):
            continue
        center = hands[a:b,:,:2].mean((0,1))
        baseline = pts[a:b,5:7,1].mean()
        if abs(center[1]-baseline)>.20*span:
            continue
        claps.append(dict(first=a,end=b,xy=center.round(2).tolist()))
    return dict(steps=steps,claps=claps)


def prepare(data,shot,info,cancel):
    if (not info or shot.get('held_props') or data.get('held_prop_mode')=='OFF'
            or any(data.get('cast_signature') or ()) or data.get('people_focus','ALL')!='ALL'):
        return False
    locked,strings = _ensemble(info)
    if not locked:
        return False
    rows = (shot.get('stage_roles') or {}).get('actors',())
    leads = [r for r in rows if r['role']=='principal']
    others = defaultdict(list)
    for row in rows:
        if row['role']=='background':
            others[row['actor']].append(row)
    if len(leads)!=1 or leads[0]['actor'] in others or not others:
        return False
    if not strings and all(len(rows)<2 for rows in others.values()):
        return False
    if __package__:
        from .previs_racket import _poses
        from .previs_prop_observation import _images
    else:
        from previs_racket import _poses
        from previs_prop_observation import _images
    n,first = shot['end']-shot['first'],shot['first']+1
    fps = data['fps']
    lead = leads[0]
    span = lead['box'][3]-lead['box'][1]
    if n<fps or lead['evidence']['feet_ratio']<.75 or span<.38*data['height']:
        return False
    pts = {r['segment']:_poses(shot,r,n) for r in rows}
    if any(p is None for p in pts.values()):
        return False
    players = [_player(group,pts,first,n,fps) for group in others.values()]
    players = [r for r in players if r and r['span']<=.73*span]
    if not players:
        return False
    import cv2
    review = set()
    confirmed = []
    for player in players:
        a,b,c,d = np.rint(player['box']).astype(int)
        a,b = max(0,a),max(0,b)
        c,d = min(data['width'],c),min(data['height'],d)
        if min(c-a,d-b)<12:
            continue
        scale = min(1.,108/max(c-a,d-b))
        witnesses = []
        for start,end in player['gaps']:
            # Only retain small cropped patches for one bounded hole at a time.
            if end-start>min(600,fps*10):
                break
            lo,hi = max(0,start-5),min(n,end+5)
            clips = []
            for _,img in _images(data,shot['first']+lo,set(range(hi-lo)),cancel):
                roi = img[b:d,a:c]
                if not roi.size:
                    break
                clips.append(cv2.resize(roi,None,fx=scale,fy=scale,interpolation=cv2.INTER_AREA))
            if len(clips)!=hi-lo or not _gaps(np.asarray(clips),start-lo,end-lo):
                break
            witnesses.extend([first+start,first+end-1])
        else:
            review.update(witnesses)
            confirmed.append(player)
    musicians = sorted((r for r in confirmed if 'reach' in r),key=lambda r:r['reach'])
    dance = dict(steps=[],claps=[])
    if strings and len(musicians)==2:
        guitar,violin = musicians
        if (violin['reach']-guitar['reach']>=.075 and np.ptp(violin['stroke'])>=.095
                and abs(violin['head'][0]-guitar['head'][0])>=.57*min(r['span'] for r in musicians)):
            guitar['instrument'],violin['instrument'] = 'guitar','violin'
            dance = _dance(pts[lead['segment']],span,fps)
    players = [r for r in confirmed if r['gaps'] or r.get('instrument')]
    if not players:
        return False
    for player in players:
        if 'instrument' not in player:
            player.pop('stroke',None)
    review.update(first+c['first'] for c in dance['claps'])
    review.update(first+s['first']+len(s['values'])//2 for s in dance['steps'])
    shot['seated_ensemble'] = dict(actor=lead['actor'],lead=lead['segment'],players=players,
                                   dance=dance,review_frames=sorted(review))
    return True


def install(scene,shot,actors,cam,w,h,fps):
    from . import previs_seated_ensemble_scene
    return previs_seated_ensemble_scene.install(scene,shot,actors,cam,w,h,fps)
