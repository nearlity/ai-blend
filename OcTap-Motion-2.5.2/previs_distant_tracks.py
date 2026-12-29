"""Recover a brief receding subject after a pan, without stretching the previous actor."""
import json
import math
from pathlib import Path

import numpy as np


def _track(rows, shot, width, height, fps):
    roles = shot['stage_roles'].get('actors') or ()
    occupied = {str(key) for r in roles for key in r.get('tracks', ())}
    last = max((r.get('last', 0) for r in roles), default=0)
    if not last:
        return
    tracks = {}
    for frame, detections in enumerate(rows, shot['first'] + 1):
        if frame <= last or frame > shot['end']:
            continue
        for row in detections:
            key = str(row.get('id'))
            if key in occupied or key == 'None' or row.get('confidence', 0) < .48:
                continue
            x,y,r,b = row['box']
            if (min(x,y,width-r,height-b) <= 0 or not .055*height < b-y < .32*height
                    or not .26 < (r-x)/(b-y) < 1.55):
                continue
            tracks.setdefault(key, []).append((frame,(x+r)/2,(y+b)/2,r-x,b-y,row['confidence']))
    best = None
    for key, samples in tracks.items():
        for segment in np.split(np.asarray(samples), np.flatnonzero(np.diff(np.asarray(samples)[:,0]) != 1)+1):
            if not max(6,.2*fps) <= len(segment) <= 1.8*fps:
                continue
            t,x,y,w,h,conf = segment.T
            span = math.hypot(x[-1]-x[0],y[-1]-y[0])
            if (np.median(conf) < .64 or span < .16*width or span < 2*np.median(h)
                    or np.median(w[-3:]*h[-3:]) > .76*np.median(w[:3]*h[:3])
                    or span < .91*np.hypot(np.diff(x),np.diff(y)).sum()
                    or np.max(np.hypot(np.diff(x),np.diff(y))/h[1:]) > .92):
                continue
            score = span*np.mean(conf)
            if best is None or score > best[0]:
                best = score,key,segment
    return best


def _match(image, thumb, expect, ratio, height):
    """Contrast ridges survive lighting changes. Do not pad a cropped person with copies."""
    import cv2
    def features(frame):
        return np.clip(cv2.GaussianBlur(frame,(0,0),max(1.,height*.1)).astype(np.float32)-frame,0,57)
    margin = int(math.ceil(height*2))
    img = cv2.copyMakeBorder(features(image),margin,margin,margin,margin,cv2.BORDER_CONSTANT,value=0)
    sample = features(thumb)
    radius = max(4,int(height*.32))
    yy,xx = np.ogrid[-radius:radius+1,-radius:radius+1]
    penalty = .15*(xx*xx+yy*yy)/(radius*radius)
    best = None
    for scale in (.92*ratio,ratio,1.08*ratio):
        ref = cv2.resize(sample,None,fx=scale,fy=scale)
        h,w = ref.shape
        roi = cv2.getRectSubPix(img,(w+2*radius,h+2*radius),tuple(expect+margin))
        score = cv2.matchTemplate(roi,ref,cv2.TM_CCORR_NORMED)
        _,_,_,(i,j) = cv2.minMaxLoc(score-penalty)
        center = expect+[i-radius,j-radius]
        l,t = np.rint(center-[w/2,h/2]).astype(int)
        crop = ref[max(0,-t):min(h,max(0,image.shape[0]-t)),max(0,-l):min(w,max(0,image.shape[1]-l))]
        if crop.size < .23*ref.size:
            continue
        power = np.linalg.norm(crop)/max(np.linalg.norm(ref),1.)
        if power < .35 or score[j,i] < .32:
            continue
        quality = float(score[j,i]/max(power,.54)-penalty[j,i])
        if best is None or quality>best[0]:
            best = quality,center,scale
    return best


def _extend(samples, source, fps, cancel):
    """Short extrapolations require fresh image matches to the last detection."""
    import cv2
    cap = cv2.VideoCapture(str(source))
    margin = min(8, round(.21*fps))
    start = max(1,int(samples[0,0])-margin)
    ends = [int(samples[k,0]) for k in (0,-1)]
    images = {}
    try:
        cap.set(cv2.CAP_PROP_POS_FRAMES, start-1)
        for frame in range(start, ends[1]+margin+1):
            cancel()
            if not cap.grab():
                break
            if ends[0] < frame < ends[1]:
                continue
            ok, img = cap.retrieve()
            if ok:
                images[frame] = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    finally:
        cap.release()
    extra = []
    for direction, seq in ((1,samples),(-1,samples[::-1])):
        frame,x,y,w,h,_ = seq[-1]
        ref = images.get(int(frame))
        if ref is None:
            continue
        thumb = cv2.getRectSubPix(ref, (max(4,round(w)), max(6,round(h))), (x,y))
        if thumb.std() < 9:
            continue
        center = np.array([x,y])
        velocity = np.median(np.diff(seq[-4:,1:3], axis=0), axis=0)
        for step in range(1,margin+1):
            t = int(frame)+step*direction
            img = images.get(t)
            if img is None:
                break
            predict = center + velocity
            ratio = float(np.clip(1.+step*(h-seq[-4,4])/(3*h),.8,1.48))
            match = _match(img,thumb,predict,ratio,h)
            if not match or match[0] < .565:
                break
            score,new,scale = match
            velocity = .58*velocity+.42*(new-center)
            center = new
            extra.append([t,*center,w*ratio,h*ratio,score])
    return np.array(sorted(samples.tolist()+extra))


def observe(data, shot, cancel):
    plan = shot.get('view_motion') or {}
    if plan.get('kind') != 'ridge_pan' or not shot.get('actors'):
        return
    path = Path(shot['actors'][0]['data']).parent.parent/'people-detections.json'
    if not path.exists():
        return
    try:
        rows = json.loads(path.read_bytes())
    except (OSError, ValueError):
        return
    if (not isinstance(rows, list) or len(rows) != shot['end'] - shot['first']
            or not all(isinstance(row, list) for row in rows)):
        return
    hit = _track(rows, shot, data['width'], data['height'], data['fps'])
    if not hit:
        return
    _,key,obs = hit
    seq = _extend(obs,data['source'],data['fps'],cancel)
    sign = float(np.sign(obs[-1,1]-obs[0,1]))
    frames = []
    for i,row in enumerate(seq):
        if not shot['first'] < row[0] <= shot['end']:
            continue
        nearby = seq[max(0,i-1):i+2,1:5]
        x,y,w,h = nearby.mean(axis=0) if len(nearby)==3 else row[1:5]
        frames.append(dict(frame=int(row[0]), center=[float(x),float(y)], height=float(h),
                           lean=sign*float(np.clip(w/h-.30,0,.75))))
    plan['distant_track'] = dict(track=key, frames=frames, detected=[int(obs[0,0]),int(obs[-1,0])])


def install(scene, shot, cam, w, h):
    import bpy
    from mathutils import Quaternion, Vector
    from . import previs_characters,base_bodies
    from .previs_scene import _visibility
    from .previs_stage_scene import _pixel_focal, _ray
    plan = shot['view_motion']['distant_track']
    frames = plan['frames']
    ids = [str(obj.get('octap_previs_actor','')) for obj in scene.objects]
    ident = 1+max((int(x) for x in ids if x.isdecimal()),default=0)
    created = previs_characters.create(bpy.context,'BLOCK','BASE_1',ident,preset='REFERENCE')
    rig = created['armature']
    for obj in created['objects']:
        obj['octap_previs_shot_id'] = str(shot['id'])
    rig['octap_previs_actor'] = rig['octap_previs_identity'] = str(ident)
    rig['octap_distant_track'] = plan['track']
    rig.rotation_mode = 'QUATERNION'
    height = base_bodies.starter_height()
    prev = None
    for row in frames:
        t = row['frame']
        scene.frame_set(t)
        x,y = row['center']
        roll = Quaternion((0,0,1), row['lean'])
        orient = cam.matrix_world.to_quaternion() @ roll @ Quaternion((1,0,0),-math.pi/2) @ Quaternion((0,0,1),math.pi)
        if prev is not None:
            orient.make_compatible(prev)
        prev = orient.copy()
        depth = _pixel_focal(scene,cam,w)*height*math.cos(row['lean'])/row['height']
        rig.rotation_quaternion = orient
        rig.location = cam.matrix_world.translation + _ray(scene,cam,x/w,y/h)*depth - orient@Vector((0,0,height*.5))
        rig.keyframe_insert('location',frame=t)
        rig.keyframe_insert('rotation_quaternion',frame=t)
    first,last = frames[0]['frame'],frames[-1]['frame']
    _visibility(created['objects'],first,last+1)
    return dict(actor=str(ident),first=first,last=last,track=plan['track'],source='short_receding_track')
