"""Measure the first visible part of a tracked face in a confirmed dark doorway."""
import json
from pathlib import Path
import zipfile

import numpy as np


def _measure(video, keypoints, first, fps, source_size, cancel):
    import cv2
    count = min(len(keypoints), max(6, round(.40*fps)))
    if count < 6 or first < .75*fps:
        return None
    width = min(400, source_size[0])
    height = round(width*source_size[1]/source_size[0])
    points = keypoints[:count, :3].copy()
    points[:, :, :2] *= [width/source_size[0],height/source_size[1]]
    valid = points[:, :, 2].min(1) > .49
    if valid.sum() < .65*count or not valid[:3].any():
        return None
    center = .5*points[:, 0, :2]+.25*points[:, 1:3, :2].sum(1)
    diameters = 2.8*np.linalg.norm(points[:, 1, :2]-points[:, 2, :2],axis=1)
    diameter = np.median(diameters[valid])
    if not 9 <= diameter <= width*.28:
        return None
    paired = valid[2:] & valid[:-2]
    if not paired.any():
        return None
    dx = np.median((center[2:,0]-center[:-2,0])[paired])*.5
    start = max(0,first-round(.75*fps))
    anchor = first-start
    images = []
    capture = cv2.VideoCapture(str(video))
    try:
        capture.set(cv2.CAP_PROP_POS_FRAMES, start)
        for i in range(anchor+count):
            cancel()
            ok, bgr = capture.read()
            if not ok:
                return None
            image = cv2.resize(bgr,(width,height),interpolation=cv2.INTER_AREA)
            images.append(cv2.cvtColor(image,cv2.COLOR_BGR2LAB))
    finally:
        capture.release()
    y,x = np.indices((height,width))
    patches = []
    for i in np.flatnonzero(valid & (np.arange(count)>=3)):
        mask = (x-center[i,0])**2+(y-center[i,1])**2 < (.30*diameters[i])**2
        patches.append(images[anchor+i][mask])
    if not patches:
        return None
    colors = np.concatenate(patches)
    if not len(colors):
        return None
    # Learn this person's lit face surface after detection. The nearby
    # shadow, wooden leaf and fixed jamb must not trigger their entrance.
    colors = colors[colors[:,0] > np.quantile(colors[:,0],.65)]
    if len(colors) < 25:
        return None
    model = np.median(colors,axis=0)
    scales = np.clip(1.48*np.median(abs(colors-model),axis=0),[8,3,3],[25,10,12])
    base = np.median(images[:4],axis=0)
    areas = []
    for i,image in enumerate(images):
        t = i-anchor
        cx,cy = center[t] if t>=0 else (center[0,0]+dx*t,np.median(center[:5,1]))
        inside = ((x-cx)/(.68*diameter))**2+((y-cy)/(.42*diameter))**2 < 1
        roi = np.nonzero(inside)
        if not len(roi[0]):
            areas.append(0)
            continue
        pixels = image[roi].astype(float)
        near = np.sum(((pixels-model)/scales)**2,axis=1)<5
        changed = np.sum(((pixels-base[roi])/scales)**2,axis=1)>4
        mask = np.zeros(inside.shape,np.uint8)
        mask[roi] = near & changed
        _,_,stats,_ = cv2.connectedComponentsWithStats(mask,8)
        areas.append(max(stats[1:,-1],default=0))
    areas = np.asarray(areas)
    full = np.median(areas[anchor+3:])
    if full < max(30,.055*diameter**2):
        return None
    threshold = max(7, .065*full)
    gone = np.flatnonzero(areas[:anchor]<threshold)
    if not len(gone):
        return None
    onset = int(gone[-1]+1)
    if (anchor-onset < 2 or onset<3 or np.min(areas[onset:anchor+2])<threshold
            or areas[onset] > .40*full or areas[max(0,onset-3):onset].mean() > .78*threshold):
        return None
    return dict(first=start+onset, levels=np.round(np.clip(areas[onset:]/full,0,1),3).tolist())


def arrivals(shot, video, fps, size, tracking, cancel):
    if abs(tracking.get('fps',0)-fps)>.01:
        return {}
    folder = Path(video).parent
    try:
        output = json.loads((folder/'people-result.json').read_text('utf8'))
    except (OSError,ValueError):
        return {}
    result = {}
    for actor in shot['actors']:
        ids = actor.get('source_person_ids',[])
        if len(ids)!=1 or actor.get('schematic') or actor.get('support'):
            continue
        rows = [r for r in output.get('results',[]) if r.get('person_id')==ids[0] and r.get('review_data_path')]
        if len(rows)!=1 or rows[0]['first'] < .75*fps:
            continue
        try:
            with np.load(Path(rows[0]['review_data_path'])/'projection-data.npz',allow_pickle=False) as data:
                kp = data['keypoints']
        except (OSError,ValueError,KeyError,zipfile.BadZipFile):
            continue
        if kp.ndim != 3 or kp.shape[1:] != (17,3) or not np.isfinite(kp[:round(fps)]).all():
            continue
        evidence = _measure(video,kp,rows[0]['first'],fps,size,cancel)
        if evidence:
            result[str(actor['id'])] = evidence
    return result
