"""Recognize a prone subject sharing a broad, nearly front-facing depth plane."""
from pathlib import Path
import zipfile

import numpy as np

from .storage import read_json


def _plane(depth, keypoints, K, size, scale):
    h,w = depth.shape
    xy = keypoints[:,:2]*[w/size[0], h/size[1]]
    seen = (keypoints[:,2]>.35)&(xy[:,0]>=0)&(xy[:,0]<w)&(xy[:,1]>=0)&(xy[:,1]<h)
    if seen.sum()<10 or not seen[[5,6,11,12]].all():
        return None
    xy = xy[seen].astype(int)
    torso = np.mean(keypoints[[5,6],:2]-keypoints[[11,12],:2],axis=0)
    if np.ptp(xy[:,0]) < .32*w or abs(torso[1]) > .82*abs(torso[0]):
        return None
    # Estimate a plane from spatially distributed background outside the body.
    (left,top),(right,bottom) = xy.min(0)-6, xy.max(0)+6
    v,u = np.mgrid[3:h-3:6,3:w-3:6]
    background = ((u<left)|(u>right)|(v<top)|(v>bottom)) & (depth[v,u]>0)
    if background.mean()<.24:
        return None
    def cloud(x,y):
        z = depth[y,x].astype(float)*scale
        return np.stack([(x*size[0]/w-K[0,2])*z/K[0,0],(y*size[1]/h-K[1,2])*z/K[1,1],z],axis=1)
    points = cloud(u[background],v[background])
    points = points[np.isfinite(points).all(1)]
    if len(points)<80:
        return None
    rng = np.random.default_rng(31)
    best = None
    for group in rng.integers(0,len(points),(40,3)):
        a,b,c = points[group]
        normal = np.cross(b-a,c-a)
        length = np.linalg.norm(normal)
        if length<1e-6:continue
        normal /= length
        if abs(normal[2])<.81:continue
        hits = np.abs((points-a)@normal)<.09
        if best is None or hits.sum()>best.sum():best=hits
    if best is None or best.mean()<.78:
        return None
    p = points[best]
    origin = p.mean(0)
    _,_,axes = np.linalg.svd(p-origin,full_matrices=False)
    normal = axes[-1]
    if normal[2]>0:normal=-normal
    if abs(normal[2])<.83:
        return None
    # A wall behind an airborne person also fits a broad plane. Here the
    # distributed, observed body surfaces themselves must lie on or just in
    # front of it across the torso and limbs for most of the shot.
    distance = (cloud(xy[:,0],xy[:,1])-origin)@normal
    if (not np.isfinite(distance).all() or np.percentile(np.abs(distance),80)>.30
            or np.median(np.abs(distance))>.18 or not -.11 < np.percentile(distance,20) < .10):
        return None
    return origin, normal


def support_frame(shot, blockout, camera, size, fps):
    actors = shot['actors']
    if (len(actors)!=1 or shot.get('partials') or shot.get('detail_proxy') or shot.get('hand_detail')
            or actors[0].get('schematic') or actors[0].get('support')):
        return None
    objects = [o for o in blockout.get('objects',[]) if o.get('shot_id')==shot['id']]
    floors = [o for o in objects if o['name']=='地面' and o['kind']=='BOX']
    if len(floors)!=1 or any(o['name'] not in {'地面','背景占位','远景轮廓'} for o in objects):
        return None
    directory = Path(shot['camera']).parent.parent
    summary = read_json(directory/'people-result.json', {}) or {}
    rows = [r for r in summary.get('results',[]) if r.get('person_id') in actors[0].get('source_person_ids',[])]
    if len(rows)!=1 or not rows[0].get('review_data_path'):
        return None
    row = rows[0]
    try:
        with np.load(Path(row['review_data_path'])/'projection-data.npz',allow_pickle=False) as observations:
            tracks = observations['keypoints']
        if tracks.ndim!=3 or tracks.shape[1:]!=(17,3) or len(tracks)<6:return None
        torso = (tracks[:,5,:2]+tracks[:,6,:2]-tracks[:,11,:2]-tracks[:,12,:2])*.5
        if np.mean(abs(torso[:,1]) < .82*abs(torso[:,0])) < .68:return None
        with np.load(directory/'da3-raw.npz',allow_pickle=False) as data:
            frames = data['indices']
            use = np.unique(np.linspace(0,len(frames)-1,min(8,len(frames))).astype(int))
            if len(use)<3:return None
            depths = data['depth'][use]
    except (OSError,ValueError,KeyError,EOFError,zipfile.BadZipFile):
        return None
    normals,origins = [],[]
    cameras = camera['camera_to_world']
    rate = summary.get('fps',30)
    for f,depth in zip(frames[use].astype(int),depths):
        obs = round(f*rate/fps)-row['first']
        if not 0<=f<len(cameras) or not 0<=obs<len(tracks):continue
        K = camera['intrinsics_frames'][f] if 'intrinsics_frames' in camera else camera['intrinsics']
        plane = _plane(depth, tracks[obs], K, size, shot.get('metric_scale',1.))
        if plane is None:continue
        p,n = plane
        convert = cameras[f,:3,:3]*[1,-1,-1]
        normals.append(convert@n)
        origins.append(convert@p+cameras[f,:3,3])
    if len(normals)<max(3,.65*len(use)):return None
    normal = np.median(normals,axis=0)
    normal /= np.linalg.norm(normal)
    if normal[2]>.63 or normal[2]<-.62 or min(np.asarray(normals)@normal)<.97:return None
    # Change the world gauge of cameras and actors together, retaining image
    # coordinates and relative camera motion exactly.
    axis = np.cross(normal,[0.,0.,1.])
    x,y,z = axis
    skew = np.array([[0.,-z,y],[z,0.,-x],[-y,x,0.]])
    rotation = np.eye(3)+skew+skew@skew/(1+normal[2])
    origin = np.median(origins,axis=0)
    floor = floors[0]
    destination = np.array([origin[0],origin[1],floor['location'][2]+floor['size'][2]/2])
    transform = np.eye(4)
    transform[:3,:3] = rotation
    transform[:3,3] = destination-rotation@origin
    return transform
