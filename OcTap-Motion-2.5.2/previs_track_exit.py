"""Reconstruct a brief exit using outward motion of the last visible body patches."""
from pathlib import Path
import pickle

import cv2
import numpy as np

try:
    from . import motion_smplx, previs_geometry as g, previs_support, previs_characters
except ImportError:
    import motion_smplx, previs_geometry as g, previs_support, previs_characters


def _read(video, start, count):
    cap = cv2.VideoCapture(str(video))
    try:
        cap.set(cv2.CAP_PROP_POS_FRAMES,start)
        frames = []
        for _ in range(count):
            ok,image = cap.read()
            if not ok:break
            scale = min(1.,768/image.shape[1])
            frames.append(cv2.resize(cv2.cvtColor(image,cv2.COLOR_BGR2GRAY),None,
                                     fx=scale,fy=scale,interpolation=cv2.INTER_AREA))
        return frames
    finally:
        cap.release()


def trace(frames, box, face, velocity, side, known, cancel):
    """Coordinates use the resized image. A trace is accepted only after crossing."""
    h,w = frames[0].shape
    patch = max(4, round(w * .009))
    radius = round(w * .055)
    step = max(6,patch)
    mask = np.zeros((h,w),np.uint8)
    x,y,r,b = box.astype(int)
    trailing = int(.20*(r-x))
    if side > 0:x -= trailing
    else:r += trailing
    mask[max(y,0):min(h,b+1),max(0,x):min(w,r+1)] = 1
    yy,xx = np.nonzero(mask[::step,::step])
    points = np.column_stack((xx*step,yy*step))
    center = np.array(face,dtype=float)
    centers = [center.copy()]
    counts = []
    for i,(before,current) in enumerate(zip(frames,frames[1:]),1):
        cancel()
        duplicates = np.mean(cv2.absdiff(before,current)) < .25
        if duplicates:
            counts.append(len(points));centers.append(center.copy())
            continue
        matched,offsets = [],[]
        for pt in points:
            x,y = pt
            if x<patch or y<patch or x>=w-patch or y>=h-patch:continue
            template = before[y-patch:y+patch+1,x-patch:x+patch+1]
            if template.std()<1.8:continue
            guess = pt+velocity
            lo = np.maximum(0,np.rint(np.minimum(pt,guess)-radius-patch).astype(int))
            hi = np.minimum((w,h),np.rint(np.maximum(pt,guess)+radius+patch+1).astype(int))
            search = current[lo[1]:hi[1],lo[0]:hi[0]]
            if min(search.shape)<=patch*2:continue
            _,score,_,pos = cv2.minMaxLoc(cv2.matchTemplate(search,template,cv2.TM_CCOEFF_NORMED))
            delta = np.array(pos)+lo+patch-pt
            if score>.67 and side*delta[0]>max(4,.4*abs(velocity[0])):
                offsets.append(delta);matched.append(pt)
        if not offsets:break
        offsets = np.array(offsets)
        median = np.median(offsets,axis=0)
        keep = np.linalg.norm(offsets-median,axis=1)<max(5,.56*np.linalg.norm(median))
        if not keep.any():break
        points = (np.asarray(matched)+offsets)[keep]
        motion = np.median(offsets[keep],axis=0)
        crossed = side*(center[0]-(w if side>0 else 0))>0
        if len(points)<6:
            # After the face has crossed the image border, even a narrow
            # sleeve can locate horizontal travel. Its vertical motion alone
            # does not establish the position of the unseen head.
            if not crossed or len(points)<2:break
            nearest = w-points[:,0].min() if side>0 else points[:,0].max()
            if nearest>.12*w:break
            motion[1] = 0
        velocity = motion
        center += motion
        centers.append(center.copy());counts.append(len(points))
    path = np.array(centers)
    if (len(path)<=known+1 or side*(path[-1,0]-(w if side>0 else 0))<.025*w
            or max(counts[known:known+3],default=0)<8):return None
    return path,counts


def extend(actor, shot, folder, data, track, output, cancel):
    fps = data['fps']; n=shot['end']-shot['first']
    run = track['runs'][0]; rate = track['fps']
    last = int(np.ceil(run['end'] / rate * fps))-1
    known = max(4,round(.16*fps)); anchor = last-known
    if last < fps or n-last < 3 or len(run['boxes']) <= known+2:return
    detector = np.rint(np.arange(anchor,last+1)*rate/fps).astype(int)-run['first']
    if detector.min()<0 or detector.max()>=len(run['boxes']):return
    boxes = np.asarray(run['boxes'])[detector,:4]
    w,h = data['width'],data['height']
    if np.median(boxes[:,3]-boxes[:,1]) < .47*h:return
    center = (boxes[:,0]+boxes[:,2])/2
    side = 1 if center[-1]>w*.5 else -1
    edge = w-boxes[-1,2] if side>0 else boxes[-1,0]
    if edge > .1*w or (center[-1]-center[0])*side < .05*w:return
    with np.load(actor['data'],allow_pickle=False) as z:
        ix = z['indices']
        if ix[-1]!=last or anchor<ix[0] or not np.all(np.diff(ix)==1):return
        if 'portrait_framing' in z:return
        pose = dict(z)
    try:
        kp = motion_smplx.read_cache(actor['raw'])['kp2d']
    except (OSError,EOFError,KeyError,RuntimeError,ValueError,pickle.UnpicklingError):
        return
    if detector.max()>=len(kp):return
    eyes = kp[detector,1:3]
    if np.median(eyes[:,:,2]) < .6:return
    face = eyes[:,:,:2].mean(1)
    # A clipped or misattributed head can project outside its track already.
    # Require the starting points to be visibly inside this person's box.
    if np.any(face[0] <= 0) or np.any(face[0] >= [w,h]):return
    if np.any(face < boxes[:,:2]) or np.any(face > boxes[:,2:4]):return
    speed = np.median(np.diff(face,axis=0),axis=0)
    if side*speed[0] < .008*w or min(face[0,0],w-face[0,0]) > .36*w:return
    count = min(n-anchor,known+1+round(.5*fps))
    frames = _read(folder/'input.mp4',anchor,count)
    if len(frames)<=known+1:return
    scale = frames[0].shape[1]/w
    found = trace(frames,boxes[0]*scale,face[0]*scale,speed*scale,side,known,cancel)
    if found is None:return
    xy,counts = found
    xy /= scale
    if np.max(np.linalg.norm(xy[:known+1]-face,axis=1)) > .06*w:return
    _bake(actor,shot,data,pose,anchor,xy,counts,output)


def _bake(actor,shot,data,pose,anchor,xy,counts,output):
    ix = pose['indices']; first = int(ix[0]); last = int(ix[-1]); end = anchor+len(xy)
    frames = np.arange(anchor,end)
    indices = np.arange(first,end)
    source = Path(actor['data'])
    lookup = np.minimum(indices-first,last-first)
    for name,values in pose.items():
        if values.ndim and len(values)==len(ix):pose[name]=values[lookup]
    pose['indices']=indices.astype(ix.dtype)
    with np.load(shot['camera'],allow_pickle=False) as cam:
        C=cam['camera_to_world'][frames]
        K=cam['intrinsics_frames'][frames] if 'intrinsics_frames' in cam else np.broadcast_to(cam['intrinsics'],(len(frames),3,3))
    with np.load(Path(__file__).with_name('base-bodies.npz')) as bodies:
        model = int(actor['kind'][-1])-1
        rest = bodies['joints'][model] @ g.MODEL_TO_BODY
        eye_offset = bodies['vertices'][model][[2800,6260]].mean(axis=0) @ g.MODEL_TO_BODY - rest[15]
        height = np.ptp(bodies['vertices'][model,:,2])
    basis = C[:,:3,:3] @ np.diag([1.,-1.,-1.])
    ray = (xy-K[:,:2,2]) / K[:,[0,1],[0,1]]
    def position(name,rotations,rest,offset):
        roots = pose[name].copy()
        s = slice(anchor-first,None)
        head = previs_support.joint_positions(rotations[s],roots[s],rest)[:,15] + rotations[s,15]@offset
        xyz = np.einsum('tji,tj->ti',basis,head-C[:,:3,3])
        desired = C[:,:3,3]+np.einsum('tij,tj->ti',basis,np.c_[ray,np.ones(len(ray))]*xyz[:,2:3])
        delta = desired-head
        weight = np.minimum(1.,np.arange(len(frames))/max(2.,data['fps']*.16))
        roots[s] += delta*weight[:,None]
        return roots
    if 'block_rotations' in pose:
        with np.load(Path(__file__).with_name('previs-block.npz')) as block:
            block_rest=block['joints']*height@g.MODEL_TO_BODY
            center=block['vertices'][block['weights'][:,15]>.5].mean(0)*height@g.MODEL_TO_BODY
        if 'block_root_positions' not in pose:
            pose['block_root_positions']=previs_characters.align_block_feet(
                {'octap_previs_character_family':'BLOCK'},actor['kind'],pose['world_rotations'],pose['block_rotations'],pose['root_positions'])
        pose['block_root_positions']=position('block_root_positions',pose['block_rotations'],block_rest,center-block_rest[15])
    pose['root_positions']=position('root_positions',pose['world_rotations'],rest,eye_offset)
    dest = Path(output)/f"shot-{int(shot['id']):02d}"/'tracked-exit'/source.name
    if dest.resolve()==source.resolve():raise ValueError('离场修正需要独立输出目录')
    dest.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(dest,**pose)
    actor['data'] = str(dest)
    presence = actor.setdefault('presence',{})
    start = presence.get('visible_range',[first,0])[0]
    presence['visible_range']=[start,end]
    presence['tracked_exit']=dict(source=str(source),first=anchor,previous_end=last+1,tracked_until=end-1,
                                  trailing_patches=counts[last-anchor:])
