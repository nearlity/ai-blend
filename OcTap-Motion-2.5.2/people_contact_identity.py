"""Reconnect a visible performer whose body detector drops during a sustained overlap."""
import copy
from pathlib import Path

import numpy as np


def _pair(people, count, fps):
    # Two co-visible opening performers, one uninterrupted companion, and a
    # sequence of mutually exclusive returns. Never collapse a crowd to two.
    if not 3 <= len(people) <= 6 or any(len(p['runs']) != 1 or p.get('role_type') for p in people):
        return None
    full = [p for p in people if p['first'] <= 2 and p['end'] >= count-2]
    if len(full) != 1:
        return None
    pieces = sorted((p for p in people if p is not full[0]), key=lambda p: p['first'])
    if (pieces[0]['first'] > 2 or pieces[-1]['end'] < count-2
            or min(p['end']-p['first'] for p in pieces) < fps//2):
        return None
    if any(b['first']-a['end'] < fps//2 for a, b in zip(pieces, pieces[1:])):
        return None
    return full[0], pieces


def _at(run, frame):
    return np.asarray(run['boxes'][frame-run['first']])


def _head_seed(box):
    x,y,r,b = box
    w,h = r-x,b-y
    return np.array([(x+r)/2, y+min(.21*w,.095*h)]), min(.16*w,.065*h)


def _patch(lab, box):
    center, radius = _head_seed(box)
    x,y = np.maximum(0,np.rint(center-radius).astype(int))
    r,b = np.rint(center+radius).astype(int)
    return lab[y:b,x:r].reshape(-1,3)


def _color_model(positive, negative):
    from scipy.ndimage import gaussian_filter
    def density(pixels):
        counts = np.histogramdd(np.vstack(pixels), bins=(12,32,32),
                                range=((0,256),(96,160),(96,160)))[0]
        return gaussian_filter(counts/max(1,counts.sum()),(.75,1.,1.))
    target, background = density(positive), density(negative)
    model = target/(target+background+.00008)
    def share(samples):
        pixels = np.vstack(samples).astype(int)
        return np.mean(model[pixels[:,0]*12//256,np.clip((pixels[:,1]-96)//2,0,31),
                             np.clip((pixels[:,2]-96)//2,0,31)]>.75)
    # Similar-looking co-stars or a background of the same colour do not
    # supply an independent identity witness.
    return model if share(positive)>=.40 and share(negative[::3])<=.12 else None


def _locate(lab, model, center, radius):
    import cv2
    values = lab.astype(int)
    probability = model[values[:,:,0]*12//256, np.clip((values[:,:,1]-96)//2,0,31),
                        np.clip((values[:,:,2]-96)//2,0,31)]
    mask = cv2.morphologyEx((probability>.75).astype('uint8'),cv2.MORPH_CLOSE,
                            np.ones((3,3),'uint8'))
    count,_,stats,centers = cv2.connectedComponentsWithStats(mask)
    options = []
    for j in range(1,count):
        _,_,w,h,area = stats[j]
        distance = np.linalg.norm(centers[j]-center)
        if (min(w,h)<2 or max(w,h)>max(12,8*radius) or min(w,h)<.19*max(w,h)
                or area<max(6,.08*radius**2) or distance>max(12,2.1*radius)):
            continue
        new_radius = max(2.,np.sqrt(area/np.pi))
        cost = distance/max(4,radius)+.6*abs(np.log(new_radius/radius))
        options.append((cost,j,new_radius))
    if not options:
        return None
    _,j,new_radius = min(options)
    return centers[j],.82*radius+.18*new_radius


def _trace(video, opening, companion, count, fps, cancel):
    import cv2
    cap = cv2.VideoCapture(str(video))
    width = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
    scale = min(1.,512/max(1,width))
    positive,negative = [],[]
    seed_end = int(min(opening['end']-1,opening['first']+fps))
    evidence = {}
    try:
        for f in range(count):
            cancel()
            ok,image = cap.read()
            if not ok:
                return {}
            if f < max(opening['first'], companion['first']):
                continue
            lab = cv2.cvtColor(cv2.resize(image,None,fx=scale,fy=scale),cv2.COLOR_BGR2LAB)
            if f < seed_end:
                if (f-opening['first']) % 3:
                    continue
                a,b = _at(opening,f)*scale, _at(companion,f)*scale
                if min(a[2],b[2])-max(a[0],b[0])>0:
                    continue
                center,radius = _head_seed(a)
                if radius < 2.5:
                    return {}
                positive.append(_patch(lab,a))
                x,y,r,bottom = a.astype(int)
                # Compare with the background on the outside of the opening
                # pair. The area between them can already contain their limbs.
                outside = lab[:,:x] if center[0] < (b[0]+b[2])/2 else lab[:,r:]
                negative.extend((_patch(lab,b),lab[(y+bottom)//2:bottom,x:r].reshape(-1,3)[::3],
                                 outside.reshape(-1,3)[::31]))
                continue
            if f == seed_end:
                if len(positive)<5:
                    return {}
                model = _color_model(positive,negative)
                if model is None:
                    return {}
                center,radius = _head_seed(_at(opening,f)*scale)
                radius *= 1.3
            found = _locate(lab,model,center,radius)
            if found is None:
                # A broken trail cannot establish that the person on its far
                # side is the same. Do not propagate the last seen position.
                return {}
            center,radius = found
            evidence[f] = np.array([*center,radius])/scale
    finally:
        cap.release()
    return evidence


def _supports(run, other, evidence):
    votes = []
    for i,seen in enumerate(run['observed']):
        f = run['first']+i
        if not seen or f not in evidence or not other['first'] <= f < other['end']:
            continue
        x,y,r = evidence[f]
        box, rival = _at(run,f),_at(other,f)
        top_error = abs(y-r-box[1])
        in_head = (box[0] <= x <= box[2] and box[1]-.1*r <= y <= box[1]+.48*(box[3]-box[1]))
        votes.append(in_head and top_error < .8*r and top_error+.2*r < abs(y-r-rival[1]))
    return len(votes)>=8 and np.mean(votes)>=.76


def _bridge(left, right, other, evidence, width, height):
    """Estimate body crops only between a pair of detector-confirmed endpoints."""
    a,b = left['end']-1,right['first']
    contact = []
    for f in range(a+1,b):
        x,y,r = evidence[f]
        x1,y1,x2,y2 = _at(other,f)
        contact.append(x1-r<=x<=x2+r and y1-r<=y<=y1+.72*(y2-y1))
    if np.mean(contact)<.90:
        return []
    def relative(frame,box):
        x,y,_ = evidence[frame]
        c = _at(other,frame)
        return (box-np.array([x,y,x,y]))/max(1.,c[3]-c[1])
    first = relative(a,_at(left,a))
    last = relative(b,_at(right,b))
    boxes = []
    for f in range(a+1,b):
        x,y,_ = evidence[f]
        c = _at(other,f)
        t = (f-a)/(b-a)
        box = np.array([x,y,x,y])+((1-t)*first+t*last)*(c[3]-c[1])
        box = np.clip(box,0,[width,height,width,height])
        # When the source crops both neighbouring bodies at the floor of the
        # image, preserve that edge as the camera moves and tilts.
        if min(left['boxes'][-1][3],right['boxes'][0][3]) >= .97*height:
            box[3] = max(box[3],min(c[3],height))
        if min(box[2:]-box[:2])<=1:
            return []
        boxes.append(box.tolist())
    return boxes


def reconnect(video, people, count, width, height, cancel, directory, fps=30):
    pair = _pair(people,count,fps)
    if not pair:
        return people,None
    partner,fragments = pair
    runs = [p['runs'][0] for p in fragments]
    other = partner['runs'][0]
    if other['first']>runs[0]['first'] or other['end']<runs[-1]['end']:
        return people,None
    evidence = _trace(video,runs[0],other,runs[-1]['end'],fps,cancel)
    if not evidence or not all(_supports(r,other,evidence) for r in runs):
        return people,None
    merged = copy.deepcopy(runs[0])
    gaps = []
    for left,right in zip(runs,runs[1:]):
        if left['end']-1 not in evidence:
            return people,None
        boxes = _bridge(left,right,other,evidence,width,height)
        if not boxes:
            return people,None
        gaps.append([left['end'],right['first']])
        merged['boxes'].extend(boxes+right['boxes'])
        merged['observed'].extend([False]*len(boxes)+right['observed'])
        merged['end'] = right['end']
    sources = list(dict.fromkeys(k for p in fragments for k in p.get('source_ids',[p['id']])))
    actor = dict(fragments[0],runs=[merged],end=merged['end'],
                 source_ids=sources,observed_frames=sum(merged['observed']))
    # Save the independently measured head separately from the inferred body
    # boxes. The original detector history and its observation flags stay usable.
    dest = Path(directory)/'contact-head-evidence.npz'
    try:from .people_contact_views import measure
    except ImportError:from people_contact_views import measure
    views = measure(video,runs[0],other,evidence,runs[-1]['end'],fps,cancel)
    np.savez_compressed(dest,frames=np.array(list(evidence)),head=np.array(list(evidence.values())),
                        fps=fps,size=[width,height],**views)
    actor['contact_head_evidence'] = str(dest)
    if views:
        actor['contact_pair_view'] = [str(dest),0]
        partner = dict(partner,contact_pair_view=[str(dest),1])
    report = dict(sources=sources,target=actor['id'],companion=partner['id'],
                  continued_ranges=gaps,head_samples=len(evidence))
    return [actor,partner],report


def fit_root(path, indices, roots, rotations, cameras, intrinsics, rest, head_vertices, size, fps):
    """Anchor the solve to the witnessed crown as the two body crops overlap."""
    from scipy.ndimage import gaussian_filter1d, median_filter
    try:
        from .previs_portrait_framing import frame_roots, _head_offset
    except ImportError:
        from previs_portrait_framing import frame_roots, _head_offset
    with np.load(path,allow_pickle=False) as archive:
        source_frames = archive['frames']
        time = indices*float(archive['fps'])/fps
        head = np.stack([np.interp(time,source_frames,axis) for axis in archive['head'].T],axis=1)
        scale = np.asarray(size)/archive['size']
    head *= [*scale,scale[0]]
    # Projected area changes when hands hide the crown. Use its width only
    # when the original 3D head size clearly disagrees, retaining a tolerance.
    radius = gaussian_filter1d(median_filter(head[:,2],size=5,mode='nearest'),max(1.,fps*.10))
    center = head_vertices.mean(axis=0)
    physical = np.ptp(head_vertices[:,0])
    world_head = roots+_head_offset(rotations,rest,center)
    depth = -np.einsum('ij,ij->i',world_head-cameras[:,:3,3],cameras[:,:3,2])
    if np.any(depth<=.05):
        return roots
    existing_width = intrinsics[:,0,0]*physical/depth
    head[:,2] = np.clip(existing_width,1.8*radius,2.8*radius)
    head[:,:2] = gaussian_filter1d(head[:,:2],max(.6,fps*.035),axis=0,mode='nearest')
    target = frame_roots(rotations,rest,center,physical,head,cameras,intrinsics)
    blend = np.clip((time-source_frames[0])/max(1.,fps*.4),0.,1.)
    return roots+(target-roots)*blend[:,None]
