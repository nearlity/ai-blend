"""Recover moving close-up subjects when an articulated person is unobservable.

Keep the source image measurements independent from the Blender assembly. The
semantic cue only selects candidate crops, never a trajectory or a prop shape.
"""
from pathlib import Path
import numpy as np


def eligible(shot, data):
    if (data.get('block_model') != 'REFERENCE' or data.get('motion_profile') != 'SIMPLIFIED'
            or not data.get('include_blockout', True) or any(data.get('cast_signature') or ())
            or data.get('held_prop_mode') != 'AUTO' or any(shot.get(key) for key in
            ('actors','local_motion','detail_proxy','hand_detail','footwear_detail','partials','edge_reach',
             'detail_view','vehicle_view','object_tracks','held_props'))):
        return False
    if shot.get('limb_detail_pending') and shot.get('detail_kind') in ('hand','limbs'):
        return True
    candidates = (data.get('scene_continuity') or {}).get('performance_candidates') or {}
    for obs in candidates.get('shots') or ():
        if str(obs.get('shot')) == str(shot['id']):
            if shot.get('detail_kind') in ('head','foot'):
                return False
            layout = obs.get('layout') or {}
            return (layout.get('framing') == 'detail' and layout.get('camera') in ('static','unknown')
                    and bool(obs.get('held_items')))
    return False


def _read(path, count, cancel):
    import cv2
    cap = cv2.VideoCapture(str(path))
    try:
        for i in range(count):
            if i % 8 == 0:
                cancel()
            ok, frame = cap.read()
            if not ok:
                break
            h, w = frame.shape[:2]
            if max(w,h) > 480:
                scale = 480/max(w,h)
                frame = cv2.resize(frame, (round(w*scale),round(h*scale)), interpolation=cv2.INTER_AREA)
            yield i,frame
    finally:
        cap.release()


def _region(mask):
    import cv2
    n,labels,stats,_ = cv2.connectedComponentsWithStats(mask.astype('uint8'))
    if n < 2:
        return np.zeros(mask.shape,bool)
    return labels == 1+int(stats[1:,4].argmax())


def _index(im):
    # Joint colour bins, learnt from this shot's near and far depth samples.
    b,g,r = np.moveaxis(im.astype(np.int32)//16,2,0)
    return (b*16+g)*16+r


def _learn(samples, depth):
    import cv2
    near,far,edges,regions = [],[],[],[]
    contrast = []
    for im,z in zip(samples,depth):
        h,w = im.shape[:2]
        z = cv2.resize(z.astype(np.float32),(w,h))
        if not np.isfinite(z).all() or (z>0).mean()<.95:
            continue
        a,b = np.percentile(z,[10,56])
        if b <= a*1.015:
            continue
        close = _region(z < a+.36*(b-a))
        if not .035 < close.mean() < .60:
            continue
        gray = cv2.cvtColor(im,cv2.COLOR_BGR2GRAY)
        contrast.append(float(np.median(gray[close])-np.median(gray[z>=b])))
        if b < a*1.16:
            continue
        edge = np.array([close[:,:3].mean(),close[:,-3:].mean(),close[:3].mean(),close[-3:].mean()])
        if edge.max() < .12:
            continue
        bins = _index(im)
        near.append(np.bincount(bins[close],minlength=4096))
        far.append(np.bincount(bins[z>=a+.72*(b-a)],minlength=4096))
        edges.append(edge)
        regions.append(close)
    sign = -1 if contrast and np.median(contrast)>0 else 1
    if len(regions)<max(2,len(samples)*.5):
        return sign,None
    side = int(np.mean(edges,axis=0).argmax())
    def density(counts):
        a = np.sum(counts,axis=0).astype(float).reshape(16,16,16)
        for j in range(3):
            pad = [(0,0)]*3
            pad[j] = (1,1)
            arr = np.pad(a,pad)
            a = sum(weight*arr.take(np.arange(16)+i,axis=j) for i,weight in enumerate((1,3,1)))
        return a.ravel()/a.sum()
    fg,bg = density(near),density(far)
    good = (fg > 1.6*bg) & (fg > 1.e-5)
    prior = np.mean(regions,axis=0)
    zone = cv2.dilate((prior>.06).astype('uint8'),np.ones((25,25),'uint8'))>0
    return sign,(side,good,zone,prior)


def _oriented(a,side):
    return (a,a[:,::-1],a.T,a[::-1].T)[side]


def _bar(im,model,delta):
    """Infer a single flat-ended block, even if several digits are visible."""
    import cv2
    side,good,zone,prior = model
    mask = zone & (good[_index(im)] | ((delta>38)&(prior>.14)))
    mask = _oriented(mask,side)
    h,w = mask.shape
    size = max(3,round(min(h,w)*.018)|1)
    mask = cv2.morphologyEx(mask.astype('uint8'),cv2.MORPH_CLOSE,np.ones((size,size),'uint8'))
    mask = _region(cv2.morphologyEx(mask,cv2.MORPH_OPEN,np.ones((3,3),'uint8')))
    y,x = np.nonzero(mask)
    if not .025 < mask.mean() < .65 or mask[:,:max(2,w//28)].mean()<.07:
        return
    reach = float(np.percentile(x,99.3))
    if reach<.12*w:
        return
    base = y[x<.18*reach]
    tip = y[x>.87*reach]
    if len(tip)<5 or len(base)<5:
        return
    width = np.ptp(np.percentile(base,[7,93]))
    if width < .07*h:
        return
    def point(u,v):
        return [(u,v),(w-1-u,v),(v,u),(v,w-1-u)][side]
    return (*point(0,float(np.median(base))), *point(reach,float(np.median(tip))),width)


def _sections(mask, bands=48, slots=4):
    """Cross sections of the visible solid, preserving gaps between occluding parts.

    Components can split and merge at contact. Avoid switching the identity
    of a whole prop simply because a narrow branch touched another object.
    """
    import cv2
    h,w = mask.shape
    n,labels,stats,_ = cv2.connectedComponentsWithStats(mask)
    keep = (stats[:,4]>.004*h*w) & (np.maximum(stats[:,2]/w,stats[:,3]/h)>.14)
    keep[0] = False
    coverage = cv2.resize(keep[labels].astype('float32'),(w,bands),interpolation=cv2.INTER_AREA)
    out = np.zeros((bands,slots,2),np.float32)
    for row,signal in enumerate(coverage):
        runs = np.flatnonzero(np.diff(np.r_[False,signal>.40,False])).reshape(-1,2)
        if len(runs):
            width = np.diff(runs,axis=1).ravel()
            use = runs[np.argsort(-width)[:slots]]
            use = use[np.argsort(use[:,0])]
            out[row,:len(use)] = use
    return out


def _smooth(values):
    # Attenuate one-exposure noise. Preserve motion and real starts/stops.
    padded = np.pad(values,[(1,1)]+[(0,0)]*(values.ndim-1), mode='edge')
    prev,following = padded[:-2],padded[2:]
    return .5*values+.25*(prev+following)


def _fill(t):
    first,last = min(t),max(t)
    samples = np.array(list(t.values()))
    x = np.arange(first,last+1)
    points = np.array([np.interp(x,list(t),v) for v in samples.reshape(len(t),-1).T])
    return first, _smooth(_smooth(points.T.reshape((len(x),*samples.shape[1:]))))


def observe(folder, count, fps, cancel):
    import cv2
    try:
        from . import previs_insert_surface
    except ImportError:
        import previs_insert_surface
    video = folder/'input.mp4'
    if count<5 or not (folder/'da3-raw.npz').is_file():
        return
    with np.load(folder/'da3-raw.npz',allow_pickle=False) as d:
        if not {'depth','indices'}.issubset(d.files):
            return
        idx = d['indices'].astype(int)
        pick = np.unique(np.linspace(0,len(idx)-1,min(15,len(idx))).astype(int))
        depth = d['depth'][pick]
    selected = set(idx[pick])
    key = set(np.linspace(0,count-1,min(25,count)).round().astype(int))
    sample = {i:im for i,im in _read(video,count,cancel) if i in key or i in selected}
    if not selected.issubset(sample) or not key.issubset(sample):
        return
    h,w = sample[0].shape[:2]
    if min(h,w)<48:
        return
    sign,model = _learn([sample[i] for i in idx[pick]],depth)
    stack = np.stack([sample[i] for i in sorted(key)])
    median = np.median(stack,axis=0).astype('uint8')
    levels = np.stack([cv2.cvtColor(im,cv2.COLOR_BGR2GRAY) for im in stack])
    q1,q2 = np.percentile(levels,[12,88],axis=0)
    changed = (q2-q1)>32
    if not .012<changed.mean()<.75:
        return
    background = (q2 if sign>0 else q1).astype('int16')
    surface = previs_insert_surface.detect(median)
    if model and not any(s['kind']=='disk' for s in surface):
        clean = np.percentile(stack,85 if sign>0 else 15,axis=0).astype('uint8')
        alternative = previs_insert_surface.detect(clean)
        if len(alternative)>len(surface):
            surface = alternative
    # A broad near field with sustained edge contact is a cropped limb candidate.
    # For thin or detached objects track the actual silhouette, not a body pivot.
    bars = {}
    ribbons = []
    for i,im in _read(video,count,cancel):
        delta = (background-cv2.cvtColor(im,cv2.COLOR_BGR2GRAY))*sign
        if model:
            item = _bar(im,model,delta)
            if item is not None:
                bars[i] = item
        binary = (delta>40).astype('uint8')
        mask = cv2.morphologyEx(binary,cv2.MORPH_CLOSE,np.ones((5,5),'uint8'))
        radius = max(3, round(.026*min(w,h))|1)
        mask = cv2.morphologyEx(mask,cv2.MORPH_OPEN,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(radius,radius)))
        ribbons.append(_sections(mask))
    if len(ribbons)!=count:
        return
    tracks = []
    if (len(bars)>.65*count and max(np.diff(list(bars)),default=0)<=max(2,round(fps*.18))
            and not any(s['kind']=='disk' for s in surface)):
        start,line = _fill(bars)
        for _ in range(max(1,round(.1*fps))):
            line = _smooth(line)
        line[:,4] = np.clip(np.median(line[:,4])*.60,.10*min(w,h),.31*min(w,h))
        if np.ptp(line[:,2:4],axis=0).max()>.035*min(h,w):
            tracks.append(('block',start,line))
    if not tracks:
        sections = np.stack(ribbons)
        width = np.diff(sections,axis=-1)
        coverage = width.sum(axis=(1,2,3))/(sections.shape[1]*w)
        if (coverage>.012).mean()<.45 or np.median(coverage)>.52:
            return
        tracks.append(('sweep',0,sections))
    return dict(size=[w,h],shapes=surface,tracks=[
        dict(kind=kind,start=int(i),points=(arr.astype(np.int32) if kind=='sweep' else arr.round(2)).tolist()) for kind,i,arr in tracks])


def collect(data,folder,cancel,retake=None):
    try:
        from . import previs_manipulation
    except ImportError:
        import previs_manipulation
    previs_manipulation.collect(data,folder,cancel,retake)
    for shot in data['shots']:
        if (retake is not None and int(shot['id'])!=int(retake)) or not eligible(shot,data):
            continue
        directory = Path(folder)/f"shot-{int(shot['id']):02d}"
        plan = observe(directory,shot['end']-shot['first'],data['fps'],cancel)
        if not plan:
            continue
        shot['local_motion'] = plan
        shot.pop('limb_detail_pending',None)
        shot['limitations'] = [item for item in shot.get('limitations',()) if item not in
            ('局部特写待校正','no reliable full-body track; camera only')]
        shot['limitations'].append('特写按可见轮廓生成，画外姿态和纵深待确认')
