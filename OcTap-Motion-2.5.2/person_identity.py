"""Optional, pinned appearance evidence for fragmented identities.

This module is lightweight in Blender. Torch/OpenCV run only in the worker;
missing resources retain the native tracker instead of downloading at inference.
"""
from pathlib import Path
import copy
import importlib.util
import numpy as np

try:
    from .storage import data_root, read_json, file_hash
    from .runtime import runtime_root
    from . import person_tracking as tracking
except ImportError:
    from storage import data_root, read_json, file_hash
    from runtime import runtime_root
    import person_tracking as tracking

FILES = {
    'osnet.py': 'c7c1c29187d6330f859c91da229271531920464c7011aec13842a086b2263cae',
    'osnet-msmt17.pth': '48df972f72887b95cf3b43b3a07c3a7d2398381aea0f9cae64a7ef11d512b727',
}


def validate(root):
    for name, digest in FILES.items():
        if file_hash(Path(root)/name) != digest:
            raise ValueError('人物续接资源损坏，请重新安装')


def locate():
    config = read_json(data_root()/'runtime-config.json', {}) or {}
    explicit = config.get('identity_root')
    candidates = [Path(explicit)] if explicit else sorted(
        (runtime_root().parents[1]/'identity').glob('*'), reverse=True)
    for root in candidates:
        if all((root/name).is_file() for name in FILES):
            return root
    return None


def overlaps(a, b):
    return any(max(x['first'], y['first']) < min(x['end'], y['end'])
               for x in a['runs'] for y in b['runs'])


def opening_fragment(people, history, width, height):
    """Find a single short foreground track preceding an otherwise empty shot."""
    if len(people)<2:
        return None
    first=min(p['first'] for p in people)
    if not 8<=first<=18:
        return None
    known={str(i) for p in people for i in p.get('source_ids',[p['id']])}
    possible={}
    for f,rows in enumerate(history[:first]):
        for row in rows:
            ident=str(row['id'])
            if ident not in known and row.get('confidence',0)>=.55:
                possible.setdefault(ident,{})[f]=row
    candidates=[]
    for ident,frames in possible.items():
        begin,end=min(frames),max(frames)+1
        if begin>3 or end-begin>=15 or len(frames)<7 or len(frames)<.72*(end-begin) or first-end>4:
            continue
        if any(str(r['id'])==ident for rows in history[first:] for r in rows):
            continue
        box=np.median([r['box'] for r in frames.values()],axis=0)
        if ((box[2]-box[0])<.25*width or box[3]-box[1]<.48*height or
                not .15*width<(box[0]+box[2])/2<.85*width or
                np.median([r['confidence'] for r in frames.values()])<.78):
            continue
        candidates.append(dict(id='opening-fragment',source_ids=[ident],frames=frames))
    return candidates[0] if len(candidates)==1 else None


def restore_opening(people, fragment, evidence):
    """Require an independent appearance match and an adjacent, overlapping box."""
    frames=fragment['frames']
    bank=evidence.get(fragment['id'],[])
    if len(bank)<2:
        return people,None
    source=np.asarray([r['vector'] for r in bank])
    scored=[]
    for person in people:
        samples=evidence.get(person['id'],[])
        if len(samples)<2:return people,None
        scores=source@np.asarray([r['vector'] for r in samples]).T
        count=min(scores.shape)
        best=scores.max(axis=1)
        score=(np.median(np.sort(scores.max(0))[-count:])+np.median(np.sort(best)[-count:]))*.5
        scored.append((float(score),person,float(best.min())))
    scored.sort(key=lambda row:row[0],reverse=True)
    score,person,weakest=scored[0]
    if score<.70 or weakest<.56 or score-scored[1][0]<.075:
        return people,None
    run=person['runs'][0];first=min(frames);last=max(frames)
    if not 0<=run['first']-last-1<=4 or tracking._box_overlap(frames[last]['box'],run['boxes'][0])<.20:
        return people,None
    original=run['first']
    observations={t:r['box'] for t,r in frames.items()}
    observations.update({original+i:box for i,box in enumerate(run['boxes']) if run['observed'][i]})
    merged=tracking.visible_runs(observations)
    if len(merged)!=1:return people,None
    result=copy.deepcopy(people);target=next(p for p in result if p['id']==person['id'])
    target['runs'][0]=merged[0];target['first']=first
    target['source_ids']=list(dict.fromkeys(person.get('source_ids',[person['id']])+fragment['source_ids']))
    target['observed_frames']=sum(sum(r['observed']) for r in target['runs'])
    return result,dict(native=fragment['source_ids'][0],target=person['id'],first=first,previous_first=original,
                       score=round(score,4),margin=round(score-scored[1][0],4))


def extract(prepared, history, people, root, cancel=lambda: None, progress=lambda *_: None):
    """Bounded, evenly distributed appearance samples; CPU avoids GPU contention."""
    validate(root)
    import cv2
    import torch
    spec = importlib.util.spec_from_file_location('octap_pinned_osnet', Path(root)/'osnet.py')
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    model = module.osnet_x1_0(num_classes=1041, pretrained=False).eval()
    state = torch.load(Path(root)/'osnet-msmt17.pth', map_location='cpu', weights_only=True)
    state = state.get('state_dict', state)
    state = {k.removeprefix('module.'): v for k, v in state.items()
             if not k.removeprefix('module.').startswith('classifier.')}
    missing = model.load_state_dict(state, strict=False)
    if set(missing.missing_keys) != {'classifier.weight', 'classifier.bias'} or missing.unexpected_keys:
        raise ValueError('人物续接模型结构不匹配')
    source_map = {str(src): p['id'] for p in people for src in p.get('source_ids', [p['id']])}
    samples = {}
    for frame, rows in enumerate(history):
        for row in rows:
            ident = source_map.get(str(row['id']))
            if ident is None or row.get('confidence', 0) < .6: continue
            bank = samples.setdefault(ident, [])
            if not bank or frame-bank[-1][0] >= 8: bank.append((frame, row['box']))
    wanted = {}
    for ident, bank in samples.items():
        ids = np.unique(np.linspace(0, len(bank)-1, min(64, len(bank))).astype(int))
        for i in ids:
            frame, box = bank[i]; wanted.setdefault(frame, []).append((ident, box))
    result = {}; batch = []; keys = []
    def flush():
        if not batch: return
        cancel()
        with torch.inference_mode():
            x = torch.from_numpy(np.stack(batch)).permute(0, 3, 1, 2).float()/255
            x = (x-torch.tensor([.485,.456,.406])[None,:,None,None])/torch.tensor([.229,.224,.225])[None,:,None,None]
            vectors = torch.nn.functional.normalize(model(x), dim=1).numpy()
        for key, vector in zip(keys, vectors):
            result.setdefault(key[0], []).append(dict(frame=key[1], vector=vector.tolist()))
        batch.clear(); keys.clear()
    cap = cv2.VideoCapture(str(prepared)); threads = torch.get_num_threads()
    try:
        torch.set_num_threads(min(6, threads))
        for frame in range(len(history)):
            cancel(); ok, image = cap.read()
            if not ok: raise ValueError('视频解码不完整，请重新分析')
            for ident, box in wanted.get(frame, []):
                x,y,r,b = np.asarray(box, int)
                crop = image[max(0,y):b, max(0,x):r]
                if crop.size:
                    batch.append(cv2.resize(crop,(128,256))[:,:,::-1].copy()); keys.append((ident,frame))
            if len(batch) >= 24: flush()
            if frame % 30 == 0: progress(frame/max(1,len(history)), '核对遮挡前后人物')
        flush()
    finally:
        cap.release(); torch.set_num_threads(threads)
    return result


def reaction_face_bank(prepared, track, cancel):
    """Small local face-appearance bank for a prominent, already tracked actor."""
    try:
        import cv2
        try: from . import previs_dim_faces
        except ImportError: import previs_dim_faces
    except ImportError:
        return []
    if not prepared or not hasattr(cv2, 'FaceDetectorYN') or not previs_dim_faces.MODEL.is_file():
        return []
    boxes = {run['first']+i: box for run in track['runs']
             for i,(box,seen) in enumerate(zip(run['boxes'],run.get('observed',()))) if seen}
    frames = sorted(boxes)
    if len(frames) < 10:
        return []
    sample = np.linspace(0, len(frames)-1, 10).round().astype(int)
    # Standard five-landmark alignment, followed by local contrast normalization.
    canonical = np.float32([[38.3,51.7],[73.5,51.5],[56,71.7],[41.5,92.4],[70.7,92.2]])
    captures = []
    cap = cv2.VideoCapture(str(prepared))
    try:
        detector = previs_dim_faces._face_detector()
        for frame in (frames[i] for i in sample):
            cancel()
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame)
            ok, image = cap.read()
            if not ok:
                continue
            x,y,r,b = map(int,boxes[frame])
            h,w = image.shape[:2]
            left,top = max(0,x-20),max(0,y-20)
            crop = image[top:min(h,round(y+.55*(b-y)+30)),left:min(w,r+20)]
            if min(crop.shape[:2]) < 60:
                continue
            scale = min(2.,400/crop.shape[1])
            source = cv2.resize(crop,None,fx=scale,fy=scale)
            hh,ww = source.shape[:2]
            source = cv2.copyMakeBorder(source,0,(-hh)%32,0,(-ww)%32,
                                        cv2.BORDER_CONSTANT,value=(40,40,40))
            detector.setInputSize((source.shape[1],source.shape[0]))
            _, detections = detector.detect(source)
            if detections is None:
                continue
            faces = []
            for row in detections:
                px,py,bw,bh = row[:4]
                cx,cy = (px+bw*.5)/scale+left,(py+bh*.5)/scale+top
                if (bw/scale >= max(14,.08*(b-y)) and x-.02*w < cx < r+.02*w
                        and y-.03*h < cy < y+.42*(b-y)):
                    faces.append(row)
            if not faces:
                continue
            best = max(faces,key=lambda row:row[2]*row[3])
            if any(row[2]*row[3] > .65*best[2]*best[3] for row in faces if row is not best):
                continue  # Another comparable face in the crop is ambiguous.
            landmarks = best[4:14].reshape(5,2)
            yaw = (landmarks[2,0]-landmarks[:2,0].mean()) / best[2]
            matrix,_ = cv2.estimateAffinePartial2D(landmarks,canonical,method=cv2.LMEDS)
            if matrix is None or abs(yaw) > .24:
                continue
            gray = cv2.cvtColor(cv2.warpAffine(source,matrix,(112,112)),cv2.COLOR_BGR2GRAY).astype(np.float32)
            detail = gray-cv2.GaussianBlur(gray,(9,9),0)
            feature = cv2.resize(detail[35:106,24:89],(33,36)).ravel()
            feature -= feature.mean()
            norm = np.linalg.norm(feature)
            if norm > 1.:
                captures.append((feature/norm,float(yaw)))
    except cv2.error:
        return []
    finally:
        cap.release()
    return captures


def reconnect(people, banks, history, width, height, fps=30, cuts=()):
    """Require reciprocal multi-frame evidence, unique matches and continuity.

    Co-visible tracks are negative examples, not candidates. A long reconnect
    additionally needs an image-edge exit or an observed occluder. Cuts are
    never crossed. Invisible intervals remain invisible, not inferred poses.
    """
    people = copy.deepcopy(people)
    vectors = {str(k): np.asarray([r['vector'] for r in rows], float) for k,rows in banks.items() if rows}
    for key, value in list(vectors.items()):
        if value.ndim != 2 or not np.isfinite(value).all(): vectors.pop(key); continue
        vectors[key] = value/np.maximum(np.linalg.norm(value,axis=1,keepdims=True),1e-8)
    joins=[]
    def scores(a,b):
        va,vb=vectors.get(a),vectors.get(b)
        if va is None or vb is None or min(len(va),len(vb))<4 or va.shape[1]!=vb.shape[1]: return None
        similarity=va@vb.T
        # Compare equal amounts of evidence. A short fragment need not look
        # like every pose in a much longer track, but must match several frames.
        count=min(similarity.shape)
        return (float(np.median(np.sort(similarity.max(1))[-count:])),
                float(np.median(np.sort(similarity.max(0))[-count:])))
    while True:
        candidates=[]
        for i,a in enumerate(people):
            for b in people[i+1:]:
                if overlaps(a,b): continue
                continuity=False; nearest=float('inf')
                for x in a['runs']:
                    for y in b['runs']:
                        left,right=(x,y) if x['end']<=y['first'] else (y,x)
                        gap=right['first']-left['end']
                        if not 0<=gap<=6.5*fps or any(left['end']<=c<=right['first'] for c in cuts): continue
                        p,q=np.asarray(left['boxes'][-1]),np.asarray(right['boxes'][0])
                        scale=max(1,((p[3]-p[1])+(q[3]-q[1]))/2)
                        distance=np.linalg.norm((p[:2]+p[2:]-q[:2]-q[2:])/2)/scale
                        ratio=(p[3]-p[1])/max(1,q[3]-q[1])
                        edge=any(v[0]<=.015*width or v[1]<=.015*height or v[2]>=.985*width or v[3]>=.985*height for v in (p,q))
                        occluded=tracking._covered_absence(history,left,right,set(a.get('source_ids',[a['id']])+b.get('source_ids',[b['id']])))
                        valid=distance<=2 and .3<=ratio<=3.3 and (gap<=fps or edge or occluded)
                        continuity |= valid
                        if valid: nearest=min(nearest,gap)
                if not continuity: continue
                pair=scores(a['id'],b['id'])
                if pair is None or min(pair)<.70 or max(pair)<.74: continue
                margins=[]
                for source,other,score in ((a,b,pair[0]),(b,a,pair[1])):
                    negatives=[scores(source['id'],p['id']) for p in people
                               if p['id'] not in (source['id'],other['id']) and overlaps(source,p)]
                    margins.append(score-max((r[0] for r in negatives if r is not None),default=0))
                if min(margins)>=.03:
                    candidates.append((min(pair),a['id'],b['id'],min(margins),nearest))
        by_id={p['id']:p for p in people}
        def competing(c,d):
            shared=set(c[1:3])&set(d[1:3])
            if not shared:return False
            other_c=next(k for k in c[1:3] if k not in shared)
            other_d=next(k for k in d[1:3] if k not in shared)
            return overlaps(by_id[other_c],by_id[other_d])
        eligible=[c for c in candidates if all(c[0]-d[0]>=.03 for d in candidates
                  if c!=d and competing(c,d))]
        if not eligible: break
        score,a,b,margin,gap=min(eligible,key=lambda c:(c[4],-c[0]))
        first={p['id']:p['first'] for p in people}
        target,source=sorted((a,b),key=lambda k:(first[k],int(k)))
        manifest=dict(schema=tracking.SCHEMA,fps=fps,frames=len(history),width=width,height=height,tracks=people)
        people=tracking.merge_tracks(manifest,source,target)['tracks']
        vectors[target]=np.concatenate((vectors[target],vectors[source]))
        joins.append(dict(source=source,target=target,similarity=round(score,5),negative_margin=round(margin,5),method='appearance_reid'))
    # A confirmed identity handoff across a short detector hole is one run.
    # Preserve longer invisibility and retain the observed mask for every frame.
    for person in people:
        if not person.get('source_ids'): continue
        observations={r['first']+i:box for r in person['runs'] for i,box in enumerate(r['boxes']) if r['observed'][i]}
        person['runs']=tracking.visible_runs(observations)
    return people,dict(policy='appearance-reid-1',joins=joins)
