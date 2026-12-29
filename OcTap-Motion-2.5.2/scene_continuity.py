"""Whole-source scene observations. A location can recur without a landmark being visible."""
from collections import defaultdict
import hashlib

import cv2
import numpy as np
if __package__:
    from . import scene_places, previs_semantics, shot_detection
    from .runtime import runtime_root
else:
    import scene_places, previs_semantics, shot_detection
    from runtime import runtime_root


SCHEMA = 'octap-scene-continuity-6'
BACKBOARD = 'basketball backboard'
LABELS = {'basketball backboard', 'basketball hoop', 'basketball court', 'door', 'window',
          'fence', 'railing', 'pillar', 'bench', 'chair', 'table', 'lamp', 'sofa', 'cabinet',
          'dashboard', 'steering wheel', 'rock', 'building', 'stairs', 'train', 'tree'}


def cut_key(sheet):
    cuts = ','.join(f"{r['id']}:{r['first']}-{r['end']}" for r in sheet['shots'])
    return hashlib.sha256((sheet.get('source_sha256', '') + '|' + cuts).encode()).hexdigest()


def valid(sheet):
    plan = sheet.get('scene_continuity') or {}
    return plan.get('schema') == SCHEMA and plan.get('cut_key') == cut_key(sheet)


def attach_performance(source, sheet, plan, cancel):
    return previs_semantics.attach(source, sheet, plan, cancel, runtime_root())


def _features(image, sift, foreground=None):
    height, width = image.shape[:2]
    mask = np.zeros((height, width), np.uint8)
    mask[round(.09*height):round(.90*height), round(.025*width):round(.975*width)] = 255
    if foreground is not None:
        mask[foreground]=0
    # Fixed subtitles and corner logos must never be enough to join two sets.
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    keys, desc = sift.detectAndCompute(gray, mask)
    points = np.asarray([k.pt for k in keys], np.float32)
    hist = cv2.calcHist([image], [0,1,2], mask, [6,6,6], [0,256]*3).ravel()
    hsv=cv2.cvtColor(image,cv2.COLOR_BGR2HSV)
    border=[]
    for y in (.16,.42,.68):
        for x in (.03,.20,.71,.88):
            patch=hsv[int(y*height):int((y+.16)*height),int(x*width):int((x+.09)*width)]
            visible=mask[int(y*height):int((y+.16)*height),int(x*width):int((x+.09)*width)]
            counts=cv2.calcHist([patch],[0,1,2],visible,[8,3,4],[0,180,0,256,0,256]).ravel()
            border.append(np.sqrt(counts/max(1,counts.sum())))
    return points, desc, hist / max(hist.sum(), 1), np.array(border)


def _same_background(left, right, size):
    pa, a = left[:2]
    pb, b = right[:2]
    if a is None or b is None or min(len(a),len(b)) < 14:
        return 0
    pairs = cv2.BFMatcher().knnMatch(a, b, k=2)
    good = [m for m,n in pairs if m.distance < .70*n.distance]
    if len(good) < 14:
        return 0
    src = pa[[m.queryIdx for m in good]]
    dst = pb[[m.trainIdx for m in good]]
    matrix, mask = cv2.findHomography(src, dst, cv2.RANSAC, 2.5)
    if matrix is None or mask is None:
        return 0
    keep = mask.ravel().astype(bool)
    if keep.sum() < max(14,.40*len(good)):
        return 0
    for coordinates in (src[keep], dst[keep]):
        uv = coordinates / size
        edge = (uv[:,0]<.29) | (uv[:,0]>.71)
        if edge.sum()<5 or np.prod(np.ptp(uv,axis=0))<.075:
            return 0
        # A top watermark plus bottom subtitles can have excellent overall coverage,
        # even with hundreds of inliers. Require landmarks in the picture between them.
        interior = uv[(uv[:,1] > .30) & (uv[:,1] < .72)]
        if len(interior) < max(6, .05*len(uv)) or np.ptp(interior, axis=0).max() < .14:
            return 0
    scale=np.diag([*size,1.])
    normalized=np.linalg.inv(scale)@matrix@scale
    pairs=np.column_stack((src[keep]/size,dst[keep]/size))
    selected=[int(np.argmin(np.linalg.norm(pairs-.5,axis=1)))]
    spacing=np.full(len(pairs),np.inf)
    for _ in range(min(15,len(pairs)-1)):
        difference=(pairs-pairs[selected[-1]]).reshape(-1,2,2)
        spacing=np.minimum(spacing,np.linalg.norm(difference,axis=2).min(1))
        index=int(np.argmax(spacing))
        if spacing[index]<.045:break
        selected.append(index)
    return int(keep.sum()),(normalized/normalized[2,2]).round(7).tolist(),pairs[selected].round(5).tolist()


def _background_features(image,sift,model):
    foreground=None
    if model is not None:
        # A string device makes Ultralytics hide CUDA from the later pose worker.
        from torch import device
        prediction=model.predict(image,imgsz=640,conf=.18,device=device('cpu'),retina_masks=True,
                                 verbose=False,max_det=32)[0]
        if prediction.masks is not None:
            foreground=prediction.masks.data.any(dim=0).cpu().numpy().astype('uint8')
            foreground=cv2.dilate(foreground,np.ones((7,7),np.uint8)).astype(bool)
    return _features(image,sift,foreground)


def _board(image, box):
    """Use long frame edges to distinguish a rigid board from a ball or an unfocused sign."""
    h,w = image.shape[:2]
    x,y,X,Y = np.clip(np.rint(box).astype(int), [0,0,0,0], [w-1,h-1,w,h])
    if min(X-x,Y-y)<15:
        return None
    cut = cv2.cvtColor(image[y:Y,x:X],cv2.COLOR_BGR2GRAY)
    lines = cv2.createLineSegmentDetector().detect(cut)[0]
    if lines is None:
        return None
    bw,bh=X-x,Y-y
    horiz,vert=[],[]
    for x1,y1,x2,y2 in lines[:,0]:
        dx,dy=x2-x1,y2-y1
        if abs(dx)>.58*bw and abs(dy)<.65*abs(dx):
            horiz.append((abs(dx), (y1+y2)/2, dy/dx, x1,y1))
        if abs(dy)>.55*bh and abs(dx)<.65*abs(dy):
            vert.append((abs(dy), (x1+x2)/2, dx/dy, x1,y1))
    if not horiz or not vert:
        return None
    top=max(horiz,key=lambda r:r[0])
    side=max(vert,key=lambda r:r[0])
    if top[1]>.6*bh or side[1]<.53*bw:
        return None
    # Preserve the observed tilt. Use the visible rectangle bounds if a player covers an edge.
    slope,lean=top[2],side[2]
    right=(side[3]+lean*(top[4]+slope*(side[3]-top[3])-side[4]))
    top_right=np.array([x+right,y+top[4]+slope*(right-top[3])])
    across=np.array([bw/(1+abs(slope*lean)),slope*bw/(1+abs(slope*lean))])
    drop=max(.38*bh,bh-abs(across[1]))
    down=np.array([lean*drop,drop])
    quad=np.array([top_right-across,top_right,top_right+down,top_right-across+down])
    # An inner painted target has a second, parallel line several pixels inside the first.
    double=any(.042*bh < abs((r[4]+r[2]*(bw*.5-r[3]))-(top[4]+slope*(bw*.5-top[3]))) < .17*bh
               and abs(r[2]-slope)<.11 for r in horiz)
    clipped = y < .045*h and side[0]>.65*bh
    if clipped:
        # The upper border can be outside the crop. The dark diagonal through the
        # missing corner is often the foreground actor, not part of the board.
        lower=[]
        for x1,y1,x2,y2 in lines[:,0]:
            if abs(x2-x1)>.28*bw and abs(y2-y1)<.30*abs(x2-x1) and min(y1,y2)>.74*bh:
                lower.append((abs(x2-x1),(y2-y1)/(x2-x1),x1,y1))
        if not lower:return None
        _,slope,lx,ly=max(lower)
        edge_x=side[3]+lean*(bh-side[4])
        br=np.array([x+edge_x,y+ly+slope*(edge_x-lx)])
        down=np.array([lean*bh,bh])
        across=np.array([1.,slope])*max(bw,1.23*bh)
        quad=np.array([br-across-down,br-down,br,br-across])
    return (quad/[w,h]).round(5).tolist(), ('target' if double or clipped else 'board')


def _objects(model, image, frame, confidence=.030):
    if model is None:
        return []
    # Parsing also runs on machines busy generating another scene. Leave the GPU to the body worker.
    from torch import device
    pred=model.predict(image,imgsz=640,conf=confidence,device=device('cpu'),verbose=False,max_det=48)[0]
    h,w=image.shape[:2]
    out=[]
    for cls,conf,box in zip(pred.boxes.cls.tolist(),pred.boxes.conf.tolist(),pred.boxes.xyxy.tolist()):
        label=pred.names[int(cls)]
        uv=np.asarray(box)/[w,h,w,h]
        if label=='basketball backboard':
            measured=_board(image,box)
            if not measured:
                continue
            corners,region=measured
            row=dict(kind=label,frame=frame,box=uv.round(5).tolist(),
                     corners=corners,region=region,confidence=round(conf,3))
            x,y,X,Y=np.clip(np.rint(box).astype(int),[0,0,0,0],[w-1,h-1,w,h])
            lab=cv2.cvtColor(image[y:Y,x:X],cv2.COLOR_BGR2LAB)
            colors=cv2.calcHist([lab],[0,1,2],None,[6,8,8],[0,256]*3).ravel()
            row['_surface_appearance']=np.sqrt(colors/colors.sum())
            if region=='board' and _painted_target(image,box,corners):
                row['painted_target']=True
            # A side-clipped, tall rectangle can be the narrow visible part
            # of a wall board. A red sill below it is not a measured hoop:
            # the full target width is unknown, so the rim ratio is invalid.
            partial = (x <= .01*w or X >= .99*w) and X-x < .78*(Y-y)
            if region=='target' and not partial:
                b,g,r=image.astype('float32').transpose(2,0,1)
                mask=((r>1.15*g)&(r>1.15*b)&(r-g>18)&(abs(g-b)<26)).astype('uint8')
                mask=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(7,3)))
                contours=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]
                bw=box[2]-box[0]
                near=[(x+ww/2,y+min(hh*.35,ww*.105)) for x,y,ww,hh in map(cv2.boundingRect,contours)
                      if .49*bw<ww<1.32*bw and ww>1.6*hh and box[0]-.6*bw<x+ww/2<box[2]+.35*bw
                      and box[1]+.43*(box[3]-box[1])<y<box[3]+.2*bw]
                if len(near)==1:row['rim_center']=(np.array(near[0])/[w,h]).round(5).tolist()
            out.append(row)
        elif conf>=(.040 if label=='basketball court' else .34):
            out.append(dict(kind=label,frame=frame,box=uv.round(5).tolist(),confidence=round(conf,3)))
    return out


def _painted_target(image, box, corners):
    """Look for the smaller centered, three-sided target inside an observed outer board."""
    h,w=image.shape[:2]
    x,y,X,Y=np.clip(np.rint(box).astype(int),[0,0,0,0],[w-1,h-1,w,h])
    patch=cv2.cvtColor(image[y:Y,x:X],cv2.COLOR_BGR2GRAY)
    lines=cv2.createLineSegmentDetector().detect(patch)[0]
    if lines is None:return False
    a,b,_,d=np.asarray(corners)*[w,h]
    basis=np.array([b-a,d-a])
    if abs(np.linalg.det(basis))<1:return False
    ends=(lines[:,0].reshape(-1,2,2)+[x,y]-a)@np.linalg.inv(basis)
    # Normalizing to the outer board handles a strongly sloping or foreshortened view.
    delta=ends[:,1]-ends[:,0]
    middle=ends.mean(axis=1)
    horizontals=ends[(abs(delta[:,0])>.22)&(abs(delta[:,0])<.50)&
                     (abs(delta[:,1])<.22*abs(delta[:,0]))&
                     (abs(middle[:,0]-.5)<.12)&(middle[:,1]>.30)&(middle[:,1]<.85)]
    verticals=ends[(abs(delta[:,1])>.20)&(abs(delta[:,0])<.22*abs(delta[:,1]))]
    for edge in horizontals:
        left,right=sorted(edge,key=lambda point:point[0])
        def joined(point):
            for side in verticals:
                top,bottom=sorted(side,key=lambda p:p[1])
                if abs(top[0]-point[0])<.04 and abs(top[1]-point[1])<.11 and bottom[1]>point[1]+.19:
                    return True
            return False
        if joined(left) and joined(right):return True
    return False


def _overlap(a,b):
    a,b=np.asarray(a),np.asarray(b)
    common=np.prod(np.maximum(0,np.minimum(a[2:],b[2:])-np.maximum(a[:2],b[:2])))
    return common/max(1e-7,min(np.prod(a[2:]-a[:2]),np.prod(b[2:]-b[:2])))


def _observed(samples):
    tracks=[]
    for frame,objects in samples:
        used=set()
        for obj in sorted(objects,key=lambda r:-r['confidence']):
            scored=[(_overlap(t[-1]['box'],obj['box']),i) for i,t in enumerate(tracks)
                    if i not in used and t[-1]['kind']==obj['kind'] and t[-1]['frame']!=frame]
            score,index=max(scored,default=(0,None))
            if score>.32:
                tracks[index].append(obj)
            else:
                index=len(tracks)
                tracks.append([obj])
            used.add(index)
    return [t for t in tracks if len(t)>=min(2,len(samples)) or
            (t[0]['kind']=='basketball backboard' and
             (t[0]['confidence']>=.10 or (t[0]['region']=='target' and t[0]['box'][1]<.045)))]


def _direct_board(track, tracks):
    if any(s.get('rim_center') for s in track):return 'board-and-rim'
    if any(s.get('painted_target') for s in track):return 'outer-board-and-target'
    if (len(track)>1 and any(s['region']=='target' and s['box'][1]>=.045 for s in track)
            and any(t[0]['kind']=='basketball court' and len(t)>1 for t in tracks)):
        return 'target-on-observed-court'
    return None


def _confirm_boards(cap,sheet,observations,size,model,signatures,boundary_links,cancel,background):
    provisional=dict(views=[dict(shot=s['id'],location='set-'+str(group+1)) for s,group in zip(sheet['shots'],background[0])],
                     boundary_links=boundary_links)
    scene_places.assign(provisional,signatures,cancel,sheet['shots'])
    places=[v['place'] for v in provisional['views']]
    anchors=defaultdict(list)
    surfaces=defaultdict(list)
    weak=[]
    for shot,place,tracks in zip(sheet['shots'],places,observations):
        weak_here=[]
        retained=[]
        for track in tracks:
            if track[0]['kind']!=BACKBOARD:
                retained.append(track)
                continue
            evidence=_direct_board(track,tracks)
            if evidence:
                track[0]['board_evidence']=evidence
                retained.append(track)
                anchors[place].append(shot['id'])
                for s in track:
                    if '_surface_appearance' in s:
                        surfaces[place,s['region']].append(s['_surface_appearance'])
            else:
                weak_here.append(track)
        tracks[:]=retained
        weak.append(weak_here)
    if not anchors:return []

    for shot,place,tracks,candidates in zip(sheet['shots'],places,observations,weak):
        if place not in anchors or any(t[0]['kind']==BACKBOARD for t in tracks):continue
        first,end=shot['first']+1,shot['end']
        checked={}
        def lookup(frame):
            if frame not in checked:
                cancel()
                image=cap.read(frame-1)
                image=cv2.resize(image,tuple(size),interpolation=cv2.INTER_LINEAR)
                checked[frame]=[r for r in _objects(model,image,frame,confidence=.018) if r['kind']==BACKBOARD]
            return checked[frame]
        frames=sorted({first+round(p*(end-first)) for p in (.22,.27,.32)})
        candidates=candidates+_observed([(f,lookup(f)) for f in frames])
        for track in candidates:
            if any(_overlap(track[0]['box'],t[0]['box'])>.32 for t in tracks if t[0]['kind']==BACKBOARD):continue
            evidence=_direct_board(track,tracks)
            if evidence is None:
                # A return still needs its own geometry. A second matching exposure corroborates
                # the local placement, while class identity comes from the independent background group.
                sample=max(track,key=lambda r:r['confidence'])
                similarity=max((float(np.dot(sample['_surface_appearance'],other))
                                for other in surfaces[place,sample['region']]),default=0.)
                if similarity<.75:continue
                neighbors={sample['frame']-1,sample['frame']+1}
                matches=[r for f in sorted(neighbors) if first<=f<=end for r in lookup(f)
                         if r['region']==sample['region'] and _overlap(r['box'],sample['box'])>.65]
                if len(track)<2 and not matches:continue
                evidence='local-return-in-confirmed-place'
                track[0]['board_reference_shots']=anchors[place]
                track[0]['board_surface_match']=round(similarity,3)
            track[0]['board_evidence']=evidence
            tracks.append(track)
    return provisional.get('place_links',[])


def analyze(source,sheet,cancel=lambda:None,*,use_semantics=True):
    foreground_model=None
    try:
        try:from .previs_footwear import _model
        except ImportError:from previs_footwear import _model
        model=_model(LABELS)
        if model is not None:
            foreground_model=_model({'person','man','woman','boy','girl','human face','hand','shoe','running shoe','boot'})
    except (ImportError,ModuleNotFoundError):
        model=None
    cap=shot_detection.ReferenceFrames(source,sheet.get('source_pts_s',sheet['timestamps_s']),cancel)
    shots=sheet['shots']
    size=np.array([800,max(64,round(800*sheet['height']/sheet['width']))])
    sift=cv2.SIFT_create(nfeatures=720)
    features,observations,signatures=[],[],[]
    boundary_links=[]
    previous_edge=None
    try:
        with scene_places.background_descriptors(model) as descriptor:
            for shot in shots:
                length=shot['end']-shot['first']
                offsets=sorted({round((length-1)*p) for p in (.27,.52,.78)})
                samples=[]
                shot_signatures=[]
                edge_indices=[]
                if len(shots)>1:
                    margin=min(round(.10*sheet['fps']),max(0,(length-1)//3))
                    edge_indices=[shot['first']+margin,shot['end']-1-margin]
                sample_indices=[shot['first']+offset for offset in offsets]
                images={at:cv2.resize(cap.read(at),tuple(size),interpolation=cv2.INTER_AREA)
                        for at in sorted(set(edge_indices + sample_indices))}
                if edge_indices:
                    edges=[_background_features(images[at],sift,foreground_model) for at in edge_indices]
                    if previous_edge is not None:
                        old_id,old_frame,old_feature=previous_edge
                        match=_same_background(old_feature,edges[0],size)
                        if match and match[0]>=24:
                            boundary_links.append(dict(shots=[old_id,shot['id']],frames=[old_frame,shot['first']+margin+1],
                                                       boundary_matches=match[0]))
                    previous_edge=(shot['id'],shot['end']-margin,edges[-1])
                for index in sample_indices:
                    cancel()
                    image=images[index]
                    if not samples:
                        features.append(_background_features(image,sift,foreground_model))
                    samples.append((index+1,_objects(model,image,index+1)))
                    if descriptor:
                        shot_signatures.append(dict(descriptor))
                signatures.append(shot_signatures)
                observations.append(_observed(samples))
        background=_background_groups(shots,features,size,cancel)
        board_place_links=[]
        if model is not None and any(t[0]['kind']==BACKBOARD for tracks in observations for t in tracks):
            board_place_links=_confirm_boards(cap,sheet,observations,size,model,signatures,boundary_links,cancel,background)
        for tracks in observations:
            for track in tracks:
                for sample in track:sample.pop('_surface_appearance',None)
    finally:
        cap.release()
    plan = assemble(sheet,features,observations,size,cancel,model is not None,background=background,signatures=signatures)
    plan['boundary_links']=boundary_links
    scene_places.assign(plan, signatures, cancel, shots, prior_links=board_place_links)
    plan['registered_returns'] = scene_places.registered_returns(plan)
    if use_semantics:
        attach_performance(source, sheet, plan, cancel)
    return plan


def _background_groups(shots,features,size,cancel):
    parents=list(range(len(shots)))
    def group(i):
        while i!=parents[i]:
            parents[i]=parents[parents[i]]
            i=parents[i]
        return i
    links=[]
    hist=np.array([f[2] for f in features])
    for j,feature in enumerate(features):
        cancel()
        if not j:continue
        closest=np.argsort(np.abs(hist[:j]-hist[j]).sum(1))[:16]
        for i in sorted(set(map(int,closest))|set(range(max(0,j-3),j))):
            match=_same_background(features[i],feature,size)
            if match:
                parents[group(j)]=group(i)
                frame_pair=[s['first']+1+round((s['end']-s['first']-1)*.27) for s in (shots[i],shots[j])]
                links.append(dict(shots=[shots[i]['id'],shots[j]['id']],background_matches=match[0],homography=match[1],
                                  source_frames=frame_pair,matched_xy=match[2]))
            else:
                similarity=np.sort((features[i][3]*feature[3]).sum(1))[3:10].mean()
                if similarity>.75 and np.std(feature[3],axis=0).sum()>2:
                    parents[group(j)]=group(i)
                    links.append(dict(shots=[shots[i]['id'],shots[j]['id']],appearance=round(float(similarity),3)))
    return [group(i) for i in range(len(shots))],links


def assemble(sheet,features,observations,size,cancel,semantic,*,background=None,signatures=()):
    shots=sheet['shots']
    groups,links=background if background is not None else _background_groups(shots,features,size,cancel)
    parents=list(groups)
    def group(i):
        while i!=parents[i]:
            parents[i]=parents[parents[i]]
            i=parents[i]
        return i
    # A distinctive assembly and its playing surface can identify a set across reverse angles.
    # Only associate nearby confirmed views; a separate court later in the film is a new location.
    court=[i for i,tracks in enumerate(observations) if any(t[0]['kind']=='basketball court' or
          (t[0].get('board_evidence') and t[0]['board_evidence']!='local-return-in-confirmed-place') for t in tracks)]
    for i,j in zip(court,court[1:]):
        if j-i>3 or shots[j]['start_seconds']-shots[i]['end_seconds']>=8:continue
        if all(not any(t[0]['kind']=='basketball court' for t in observations[k]) for k in (i,j)):
            # Two genuine boards can belong to different locations. Require compatible
            # background descriptors in addition to their independently measured local parts.
            if not signatures or not signatures[i] or not signatures[j]:continue
            similarities=[]
            for scale in (6,8,10):
                a,b=[np.mean([s[scale] for s in signatures[k]],axis=0) for k in (i,j)]
                similarities.append(np.dot(a,b)/max(1e-8,np.linalg.norm(a)*np.linalg.norm(b)))
            if sum(np.array(similarities)>=[.960,.950,.948])<2:continue
        parents[group(j)]=group(i)
    locations=defaultdict(list)
    instances=[]
    catalog={}
    shot_index={str(s['id']):i for i,s in enumerate(shots)}
    for i,(shot,tracks) in enumerate(zip(shots,observations)):
        location='set-'+str(group(i)+1)
        locations[location].append(shot['id'])
        visible=[]
        for t in tracks:
            kind=t[0]['kind']
            if kind==BACKBOARD and not t[0].get('board_evidence'):continue
            # Repeated classes such as chairs can represent different physical objects.
            # Keep independent identities unless the evidence specifically identifies the assembly.
            unique=kind in {'basketball backboard','basketball court'} and sum(r[0]['kind']==kind for r in tracks)==1
            key=location+'/'+kind.replace(' ','-') if unique else f"{location}/{shot['id']}/{len(visible)+1}"
            asset_location=location
            if t[0].get('board_reference_shots'):
                refs=[shot_index[str(s)] for s in t[0]['board_reference_shots']]
                candidates={group(k) for k in refs}
                if not unique or len(refs)!=len(set(refs)) or len(candidates)!=1:continue
                asset_location='set-'+str(candidates.pop()+1)
                key=asset_location+'/basketball-backboard'
            if not unique:
                options=set()
                for link in links:
                    if link['shots'][1]!=shot['id'] or 'homography' not in link:continue
                    previous=next(v for v in instances if v['shot']==link['shots'][0])
                    for obj in previous['visible']:
                        sample=obj['samples'][0]
                        if sample['kind']!=kind or obj['asset'] in {v['asset'] for v in visible}:continue
                        x,y,X,Y=sample['box']
                        rect=cv2.perspectiveTransform(np.float32([[[x,y],[X,y],[X,Y],[x,Y]]]),np.asarray(link['homography']))[0]
                        bounds=np.r_[rect.min(0),rect.max(0)]
                        if _overlap(bounds,t[0]['box'])>.7 and .5<np.prod(bounds[2:]-bounds[:2])/max(1e-7,np.prod(np.subtract(t[0]['box'][2:],t[0]['box'][:2])))<2:
                            options.add(obj['asset'])
                if len(options)==1:key=options.pop()
            catalog.setdefault(key,dict(id=key,kind=kind,location=asset_location,shots=[]))['shots'].append(shot['id'])
            visible.append(dict(asset=key,samples=t))
        instances.append(dict(shot=shot['id'],location=location,visible=visible))
    # Keep editorial context for inserts between returning views without promoting
    # unobserved objects, especially in intercut sequences from different locations.
    index={s['id']:i for i,s in enumerate(shots)}
    for i,view in enumerate(instances):
        view['context_locations']=[loc for loc,members in locations.items() if loc!=view['location']
                                   and any(index[m]<i for m in members) and any(index[m]>i for m in members)]
    return dict(schema=SCHEMA,cut_key=cut_key(sheet),semantic_observations=semantic,
                locations=dict(locations),background_links=links,assets=list(catalog.values()),views=instances)
