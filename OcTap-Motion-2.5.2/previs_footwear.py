"""Recover close footwear from the source when full-body landmarks lack support."""
from pathlib import Path
import numpy as np

MODEL_NAME='yoloe-11s-seg-pf.pt'
MODEL_SHA='292bdf157a9ec7315f34b567cb93467c5043cd1889a1cc18abbfdeb88d7a948d'
LABELS={'shoe','running shoe','dress shoe','leather shoe','boot','hiking boot','sandal','slipper'}


def _model(labels=LABELS):
    try:from .runtime import runtime_root
    except ImportError:from runtime import runtime_root
    try:from .storage import file_hash
    except ImportError:from storage import file_hash
    for path in (Path(__file__).parent/'assets'/MODEL_NAME,runtime_root()/'models/checkpoints/footwear'/MODEL_NAME):
        if path.is_file() and file_hash(path)==MODEL_SHA:break
    else:return None
    from torch import nn
    from ultralytics import YOLOE
    model=YOLOE(str(path))
    ids=[i for i,name in model.names.items() if name in labels]
    names={j:model.names[i] for j,i in enumerate(ids)}
    # Restrict the released vocabulary before top-class selection; otherwise "person"
    # on a cropped trouser leg masks the shoe proposal at the very same location.
    head=model.model.model[-1]
    for branch in head.lrpc:
        layer=branch.vocab
        size=len(ids)
        new=nn.Linear(layer.in_features,size) if isinstance(layer,nn.Linear) else nn.Conv2d(layer.in_channels,size,1)
        branch.vocab=new.to(layer.weight)
        branch.vocab.weight.data.copy_(layer.weight.data[ids])
        branch.vocab.bias.data.copy_(layer.bias.data[ids])
    head.nc=len(ids);head.no=head.nc+head.reg_max*4;model.model.names=names
    return model


def _candidates(model, image, *, contacts=None):
    import cv2
    h,w=image.shape[:2]
    pred=model.predict(image,imgsz=640,conf=.036,iou=.48,agnostic_nms=True,retina_masks=True,
                       verbose=False,max_det=15)[0]
    if pred.masks is None:return []
    result=[]
    for mask,prob in zip(pred.masks.data.cpu().numpy(),pred.boxes.conf.cpu().numpy()):
        mask=mask.astype('uint8');ys,xs=np.nonzero(mask)
        if contacts is not None and len(xs) and prob>.26:
            contacts.append((float(prob),int(xs.min()),int(ys.min()),int(xs.max()),int(ys.max()),len(xs)/mask.size))
        if len(xs)<.021*h*w:continue
        box=np.array([xs.min(),ys.min(),xs.max(),ys.max()])
        bw,bh=box[2:]-box[:2]
        if bw<.16*w or bh<.11*h or bw>1.22*w or box[3]<.32*h:continue
        area=mask.sum()
        if any(np.logical_and(mask,b['mask']).sum()>.66*min(area,b['area']) for b in result):continue
        color=np.median(image[ys[::6],xs[::6]],axis=0)[::-1]
        result.append(dict(mask=mask,box=box,area=area,color=color,score=float(prob)))
    return result


def _outline(mask):
    import cv2
    contours,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    contour=max(contours,key=cv2.contourArea)
    center=np.array(cv2.minAreaRect(contour)[0])
    # Use an interior centre even for a rolled shoe or a boot with a narrow ankle.
    dist=cv2.distanceTransform(mask,cv2.DIST_L2,3)
    if cv2.pointPolygonTest(contour,tuple(center),False)<=0:
        center=np.array(cv2.minMaxLoc(dist)[3],float)
    theta=np.arange(32)*2*np.pi/32
    ray=np.c_[np.cos(theta),np.sin(theta)]
    length=np.arange(0,int(np.hypot(*mask.shape)),1.)
    xy=np.rint(center+ray[:,None]*length[None,:,None]).astype(int)
    x,y=xy.transpose(2,0,1);h,w=mask.shape
    inside=(x>=0)&(x<w)&(y>=0)&(y<h)&(mask[y.clip(0,h-1),x.clip(0,w-1)]!=0)
    boundary=np.max(inside*length,axis=1)
    return (center+ray*boundary[:,None])/[w,h]


def _tracks(frames, fps):
    from scipy.optimize import linear_sum_assignment
    tracks=[]
    for t,rows in enumerate(frames):
        active=[tr for tr in tracks if t-tr[-1][0]<=max(3,round(.24*fps))]
        if active and rows:
            costs=np.full((len(active),len(rows)),100.)
            for i,tr in enumerate(active):
                prev=tr[-1][1]
                for j,row in enumerate(rows):
                    a,b=prev['box'],row['box'];size=np.linalg.norm(a[2:]-a[:2])
                    shift=np.linalg.norm((a[:2]+a[2:]-b[:2]-b[2:])*.5)/max(1,size)
                    ratio=abs(np.log(row['area']/prev['area']))
                    color=np.mean(abs(row['color']-prev['color']))/90
                    costs[i,j]=shift*1.6+ratio*.38+color*.6
            ii,jj=linear_sum_assignment(costs)
            matched=set()
            for i,j in zip(ii,jj):
                if costs[i,j]<1.18:
                    active[i].append((t,rows[j]));matched.add(j)
        else:matched=set()
        tracks.extend([[(t,row)] for j,row in enumerate(rows) if j not in matched])
    return tracks


def _propagate(tracks, images, folder, fps, cancel):
    """Anchor whole shoes where their silhouette is clear, then follow them through crossings."""
    import cv2
    import torch
    import tempfile
    try:from . import interaction_runtime
    except ImportError:import interaction_runtime
    root=interaction_runtime.locate()
    if not root or not torch.cuda.is_available() or len(images)>150:return tracks
    try:
        import sys
        for name in ('deps','deps-warp','sam2'):
            path=str(root/name)
            if path not in sys.path:sys.path.insert(0,path)
        from sam2.build_sam import build_sam2_video_predictor
        from pathlib import Path as FilePath
        try:from .storage import file_hash
        except ImportError:from storage import file_hash
        ckpt=FilePath(root)/'models/sam2.pt'
        if file_hash(ckpt)!=interaction_runtime.validate_manifest(root)['files']['models/sam2.pt']['sha256']:
            return tracks
        predictor=build_sam2_video_predictor('configs/sam2.1/sam2.1_hiera_b+.yaml',str(ckpt),device='cuda')
        supported=[]
        for tr in tracks:
            if len(tr)<max(4,.20*fps) or max(r['score'] for _,r in tr)<.14:continue
            areas=np.array([r['area'] for _,r in tr]);limit=np.percentile(areas,65)
            candidates=[(t,r) for t,r in tr if r['area']>=limit and r['area']<=max(1.55*limit,np.percentile(areas,85))]
            if candidates:supported.append((tr,max(candidates,key=lambda item:item[1]['score'])))
        if not supported or len(supported)>8:return tracks
        refined=[]
        with tempfile.TemporaryDirectory(dir=folder) as temp, torch.inference_mode(), torch.autocast('cuda',dtype=torch.bfloat16):
            for i,image in enumerate(images):
                cv2.imencode('.jpg',image)[1].tofile(str(FilePath(temp)/f'{i:05}.jpg'))
            state=predictor.init_state(temp,offload_video_to_cpu=True,offload_state_to_cpu=True)
            for tr,(seed,row) in supported:
                cancel();predictor.reset_state(state);seen={}
                predictor.add_new_mask(inference_state=state,frame_idx=seed,obj_id=1,mask=row['mask'])
                for backwards in (True,False):
                    for t,_,logits in predictor.propagate_in_video(state,start_frame_idx=seed,reverse=backwards):
                        cancel();mask=(logits[0,0]>0).cpu().numpy().astype('uint8')
                        ys,xs=np.nonzero(mask)
                        if len(xs)<max(.008*mask.size,.12*row['area']):continue
                        color=np.median(images[t][ys[::7],xs[::7]],axis=0)[::-1]
                        if np.mean(abs(color-row['color']))>63:continue
                        seen[t]=dict(mask=mask,score=row['score'],area=len(xs),color=color,
                                     box=np.array([xs.min(),ys.min(),xs.max(),ys.max()]))
                refined.append(seen)
        # Fragments that propagated onto the same item give it one animation track.
        kept=[]
        for seen in sorted(refined,key=len,reverse=True):
            if not seen:continue
            duplicate=False
            for other in kept:
                ts=sorted(set(seen)&set(other))
                if len(ts)<3:continue
                overlapping=[np.logical_and(seen[t]['mask'],other[t]['mask']).sum()/min(seen[t]['area'],other[t]['area'])>.70 for t in ts[::3]]
                if np.mean(overlapping)>.66:duplicate=True;break
            if not duplicate:kept.append(seen)
        return [sorted(s.items()) for s in kept] or tracks
    except (ImportError,OSError,RuntimeError,ValueError):
        cancel()
        return tracks


def detect(folder, shot, model, fps, cancel, *, contact_samples=None):
    import cv2
    n=shot['end']-shot['first']
    if n<4:return
    cap=cv2.VideoCapture(str(folder/'input.mp4'))
    def read_frame(t):
        cap.set(cv2.CAP_PROP_POS_FRAMES,int(t))
        ok,im=cap.read()
        if not ok:return None
        h,w=im.shape[:2]
        return cv2.resize(im,(512,max(64,round(512*h/w))),interpolation=cv2.INTER_AREA)
    try:
        samples=np.unique(np.linspace(0,n-1,min(9,n),dtype=int))
        picks={}
        for t in samples:
            cancel();image=read_frame(t)
            if image is None:return
            boxes=contact_samples.setdefault(int(t),[]) if contact_samples is not None else None
            picks[t]=_candidates(model,image,contacts=boxes)
        supported=sum(any(r['score']>.14 for r in rr) for rr in picks.values())
        if supported<max(3,len(samples)*.54):return
        items=[]
        for start in range(0,n,120):
            frames=[];images=[]
            cap.set(cv2.CAP_PROP_POS_FRAMES,start)
            for t in range(start,min(n,start+120)):
                cancel()
                ok,image=cap.read()
                if not ok:return
                h,w=image.shape[:2]
                image=cv2.resize(image,(512,max(64,round(512*h/w))),interpolation=cv2.INTER_AREA)
                rows=picks[t] if t in picks else _candidates(model,image)
                frames.append(rows);images.append(image)
            for row in _window(folder,frames,images,fps,cancel):
                row['start']+=start
                row['end']+=start
                items.append(row)
    finally:cap.release()
    cover=np.zeros(n,bool)
    for item in items:cover[item['start']:item['end']]=True
    if cover.mean()>=.85:return items


def _recover_entrances(original, tracks, images, fps):
    """Keep a late, distinctly coloured shoe that propagation merged into a planted one."""
    import cv2
    if len(tracks) not in (1,2) or not images:
        return tracks
    n=len(images)
    fixed=[dict(tr) for tr in tracks if len(tr)>=.77*n]
    if len(fixed)!=len(tracks):return tracks
    h,w=images[0].shape[:2]
    for tr in original:
        start,end=tr[0][0],tr[-1][0]
        if (len(tr)<max(4,round(.18*fps)) or len(tr)<.72*(end-start+1) or
                start<.22*n or end<n-1-round(.1*fps) or max(r['score'] for _,r in tr)<.23):
            continue
        color=np.median([a['color'] for _,a in tr],axis=0)
        if any(np.mean(abs(color-np.median([r['color'] for r in rows.values()],axis=0)))<76
               for rows in fixed):continue
        if not any(r['box'][0]<.06*w or r['box'][2]>.94*w for _,r in tr):continue
        # Require real occlusion of an earlier silhouette, not a third shoe walking past.
        back=max(0,start-round(.44*fps))
        planted=[rows[back] for rows in fixed if back in rows]
        if not planted:continue
        def overlap(row,mask):
            return np.logical_and(row['mask'],mask).sum()/max(1,row['area'])
        touched=max(planted,key=lambda row:np.median([overlap(row,r['mask']) for _,r in tr]))
        if np.median([overlap(touched,a['mask']) for _,a in tr])<.12:continue
        # The shoe can be blurred before the detector locks. Recover the approach
        # only from connected pixels entering from the same edge, up to 1/3 s.
        base=np.median(images[max(0,back-2):back+1],axis=0).astype(np.float32)
        left=np.median([a['box'][0]+a['box'][2] for _,a in tr])<w
        extra=[]
        for t in range(start-1,max(-1,start-1-round(.32*fps)),-1):
            image=images[t].astype(np.float32)
            diff=np.mean(abs(image-base),axis=2)
            match=np.mean(abs(image[:,:,::-1]-color),axis=2)
            mask=cv2.morphologyEx(((diff>38)&(match<60)).astype('uint8'),cv2.MORPH_CLOSE,np.ones((7,7),'uint8'))
            _,lab,stats,_=cv2.connectedComponentsWithStats(mask)
            ids=[i for i,(x,y,bw,bh,area) in enumerate(stats) if i and area>.018*w*h
                 and (x<.10*w if left else x+bw>.90*w) and bw>.12*w and y+bh>.2*h]
            if not ids:break
            k=max(ids,key=lambda i:stats[i,4])
            x,y,bw,bh,area=stats[k]
            extra.append((t,dict(box=np.array([x,y,x+bw-1,y+bh-1]),mask=(lab==k).astype('uint8'),
                                area=int(area),score=.09,color=color)))
        # A propagation fragment producing only an edge artefact is insufficient.
        if extra and any(overlap(touched,r['mask'])>.10 for _,r in extra):
            return [*tracks,list(reversed(extra))+tr]
    return tracks


def _window(folder,frames,images,fps,cancel):
    items=[]
    original=_tracks(frames,fps)
    tracks=_propagate(original,images,folder,fps,cancel)
    masks_by_frame={}
    if tracks is not original:
        tracks=_recover_entrances(original,tracks,images,fps)
        for run in tracks:
            for frame,row in run:
                masks_by_frame.setdefault(frame,[]).append(row)
    for track in tracks:
        if len(track)<max(4,round(.22*fps)) or max(r['score'] for _,r in track)<.14:continue
        start,end=track[0][0],track[-1][0]
        if masks_by_frame:
            track=_foreground_track(track,frames,fps,masks_by_frame)
        times=np.array([t for t,_ in track])
        contours=np.array([_outline(r['mask']) for _,r in track])
        ticks=np.arange(start,end+1)
        filled=np.stack([np.interp(ticks,times,col) for col in contours.reshape(len(times),-1).T],axis=1).reshape(-1,32,2)
        if len(filled)>2:
            median=np.median(np.stack([filled[:-2],filled[1:-1],filled[2:]]),axis=0)
            filled[1:-1]=.60*filled[1:-1]+.40*median
        items.append(dict(start=int(start),end=int(end+1),color=np.median([r['color'] for _,r in track],axis=0).tolist(),
                          contours=filled.round(5).tolist(),samples=len(times)))
    return items


def _foreground_track(track, frames, fps, masks_by_frame):
    """Reject a propagated mask that repeatedly absorbs background around a measured shoe."""
    first,last=track[0][0],track[-1][0]
    color=np.median([r['color'] for _,r in track],axis=0)
    anchors=[]
    previous=None
    for t, propagated in track:
        choices=[]
        for observed in frames[t]:
            ratio=observed['area']/max(1,propagated['area'])
            distance=float(np.mean(abs(color-observed['color'])))
            if observed['score']<.09 or distance>=49 or not .06<ratio<.49:
                continue
            covered=np.count_nonzero(propagated['mask'] & observed['mask'])/observed['area']
            if covered<=.79:
                continue
            # A small shoe crossing a larger one must keep its own track.
            if any(other is not propagated and other['area']<.7*propagated['area']
                   and np.count_nonzero(other['mask'] & observed['mask'])>.70*observed['area']
                   for other in masks_by_frame[t]):
                continue
            score=observed['score']-.005*distance
            if previous is not None:
                length=max(1,np.linalg.norm(previous[2:]-previous[:2]))
                score-=.40*np.linalg.norm(observed['box']-previous)/length
            choices.append((score,observed))
        if choices:
            row=max(choices,key=lambda pair:pair[0])[1]
            anchors.append((t,row))
            previous=row['box']
    if (len(anchors)<max(8,.65*(last-first+1)) or sum(r['score']>.33 for _,r in anchors)<3
            or anchors[0][0]>first+2 or anchors[-1][0]<last-2
            or max(np.diff([t for t,_ in anchors]))>max(2,round(fps/3))):
        return track
    return anchors


def _isolated_legs(shot, rows, points):
    """Only a single cropped subject can yield to a two-foot support fit."""
    actors=shot['actors']
    if not actors:
        return True
    if (len(actors)!=1 or len(rows)!=1 or points is None or len(points)<9
            or shot.get('contact_groups') or shot.get('held_props')
            or actors[0].get('support') or actors[0].get('hand_supports')):
        return False
    actor=actors[0]
    if actor.get('schematic'):
        # A provisional full-body fit must not veto measured feet. Only allow
        # one cropped subject with an unambiguous link to the detector row.
        evidence=shot.get('partial_report') or {}
        if (not actor.get('complete_partial') or not actor.get('unrefined_data')
                or evidence.get('mode')!='moving lower-body insert'
                or len(evidence.get('color_ids',()))!=1
                or str(evidence['color_ids'][0])!=str(actor.get('color_id'))
                or rows[0].get('person_id') is None
                or list(map(str,actor.get('source_person_ids',())))!=[str(rows[0]['person_id'])]):
            return False
    if points.ndim!=3 or points.shape[1]<17 or points.shape[2]<3:
        return False
    confident=np.isfinite(points[:,:,:3]).all(2) & (points[:,:,2]>.4)
    torso=confident[:,5:7].all(1)
    head=confident[:,:5].sum(1)>=2
    return bool(np.mean(confident[:,15:17].any(1))>=.45 and
                np.mean(confident[:,13:15].any(1))>=.25 and
                np.mean(torso)<.2 and np.mean(head)<.1)


def refine(data, cancel, retake=None):
    import json
    model=None
    for shot in data['shots']:
        if retake and str(shot['id'])!=str(retake):continue
        actors=shot['actors'];n=shot['end']-shot['first']
        if n<4 or len(actors)>3 or shot.get('hand_detail'):continue
        folder=Path(shot['camera']).parent.parent
        people=folder/'people-result.json'
        summary=json.loads(people.read_text('utf8')) if people.is_file() else {}
        rows=summary.get('results',[])
        supported=False
        k=None
        for row in rows:
            archive=Path(row.get('review_data_path',''))/'projection-data.npz'
            if archive.is_file():
                with np.load(archive,allow_pickle=False) as raw:k=raw['keypoints']
                upper=(k[:,:11,2]>.50).sum(1)>=3
                if upper.sum()>max(3,.21*n*summary.get('fps',30)/data['fps']):supported=True;break
        if supported:continue
        if model is None:
            model=_model()
            if model is None:return
        # A near shoe is a different cue from repeated two-foot contacts.
        # A pair of tracked ankles may produce a nominal body without any
        # observed head or shoulders. Keep the source track and its identity.
        contacts={} if (_isolated_legs(shot,rows,k) and not retake and data.get('block_model')=='REFERENCE'
                        and data.get('motion_profile')=='SIMPLIFIED' and not any(data.get('cast_signature',()))
                        and not any(shot.get(k) for k in ('detail_proxy','partials','detail_view',
                                                         'hand_detail','vehicle_view','footwear_detail'))) else None
        found=detect(folder,shot,model,data['fps'],cancel,contact_samples=contacts)
        if contacts and (not found or actors):
            if __package__:
                from . import previs_foot_contacts
            else:
                import previs_foot_contacts
            def observe(image):
                boxes=[]
                _candidates(model,image,contacts=boxes)
                return boxes
            contact_plan=previs_foot_contacts.measure(folder/'input.mp4',n,data['fps'],contacts,observe,cancel)
            if contact_plan:
                found=contact_plan
                shot['foot_contact_mode']=found['kind']
                shot['foot_contact_events']=(found.get('flights',[]) if found['kind']=='paired_jump' else
                                              [row[:2] for row in found.get('stations',[])])
                shot['limitations']=[note for note in shot.get('limitations',[])
                                     if note!='no reliable full-body track; camera only']
                shot['limitations'].append('落脚按局部观测定位，画外姿态与身份待确认')
        if found:
            target=folder/'footwear-observations.json'
            target.write_text(json.dumps(found,separators=(',',':')),'utf8')
            shot['footwear_detail']=str(target)
