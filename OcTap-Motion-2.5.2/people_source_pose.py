"""Measure difficult full-frame tracks before 3D recovery, using local ViTPose."""
from pathlib import Path
import gc
import numpy as np

if __package__:
    from .compute_devices import optional_bf16_resources, optional_cuda_failure
else:
    from compute_devices import optional_bf16_resources, optional_cuda_failure


def open_extractor(runtime, *, resources=None):
    import torch
    from interaction_runtime import pose_model, POSE_SHA256
    from storage import file_hash
    path=pose_model(runtime)
    if path is None:return None,'unavailable'
    try:
        reason,device=optional_bf16_resources(torch,4,skip_total_gib=6)
        if resources is not None:resources.update(device)
        if reason:return None,reason
        if file_hash(path)!=POSE_SHA256:raise ValueError('完整姿态模型校验失败')
        from gvhmr.utils.preproc.vitpose import VitPoseExtractor
        return VitPoseExtractor(ckpt_path=str(path),batch_size=1,tqdm_leave=False),'measured'
    except RuntimeError as error:
        reason=optional_cuda_failure(error)
        if not reason:raise
    gc.collect();torch.cuda.empty_cache()
    return None,reason


def measure(model, image, box):
    import torch
    from gvhmr.utils.geo.hmr_cam import get_bbx_xys_from_xyxy
    from gvhmr.utils.preproc.vitfeat_extractor import get_batch
    xy=get_bbx_xys_from_xyxy(torch.tensor([box],dtype=torch.float32),base_enlarge=1.2)
    imgs,info=get_batch(image[None,...,::-1].copy(),xy,img_ds=1,path_type='np')
    measured=model.extract(imgs,info,img_ds=1).cpu().numpy()[0]
    measured[:,2]=np.clip(measured[:,2],0,1)
    return measured


def rival_majority(measured, rivals):
    trusted=measured[(measured[:,2]>=.65)&np.isfinite(measured).all(1),:2]
    return any(np.count_nonzero(((trusted>=box[:2])&(trusted<=box[2:])).all(1))*2>len(trusted)
               for box in rivals)


def rival_boxes(history, origins):
    return [row['box'] for row in history if str(row['id']) not in origins
            and row['confidence']>=.50 and row.get('recovery')!='source_mask_continuation']


def pose_evidence(measured, rivals, directly_observed):
    # A box interpolated across an occlusion can contain the other person.
    # Keep the raw diagnostic, but do not feed those joints into 3D inference.
    overlaps_rival = rival_majority(measured, rivals)
    return (None if overlaps_rival and not directly_observed else measured), overlaps_rival


def collect(video, people, runtime, cancel, *, history=None, policy='DEDUP', clock=None):
    import cv2
    import torch
    import time
    if __package__:
        from . import people_pose_sampling as sampling
        from .interaction_runtime import POSE_SHA256
    else:
        import people_pose_sampling as sampling
        from interaction_runtime import POSE_SHA256
    started=time.monotonic()
    selected=[p for p in people if not p.get('role_type')]
    if not selected:return dict(state='unavailable')
    resources={}
    fallback=dict(model='vitpose_h',fallback='existing_body_pipeline',resources=resources)
    model,state=open_extractor(runtime,resources=resources)
    if model is None:return dict(state=state,**fallback)
    cap=cv2.VideoCapture(str(video));count=int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    boxes={p['id']:{} for p in selected}
    own={p['id']:set(map(str,p.get('source_ids',[p['id']]))) for p in selected}
    for p in selected:
        for run in p['runs']:
            observed=run.get('observed',())
            boxes[p['id']].update((run['first']+i,(box, i>=len(observed) or bool(observed[i])))
                                  for i,box in enumerate(run['boxes']))
    try:
        arrays,collisions,withheld,stats=sampling.sample(
            cap,count,boxes,own,history,clock,policy,lambda image,box:measure(model,image,box),
            pose_evidence,rival_boxes,cancel)
        for person in selected:
            path=Path(video).parent/f"person-{person['id']}-source-pose.npz"
            sampling.save(path,*arrays[person['id']],clock)
            person.update(pose_observations=str(path),pose_source='vitpose_h_full_frame')
        return dict(state='measured',model='vitpose_h',resources=resources,tracks=len(selected),exposures=sum(len(v) for v in boxes.values()),
                    policy=policy,algorithm=sampling.POLICY,model_sha256=POSE_SHA256,by_track=stats,
                    inferred_person_frames=sum(v.get('inferred',0) for v in stats.values()),
                    elapsed_s=round(time.monotonic()-started,3),
                    worker_peak_allocated_bytes=int(torch.cuda.max_memory_allocated()) if torch.cuda.is_available() else None,
                    rival_joint_frames=collisions if history is not None else None,
                    rival_joint_frame_count=len({f for frames in collisions.values() for f in frames}) if history is not None else None,
                    rival_joint_withheld=withheld if history is not None else None)
    except RuntimeError as error:
        reason=optional_cuda_failure(error)
        if not reason:raise
        return dict(state=reason,**fallback)
    finally:
        cap.release();del model;gc.collect();torch.cuda.empty_cache()


def _opening(lines, box):
    """Find a sill at the body's lower edge, two side jambs and a common lintel."""
    x1,y1,x2,y2=box
    w,h=x2-x1,y2-y1
    xa,ya,xb,yb=lines.T
    left,right=np.minimum(xa,xb),np.maximum(xa,xb)
    top,bottom=np.minimum(ya,yb),np.maximum(ya,yb)
    horizontal=(bottom-top)<=.055*(right-left)
    vertical=(right-left)<=.055*(bottom-top)
    y=(ya+yb)*.5
    sill=horizontal & (np.abs(y-y2)<=max(2,.055*h)) & (np.minimum(right,x2)-np.maximum(left,x1)>=.66*w)
    lintels=np.flatnonzero(horizontal & (right-left>=1.65*w) & (right-left<=4.8*w) &
            (left<x1) & (right>x2) & (y<y1-.22*h) & (y>y1-2.4*h))
    if not sill.any():return None
    for i in sorted(lintels,key=lambda i:right[i]-left[i],reverse=True):
        height=y2-y[i];width=right[i]-left[i]
        sides=vertical & (np.minimum(bottom,y2)-np.maximum(top,y[i])>=.29*height)
        mid=(xa+xb)*.5
        if all(np.any(sides & (np.abs(mid-edge)<=max(3,.065*width))) for edge in (left[i],right[i])):
            return np.array([left[i],y[i],right[i],y[np.flatnonzero(sill)[np.argmin(abs(y[sill]-y2))]]])
    return None


def _registered_opening(images, boxes, cancel):
    import cv2
    detector=cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD)
    # Use a genuine measured exposure with both jambs present. People's boxes
    # can cover the boundary on other frames; never fill in a missing jamb.
    anchor=None
    for i,(image,box) in enumerate(zip(images,boxes)):
        cancel()
        rows=detector.detect(image)[0]
        if rows is not None:
            anchor=_opening(rows[:,0],box)
            if anchor is not None:break
    if anchor is None:return None
    left,top,right,sill=anchor
    w,h=right-left,sill-top
    x0=max(0,int(left-.09*w));x1=min(image.shape[1],int(right+.09*w))
    y0=max(0,int(top-.09*h));y1=min(image.shape[0],int(top+.15*h))
    template=image[y0:y1,x0:x1]
    if min(template.shape)<8 or template.std()<10:return None
    offsets=[];agreement=[];qualities=[]
    for frame,box in zip(images,boxes):
        cancel()
        # Match structural pixels above the body, independently of tracked heads.
        search=frame[max(0,int(y0-.45*h)):min(frame.shape[0],int(y1+.45*h))]
        if search.shape[0]<template.shape[0]:return None
        corr=cv2.matchTemplate(search,template,cv2.TM_CCOEFF_NORMED)
        _,score,_,point=cv2.minMaxLoc(corr)
        # Near-identical repeating windows do not establish the camera's translation.
        margin=max(4,round(.15*w))
        corr[:,max(0,point[0]-margin):point[0]+margin+1]=-1
        if score-float(corr.max())<.05:return None
        dx=point[0]-x0;dy=point[1]+max(0,int(y0-.45*h))-y0
        if score<.85 or box[0]<left+dx-.025*w or box[2]>right+dx+.025*w:return None
        if box[1]<top+dy:return None
        agreement.append(abs(box[3]-(sill+dy)))
        offsets.append([dx,dy]);qualities.append(score)
    if np.percentile(agreement,90)>max(2,.045*np.median(boxes[:,3]-boxes[:,1])):return None
    return (np.asarray(offsets),dict(anchor_index=i,rect=[round(float(value),2) for value in anchor],
        minimum_lintel_ncc=round(min(qualities),3),sill_error_p90_px=round(float(np.percentile(agreement,90)),3)))


def _reflection_motion(candidate, peers, frames, offsets, box_width):
    # The common translation is measured on the lintel. A pan moving every
    # head in the same direction is not evidence of a repeated actor.
    target=candidate-offsets
    diff=np.diff(frames)==1
    if diff.sum()<10:return None
    axis=int(np.argmax(np.ptp(target,axis=0)))
    y=target[:,axis];dy=np.diff(y)[diff]
    if np.ptp(y)<.6*box_width or dy.std()<.025*box_width:return None
    comparisons=[]
    for track,centres in peers.items():
        x=(centres-offsets)[:,axis];dx=np.diff(x)[diff]
        if np.ptp(x)<.30*box_width or dx.std()<.02*box_width:return None
        slope,bias=np.polyfit(x,y,1)
        comparisons.append(dict(track=track,position_r=float(np.corrcoef(x,y)[0,1]),
            velocity_r=float(np.corrcoef(dx,dy)[0,1]),scale=float(slope),
            error_p90_px=float(np.percentile(abs(y-(slope*x+bias)),90))))
    comparisons.sort(key=lambda row:row['velocity_r'],reverse=True)
    best,second=comparisons[:2]
    if (best['position_r']<.95 or best['velocity_r']<.83 or second['velocity_r']>.35
            or not .15<best['scale']<.95 or best['error_p90_px']>.10*box_width):return None
    ref=(peers[best['track']]-offsets)[:,axis]
    errors=[]
    for phase in (0,1):
        train=(frames%2)==phase
        if min(train.sum(),(~train).sum())<4 or np.ptp(ref[train])<.4*box_width:return None
        slope,bias=np.polyfit(ref[train],y[train],1)
        errors.extend(abs(y[~train]-(slope*ref[~train]+bias)))
    heldout=float(np.percentile(errors,90))
    if heldout>.12*box_width:return None
    return dict(paired_track=best['track'],heldout_error_p90_px=heldout,motion_axis='xy'[axis],consecutive_pairs=int(diff.sum()),
                comparisons=comparisons)


def confirmed_reflections(prepared,people,decoded_source_frames,cancel):
    """Return evidence for small repeated upper bodies confined to a measured opening."""
    import cv2
    mapping=np.asarray(decoded_source_frames)
    if len(people)<3 or mapping.ndim!=1 or not len(mapping) or mapping.dtype.kind not in 'iu':return {}
    if np.any(mapping<0) or np.any(mapping[1:]<mapping[:-1]):return {}
    tracks={};prepared=Path(prepared)
    for person in people:
        cancel()
        key=str(person['id'])
        if (not key.isdecimal() or person.get('pose_source')!='vitpose_h_full_frame'
                or person.get('role_type') or person.get('mask_recovered') or person.get('dark_gap_confirmed')
                or len(person.get('source_ids',[key]))!=1):continue
        path=prepared.parent/f'person-{key}-source-pose.npz'
        if path.resolve()!=Path(person.get('pose_observations') or '').resolve():continue
        try:
            with np.load(path,allow_pickle=False) as archive:pose=archive['keypoints']
        except (OSError,KeyError,ValueError,EOFError):continue
        if pose.shape!=(len(mapping),17,3):continue
        boxes={}
        for run in person.get('runs',[]):
            for i,(box,seen) in enumerate(zip(run['boxes'],run.get('observed',[])),run['first']):
                if seen and 0<=i<len(mapping) and np.isfinite(box).all():boxes[i]=np.asarray(box,dtype=float)
        if boxes:tracks[key]=(boxes,pose)
    if len(tracks)<3:return {}
    cap=cv2.VideoCapture(str(prepared))
    try:
        width=cap.get(cv2.CAP_PROP_FRAME_WIDTH);height=cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
        if min(width,height)<64 or int(cap.get(cv2.CAP_PROP_FRAME_COUNT))!=len(mapping):return {}
        scale=min(1.,720/max(width,height));confirmed={}
        for key,(seen,pose) in tracks.items():
            cancel()
            # A single prepared repeat contributes one source exposure.
            index={}
            for i in sorted(seen):index.setdefault(int(mapping[i]),i)
            if not 12<=len(index)<=60:continue
            ids=np.array(list(index.values()));frames=np.array(list(index))
            boxes=np.stack([seen[i] for i in ids]);wh=boxes[:,2:]-boxes[:,:2]
            if np.any(boxes[:,:2]<.015*np.array([width,height])) or np.any(boxes[:,2:]>.985*np.array([width,height])):continue
            if np.any(wh<8) or np.max(wh[:,1])>.30*height or np.max(wh[:,0])>.24*width:continue
            if (not np.isfinite(pose[ids]).all() or (pose[ids,11:17,2]>=.65).any()
                    or (pose[ids,3:5,2]<.55).any()):continue
            # For a fair rival comparison both larger independent bodies must be
            # directly observed on the same source exposures, with upper and lower evidence.
            peers={}
            for other,(peer_boxes,joints) in tracks.items():
                if other==key or not all(i in peer_boxes for i in ids):continue
                b=np.stack([peer_boxes[i] for i in ids])
                if np.median((b[:,3]-b[:,1])/wh[:,1])<2:continue
                p=joints[ids]
                if (not np.isfinite(p).all() or (p[:,3:5,2]<.55).any()
                        or np.mean((p[:,13:17,2]>=.65).any(1))<.8):continue
                peers[other]=p[:,3:5,:2].mean(axis=1)*scale
            if len(peers)<2:continue
            # An overlapping, unmeasured third party leaves the source identity ambiguous.
            if any(str(person['id']) not in {key,*peers} and
                   np.any((ids>=person.get('first',0)) & (ids<person.get('end',len(mapping)))) for person in people):continue
            images=[]
            previous=None
            for i in ids:
                cancel()
                if i!=previous:cap.set(cv2.CAP_PROP_POS_FRAMES,int(i))
                ok,image=cap.read();previous=i+1
                if not ok:break
                gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
                if scale<1:gray=cv2.resize(gray,None,fx=scale,fy=scale,interpolation=cv2.INTER_AREA)
                images.append(gray)
            if len(images)!=len(ids):continue
            registered=_registered_opening(images,boxes*scale,cancel)
            if registered is None:continue
            offsets,opening=registered
            motion=_reflection_motion(pose[ids,3:5,:2].mean(axis=1)*scale,peers,frames,offsets,np.median(wh[:,0])*scale)
            if motion:
                matched=tracks[motion['paired_track']][1][ids]
                target_width=np.linalg.norm(pose[ids,3,:2]-pose[ids,4,:2],axis=1)
                peer_width=np.linalg.norm(matched[:,3,:2]-matched[:,4,:2],axis=1)
                if min(target_width.min(),peer_width.min())*scale<3:continue
                width_ratio=target_width/peer_width
                if not .2<np.median(width_ratio)<.82 or np.percentile(width_ratio,80)>.90:continue
                motion['ear_span_ratio']=round(float(np.median(width_ratio)),3)
                opening['anchor_source_frame']=int(frames[opening.pop('anchor_index')])
                confirmed[key]=dict(method='opening_confined_correlated_upper_body',source_frames=frames.tolist(),
                    source_frame_base=0,image_scale=scale,trusted_lower_body_exposures=0,opening=opening,**motion)
        return confirmed
    finally:cap.release()

