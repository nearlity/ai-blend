"""Extend a known person's visible boundary with the bundled video segmenter."""
from pathlib import Path
from itertools import groupby
import gc
import sys
import tempfile
import numpy as np

if __package__:
    from .compute_devices import optional_bf16_resources, optional_cuda_failure
else:
    from compute_devices import optional_bf16_resources, optional_cuda_failure

def _continuity(box, mask, previous_box, previous_mask):
    height=max(1.,previous_box[3]-previous_box[1])
    top,bottom=box[[1,3]]-previous_box[[1,3]]
    if abs(top-bottom)>.42*height and abs(top)>2*abs(bottom)+4:
        return None
    scale=np.tile(np.maximum(1.,previous_box[2:]-previous_box[:2]),2)
    box_change=float(np.mean(abs(box-previous_box)/scale))
    overlap=np.count_nonzero(mask & previous_mask)/max(1,np.count_nonzero(mask | previous_mask))
    return box_change+1.-overlap


def _near_crop(box,rival):
    centre=(np.asarray(box[:2])+box[2:])*.5
    radius=.6*max(np.subtract(box[2:],box[:2]))
    return bool(((centre+radius)>rival[:2]).all() and ((centre-radius)<rival[2:]).all())


def _retains_cropped_mask(box, area, previous_box, previous_mask, width, height):
    if previous_box is None or area < .5*np.count_nonzero(previous_mask):
        return False
    # A body leaving the image can keep less of its seed mask while its visible
    # portion still follows the immediately adjacent mask into the same border.
    left = max(box[0], previous_box[0]) <= 2
    top = max(box[1], previous_box[1]) <= 2
    right = min(box[2], previous_box[2]) >= width-3
    bottom = min(box[3], previous_box[3]) >= height-3
    return left or top or right or bottom


def _seed_priorities(options):
    """Keep one well-supported seed across each contiguous missing span."""
    priorities={}
    for _,span in groupby(enumerate(sorted(options)),key=lambda item:item[1]-item[0]):
        frames=[f for _,f in span]
        losses={}
        for frame in frames:
            for row in options[frame]:
                losses.setdefault(row['attempt'],[]).append(row['loss'])
        order=sorted(losses,key=lambda attempt:(-len(losses[attempt]),np.median(losses[attempt]),attempt))
        ranking={attempt:i for i,attempt in enumerate(order)}
        priorities.update((frame,ranking) for frame in frames)
    return priorities


def _bounded_detector_gaps(owned, options, fps):
    """Defer a short tracker handoff with two reliable endpoints to the existing bridge."""
    gaps={}
    for _,span in groupby(enumerate(sorted(options)),key=lambda item:item[1]-item[0]):
        frames=[f for _,f in span]
        if not 6<=len(frames)<=round(fps):
            continue
        start,end=frames[0],frames[-1]+1
        before,after=owned.get(start-1),owned.get(end)
        if not before or not after or before.get('recovery') or after.get('recovery') or before['id']==after['id']:
            continue
        first_box,last_box=np.asarray(before['box']),np.asarray(after['box'])
        first_size,last_size=first_box[2:]-first_box[:2],last_box[2:]-last_box[:2]
        area=np.prod(last_size)/max(1.,np.prod(first_size))
        distance=np.linalg.norm((first_box[:2]+first_box[2:]-last_box[:2]-last_box[2:])*.5)
        if not .67<=area<=1.5 or distance>.42*max(np.linalg.norm(first_size),np.linalg.norm(last_size)):
            continue
        supports=[]
        for endpoint,other in ((range(start-5,start),before),(range(end,end+5),after)):
            supports.append(sum(row['confidence']>=.45 and row['id']==other['id'] and not row.get('recovery')
                                for frame in endpoint if (row:=owned.get(frame)) is not None))
        if min(supports)>=2:
            gaps.update((frame,(start,end)) for frame in frames)
    return gaps


def _verified_prefix(owned, first, fps):
    """Keep a short, source-detected entry as a second seed for a known actor."""
    anchors = [(f, row) for f, row in sorted(owned.items()) if first <= f < first+round(.25*fps)
               and not row.get('recovery') and row['confidence'] >= .50]
    if not anchors:
        return None
    _, anchor = anchors[0]
    anchor_boxes = [row['box'] for _, row in anchors if row['id'] == anchor['id']]
    box = np.median(anchor_boxes[:3], axis=0)
    early = [f for f, row in sorted(owned.items()) if first-round(2.5*fps) <= f < first
             and row['id'] == anchor['id'] and not row.get('recovery') and row['confidence'] >= .50]
    clusters = np.split(early, np.flatnonzero(np.diff(early)>round(.20*fps))+1)
    min_count = max(5, round(.25*fps))
    for cluster in reversed(clusters):
        if len(cluster) < min_count:
            continue
        exit_box = np.median([owned[f]['box'] for f in cluster[-3:]],axis=0)
        span = np.maximum(box[2:]-box[:2], exit_box[2:]-exit_box[:2])
        distance = np.linalg.norm((box[:2]+box[2:]-exit_box[:2]-exit_box[2:])*.5)
        ratio = np.prod(exit_box[2:]-exit_box[:2])/max(1., np.prod(box[2:]-box[:2]))
        if .65 <= ratio <= 1.55 and distance <= .42*np.linalg.norm(span):
            return dict(first=int(cluster[0]), end=int(cluster[-1])+1)
    return None


def _the_same_pose(points,rival,box):
    shared=(points[:,2]>=.65)&(rival[:,2]>=.65)&np.isfinite(points).all(1)&np.isfinite(rival).all(1)
    if shared.sum()<4:
        return True
    distance=np.linalg.norm(points[shared,:2]-rival[shared,:2],axis=1)
    return bool(np.median(distance)<=max(12.,.09*np.linalg.norm(np.subtract(box[2:],box[:2]))))


def _select(candidates, rivals, model, read_image, priority=None, *, pose_skip=None):
    if __package__:
        from .people_source_pose import measure, rival_majority
    else:
        from people_source_pose import measure, rival_majority
    image=None
    rivals_measured={}
    priority=priority or {}
    for row in sorted(candidates,key=lambda item:(priority.get(item['attempt'],0),item['loss'],item['attempt'])):
        close=[box for box in rivals if _near_crop(row['box'],box)]
        row['pose_check']='not_needed'
        if close:
            row['pose_check']='unavailable'
            if pose_skip:
                row['pose_check']=pose_skip
                continue
            if model is not None:
                if image is None:
                    image=read_image()
                points=measure(model,image,row['box'])
                matching=[box for box in close if rival_majority(points,[box])]
                for box in matching:
                    key=tuple(box)
                    if key not in rivals_measured:
                        rivals_measured[key]=measure(model,image,box)
                if any(_the_same_pose(points,rivals_measured[tuple(box)],box) for box in matching):
                    row['pose_check']='rival'
                    continue
                row['pose_check']='distinct_pose' if matching else 'retained'
        return row
    return None


def open_video_predictor(torch, *, cancel=lambda: None, image_size=None):
    """Load the existing, verified local SAM2 video model without downloading resources."""
    if __package__:
        from . import interaction_runtime
        from .storage import file_hash
    else:
        import interaction_runtime
        from storage import file_hash
    reason, resources = optional_bf16_resources(torch, 3)
    if reason:
        return None, reason, resources
    try:
        component = interaction_runtime.locate()
    except FileNotFoundError:
        return None, 'unavailable', resources
    cancel()
    checkpoint = component/'models/sam2.pt'
    if file_hash(checkpoint) != interaction_runtime.validate_manifest(component)['files']['models/sam2.pt']['sha256']:
        raise ValueError('人物连续性模型校验失败')
    cancel()
    for name in ('deps', 'deps-warp', 'sam2'):
        path = str(component/name)
        if path not in sys.path:
            sys.path.insert(0, path)
    from sam2.build_sam import build_sam2_video_predictor
    overrides = ['++model.fill_hole_area=0']
    if image_size is not None:
        overrides.append(f'++model.image_size={image_size}')
    predictor = build_sam2_video_predictor('configs/sam2.1/sam2.1_hiera_b+.yaml', str(checkpoint),
        device='cuda', hydra_overrides_extra=overrides)
    predictor.fill_hole_area = 0
    return predictor, None, resources


def supplement(video, people, history, cancel, *, runtime):
    import cv2
    import torch
    from person_tracking import visible_runs
    from people_source_pose import open_extractor, rival_boxes
    if any(p.get('role_type') for p in people):
        return dict(state='not_needed')
    def skipped(reason):
        return dict(state=reason,extensions=[],attempts=attempts,resources=resources,
                    fallback='keep_detected_tracks')

    resources={};attempts=[]
    if not torch.cuda.is_available():
        reason,resources=optional_bf16_resources(torch,3)
        return skipped(reason)
    predictor=None;report=[];count=len(history)
    cap=cv2.VideoCapture(str(video))
    width,height=[int(cap.get(k)) for k in (cv2.CAP_PROP_FRAME_WIDTH,cv2.CAP_PROP_FRAME_HEIGHT)]
    fps=cap.get(cv2.CAP_PROP_FPS) or 30.
    archive=Path(video).parent/'mask-continuation'
    pending=[]
    try:
        for person in sorted(people,key=lambda item:(item['first'],int(item['id']))):
            cancel()
            origins=set(map(int,person.get('source_ids',[person['id']])))
            owned={f:row for f,rows in enumerate(history) for row in rows if int(row['id']) in origins}
            own={frame:row['box'] for frame,row in owned.items()}
            additions={}
            runs=sorted(person['runs'],key=lambda item:(item['first'],item['end']))
            first_run=runs[0]
            prefix=_verified_prefix(owned,first_run['first'],fps)
            for run in [*runs,*([prefix] if prefix else [])]:
                if run is prefix and any(f <= prefix['first']-round(.4*fps) for f in additions):
                    continue
                for reverse in (True,False):
                    boundary=run['first'] if reverse else run['end']-1
                    edge=range(boundary,min(run['end'],boundary+15)) if reverse else range(max(run['first'],boundary-14),boundary+1)
                    candidates=[(row['confidence'],f,row['box']) for f in edge for row in history[f] if int(row['id']) in origins]
                    if not candidates:continue
                    _,seed,box=max(candidates,key=lambda row:(row[0],-row[1],tuple(row[2])))
                    first=max(0,boundary-90) if reverse else seed
                    end=seed+1 if reverse else min(count,boundary+91)
                    if run is prefix:
                        first=max(first,first_run['first']-90)
                        end=min(end,first_run['end'])
                    if end-first<9 or max(np.subtract(box[2:],box[:2]))<.12*height:continue
                    needed=[f for f in range(first,end) if f not in own]
                    if len(needed)<6:continue
                    if predictor is None:
                        predictor,reason,resources=open_video_predictor(torch,cancel=cancel)
                        if reason:return skipped(reason)
                    with tempfile.TemporaryDirectory(prefix='person-boundary-',dir=Path(video).parent) as temporary:
                        folder=Path(temporary);cap.set(cv2.CAP_PROP_POS_FRAMES,first)
                        for f in range(first,end):
                            cancel();ok,image=cap.read()
                            if not ok:raise ValueError('人物连续性复查解码不完整')
                            ok,encoded=cv2.imencode('.jpg',image)
                            if not ok:raise ValueError('人物连续性图像准备失败')
                            encoded.tofile(str(folder/f'{f-first:05}.jpg'))
                        accepted=[];previous=None;previous_mask=None;seed_area=None
                        traced_frames=[];traced_masks=[];traced_outcomes=[]
                        attempt=len(attempts)
                        with (torch.random.fork_rng(devices=[torch.cuda.current_device()]),
                              torch.backends.cudnn.flags(benchmark=False,deterministic=True),
                              torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16)):
                            torch.random.default_generator.manual_seed(0)
                            torch.cuda.manual_seed(0)
                            state=predictor.init_state(str(folder),offload_video_to_cpu=True,offload_state_to_cpu=True)
                            predictor.add_new_points_or_box(state,box=np.asarray(box,dtype=np.float32),frame_idx=seed-first,obj_id=1)
                            for idx,_,logits in predictor.propagate_in_video(state,start_frame_idx=seed-first,reverse=reverse):
                                cancel();f=first+idx;mask=logits[0,0].cpu().numpy()>0;ys,xs=np.nonzero(mask)
                                traced_frames.append(f)
                                traced_masks.append(np.packbits(mask,axis=None))
                                traced_outcomes.append('small_mask')
                                if len(xs)<64:break
                                current=np.array([xs.min(),ys.min(),xs.max(),ys.max()])
                                if seed_area is None:seed_area=len(xs)
                                if len(xs)<96 or min(current[2:]-current[:2])<12:break
                                if len(xs)<.18*seed_area and not (run is prefix and _retains_cropped_mask(
                                        current,len(xs),previous,previous_mask,width,height)):
                                    break
                                loss=0.
                                if previous is not None:
                                    shift=np.linalg.norm((current[:2]+current[2:]-previous[:2]-previous[2:])/2)
                                    traced_outcomes[-1]='centre_jump'
                                    if shift>max(20.,.6*np.linalg.norm(previous[2:]-previous[:2])):break
                                    loss=_continuity(current,mask,previous,previous_mask)
                                    traced_outcomes[-1]='top_edge_jump'
                                    if f not in own and loss is None:break
                                previous,previous_mask=current,mask
                                if f in own:
                                    reference=np.asarray(own[f])
                                    overlap=np.maximum(0,np.minimum(current[2:],reference[2:])-np.maximum(current[:2],reference[:2])).prod()
                                    area=np.prod(reference[2:]-reference[:2])
                                    # A mask that has drifted off a known detection
                                    # cannot certify an unseen interval after it.
                                    traced_outcomes[-1]='anchor_disagreement'
                                    if overlap<.40*area or np.prod(current[2:]-current[:2])<.25*area:break
                                    traced_outcomes[-1]='anchor'
                                    continue
                                collision=False
                                for row in history[f]:
                                    if int(row['id']) in origins:continue
                                    a,b,c,d=np.rint(row['box']).astype(int)
                                    if mask[max(0,b):min(height,d),max(0,a):min(width,c)].sum()>.85*len(xs):
                                        collision=True;break
                                traced_outcomes[-1]='rival_mask'
                                if collision:break
                                traced_outcomes[-1]='candidate'
                                accepted.append((f,dict(box=current.tolist(),loss=round(loss,7),attempt=attempt)))
                        del state;gc.collect();torch.cuda.empty_cache()
                        archive.mkdir(exist_ok=True)
                        name=f'{attempt:03d}.npz'
                        np.savez_compressed(archive/name,frames=traced_frames,shape=(height,width),
                                            masks=traced_masks,outcomes=traced_outcomes)
                        attempts.append(dict(id=person['id'],seed=seed,reverse=reverse,
                                             first=first,end=end,mask_file=f'{archive.name}/{name}'))
                        if run is prefix:
                            attempts[-1]['boundary']='verified_short_prefix'
                        if len(accepted)>=6:
                            for f,row in accepted:
                                additions.setdefault(f,[]).append(row)
                            report.append(dict(id=person['id'],seed=seed,first=min(f for f,_ in accepted),
                                end=max(f for f,_ in accepted)+1,frames=len(accepted),method='source_mask_continuation'))
            if additions:
                pending.append((person,own,set(map(str,origins)),additions,_bounded_detector_gaps(owned,additions,fps)))
        if predictor is None:
            return dict(state='not_needed',reason='no_qualifying_gap',extensions=[],attempts=[])
        predictor=None;gc.collect();torch.cuda.empty_cache()
        needs_pose=any(_near_crop(item['box'],box) for _,_,origins,options,bridged in pending
                       for frame,candidates in options.items() if frame not in bridged for item in candidates
                       for box in rival_boxes(history[frame],origins))
        pose_resources={}
        model,pose_state=open_extractor(runtime,resources=pose_resources) if needs_pose else (None,'not_needed')
        pose_skip=pose_state if model is None and pose_state not in ('unavailable','not_needed') else None
        selections={}
        accepted_tracks=[]
        for person,own,origins,options,bridged in pending:
            additions={}
            decisions={}
            priorities=_seed_priorities(options)
            for frame,candidates in sorted(options.items()):
                cancel()
                if frame in bridged:
                    decisions[frame]=dict(candidates=candidates,selected=None,decision='detector_handoff_bridge',
                                          gap=bridged[frame])
                    continue
                def read_image():
                    cap.set(cv2.CAP_PROP_POS_FRAMES,frame)
                    ok,image=cap.read()
                    if not ok:raise ValueError('续接候选姿态复核解码不完整')
                    return image
                rivals=rival_boxes(history[frame],origins)
                choice=_select(candidates,rivals,model,read_image,priorities[frame],pose_skip=pose_skip)
                decisions[frame]=dict(candidates=candidates,selected=choice['attempt'] if choice else None)
                if choice:
                    additions[frame]=choice['box']
            selections[person['id']]=decisions
            if additions:
                own.update(additions)
                runs=visible_runs(own)
                if runs:
                    accepted_tracks.append((person,runs,len(own),additions))
        # Commit only after all GPU verification finishes. An optional model
        # failing mid-shot must leave the detector history intact.
        for person,runs,count_observed,additions in accepted_tracks:
            person.update(runs=runs,first=runs[0]['first'],end=runs[-1]['end'],observed_frames=count_observed,mask_recovered=True)
            for f,box in additions.items():
                history[f].append(dict(id=int(person['id']),box=box,confidence=.51,recovery='source_mask_continuation'))
        return dict(state='checked',extensions=report,attempts=attempts,pose_check=pose_state,selections=selections,
                    resources=resources,pose_resources=pose_resources,
                    accepted_frames=sum(len(additions) for _,_,_,additions in accepted_tracks))
    except RuntimeError as error:
        reason=optional_cuda_failure(error)
        if not reason:raise
        return skipped(reason)
    finally:
        cap.release();predictor=None;model=None;gc.collect();torch.cuda.empty_cache()
