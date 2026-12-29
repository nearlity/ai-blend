"""Recover visible background around tracked people using the bundled SAM2 model."""
import sys

import numpy as np

try:
    from . import interaction_runtime, previs_source_joints
    from .storage import file_hash
except ImportError:
    import interaction_runtime, previs_source_joints
    from storage import file_hash


def _predictor():
    import torch
    from importlib import import_module
    if not torch.cuda.is_available() or torch.cuda.mem_get_info()[0] < 3 * 1024**3:
        raise RuntimeError('分割显存不足，使用人物跟踪边界')
    root = interaction_runtime.locate()
    checkpoint = root/'models/sam2.pt'
    if file_hash(checkpoint) != interaction_runtime.validate_manifest(root)['files']['models/sam2.pt']['sha256']:
        raise ValueError('人物分割模型校验失败')
    for name in ('deps', 'deps-warp', 'sam2'):
        path = str(root/name)
        if path not in sys.path:
            sys.path.insert(0, path)
    make = import_module('sam2.build_sam').build_sam2
    predictor = import_module('sam2.sam2_image_predictor').SAM2ImagePredictor
    return predictor(make('configs/sam2.1/sam2.1_hiera_b+.yaml', str(checkpoint), device='cuda'))


def _outline(predictor, image, box, landmarks):
    import cv2
    h, w = image.shape[:2]
    left, top, right, bottom = box
    area = max(1, (right-left)*(bottom-top))
    points = landmarks[landmarks[:,2] > .52,:2]
    points = points[(points >= [left,top]).all(1) & (points <= [right,bottom]).all(1)]
    if len(points) < 3 or np.ptp(points,axis=0).max() < .12*max(right-left,bottom-top):
        return
    masks, scores, _ = predictor.predict(box=np.array(box), point_coords=points,
                                         point_labels=np.ones(len(points),dtype=int), multimask_output=True)
    for i in np.argsort(scores)[::-1]:
        mask = masks[i].astype('uint8')
        if scores[i] < .74 or not .16*area <= mask.sum() <= 1.25*area:
            continue
        pad = max(2,round(.015*min(w,h)))
        buffer = cv2.dilate(mask,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*pad+1,2*pad+1)))
        x,y = np.rint(points).astype(int).T
        if not np.all(buffer[y.clip(0,h-1),x.clip(0,w-1)]):
            continue
        ys,xs=np.nonzero(mask)
        if np.ptp(ys) < .64*(bottom-top) or np.ptp(xs) < .45*(right-left):
            continue
        return buffer.astype(bool)


def background(samples, quality, shot, people, size, fps, cancel=lambda: None):
    """Only release pixels from a rectangle when its own tracked person has a verified outline."""
    import cv2
    if not shot or not people.get('tracks') or not samples:
        return samples, 0
    poses = {}
    for actor in shot.get('actors',[]):
        origins = actor.get('source_person_ids',[])
        if len(origins)==1:
            key=str(origins[0])
            # Ambiguous fragments keep the conservative rectangle.
            poses[key] = (None if key in poses else previs_source_joints.observations(shot,actor,size,fps))
    if not any(p is not None and np.any(p[:,:,2] > .52) for p in poses.values()):
        return samples, 0
    try:
        import torch
        predictor = _predictor()
    except (ImportError, OSError, ValueError, RuntimeError, IndexError):
        return samples, 0
    chosen = np.linspace(0,len(samples)-1,min(12,len(samples)),dtype=int)
    result=[]; accepted=0
    try:
        with torch.inference_mode():
            for idx in chosen:
                cancel()
                frame,image,z,old = samples[idx]
                h,w = image.shape[:2]
                scale = np.array([w,h])/size
                tick = round(frame*people['fps']/fps)
                known = quality[frame].copy()
                predictors_ready = False
                for track in people['tracks']:
                    for run in track['runs']:
                        if not run['first'] <= tick < run['end']:
                            continue
                        rect = np.asarray(run['boxes'][tick-run['first']],float)[:4] * np.tile(scale,2)
                        rect = np.rint(rect).astype(int).clip([0,0,0,0],[w-1,h-1,w-1,h-1])
                        l,t,r,b=rect
                        if r<=l or b<=t:
                            continue
                        pose = poses.get(str(track['id']))
                        outline=None
                        if pose is not None and frame<len(pose) and (pose[frame,:,2]>.52).sum()>=3:
                            points=pose[frame].copy()
                            points[:,:2]*=scale
                            if not predictors_ready:
                                predictor.set_image(cv2.cvtColor(image,cv2.COLOR_BGR2RGB))
                                predictors_ready=True
                            outline=_outline(predictor,image,rect,points)
                        if outline is None:
                            dx,dy=np.maximum(1,np.ceil(10*scale).astype(int))
                            known[max(0,t-dy):min(h,b+dy+1), max(0,l-dx):min(w,r+dx+1)]=False
                        else:
                            known &= ~outline
                            accepted+=1
                result.append((frame,image,z,known))
    except (RuntimeError,ValueError,cv2.error) as error:
        if 'cancel' in str(error).lower() or '取消' in str(error):
            raise
        return samples,0
    finally:
        del predictor
    return (result,accepted) if accepted else (samples,0)
