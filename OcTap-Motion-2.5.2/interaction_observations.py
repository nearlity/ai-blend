"""Image evidence for visible arms; ambiguous limbs never share an identity."""
import json
from pathlib import Path
import cv2
import numpy as np
from storage import file_hash, atomic_json
from interaction_runtime import pose_model as model_path, POSE_SHA256 as MODEL_SHA256


def flow_track(images, points, trust, observed, check=lambda:None, reverse=False):
    n, people, joints = trust.shape
    out = np.zeros_like(points); weight = np.zeros_like(trust, dtype=np.float32)
    order = list(range(n))[::-1] if reverse else list(range(n))
    previous = None; live = np.zeros((people, joints), bool); last = points[order[0]].copy()
    for f in order:
        check()
        if previous is not None:
            step, status, error = cv2.calcOpticalFlowPyrLK(images[previous], images[f],
                last.reshape(-1,1,2).astype('float32'), None, winSize=(31,31), maxLevel=3, criteria=(3,30,.01))
            back, bs, _ = cv2.calcOpticalFlowPyrLK(images[f], images[previous], step, None,
                winSize=(31,31), maxLevel=3, criteria=(3,30,.01))
            live &= (status.reshape(people,joints).astype(bool) & bs.reshape(people,joints).astype(bool)
                     & (np.linalg.norm(back.reshape(people,joints,2)-last, axis=-1)<1.5)
                     & (error.reshape(people,joints)<25))
            last = step.reshape(people,joints,2)
        reset = trust[f] > .6
        last[reset] = points[f][reset]; live[reset] = True
        for person in range(people):
            for j in range(joints):
                candidates = observed[f,:,j]
                distance = np.linalg.norm(candidates[:,:2]-last[person,j], axis=-1)
                valid = (candidates[:,2]>.6) & (distance<16)
                if live[person,j] and valid.any():
                    i = np.argmin(np.where(valid,distance,np.inf))
                    last[person,j] = .65*last[person,j] + .35*candidates[i,:2]
                    weight[f,person,j] = .5
        weight[f][reset] = trust[f][reset]
        out[f] = last; previous = f
    return out, weight


def combine(images, vit, rtm, masks, check=lambda:None):
    """Independent model agreement initializes identities before overlap.

    During overlap, a detected point only corroborates the separately tracked
    pixel trajectory. Conflicting forward/backward paths and duplicate joints
    are discarded. This is evidence gating, not hidden-pose ground truth.
    """
    if vit.shape != rtm.shape or vit.ndim != 4 or vit.shape[1:] != (2,17,3):
        raise ValueError('Invalid pair keypoint observations')
    if len(images) != len(vit) or len(masks) != len(vit) or not np.isfinite(vit).all() or not np.isfinite(rtm).all():
        raise ValueError('Incomplete image observations')
    confidence = np.minimum(vit[...,2],rtm[...,2])
    agreement = np.linalg.norm(vit[...,:2]-rtm[...,:2],axis=-1)<20
    ownership = np.zeros_like(confidence,bool)
    for f, image in enumerate(images):
        check(); h,w=image.shape
        visible = np.unpackbits(masks[f],axis=1,count=h*w).reshape(2,h,w).astype(bool)
        for p in range(2):
            xy=np.rint(vit[f,p,:,:2]).astype(int);x,y=xy.T
            inside=(x>=0)&(y>=0)&(x<w)&(y<h);x=np.clip(x,0,w-1);y=np.clip(y,0,h-1)
            ownership[f,p]=inside & visible[p,y,x] & ~visible[1-p,y,x]
    duplicate = np.linalg.norm(vit[:,0,:,:2]-vit[:,1,:,:2],axis=-1)<10
    trust=np.where((confidence>.6)&agreement&ownership&~duplicate[:,None],confidence,0)
    observed=np.concatenate([vit,rtm],axis=1)
    fw,w=flow_track(images,vit[...,:2],trust,observed,check)
    bw,b=flow_track(images,vit[...,:2],trust,observed,check,reverse=True)
    agree=np.linalg.norm(fw-bw,axis=-1)<20
    xy=np.where((b>w)[...,None],bw,fw);weight=np.maximum(w,b)
    weight[(w>0)&(b>0)&~agree]=0
    duplicate=np.linalg.norm(xy[:,0]-xy[:,1],axis=-1)<15
    weight=np.where(duplicate[:,None],0,weight)
    weight[:,:,:5]=0;weight[:,:,11:]=0
    return dict(xy=xy.astype(np.float32),weight=weight.astype(np.float32))


def extract(work, runtime, check=lambda:None, progress=lambda *args:None, device='cuda'):
    """Optional resource; never fall back to a weaker single-estimator fit."""
    checkpoint=model_path(runtime)
    if checkpoint is None:return None
    if file_hash(checkpoint)!=MODEL_SHA256:raise ValueError('互动姿态资源损坏，请重新安装')
    tracking=json.loads((work/'tracking.json').read_text(encoding='utf8'))
    provenance=dict(version=1,tracking=file_hash(work/'tracking.json'),
                    masks=file_hash(tracking['masks']),model=MODEL_SHA256)
    target=work/'pair-observations.npz';record=work/'pair-observations.json'
    if target.exists() and record.exists():
        saved=json.loads(record.read_text(encoding='utf8'))
        if saved['source']!=provenance or saved['sha256']!=file_hash(target):
            raise ValueError('姿态观测缓存不匹配，请重新生成')
        with np.load(target) as data:return dict(data)
    import gc,torch
    from gvhmr.utils.preproc.rtmpose import RTMPoseExtractor
    from gvhmr.utils.preproc.vitpose import VitPoseExtractor
    from gvhmr.utils.geo.hmr_cam import get_bbx_xys_from_xyxy
    from gvhmr.utils.preproc.vitfeat_extractor import get_batch
    from interaction_track import read_frame
    import onnxruntime as ort
    ort.preload_dlls(directory=str(Path(torch.__file__).parent/'lib'))
    n=tracking['frames'];frames=Path(tracking['frames_path']);results={}
    for backend in ['rtm','vit']:
        model=(RTMPoseExtractor(onnx_model=str(runtime/'models/checkpoints/rtmpose/rtmpose-m.onnx'),device=device)
               if backend=='rtm' else VitPoseExtractor(ckpt_path=str(checkpoint),batch_size=2,flip_test=True))
        observed=[]
        for f in range(n):
            check();image=read_frame(frames/f'{f:05}.jpg')
            boxes=torch.tensor([p[f]['box'] for p in tracking['tracks']],dtype=torch.float32)
            xys=get_bbx_xys_from_xyxy(boxes,base_enlarge=1.2).float()
            if backend=='rtm':
                c,z=xys[:,:2],xys[:,2:3]
                kp,score=model.pose(image,bboxes=torch.cat([c-z/2,c+z/2],dim=1).numpy())
                points=np.concatenate([kp,score[...,None]],-1)
            else:
                crops,crop_info=get_batch(np.repeat(image[None,...,::-1].copy(),2,axis=0),xys,img_ds=1,path_type='np')
                points=model.extract(crops,crop_info,img_ds=1).cpu().numpy()
            observed.append(points)
            progress('interaction_observe',.85+.025*((backend=='vit')+(f+1)/n),'核对可见手臂')
        results[backend]=np.asarray(observed)
        del model;gc.collect();torch.cuda.empty_cache()
    # Keep raw observations independently for diagnostics and reproducibility.
    np.savez_compressed(work/'pair-keypoints.npz',**results)
    images=[cv2.cvtColor(read_frame(frames/f'{f:05}.jpg'),cv2.COLOR_BGR2GRAY) for f in range(n)]
    with np.load(tracking['masks']) as archive:masks=archive['packed']
    observations=combine(images,results['vit'],results['rtm'],masks,check)
    temp=target.with_suffix('.tmp.npz');np.savez_compressed(temp,**observations);temp.replace(target)
    atomic_json(record,dict(source=provenance,sha256=file_hash(target),points=int((observations['weight']>0).sum())))
    return observations
