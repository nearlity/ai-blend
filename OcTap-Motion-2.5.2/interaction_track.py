"""Independent SAMURAI tracks for a pair initialized before close contact."""
import gc,json
from pathlib import Path
import cv2,numpy as np
from storage import atomic_json,file_hash
from people_worker import cancelled


def read_frame(path):
    # OpenCV imread on Windows cannot reliably open non-ASCII cache paths.
    pixels=cv2.imdecode(np.fromfile(str(path),dtype=np.uint8),cv2.IMREAD_COLOR)
    if pixels is None:raise ValueError('视频帧无法读取，请重新解析视频')
    return pixels


def appearance(frames,tracks,masks,progress=lambda *a:None):
    first=read_frame(frames/'00000.jpg').astype(np.float32)
    def normalized(image):return image/(image.sum(-1,keepdims=True)+1e-8)
    def colorful(image):return (image.max(-1)-image.min(-1)>image.max(-1)*.25)&(image.max(-1)>40)
    initial=np.unpackbits(masks[0],axis=1,count=first.shape[0]*first.shape[1]).reshape(2,*first.shape[:2]).astype(bool)
    prototypes=[]
    for p in range(2):
        valid=initial[p]&~initial[1-p]&colorful(first)
        if valid.sum()<100:return False
        prototypes.append(np.median(normalized(first)[valid],axis=0))
    prototypes=np.array(prototypes)
    if not np.isfinite(prototypes).all() or np.linalg.norm(prototypes[0]-prototypes[1])<=.15:return False
    for f in range(len(tracks[0])):
        cancelled(frames.parent.parent)
        image=read_frame(frames/f'{f:05}.jpg').astype(np.float32);h,w=image.shape[:2]
        for p,track in enumerate(tracks):
            x1,y1,x2,y2=track[f]['box'];bw=x2-x1;bh=y2-y1
            lo=[max(0,int(x1-.25*bw)),max(0,int(y1-.35*bh))]
            hi=[min(w,int(x2+.25*bw+1)),min(h,int(y2+.15*bh+1))]
            crop=image[lo[1]:hi[1],lo[0]:hi[0]]
            distance=np.linalg.norm(normalized(crop)[:,:,None]-prototypes,axis=-1)
            mask=(colorful(crop)&(distance[:,:,p]<.16)&(distance[:,:,p]+.06<distance[:,:,1-p])).astype(np.uint8)
            _,labels,stats,_=cv2.connectedComponentsWithStats(mask,8)
            keep=np.flatnonzero(stats[:,cv2.CC_STAT_AREA]>=16);keep=keep[keep!=0]
            yy,xx=np.where(np.isin(labels,keep))
            xx+=lo[0];yy+=lo[1]
            if len(xx):track[f]['box']=[min(x1,int(xx.min())),min(y1,int(yy.min())),max(x2,int(xx.max())),max(y2,int(yy.max()))]
        progress('interaction_appearance',.85+.1*(f+1)/len(tracks[0]),'核对人物外观')
    return prototypes.tolist()


def run(prepared,folder,component,video):
    import torch
    from ultralytics import YOLO
    folder=Path(folder);frames=folder/'frames';frames.mkdir(parents=True,exist_ok=True)
    cap=cv2.VideoCapture(str(prepared));fps=cap.get(cv2.CAP_PROP_FPS);n=0
    try:
        while True:
            cancelled(folder.parent);ok,frame=cap.read()
            if not ok:break
            h,w=frame.shape[:2]
            if n==0:first_pixels=frame.copy()
            ok,encoded=cv2.imencode('.jpg',frame)
            if not ok:raise ValueError('视频解码失败')
            encoded.tofile(str(frames/f'{n:05}.jpg'));n+=1
    finally:cap.release()
    if n<16 or not np.isfinite(fps) or fps<=0:raise ValueError('双人互动需要至少 16 帧的视频')
    detector=YOLO(str(video.runtime_root()/'models/checkpoints/yolo/yolov8x.pt'))
    result=detector.predict(first_pixels,classes=[0],conf=.25,device=0,half=True,verbose=False)[0]
    initial=sorted(result.boxes.xyxy.cpu().tolist(),key=lambda b:b[0])
    atomic_json(folder/'initial-detections.json',dict(boxes=initial))
    if len(initial)!=2:raise ValueError('双人互动需从两人清晰分开的画面开始，请调整开始时间')
    del result,detector;gc.collect();torch.cuda.empty_cache()
    from sam2.build_sam import build_sam2_video_predictor
    predictor=build_sam2_video_predictor('configs/samurai/sam2.1_hiera_b+.yaml',str(component/'models/sam2.pt'),device='cuda',hydra_overrides_extra=['++model.fill_hole_area=0'])
    predictor.fill_hole_area=0
    tracks=[];packed=[];progress=video.Progress(folder.parent)
    for person,box in enumerate(initial):
        rows=[];masks=[];missing=0;previous=box
        with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
            state=predictor.init_state(str(frames),offload_video_to_cpu=True,offload_state_to_cpu=True)
            predictor.add_new_points_or_box(state,box=np.array(box,dtype=np.float32),frame_idx=0,obj_id=person+1)
            for idx,ids,logits in predictor.propagate_in_video(state):
                cancelled(folder.parent)
                mask=logits[0,0].cpu().numpy()>0;yy,xx=np.where(mask)
                visible=bool(len(xx) and xx.max()>xx.min() and yy.max()>yy.min());missing=0 if visible else missing+1
                if missing>45:raise ValueError('人物长时间完全离开画面，请缩短双人互动范围')
                # SAMURAI's published bbox uses pixel extrema, matching the
                # feature crop used by the validated interaction pipeline.
                bbox=[int(xx.min()),int(yy.min()),int(xx.max()),int(yy.max())] if visible else previous
                rows.append(dict(frame=int(idx),box=bbox,observed=visible));previous=bbox
                masks.append(np.packbits(mask.reshape(-1)))
                progress.emit('interaction_track',.05+.8*(person*n+idx+1)/(2*n),f'跟踪人物 {person+1} · {idx+1}/{n}')
        if len(rows)!=n:raise ValueError('人物跟踪不完整，请重试')
        tracks.append(rows);packed.append(np.array(masks));del state;gc.collect();torch.cuda.empty_cache()
    del predictor;gc.collect();torch.cuda.empty_cache()
    packed=np.stack(packed,axis=1)
    np.savez_compressed(folder/'pair-masks.npz',packed=packed)
    atomic_json(folder/'tracking-original.json',dict(tracks=tracks,initial=initial))
    colors=appearance(frames,tracks,packed,progress.emit)
    report=dict(frames=n,fps=float(fps),width=w,height=h,tracks=tracks,frames_path=str(frames),
                masks=str(folder/'pair-masks.npz'),feature_backbone='b-mask' if colors else 'b',
                appearance_prototypes=colors,prepared_sha256=file_hash(prepared),backend='closeint-0904267')
    atomic_json(folder/'tracking.json',report)
    return report
