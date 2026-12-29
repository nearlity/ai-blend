"""Recover a brief, cropped foreground entrance from a confirmed later identity."""
import json
import subprocess
import sys
import tempfile
from pathlib import Path
import numpy as np


def measure(video, directory, box, frames, start, component):
    import cv2
    import torch
    for path in ('deps','deps-warp','sam2'):
        sys.path.insert(0,str(component/path))
    from sam2.build_sam import build_sam2_video_predictor
    directory.mkdir()
    cap=cv2.VideoCapture(str(video))
    try:
        for i in range(start+1):
            ok,image=cap.read()
            if not ok:raise ValueError('镜头帧不足')
            h,w=image.shape[:2]
            sw=min(w,640);sh=round(h*sw/w)
            ok,data=cv2.imencode('.jpg',cv2.resize(image,(sw,sh),interpolation=cv2.INTER_LINEAR))
            if not ok:raise ValueError('镜头解码失败')
            data.tofile(str(directory/f'{start-i:05}.jpg'))
    finally:cap.release()
    torch.set_num_threads(min(5,torch.get_num_threads()))
    model=build_sam2_video_predictor('configs/sam2.1/sam2.1_hiera_b+.yaml',str(component/'models/sam2.pt'),
                                     device='cpu',hydra_overrides_extra=['++model.fill_hole_area=0'])
    model.fill_hole_area=0
    rows={}
    with torch.inference_mode():
        state=model.init_state(str(directory),offload_video_to_cpu=True,offload_state_to_cpu=True)
        model.add_new_points_or_box(state,box=np.array(box,dtype='float32')*[sw/w,sh/h,sw/w,sh/h],frame_idx=0,obj_id=1)
        for idx,_,logits in model.propagate_in_video(state):
            mask=logits[0,0].float().cpu().numpy()>0
            yy,xx=np.where(mask)
            if len(xx)<32 or len(xx)>.84*sw*sh:break
            if len(xx)<.002*sw*sh:
                previous=rows.get(start-idx+1)
                entering=previous and (xx.min()<=1 and previous[0]<.03*w or xx.max()>=sw-2 and previous[2]>.97*w)
                if not entering:break
            rows[start-idx]=[xx.min()*w/sw,yy.min()*h/sh,xx.max()*w/sw,yy.max()*h/sh]
    frames.write_text(json.dumps(rows),'utf8')


def extend(actor,shot,folder,data,output,track,cancel):
    n=shot['end']-shot['first']
    fps=data['fps']
    if not 5<=n<=min(24,fps) or len(shot['actors'])!=1 or len(track['runs'])!=1:return
    if actor.get('presence',{}).get('tracked_entry'):return
    src=Path(actor['data'])
    with np.load(src,allow_pickle=False) as archive:
        ix=archive['indices']
        if len(ix)<3 or ix[0]<max(4,.30*n) or ix[-1]!=n-1 or not np.all(np.diff(ix)==1):return
        pose={k:archive[k] for k in archive.files}
    run=track['runs'][0]
    row=round((n-1)*track['fps']/fps)-run['first']
    if not 0<=row<len(run['boxes']):return
    box=run['boxes'][row][:4]
    w,h=data['width'],data['height']
    if box[2]-box[0]<.24*w or box[3]-box[1]<.4*h:return
    try:
        try:from . import interaction_runtime
        except ImportError:import interaction_runtime
        component=interaction_runtime.locate()
    except (OSError,ValueError,IndexError):return
    dest=Path(output)/f"shot-{int(shot['id']):02d}"/'tracked-entry'
    dest.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest) as tmp:
        temp=Path(tmp);bounds=temp/'bounds.json'
        args=[sys.executable,'-B',str(Path(__file__).resolve()),str(folder/'input.mp4'),str(temp/'frames'),json.dumps(box),str(bounds),str(n-1),str(component)]
        with (dest/'tracking.log').open('wb') as log:
            proc=subprocess.Popen(args,stdout=log,stderr=subprocess.STDOUT,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
            try:
                while proc.poll() is None:
                    cancel()
                    try:proc.wait(timeout=.5)
                    except subprocess.TimeoutExpired:pass
            finally:
                if proc.poll() is None:proc.kill();proc.wait()
        if proc.returncode or not bounds.is_file():return
        rows={int(k):v for k,v in json.loads(bounds.read_text('utf8')).items()}
    if not rows or min(rows)>ix[0]-3 or not all(t in rows for t in range(min(rows),n)):return
    b=np.array([rows[t] for t in sorted(rows)])
    # A crop at the upper image boundary must persist through most of the missing run.
    if (b[:ix[0]-min(rows),1]<h*.025).mean()<.65:return
    start=min(rows)
    frames=np.arange(start,n,dtype=ix.dtype)
    lookup=np.clip(frames-ix[0],0,len(ix)-1)
    result={k:(v[lookup] if v.ndim and len(v)==len(ix) else v) for k,v in pose.items()}
    result.update(indices=frames,entry_bounds=b)
    target=dest/src.name
    if target.resolve()==src.resolve():return
    np.savez_compressed(target,**result)
    actor['data']=str(target)
    presence=actor.setdefault('presence',{})
    presence.update(visible_range=[start,n],tracked_entry={'previous_start':int(ix[0]),'observed_bounds':len(b),
                    'pose_estimated_before':int(ix[0]),'source':str(src)})


if __name__=='__main__':
    video,folder,box,bounds,start,component=sys.argv[1:]
    measure(Path(video),Path(folder),json.loads(box),Path(bounds),int(start),Path(component))
