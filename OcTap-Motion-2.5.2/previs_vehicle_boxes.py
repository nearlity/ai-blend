"""Persistent, editable vehicle cuboids fitted to several source views."""
from pathlib import Path
import math
import numpy as np


def bridge_parked_tracks(tracks,fps):
    """Join a short detector dropout only at the same stationary, paint-matched footprint."""
    joined=[]
    for track in sorted(tracks,key=lambda t:t['views'][0]['frame']):
        current=track['views'][0];box=np.array(current['box'])
        candidates=[]
        for previous in joined:
            tail=previous['views'][-1]
            if not 0<current['frame']-tail['frame']<1.55*fps:continue
            other=np.array(tail['box'])
            span=np.maximum(1.,box[2:]-box[:2])
            if max(abs(box-other)/np.tile(span,2))>.14:continue
            paint=[v.get('appearance',{}).get('body_paint') for v in (tail,current)]
            if any(p is None for p in paint) or max(abs(np.subtract(*paint)))>.14:continue
            candidates.append(previous)
        if len(candidates)==1:candidates[0]['views'].extend(track['views'])
        else:joined.append(track)
    return joined


def parked_observations(shot,fps):
    """Reuse the normal object tracker's independent detections in the lighter scene mode."""
    tracks=[]
    for item in shot.get('object_tracks',()):
        if item['category']!='vehicle' or item['motion']=='moving':continue
        views=[]
        for sample in item['samples']:
            if sample.get('source')!='detector' or not sample.get('outline'):continue
            if views and sample['frame']-views[-1]['frame']<max(1,round(.16*fps)):continue
            views.append(dict(frame=sample['frame'],box=sample['box'],outline=sample['outline'],
                              label=item['label'],confidence=sample['confidence']))
        if len(views)>=4:tracks.append(dict(id=item['id'],label=item['label'],views=views))
    return tracks


def collect(data, folder, cancel):
    import cv2
    import torch
    from ultralytics import YOLO
    try:from .runtime import runtime_root
    except ImportError:from runtime import runtime_root
    try:from .previs_footwear import _model
    except ImportError:from previs_footwear import _model
    model=_model({'truck','car','vehicle','bus','tractor','van','motor vehicle','suv','pickup truck'})
    open_vocabulary=model is not None
    if model is None:
        path=runtime_root()/'models/checkpoints/yolo/yolov8x.pt'
        if not path.is_file():return dict(state='unavailable')
        model=YOLO(str(path))
    options=dict(conf=.18,agnostic_nms=True) if open_vocabulary else dict(classes=[2,5,7],conf=.35)
    total=0
    try:
        for shot in data['shots']:
            path=Path(folder)/f"shot-{int(shot['id']):02d}"/'input.mp4'
            count=shot['end']-shot['first']
            cap=cv2.VideoCapture(str(path));tracks=[];step=max(1,min(round(.2*data['fps']),count//9))
            try:
                sample_frames=list(range(0,count,step))
                if sample_frames and sample_frames[-1]!=count-1:
                    sample_frames.append(count-1)
                for frame in sample_frames:
                    cancel();cap.set(cv2.CAP_PROP_POS_FRAMES,frame);ok,image=cap.read()
                    if not ok:raise ValueError('车辆观测解码不完整')
                    result=model.predict(image,device=0 if torch.cuda.is_available() else 'cpu',
                                         half=torch.cuda.is_available(),verbose=False,**options)[0]
                    boxes=result.boxes
                    outlines=result.masks.xy if result.masks is not None else None
                    try:from .blockout_library_fit import vehicle_cues
                    except ImportError:from blockout_library_fit import vehicle_cues
                    used=set()
                    for number,(box,cls) in enumerate(zip(boxes.xyxy.cpu().numpy(),boxes.cls.cpu().numpy())):
                        if min(box[2:]-box[:2])<25:continue
                        choices=[]
                        for i,t in enumerate(tracks):
                            # Open vocabulary labels can change from truck to vehicle
                            # across an angle change. Geometry determines continuity.
                            if i in used or frame-t['views'][-1]['frame']>3*step:continue
                            other=np.array(t['views'][-1]['box'])
                            intersection=np.maximum(0,np.minimum(box[2:],other[2:])-np.maximum(box[:2],other[:2])).prod()
                            common=intersection/max(1.,np.prod(box[2:]-box[:2])+np.prod(other[2:]-other[:2])-intersection)
                            if common>.12:choices.append((common,i))
                        if choices:i=max(choices)[1]
                        else:i=len(tracks);tracks.append(dict(id=i+1,**{'class':int(cls)},views=[]))
                        label=str(result.names[int(cls)]).lower()
                        outline=outlines[number] if outlines is not None else None
                        appearance=vehicle_cues(image,box,outline)
                        view=dict(frame=frame,box=box.tolist(),label=label,appearance=appearance,
                                  confidence=float(boxes.conf[number]))
                        if outline is not None and len(outline)>=3:
                            contour=cv2.approxPolyDP(outline,.006*cv2.arcLength(outline,True),True)
                            if 3<=len(contour)<=96:view['outline']=contour[:,0,:].round().astype(int).tolist()
                        tracks[i]['views'].append(view);used.add(i)
            finally:cap.release()
            minimum=max(4,min(6,math.ceil(count/step*.55)))
            persistent=[t for t in tracks if len(t['views'])>=minimum]
            shot['vehicle_observations']=bridge_parked_tracks(persistent,data['fps'])
            for track in shot['vehicle_observations']:
                from collections import Counter
                track['label']=Counter(v['label'] for v in track['views']).most_common(1)[0][0]
            total+=len(shot['vehicle_observations'])
        return dict(state='observed',tracks=total,model='YOLOE' if open_vocabulary else 'YOLOv8',sample_seconds=.2)
    finally:
        del model;torch.cuda.empty_cache()


def fit(tracks, cameras, intrinsics, floor, size):
    from scipy.optimize import least_squares
    rows=[];reports=[]
    corners=np.array([[x,y,z] for x in (-.5,.5) for y in (-.5,.5) for z in (-.5,.5)])
    Ks=np.broadcast_to(intrinsics,(len(cameras),3,3)) if intrinsics.ndim==2 else intrinsics
    for track in tracks:
        views=track['views'];frames=np.array([r['frame'] for r in views]);bounds=np.array([r['box'] for r in views])
        held=np.arange(len(frames))%3==1
        cam=cameras[frames];K=Ks[frames]
        center=(bounds[0,:2]+bounds[0,2:])/2
        ray=cam[0,:3,:3]@np.array([(center[0]-K[0,0,2])/K[0,0,0],-(bounds[0,3]-K[0,1,2])/K[0,1,1],-1.])
        depth=(floor-cam[0,2,3])/ray[2] if abs(ray[2])>.01 else -1
        if not .5<depth<80:continue
        initial=cam[0,:3,3]+depth*ray
        def geometry(x):
            c,s=np.cos(x[5]),np.sin(x[5]);R=np.array([[c,-s,0],[s,c,0],[0,0,1]])
            return (corners*x[2:5])@R.T+[x[0],x[1],floor+x[4]/2]
        def projections(x):
            world=geometry(x)
            local=np.einsum('tvj,tjk->tvk',world[None]-cam[:,None,:3,3],cam[:,:3,:3])
            z=np.maximum(.05,-local[:,:,2]);xy=np.stack((K[:,0,0,None]*local[:,:,0]/z+K[:,0,2,None],
                -K[:,1,1,None]*local[:,:,1]/z+K[:,1,2,None]),axis=2)
            return np.c_[xy.min(1),xy.max(1)]
        # Clipped edges only bound the box; they are not object dimensions.
        interior=(bounds>3)&(bounds<np.tile(size,2)-3)
        def residual(x):
            return ((projections(x)-bounds)*interior)[~held].ravel()
        results=[]
        for yaw in (0.,np.pi/2):
            guess=[initial[0],initial[1],3.,2.,2.,yaw]
            fitted=least_squares(residual,guess,bounds=([-150,-150,.6,.6,.5,-6.3],[150,150,12,8,5,6.3]),
                loss='soft_l1',f_scale=12,max_nfev=120)
            results.append((np.mean(abs(residual(fitted.x))),fitted.x))
        _,x=min(results,key=lambda r:r[0]);pred=projections(x)
        err=np.abs(pred-bounds)[held];valid=interior[held]
        error=float(np.median(err[valid])) if valid.any() else np.inf
        extent=float(np.median(np.maximum(bounds[:,2]-bounds[:,0],bounds[:,3]-bounds[:,1])))
        passed=bool(error<min(30.,.10*extent) and np.percentile(err[valid],90)<.22*extent)
        reports.append(dict(id=track['id'],heldout_edge_error_px=error,accepted=passed))
        if passed:
            rows.append(dict(id=f"vehicle-{track['id']}",name=f"车辆简模 {track['id']}",kind='BOX',
                location=[float(x[0]),float(x[1]),float(floor+x[4]/2)],size=x[2:5].tolist(),rotation=[0.,0.,float(x[5])],
                color=[.43,.48,.51],source='multi_view_vehicle_box'))
    return rows,reports
