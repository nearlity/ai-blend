"""Observe a turning face only where a moving dark-patch proposal has source support."""
import cv2
import numpy as np

try:
    from . import people_low_light,previs_dark_performer as dark,previs_dim_faces as faces
except ImportError:
    import people_low_light,previs_dark_performer as dark,previs_dim_faces as faces


class _WorkingCapture:
    def __init__(self,source,size):
        self.source=source
        self.size=size

    def set(self,prop,value):
        return self.source.set(prop,value)

    def grab(self):
        return self.source.grab()

    def retrieve(self):
        ok,image=self.source.retrieve()
        return (ok,cv2.resize(image,self.size,interpolation=cv2.INTER_CUBIC)) if ok else (False,None)


def _hits(image,center,radius,model):
    hits=[]
    for angle in range(0,360,30):
        for scale in (1.5,2.5):
            mat=cv2.getRotationMatrix2D(tuple(center),angle,scale)
            mat[:,2]+=[80-center[0],80-center[1]]
            cropped=cv2.warpAffine(image,mat,(160,160))
            back=cv2.invertAffineTransform(mat)
            for light,view in ((False,cropped),(True,cv2.LUT(cropped,_DISPLAY))):
                for row in faces._detect(model,view):
                    xy=cv2.transform(np.float32([[row[:2]]]),back)[0,0]
                    size=row[2]/scale
                    if (row[-1]<.68 or not .55*radius<=size<=1.65*radius
                            or np.linalg.norm(xy-center)>max(6.,.72*radius)):
                        continue
                    roll=np.arctan2(np.sin(row[3]+np.radians(angle)),np.cos(row[3]+np.radians(angle)))
                    hits.append((light,angle,np.r_[xy,size,roll,row[4],row[-1]]))
    return hits


_DISPLAY=np.uint8(255*(np.arange(256)/255.)**.46)


def _observation(image,patch,model,pose):
    hits=_hits(image,patch[:2],patch[2],model)
    pairs=[]
    for i,(lit,angle,row) in enumerate(hits):
        for other_lit,other_angle,other in hits[:i]:
            if lit==other_lit or abs((angle-other_angle+180)%360-180)>45:continue
            if np.linalg.norm(row[:2]-other[:2])>.32*min(row[2],other[2]):continue
            if max(row[2],other[2])>1.40*min(row[2],other[2]):continue
            if abs(np.angle(np.exp(1j*(row[3]-other[3]))))>.65:continue
            raw=other if lit else row
            pairs.append((min(row[-1],other[-1]),raw))
    for confidence,face in sorted(pairs,key=lambda p:-p[0])[:3]:
        kp=faces._sample_body(image,face,pose)
        if kp is None:continue
        seen=kp[:5,2]>=.30
        limb=kp[5:13,2]>=.29
        if seen.sum()<2 or not limb[:2].any() or limb.sum()<2:continue
        if np.linalg.norm(np.median(kp[:5,:2][seen],axis=0)-face[:2])>.62*face[2]:continue
        return face,kp
    return None


def recover(folder,out,bodies,cameras,ks,fps,cancel,source,first):
    """Small source shots with no existing actor. All persisted measurements use original pixels."""
    try:
        from .runtime import runtime_root
        from .storage import atomic_json,read_json
    except ImportError:
        from runtime import runtime_root
        from storage import atomic_json,read_json
    from pathlib import Path
    n=len(cameras)
    if n<8 or n>fps*12 or not (Path(folder)/'no-people.json').is_file():
        return []
    if (read_json(Path(folder)/'people-focus.json',{}) or {}).get('suppressed_ids'):
        return []
    src=cv2.VideoCapture(str(source))
    try:
        width=int(src.get(cv2.CAP_PROP_FRAME_WIDTH));height=int(src.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if not (128<=height and 220<=max(width,height)<640 and abs(src.get(cv2.CAP_PROP_FPS)-fps)<.03):
            return []
        if not 0<=first<=int(src.get(cv2.CAP_PROP_FRAME_COUNT))-n:return []
        with_check=cv2.VideoCapture(str(Path(folder)/'input.mp4'))
        try:
            if people_low_light.exposure(with_check,n) is None:return []
        finally:with_check.release()
        scale=720/max(width,height)
        size=(round(width*scale/2)*2,round(height*scale/2)*2)
        sx,sy=size[0]/width,size[1]/height
        free=np.ones(n,bool)
        from rtmlib import RTMPose
        model=faces._face_detector();pose=None
        if model is None:return []
        raw_tracks=dark._track_patches(_WorkingCapture(src,size),free,fps,cancel,first)
        selected=[]
        for tr in raw_tracks:
            tr=[(f,p/[sx,sy,np.sqrt(sx*sy)]) for f,p in tr]
            if not dark._independent_motion(src,tr,first):continue
            ts=np.array([f for f,_ in tr]);ps=np.array([p for _,p in tr])
            groups=[]
            for f in range(int(ts[0]),int(ts[-1])+1,max(2,round(fps/15))):
                cancel()
                if min(abs(ts-f))>2:continue
                src.set(cv2.CAP_PROP_POS_FRAMES,first+f);ok,image=src.read()
                if not ok:raise ValueError('低照度真脸复核解码不完整')
                patch=np.array([np.interp(f,ts,axis) for axis in ps.T])
                if pose is None:
                    pose=RTMPose(str(runtime_root()/'models/checkpoints/rtmpose/rtmpose-m.onnx'),device='cpu')
                hit=_observation(image,patch,model,pose)
                if hit is None:continue
                face,kp=hit
                if (not groups or f-groups[-1][-1][0]>max(3,.13*fps)
                        or np.linalg.norm(groups[-1][-1][1][:2]-face[:2])>1.35*face[2]):
                    groups.append([])
                groups[-1].append((f,face,kp))
            for group in groups:
                if len(group)>=3 and group[-1][0]-group[0][0]>=max(4,.12*fps):
                    selected.append((group,tr))
        actors=[]
        evidence=[]
        for group,trajectory in sorted(selected,key=lambda pair:-len(pair[0])):
            if any(group[0][0]<=o[-1][0] and group[-1][0]>=o[0][0] for o in evidence):continue
            evidence.append(group)
            item=dict(track=[(f,color) for f,color,_ in group],samples=[(f,kp) for f,_,kp in group])
            try:from . import previs_face_flow_tail
            except ImportError:import previs_face_flow_tail
            extra,flow=previs_face_flow_tail.follow(src,first,group,trajectory,fps)
            new=faces._bake(out,item,len(actors),len(actors)+1,bodies,cameras,ks,fps)
            if extra:
                # Gaussian framing at the former exit must remain identical to
                # the direct observation, even after more observations arrive.
                with np.load(new['data'],allow_pickle=False) as saved:
                    original={key:saved[key] for key in saved.files}
                item['track'].extend(extra)
                new=faces._bake(out,item,len(actors),len(actors)+1,bodies,cameras,ks,fps)
                with np.load(new['data'],allow_pickle=False) as saved:
                    extended={key:saved[key] for key in saved.files}
                for key,array in original.items():
                    extended[key][:len(array)]=array
                np.savez_compressed(new['data'],**extended)
                new['quality']['source_face_flow_frames']=[row['frame'] for row in flow]
                atomic_json(Path(out)/('source-face-flow-'+str(len(actors))+'.json'),flow)
            new['quality'].update(rotated_source_face=True,visible_witnesses=[int(f) for f,_,_ in group])
            actors.append(new)
        if actors:
            atomic_json(Path(out)/'rotated-source-face-evidence.json',[
                [dict(frame=int(f),face=face.tolist(),pose=kp.tolist()) for f,face,kp in group] for group in evidence])
        return actors
    finally:src.release()

