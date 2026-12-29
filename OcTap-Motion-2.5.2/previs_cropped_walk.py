"""Use relative scene motion, a visible torso and an occlusion edge to recover a passing figure."""
from pathlib import Path
import numpy as np


def measure(video, boxes, keypoints, width, height, fps):
    import cv2
    from scipy.ndimage import median_filter, gaussian_filter1d
    box=np.asarray(boxes)
    head=keypoints[:,0]
    shoulders=keypoints[:,5:7]
    hips=keypoints[:,11:13]
    below=keypoints[:,13:17]
    torso=hips[:,:,:2].mean(1)-shoulders[:,:,:2].mean(1)
    good=((head[:,2]>.53)&(shoulders[:,:,2].max(1)>.56)&(torso[:,1]>.17*height)
          &(np.abs(torso[:,0])<.55*torso[:,1])&(box[:,1]>.015*height)
          &(box[:,3]>.42*height)&(box[:,3]<.87*height)
          &((box[:,2]-box[:,0])<.43*width)
          &(np.mean(below[:,:,1]>box[:,None,3]-.015*height,axis=1)>=.75))
    if len(good)<1.4*fps or good.mean()<.70:
        return
    # Measure parallax on the surrounding wall above the occluding sill. Compare with the
    # tracked head; a static standing figure in a panning shot should not acquire a walk.
    cap=cv2.VideoCapture(str(video));previous=None;last=0;rows=[]
    step=max(2,round(.14*fps));size=(400,max(80,round(height*400/width)))
    try:
        for t in range(0,len(box),step):
            cap.set(cv2.CAP_PROP_POS_FRAMES,t)
            ok,im=cap.read()
            if not ok:break
            gray=cv2.resize(cv2.cvtColor(im,cv2.COLOR_BGR2GRAY),size)
            if previous is not None and good[last] and good[t]:
                l,top,r,bottom=box[last]*np.array([size[0]/width,size[1]/height]*2)
                bw=r-l;mask=np.zeros_like(gray);y0=max(0,int(top));y1=min(size[1],int(bottom-.15*(bottom-top)))
                for a,b in ((l-.86*bw,l-.06*bw),(r+.06*bw,r+.88*bw)):
                    mask[y0:y1,max(0,int(a)):max(0,min(size[0],int(b)))]=255
                p=cv2.goodFeaturesToTrack(previous,65,.012,4,mask=mask)
                if p is not None and len(p)>=6:
                    nxt,st,_=cv2.calcOpticalFlowPyrLK(previous,gray,p,None)
                    rev,back,_=cv2.calcOpticalFlowPyrLK(gray,previous,nxt,None)
                    keep=st.ravel().astype(bool)&back.ravel().astype(bool)&(np.linalg.norm((p-rev)[:,0],axis=1)<1.2)
                    flow=(nxt-p)[keep,0,0]*width/size[0]
                    if len(flow)>=5:
                        # Prefer the textured field on the subject's side of the window.
                        drift=float(np.median(flow))
                        if np.median(abs(flow-drift))<max(3.5,.5*abs(drift)):
                            relative=(head[t,0]-head[last,0])-drift
                            rows.append((t,relative/(t-last),drift/(t-last)))
            previous=gray;last=t
    finally:
        cap.release()
    if len(rows)<max(8,.28*len(box)/step):return
    ticks,speed,bg=np.array(rows).T
    speed=median_filter(speed,size=5,mode='nearest')
    integrated=np.sum(speed*np.minimum(np.diff(ticks,prepend=ticks[0]-step),step*2))
    if abs(integrated)<.16*width or abs(integrated)<.53*np.sum(abs(speed)*step):
        return
    drive=gaussian_filter1d(np.interp(np.arange(len(box)),ticks,speed),max(1.,fps*.21),mode='nearest')
    return dict(speed_px=drive.round(3).tolist(),measured_intervals=len(rows),displacement_px=round(float(integrated),2))


def observe(data, cancel, retake=None):
    import json
    for shot in data['shots']:
        if retake and str(retake)!=str(shot['id']):continue
        actors=shot['actors'];fps=data['fps'];n=shot['end']-shot['first']
        if len(actors)<2 or n<1.4*fps:continue
        candidates = [actor for actor in actors
                      if len(actor.get('source_person_ids', [])) == 1
                      and not actor.get('support') and not actor.get('schematic')]
        if not candidates:
            continue
        folder=Path(shot['camera']).parent.parent
        try:
            manifest = json.loads((folder / 'people.json').read_text('utf8'))
            results = json.loads((folder / 'people-result.json').read_text('utf8')).get('results', [])
        except FileNotFoundError:
            continue
        for actor in candidates:
            person = actor['source_person_ids'][0]
            track=next((t for t in manifest['tracks'] if t['id']==person),None)
            if not track or len(track['runs'])!=1:continue
            run=track['runs'][0];t=np.rint(np.arange(n)*manifest['fps']/fps).astype(int)-run['first']
            if t.min()<0 or t.max()>=len(run['boxes']):continue
            rows=[row for row in results if row.get('person_id')==person and row.get('review_data_path')]
            if len(rows)!=1:continue
            row=rows[0]
            cache=Path(row['review_data_path'])/'projection-data.npz'
            if not cache.is_file():continue
            with np.load(cache,allow_pickle=False) as archive:
                points=archive['keypoints']
            samples=t+run['first']-row['first']
            if samples.min()<0 or samples.max()>=len(points):continue
            points=points[samples]
            cancel()
            found=measure(folder/'input.mp4',np.array(run['boxes'])[t,:4],points,data['width'],data['height'],fps)
            if found:actor['cropped_walk']=found


def fit(rig, actor, indices, rotations, roots, cameras, intrinsics, fps):
    from . import base_bodies
    from .previs_deck_contact import _positions,_rotate
    from .previs_detail_hand import _elbow
    from .previs_detail_back import _aim
    rest=np.array([rig.data.bones[n].head_local[:] for n in base_bodies.NAMES])@base_bodies.MODEL_TO_BODY
    old=_positions(rotations,roots,rest)
    adjusted=rotations.copy()
    # Keep the visible head at its established position; hanging thigh and calf directions
    # use the scene's vertical. Only the hidden step phase is an estimate.
    up=np.array([0.,0.,1.])
    speed=np.array(actor['cropped_walk']['speed_px'])[indices]
    depth=-np.einsum('ij,ij->i',old[:,15]-cameras[:,:3,3],cameras[:,:3,2])
    meters=speed*depth/intrinsics[:,0,0]
    phase=np.cumsum(meters)*np.pi/.43
    amount=np.clip(abs(meters)*fps/.60,0,1)
    for t in range(len(roots)):
        # The chest stripe belongs to one torso shell. Giving its four
        # weighted bones different turns folds the upper edge into a wedge.
        chest=rotations[t,9]
        upright=_rotate(chest@(rest[12]-rest[0]),up,np.pi)
        adjusted[t,[0,3,6,9,13,14]]=upright@chest
        stride_axis=cameras[t,:3,0].copy();stride_axis[2]=0
        stride_axis/=max(np.linalg.norm(stride_axis),1e-6)
        for side in (0,1):
            thigh,shin,foot,toe=1+side,4+side,7+side,10+side
            swing=amount[t]*np.sin(phase[t]+side*np.pi)
            for joint,child,lead in ((thigh,shin,.38*swing),(shin,foot,.24*swing-.10*amount[t])):
                vec=rotations[t,joint]@(rest[child]-rest[joint])
                turn=_rotate(vec,-up+stride_axis*lead,2.75)
                adjusted[t,joint]=turn@rotations[t,joint]
            adjusted[t,[foot,toe]]=turn@rotations[t,[foot,toe]]
    aligned=roots+old[:,15]-_positions(adjusted,roots,rest)[:,15]
    placed=_positions(adjusted,aligned,rest)
    for t in range(len(roots)):
        for side in (0,1):
            arm,elbow,wrist,palm=(i+side for i in (16,18,20,22))
            shoulder=placed[t,arm]
            mid,end=_elbow(shoulder,old[t,wrist],old[t,elbow],
                           np.linalg.norm(rest[elbow]-rest[arm]),np.linalg.norm(rest[wrist]-rest[elbow]))
            for joint,child,target in ((arm,elbow,mid-shoulder),(elbow,wrist,end-mid)):
                original=rotations[t,joint]
                adjusted[t,joint]=_aim(original@(rest[child]-rest[joint]),target)@original
            hand_turn=adjusted[t,elbow]@rotations[t,elbow].T
            adjusted[t,[wrist,palm]]=hand_turn@rotations[t,[wrist,palm]]
    return adjusted,aligned
