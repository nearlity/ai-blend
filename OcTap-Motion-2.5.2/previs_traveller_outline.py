"""Read cropped travelling garments from direct exposures of an independently tracked subject."""
from pathlib import Path
import json
import numpy as np


def bands(frame, box, rivals=()):
    import cv2
    H,W=frame.shape[:2]
    x,y,x1,y1=map(float,box)
    width,height=x1-x,y1-y
    if (width<24 or height<.45*H or width>.55*W or y>.08*H or x<.025*W or x1>.975*W):
        return []
    left=max(0,int(x-.26*width));right=min(W,int(x1+.26*width))
    top=max(0,int(y-.12*height));bottom=min(H,int(y1+.06*height))
    image=frame[top:bottom,left:right].copy()
    scale=min(1.,300/max(image.shape[:2]))
    if scale<1:image=cv2.resize(image,None,fx=scale,fy=scale,interpolation=cv2.INTER_AREA)
    yy,xx=np.indices(image.shape[:2])
    xs=xx/scale+left
    ys=yy/scale+top
    nx=(xs-x)/width;ny=(ys-y)/height
    mask=np.full(image.shape[:2],cv2.GC_BGD,np.uint8)
    mask[(nx>=-.15)&(nx<=1.15)&(ny<1.03)]=cv2.GC_PR_BGD
    mask[(nx>.04)&(nx<.98)&(ny<.98)]=cv2.GC_PR_FGD
    seed=(nx>.4)&(nx<.64)&(ny>.25)&(ny<.60)
    if not seed.any():return []
    competing=np.zeros_like(seed)
    for bx,by,bx1,by1 in rivals:
        competing|=(xs>bx)&(xs<bx1)&(ys>by)&(ys<by1)
    if np.mean(competing[seed])>.045:return []
    mask[seed]=cv2.GC_FGD;mask[competing&~seed]=cv2.GC_BGD
    if len(np.unique(mask))<3:return []
    try:cv2.grabCut(image,mask,None,np.zeros((1,65)),np.zeros((1,65)),3,cv2.GC_INIT_WITH_MASK)
    except cv2.error:return []
    rgba=cv2.cvtColor(cv2.GaussianBlur(image,(3,3),0),cv2.COLOR_BGR2LAB).astype(float)
    _,labels=cv2.connectedComponents((mask%2).astype(np.uint8))
    names,counts=np.unique(labels[seed],return_counts=True)
    chosen=int(names[counts.argmax()])
    if not chosen:return []
    silhouette=labels==chosen
    edges=[]
    for level in (.26,.32,.42,.49):
        row=round((y+level*height-top)*scale)
        column=round((x+.52*width-left)*scale)
        found=[]
        for yy in range(max(0,row-2),min(row+3,image.shape[0])):
            spans=np.flatnonzero(np.diff(np.r_[False,silhouette[yy],False].astype(int))).reshape(-1,2)
            matches=[(lo,hi) for lo,hi in spans if lo<column<hi]
            if len(matches)==1:found.append(matches[0])
        if len(found)<3:continue
        lo,hi=np.median(found,axis=0).astype(int)
        if not .43*width*scale<hi-lo<1.2*width*scale:continue
        if lo<4 or hi+4>=image.shape[1] or np.any(competing[max(0,row-1):row+2,lo:hi]):continue
        left_diff=rgba[max(0,row-2):row+3,lo:lo+3].mean((0,1))-rgba[max(0,row-2):row+3,lo-3:lo].mean((0,1))
        right_diff=rgba[max(0,row-2):row+3,hi-3:hi].mean((0,1))-rgba[max(0,row-2):row+3,hi:hi+3].mean((0,1))
        if min(np.linalg.norm(left_diff),np.linalg.norm(right_diff))<3.5:continue
        edges.append([round(row/scale+top,2),round(lo/scale+left,2),round(hi/scale+left,2)])
    if len(edges)>=3:
        # A sleeve fold can make one horizontal cut stop inside the garment.
        # Retain boundary samples connected to the same vertical contour.
        mid=np.median(np.asarray(edges)[:,1:],axis=0)
        edges=[row for row in edges if np.max(np.abs(np.asarray(row[1:])-mid))<=.085*width]
    return edges


def measure(shot, directory, size, fps, cancel):
    import cv2
    directory=Path(directory)
    source=directory/'input.mp4'
    focus_path=directory/'people-focus.json';people_path=directory/'people.json'
    if not source.is_file() or not people_path.is_file() or not focus_path.is_file():return
    read=lambda p:json.loads(p.read_text('utf-8-sig'))
    focus=read(focus_path)
    selected=[str(k) for k,v in focus.get('reasons',{}).items() if v=='source_confirmed_travel']
    if len(selected)!=1:return
    actor=[a for a in shot.get('actors',[]) if list(map(str,a.get('source_person_ids',[])))==selected]
    if len(actor)!=1 or any(actor[0].get(k) for k in ('schematic','occluded_passer','seated_profile','complete_partial','support','hand_supports')):return
    people=read(people_path)
    if min(people.get('width',0),people.get('height',0),people.get('fps',0))<=0:return
    tracks=people.get('tracks',[]);pick=[t for t in tracks if str(t['id'])==selected[0]]
    if len(pick)!=1:return
    direct=[run for run in pick[0]['runs'] if len(run.get('observed',()))==len(run['boxes']) and sum(run['observed'])>=.48*people['fps']]
    if len(direct)!=1:return
    run=direct[0];cap=cv2.VideoCapture(str(source))
    try:
        native=cap.get(cv2.CAP_PROP_FPS);width=cap.get(cv2.CAP_PROP_FRAME_WIDTH);height=cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
        if not native or min(width,height)<=0:return
        ratios=np.array([width/people['width'],height/people['height']]*2)
        factor=np.array([size[1]/height,size[0]/width,size[0]/width])
        freq=people['fps'];step=max(3,round(freq/5));phase=round(freq*.06)
        frames=[];raw=[]
        used=set()
        for target in range(phase,len(run['boxes']),step):
            choices=[i for i in range(max(0,target-step//3),min(len(run['boxes']),target+step//3+1)) if run['observed'][i] and i not in used]
            if not choices:continue
            pos=min(choices,key=lambda i:(abs(i-target),i));used.add(pos)
            if not run['observed'][pos]:continue
            t=run['first']+pos
            rivals=[ratios*r['boxes'][t-r['first']] for other in tracks if str(other['id'])!=selected[0]
                    for r in other['runs'] if r['first']<=t<r['end']]
            cap.set(cv2.CAP_PROP_POS_FRAMES,round(t*native/freq));ok,frame=cap.read()
            if not ok:continue
            cancel()
            rows=bands(frame,np.asarray(run['boxes'][pos])*ratios,rivals)
            # Two surviving rows can both lie on a coat seam beside an occluder.
            if len(rows)>=3:
                frames.append(round(t*fps/freq));raw.append((np.asarray(rows)*factor).round(2).tolist())
        if len(frames)<4 or frames[-1]-frames[0]<.48*fps:return
        actor[0]['travel_garment']={'source_id':selected[0],'local_frames':frames,'bands':raw,
                                   'observed_start':round(run['first']*fps/freq),
                                   'observed_end':round((run['end']-1)*fps/freq),'size':list(size)}
    finally:cap.release()




