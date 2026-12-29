"""Reconstruct a very short reverse angle only with line and cast support."""
from pathlib import Path
import numpy as np


def witness(facts):
    labels=str((facts.get('layout') or {}).get('landmarks') or ()).lower()
    return (('basketball court' in labels or '篮球场' in labels) and
            ('basketball hoop' in labels or '篮筐' in labels or
             ('scoreboard' in labels and 'audience' in labels)))


def _rectangles(im,quad):
    import cv2
    h,w=im.shape[:2]
    lab=cv2.cvtColor(cv2.resize(im,(640,360)),cv2.COLOR_BGR2LAB).astype(np.float32)
    lo=lab[90:280:3,120:530:3]
    bins=np.rint(lo/[24,14,14]).astype(int)
    colors,count=np.unique(bins.reshape(-1,3),axis=0,return_counts=True)
    for j in (-count).argsort()[:13]:
        col=np.median(lo[np.all(bins==colors[j],axis=2)],axis=0)
        diff=(lab-col)/np.asarray([23.,11.,11.],np.float32)
        m=(np.sum(diff*diff,axis=2)<=1.21).astype(np.uint8)
        m[:85]=0
        m[285:]=0
        m=cv2.morphologyEx(m,cv2.MORPH_OPEN,np.ones((5,5),np.uint8))
        m=cv2.morphologyEx(m,cv2.MORPH_CLOSE,np.ones((9,21),np.uint8))
        contours,_=cv2.findContours(m,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
        for z in contours:
            if cv2.contourArea(z)<4200:
                continue
            hull=cv2.convexHull(z)
            corners=cv2.approxPolyDP(hull,.045*cv2.arcLength(hull,True),True)[:,0,:]
            if len(corners)==4 and cv2.contourArea(hull)<33000:
                pts=quad(corners,w,h)
                if pts is not None:
                    yield pts


def _coherent(candidates,n,h):
    # A second vote must come from a different source frame, never from padding.
    best={}
    for _,seed in candidates:
        group={}
        for index,corners in candidates:
            err=np.linalg.norm(corners-seed,axis=1).max()
            if err<h*.054 and (index not in group or err<group[index][0]):
                group[index]=(err,corners)
        if len(group)>len(best):
            best=group
    if len(best)<max(4,.70*n):
        return
    t=sorted(best)
    pts=np.array([best[i][1] for i in t])
    avg=np.median(pts,axis=0)
    shift=np.median(pts-avg,axis=1)
    trajectory=np.stack([np.interp(np.arange(n),t,x) for x in shift.T],axis=1)
    return avg+trajectory[:,None,:]


def _edges(frames,ts,boxes,xy):
    """Only follow a player into a short gap at the cut with a two-way match."""
    import cv2
    h,w=frames[0].shape[:2]
    for side,step in ((0,-1),(-1,1)):
        i=int(ts[side])
        gap=i if step<0 else len(frames)-1-i
        if gap<=0 or gap>min(3,len(frames)//3):
            continue
        box=np.asarray(boxes[side]).round().astype(int)
        pad=int(max(5,(box[3]-box[1])*.16))
        def match(before,after,b):
            x,y,u,v=b
            if min(x,y,w-u,h-v)<pad or min(u-x,v-y)<12:
                return
            patch=before[y:v,x:u]
            if np.std(patch.astype(float),axis=(0,1)).mean()<13.:
                return
            window=after[y-pad:v+pad,x-pad:u+pad]
            _,score,_,where=cv2.minMaxLoc(cv2.matchTemplate(window,patch,cv2.TM_CCOEFF_NORMED))
            delta=np.asarray(where)-pad
            if score>.8 and np.linalg.norm(delta)<.92*pad:
                return delta
        point=xy[side].copy()
        for _ in range(gap):
            shift=match(frames[i],frames[i+step],box)
            if shift is None:
                break
            box+=np.tile(shift,2)
            back=match(frames[i+step],frames[i],box)
            if back is None or np.linalg.norm(shift+back)>2:
                break
            point+=shift
            i+=step
            yield i,point.copy(),int(ts[side])


def _short_rim(frames,geometry,members):
    import cv2
    if __package__:
        from . import previs_court_ball as ball
    else:
        import previs_court_ball as ball
    h,w=frames[0].shape[:2]
    scale=float(np.median([r['box'][3]-r['box'][1] for r in members]))
    if len(frames)<6 or not .12*h<scale<.49*h:
        return
    rims=[]
    for ratio in (1.,.85,1.08):
        d=round(scale*.134*ratio,1)
        if d<max(8,w/130):
            continue
        center=ball._hoop([ball.regions(frame,d,cv2) for frame in frames],d,h)
        if center is None:
            continue
        mid=np.mean(geometry,axis=1)
        side=np.sign(mid[:,0]-w*.5)
        dx=(center[:,0]-mid[:,0])*side
        dy=mid[:,1]-center[:,1]
        if np.mean((dx>0)&(dx<1.4*scale)&(dy>.7*scale)&(dy<2.1*scale))<.85:
            continue
        for other in rims:
            if np.max(np.linalg.norm(center-other,axis=1))<.68*d:
                return ((center+other)*.5).round(2).tolist()
        rims.append(center)


def prepare(shot,members,w,h,facts,cancel):
    if (not witness(facts) or len(members)<3 or len(members)!=len(shot.get('actors',())) or
            not shot.get('pose_observations') or shot.get('stage_roles',{}).get('kind')!='unknown'):
        return
    import cv2
    if __package__:
        from .previs_court_stage import _quad,_jersey
    else:
        from previs_court_stage import _quad,_jersey
    n=shot['end']-shot['first']
    cap=cv2.VideoCapture(str(Path(shot['pose_observations']).parents[1]/'input.mp4'))
    frames=[]
    candidates=[]
    try:
        for i in range(n):
            cancel()
            ok,im=cap.read()
            if not ok or im.shape[:2]!=(h,w):
                return
            candidates.extend((i,r) for r in _rectangles(im,_quad))
            frames.append(im)
    finally:
        cap.release()
    geometry=_coherent(candidates,n,h)
    if geometry is None:
        return
    plans=[]
    start=shot['first']+1
    for r in members:
        ts=np.flatnonzero(r['valid'][:n])
        if len(ts)<max(3,.5*n):
            continue
        boxes=r['boxes'][ts]
        xy=np.stack([(boxes[:,0]+boxes[:,2])*.5,boxes[:,3]],axis=1)
        if (np.median(xy[:,1])<np.median(geometry[:,:2,1])-.1*h or
                not .09*h<np.median(boxes[:,3]-boxes[:,1])<.55*h):
            continue
        score=np.median([_jersey(frames[t],box) for t,box in zip(ts,boxes)])
        # On the near sideline a neutral uniform is distinct from both squads.
        level=[]
        for t,(x,y,u,v) in zip(ts,boxes):
            crop=frames[t][int(y+.23*(v-y)):int(y+.71*(v-y)),int(x+.26*(u-x)):int(u-.26*(u-x))]
            if crop.size:
                level.append(np.median(crop.max(axis=2)))
        team='light' if score>.38 else 'dark'
        if np.median(xy[:,1])>.8*h and level and np.median(level)<74:
            team='official'
        samples=[dict(frame=int(t+start),xy=pt.round(2).tolist(),pose=r['joints'][t].round(3).tolist())
                 for t,pt in zip(ts,xy)]
        edges=list(_edges(frames,ts,boxes,xy))
        for t,point,ref in edges:
            samples.append(dict(frame=start+t,xy=point.round(2).tolist(),pose=r['joints'][ref].round(3).tolist()))
        samples.sort(key=lambda s:s['frame'])
        plans.append(dict(segment=r['segment'],team=team,source_tracks=r['tracks'],
                          confirmed=len(ts),edge_support=len(edges),samples=samples,native=[samples[0]['frame'],samples[-1]['frame']]))
    if len(plans)<3 or len({p['team'] for p in plans})<2:
        return
    lane=[[int(start+t),*p.round(2).ravel().tolist()]for t,p in enumerate(geometry)]
    court=dict(plans=plans,lane=lane,surrounds=list(facts['layout']['landmarks']))
    if 'basketball hoop' in str(court['surrounds']).lower() or '篮筐' in str(court['surrounds']):
        rim=_short_rim(frames,geometry,members)
        if rim is not None:
            court['rim']=rim
    shot['stage_roles']['court']=court
