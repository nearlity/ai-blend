"""Recognize separate window-head highlights and trace each opening in a common side row."""
import numpy as np

def ray(uv,cam,lens):
    return (np.c_[uv,np.ones(len(uv))]@np.linalg.inv(lens).T*[1,-1,-1])@cam[:3,:3].T

def project_direction(direction,cam,lens):
    a=direction@cam[:3,:3]*[1,-1,-1]
    b=a@lens.T
    return b[:,:2]/b[:,2,None]

def measure(img,known,racks):
    import cv2

    h,w=known.shape
    grey=cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)
    # Strong local window header over substantially darker glazing on both sides of the aisle.
    binary=(grey>=max(145.,min(213.,float(np.quantile(grey,.94))))).astype('uint8')
    shapes,_=cv2.findContours(binary,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    if racks is None:
        return []
    (a,b),(c,d)=racks
    vx=(d-b)/(a-c)
    cands=[]
    for contour in shapes:
        x,y,ww,hh=cv2.boundingRect(contour)
        if not .008*w<=ww<=.115*w or hh<1 or hh>.075*h or ww<1.05*hh:
            continue
        mid=x+.5*ww
        if abs(mid-vx)<.07*w or y<.36*h:
            continue
        rank=int(mid>vx);k,off=racks[rank]
        if y<k*mid+off+.025*h:
            continue
        outline=grey[y:y+hh,x:x+ww]
        below=grey[y+hh+1:min(h,y+hh+max(4,round(.09*h))),x+ww//4:x+max(2,3*ww//4)]
        if not below.size or np.median(outline)-np.median(below)<32:
            continue
        bg=known[y:y+hh,x:x+ww]
        if not bg.size or bg.mean()<.50:
            continue
        # Keep the visible part of the opening. A frame edge leaves its lower sill unknown.
        strip=grey[y+hh:,x+int(.23*ww):x+max(2,int(.77*ww))]
        signal=strip.mean(1);cut=max(50.,np.median(outline)*.65)
        bright=np.flatnonzero((np.convolve((signal>cut).astype(float),np.ones(3),mode='valid')>=3)&(np.arange(max(0,len(signal)-2))>.12*h)) if len(signal)>=3 else []
        bottom=int(y+hh+(bright[0] if len(bright) else len(signal)))
        cands.append(dict(box=[float(max(0,x-.12*ww)),float(y),float(min(w,x+1.12*ww)),float(bottom)],side=rank,span=ww))
    if not cands:
        return []
    # Choose a repeated window row, independent of the separately bright upper light strips.
    family=max(([q for q in cands if abs(q['box'][1]-r['box'][1])<.07*h] for r in cands),key=lambda group:(min(sum(t['side']==0 for t in group),sum(t['side']==1 for t in group)),len(group),sum(t['span'] for t in group)))
    return sorted(family,key=lambda t:t['box'][0]) if len(family)>=3 else []

def boxpoints(box):
    x,y,X,Y=box
    return np.array([[x,y],[X,y],[X,Y],[x,Y]])

def transfer(uv,src,k_src,dst,k_dst):
    return project_direction(ray(uv,src,k_src),dst,k_dst)

def tracks(observations,cameras,lens,ref,size):
    from scipy.optimize import linear_sum_assignment

    width,height=size
    groups=[]
    for tick,windows in observations:
        for side in (0,1):
            matches=[x for x in windows if x['side']==side]
            active=[g for g in groups if g['side']==side and tick-g['seen'][-1][0] <= max(1,len(cameras)*.44)]
            new=set(range(len(matches)))
            if active and matches:
                boxes=np.array([w['box'] for w in matches]);xy=np.c_[(boxes[:,0]+boxes[:,2])*.5,boxes[:,1]]
                gaps=boxes[:,2]-boxes[:,0]
                centers=[];widths=[]
                for g in active:
                    last,box=g['seen'][-1];top=transfer(boxpoints(box)[:2],cameras[last],lens(last),cameras[tick],lens(tick))
                    centers.append(top.mean(0));widths.append(np.linalg.norm(top[1]-top[0]))
                errors=np.linalg.norm(np.array(centers)[:,None]-xy[None],axis=-1)
                ratios=np.array(widths)[:,None]/np.maximum(1,gaps)[None,:]
                cost=errors+abs(np.log(ratios))*2.
                ri,ci=linear_sum_assignment(cost)
                for i,j in zip(ri,ci):
                    if errors[i,j]>max(.025*width,.83*min(widths[i],gaps[j])) or not .43<ratios[i,j]<2.25:
                        continue
                    active[i]['seen'].append((tick,matches[j]['box']));new.remove(j)
            for j in sorted(new):
                groups.append(dict(side=side,seen=[(tick,matches[j]['box'])]))
    confirmed=[]
    for group in groups:
        if len(group['seen'])<2:
            continue
        inferred=[transfer(boxpoints(b),cameras[t],lens(t),cameras[ref],lens(ref)) for t,b in group['seen']]
        bounds=np.array([[q[:2,0].min(),q[:2,1].mean(),q[:2,0].max(),q[2:,1].mean()] for q in inferred])
        x,y,X,Y=np.median(bounds,axis=0)
        if X-x<2:continue
        residual=np.linalg.norm(np.c_[(bounds[:,0]+bounds[:,2]-x-X)*.5,bounds[:,1]-y],axis=1)
        if np.median(residual)>max(3.,(X-x)*.45):
            continue
        confirmed.append(dict(side=group['side'],box=[x,y,X,Y],ticks=[int(t) for t,b in group['seen']],residual_px=np.round(residual,3).tolist()))
    # Ambiguous overlapping openings cannot both cut one solid wall.
    chosen=[]
    for win in sorted(confirmed,key=lambda r:(-len(r['ticks']),np.median(r['residual_px']))):
        x,y,X,Y=win['box']
        if any(w['side']==win['side'] and min(X,w['box'][2])-max(x,w['box'][0])>-.7 for w in chosen):
            continue
        chosen.append(win)
    return sorted(chosen,key=lambda r:r['box'][0])

