"""Fit the fixed sides of large openings observed during a moving shot."""
import numpy as np

try:
    from .blockout_structure import _mesh
except ImportError:
    from blockout_structure import _mesh


def _jambs(image, mask):
    import cv2
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    lines = cv2.HoughLinesP(cv2.Canny(gray, 30, 82), 1, np.pi/180, 22,
                            minLineLength=int(h*.25), maxLineGap=int(h*.14))
    if lines is None:
        return {}
    y = np.arange(int(h*.04), int(h*.90))
    hits = {}
    for x1, y1, x2, y2 in lines[:, 0]:
        if y2 == y1 or abs(x2-x1) > abs(y2-y1)*.16:
            continue
        slope = (x2-x1)/(y2-y1)
        center = x1+slope*(y-y1)
        for side in (-1, 1):
            inside = np.rint(center[:, None]+side*np.array([5,9,14,20,28])).astype(int)
            outside = np.rint(center[:, None]-side*np.array([4,8,12,17])).astype(int)
            valid = (inside.min(1)>=0)&(inside.max(1)<w)&(outside.min(1)>=0)&(outside.max(1)<w)
            if not valid.any():
                continue
            inside = inside.clip(0,w-1)
            outside = outside.clip(0,w-1)
            gi = np.median(gray[y[:,None],inside],axis=1)
            go = np.median(gray[y[:,None],outside],axis=1)
            known = (mask[y[:,None],inside].mean(1)>.5)&(mask[y[:,None],outside].mean(1)>.5)
            for tone, good in [('dark',(gi<62)&(go-gi>42)),('bright',(gi>169)&(gi-go>45))]:
                good &= valid
                visible = np.sum(good & known)
                if good.sum()<h*.32 or visible<h*.07 and good.sum()<h*.56:
                    continue
                if not good[:h//3].any() or not good[h//2:].any():
                    continue
                score = (good.sum()+.5*visible)/len(y)
                key = (tone, side)
                if key not in hits or score>hits[key][1]:
                    hits[key] = (float(x1+slope*(h*.5-y1)),float(score),float(visible/h))
    return hits


def _ledge(image, mask):
    """Stacked, overlapping horizontal timber edges low in the unobstructed image."""
    import cv2
    h,w = mask.shape
    edges = cv2.Canny(cv2.cvtColor(image,cv2.COLOR_BGR2GRAY),34,86)
    edges[~mask] = 0
    lines = cv2.HoughLinesP(edges,1,np.pi/180,20,minLineLength=int(w*.17),maxLineGap=int(w*.035))
    if lines is None:
        return None
    rows = []
    for x,y,u,v in lines[:,0]:
        if x>u:
            x,u,y,v = u,x,v,y
        if (y+v)/2<h*.54 or abs(y-v)>(u-x)*.14:
            continue
        xx=np.linspace(x,u,16).astype(int)
        yy=np.linspace(y,v,16).astype(int)
        blue,green,red=image[np.minimum(yy+2,h-1),xx].astype(float).T
        if np.mean((red>blue+12)&(green>blue+3)&mask[yy,xx])>=.46:
            rows.append((x,u,(y+v)/2))
    for left,right,y in sorted(rows,key=lambda r:r[1]-r[0],reverse=True):
        group=[(a,b,k) for a,b,k in rows if min(b,right)-max(a,left)>(right-left)*.38 and abs(k-y)<h*.27]
        heights={round(k/max(2,h*.022)) for a,b,k in group}
        if len(heights)>=3 and max(heights)-min(heights)>=3:
            return (float(np.median([a for a,b,k in group])),float(np.median([b for a,b,k in group])),
                    float(min(k for a,b,k in group)),float(max(k for a,b,k in group)))
    return None


def _views(observed, width):
    candidates=[]
    for tone in ('bright','dark'):
        sides={}
        for side in (1,-1):
            track=[(f,*hits[tone,side]) for f,hits in observed if (tone,side) in hits]
            if len(track)<3 or sum(v>.11 for f,x,s,v in track)<2 or np.ptp([x for f,x,s,v in track])<width*.16:
                continue
            sides[side]=track
        if not sides:
            continue
        pairs=[]
        backwards=[]
        for f,hits in observed:
            if (tone,1) in hits and (tone,-1) in hits:
                left,right=hits[tone,1][0],hits[tone,-1][0]
                if right-left>width*.25:pairs.append((f,left,right))
                if left-right>width*.25:backwards.append(f)
        # The dark wall on either side of a bright opening supplies opposite
        # edges. Those two exterior regions cannot form a second aperture.
        if len(backwards)>=2 and not pairs:
            for side in list(sides):
                sides[side]=[s for s in sides[side] if s[0]<min(backwards) or s[0]>max(backwards)]
                if len(sides[side])<3 or sum(s[3]>.11 for s in sides[side])<2:
                    del sides[side]
        if not sides:continue
        if len(pairs)<2:
            best=max(sides,key=lambda side:sum(v for f,x,s,v in sides[side]))
            sides={best:sides[best]}
            pairs=[]
        anchor=(pairs[len(pairs)//2][0] if pairs else
                max(next(iter(sides.values())),key=lambda s:(s[2],s[3]))[0])
        candidates.append((tone,sides,pairs,anchor))
    if len(candidates)==2:
        bright,dark=candidates
        frames=lambda item:{f for track in item[1].values() for f,x,s,v in track if v>.10}
        a,b=frames(bright),frames(dark)
        if len(a&b)>.5*min(len(a),len(b)):
            return [max(candidates,key=lambda item:(len(item[2]),len(frames(item))))]
    return candidates


def _edge_world(track, height, width, cameras, matrices):
    """Triangulate a vertical jamb from horizontal bearings, with reprojection consensus."""
    ids=np.array([f for f,x,s,v in track])
    px=np.array([x for f,x,s,v in track])
    weights=np.array([(.15+v)*s for f,x,s,v in track])
    k=matrices[ids] if matrices.ndim==3 else np.broadcast_to(matrices,(len(ids),3,3))
    pixels=np.column_stack((px,np.full(len(px),height*.5),np.ones(len(px))))
    local=(np.linalg.inv(k)@pixels[...,None])[...,0]*[1,-1,-1]
    direction=np.einsum('nij,nj->ni',cameras[ids,:3,:3],local)[:,:2]
    direction/=np.maximum(np.linalg.norm(direction,axis=1,keepdims=True),1e-8)
    normal=np.column_stack((-direction[:,1],direction[:,0]))
    origins=cameras[ids,:2,3]
    rhs=(normal*origins).sum(1)
    best_score=0.;best=None
    for i in range(len(ids)):
        for j in range(i):
            a=normal[[i,j]]
            if abs(np.linalg.det(a))<.065:continue
            point=np.linalg.solve(a,rhs[[i,j]])
            diff=point-origins
            axial=(diff*direction).sum(1)
            residual=abs(normal@point-rhs)*k[:,0,0]/np.maximum(.1,axial)
            match=(axial>1.)&(axial<80.)&(residual<width*.055)
            if match.sum()<3 or np.ptp(px[match])<.16*width:continue
            score=float(np.sum(weights[match]*(1.-residual[match]/(width*.075))))
            if score>best_score:
                weight=np.sqrt(weights[match])
                best=np.linalg.lstsq(normal[match]*weight[:,None],rhs[match]*weight,rcond=None)[0]
                best_score=score
    return best


def _passage_contrast(samples, views, intervals):
    """Estimate one stable shadow and daylight value from the sides of the tracked jambs."""
    import cv2
    frames={frame:(image,mask) for frame,image,_,mask in samples}
    levels={'dark':[],'bright':[]}
    for (tone,sides,_,_),(first,end) in zip(views,intervals):
        for side,track in sides.items():
            for frame,x,_,_ in track:
                if not first<=frame<end:continue
                image,mask=frames[frame]
                h,w=mask.shape
                columns=np.clip(round(x)+side*np.arange(5,22),0,w-1)
                rows=slice(round(h*.12),round(h*.72))
                pixels=image[rows,columns][mask[rows,columns]]
                if len(pixels)<30:continue
                luma=cv2.cvtColor(pixels.reshape(-1,1,3),cv2.COLOR_BGR2GRAY).ravel()
                selected=luma[luma<62] if tone=='dark' else luma[luma>169]
                if len(selected)>=len(luma)*.40:
                    levels[tone].append(float(np.percentile(selected,75 if tone=='bright' else 50))/255)
    if min(map(len,levels.values()))<2:return None
    black=np.median(levels['dark'])
    white=np.percentile(levels['bright'],80)
    # Camera values are display-referred. The Workbench studio attenuates
    # vertical surfaces. Recover the measured highlight on the distant card.
    shadow=float(np.clip(black**2.2,.006,.075))
    daylight=float(np.interp(white*255,[153,181,204,223,237],[1,2,4,8,16]))
    return [shadow,shadow*1.04,shadow*1.10],[daylight]*3


def fit(samples, cameras, matrices, floor, actor_far, actor_points, extra_views=None, actor_tracks=()):
    if len(samples)<4:return [],{}
    forward=-cameras[[s[0] for s in samples],:3,2]
    if np.ptp(cameras[:,:3,3],axis=0).max()<.10 and np.min(forward@forward.T)>.998:
        return [],{}
    if np.max(np.abs(forward[:,2]))>.85:
        return [],{}
    h,w=samples[0][2].shape
    observed=[(f,_jambs(im,mask)) for f,im,z,mask in samples]
    edges={}
    for _,hits in observed:
        for key,(x,_,_) in hits.items():
            edges.setdefault(key,[]).append(x)
    if extra_views is not None and any(len(xs)>=2 and np.ptp(xs)>w*.08 for xs in edges.values()):
        additions=extra_views({f for f,_ in observed})
        observed.extend((f,_jambs(im,mask)) for f,im,_,mask in additions)
        observed.sort(key=lambda entry:entry[0])
        samples=[*samples,*additions]
    views=_views(observed,w)
    if not views:return [],{}
    views.sort(key=lambda item:item[3])
    intervals=[(0,len(cameras))]*len(views)
    if len(views)==2:
        # A foreground crossing or a dark interior can disconnect the exterior
        # and reverse-angle observations. Do not overlay both sets at once when
        # their reconstructed cameras face the same way.
        first,last=views[0][3],views[1][3]
        if cameras[first,:3,2]@cameras[last,:3,2]>.8:
            import cv2
            transition=[]
            for f,image,_,mask in samples:
                if first+(last-first)*.28<f<last-(last-first)*.08 and mask.mean()>.06:
                    luma=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)[mask]
                    if np.mean(luma<65)>.72:
                        transition.append((np.mean(luma>95)+np.median(luma)/2550,f))
            if transition:
                _,cut=min(transition)
                intervals=[(0,cut),(cut,len(cameras))]
            else:
                views=[max(views,key=lambda item:(len(item[2]),sum(len(t) for t in item[1].values())))]
                intervals=[(0,len(cameras))]
    rows=[];evidence=[]
    roots=np.asarray(actor_points,float).reshape(-1,3)
    def project(frame,x,y,depth):
        k=matrices if matrices.ndim==2 else matrices[frame]
        ray=np.linalg.solve(k,[x,y,1.])*[1,-1,-1]
        return cameras[frame,:3,3]+depth*(cameras[frame,:3,:3]@ray)
    def axes(frame):
        right=cameras[frame,:3,0].copy()
        right[2]=0
        right/=max(1e-8,np.linalg.norm(right))
        return right,np.array([-right[1],right[0],0.])
    def clearance(frame,normal):
        origin=cameras[frame,:3,3]
        distances=(roots-origin)@normal if len(roots) else []
        return max(2.,float(actor_far),max(distances,default=0.)+1.2,
                   float(((cameras[:,:3,3]-origin)@normal).max())+.8)
    def box(name,start,end,bottom,top,thickness,normal,color):
        # _mesh reverses this face at the camera side of the extrusion.
        if np.cross(end-start,[0.,0.,1.])@normal<0.:
            start,end=end,start
        face=np.array([start,end,end,start]);face[:,2]=[bottom,bottom,top,top]
        rows.append(_mesh(name,[(face,face+normal*thickness)],color))
    measured=_passage_contrast(samples,views,intervals) if len(set(intervals))==2 else None
    shadow,daylight=measured or ([.135,.14,.15],[.81,.82,.80])
    for (tone,sides,pairs,frame),(first,end) in zip(views,intervals):
        start_row=len(rows)
        right,normal=axes(frame)
        safe=clearance(frame,normal)+1.6
        distance=safe
        if pairs:
            _,left,right_px=next(p for p in pairs if p[0]==frame)
            borders={1:left,-1:right_px}
        else:
            side,track=next(iter(sides.items()))
            usable=[s for s in track if first<=s[0]<end and s[3]>.15]
            if len(usable)>=3:
                frame=usable[len(usable)//2][0]
                right,normal=axes(frame)
                safe=clearance(frame,normal)+1.6
                distance=safe
            borders={side:next(x for f,x,s,v in track if f==frame)}
        measured={side:_edge_world([s for s in track if first<=s[0]<end],h,w,cameras,matrices)
                  for side,track in sides.items() if sum(first<=s[0]<end for s in track)>=3}
        for side,xy in measured.items():
            if xy is None:continue
            offset=xy-cameras[frame,:2,3]
            along=float(offset@normal[:2])
            if 1.<along<distance:
                distance=along
        axis_gain=max(.4,float(-cameras[frame,:3,2]@normal))
        # A distant extra can stand in front of a wall but behind its fitted
        # plane. Check the projected body against the solid sides, including
        # frames when the opening was outside the image.
        if not actor_tracks:distance=safe
        for _ in range(3):
            plane=cameras[frame,:3,3]+distance*normal
            borders_world={side:project(frame,x,h/2,distance/axis_gain) for side,x in borders.items()}
            required=distance
            for indices,positions in actor_tracks:
                valid=(indices>=first)&(indices<end)
                origin=cameras[indices[valid],:3,3]
                actor=positions[valid]
                rays=actor-origin
                reach=rays@normal
                fraction=((plane-origin)@normal)/np.maximum(reach,1e-6)
                intersection=origin+rays*fraction[:,None]
                for side,edge in borders_world.items():
                    inside=(intersection-edge)@right*side<.35
                    at_risk=inside&(fraction>0)&(reach>0)&(fraction<1.05)
                    if at_risk.any():
                        required=max(required,float(((actor[at_risk]-cameras[frame,:3,3])@normal).max())+.55)
            if required<=distance+.001:break
            distance=required
        depth=distance/axis_gain
        span=np.linalg.norm(project(frame,w,h/2,depth)-project(frame,0,h/2,depth))
        high=max(floor+2.6,project(frame,w/2,-h*.4,depth)[2])
        jambs={side:project(frame,x,h/2,depth) for side,x in borders.items()}
        center=np.mean(list(jambs.values()),axis=0)
        wall=[.53,.52,.50] if tone=='dark' else shadow
        reveal=[.42,.42,.41] if tone=='dark' else [.34,.35,.36]
        for side,edge in jambs.items():
            outside=edge-right*side*span*1.8
            trim=edge-right*side*span*.022
            # The reveal occupies the innermost strip of the wall. Two front
            # faces spanning that same strip interfere at an oblique view.
            box('入口侧墙',trim,outside,floor-.03,high,max(.18,span*.06),normal,wall)
            box('入口侧壁',edge,trim,floor-.03,high,span*.14,normal,reveal)
        if len(jambs)==2:
            # Use the upper crop as a conservative lintel bound when the top
            # of the actual opening is out of shot.
            lintel=max(floor+2.2,project(frame,w/2,-h*.025,depth)[2])
            if high>lintel+.03:
                recess=normal*.005
                box('入口上沿',jambs[1]+recess,jambs[-1]+recess,lintel,high,span*.06,normal,wall)
        rear=center+normal*max(span*.70,safe-distance+1.)
        rear_span=span*max(1.,safe/distance)*2.4
        box('内景后墙' if tone=='dark' else '外景远面',rear-right*rear_span,rear+right*rear_span,
            floor-.04,high+rear_span*.5,.18,normal,shadow if tone=='dark' else daylight)
        if tone=='bright' and measured and max(daylight)>1:
            rows[-1]['backlit']=True
        if len(intervals)>1:
            for obj in rows[start_row:]:obj['sample_range']=[first,end]
        evidence.append(dict(tone=tone,frame=frame,depth=round(depth,3),interval=[first,end],edges={str(k):round(v,2) for k,v in borders.items()},
                             confirmations=sorted({f for track in sides.values() for f,x,s,v in track})))
    ledges=[(f,b) for f,im,z,mask in samples if (b:=_ledge(im,mask))]
    if len(ledges)>=2:
        f,(l,r,top,bottom)=max(ledges,key=lambda v:v[1][1]-v[1][0])
        right,normal=axes(f)
        edges=[(t,(rect[0]+rect[1])/2,1.,1.) for t,rect in ledges]
        xy=_edge_world(edges,h,w,cameras,matrices) if len(edges)>=3 else None
        wall_depth=min((obs['depth'] for obs in evidence if obs['interval'][0]<=f<obs['interval'][1]),default=clearance(f,normal))
        d=wall_depth*.8 if xy is None else float((xy-cameras[f,:2,3])@normal[:2])/max(.4,float(-cameras[f,:3,2]@normal))
        d=float(np.clip(d,min(1.2,wall_depth*.80),wall_depth*.90))
        a=project(f,l,top,d);b=project(f,r,top,d)
        height=max(floor+.20,float((a[2]+b[2])/2))
        box('堆料台',a,b,floor,height,max(.22,np.linalg.norm(b-a)*.32),normal,[.50,.48,.46])
        if len(intervals)>1:
            rows[-1]['sample_range']=list(next(span for span in intervals if span[0]<=f<span[1]))
    if len(intervals)==2 and intervals[0]!=intervals[1]:
        # In the observed dark passage the exterior falls into shadow before
        # the reverse view reveals the bright exit. Match both sets at that
        # exposure so a missing view never produces a single-frame flash.
        cut=intervals[0][1]
        dark=shadow
        times=sorted({f for f,_,_,_ in samples})
        before=max(f for f in times if f<cut)
        after=min(f for f in times if f>cut)
        for row in rows:
            start,end=row['sample_range']
            if end==cut and before<cut-1 and row['color']!=dark:
                row['tone_samples']=[[before,row['color']],[cut-1,dark]]
            elif start==cut and after>cut and row['color']!=dark:
                row['tone_samples']=[[cut,dark],[after,row['color']]]
    return rows,dict(openings=evidence,stack_samples=[f for f,_ in ledges] if len(ledges)>=2 else [])
