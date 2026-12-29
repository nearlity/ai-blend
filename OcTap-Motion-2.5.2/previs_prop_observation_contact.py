"""Short movable-object tracks and hand assignments on the original time line.

Small objects require repeated local visual support as well as a holding
candidate. Cloth and opening fans can also be proposed by motion and shape.
A spot is (local exposure, centre_x, centre_y, width, height, area).
"""
from collections import defaultdict

import cv2
import numpy as np


if __package__:
    from . import previs_prop_compact as compact
    from .previs_corridor_camera import _affine
else:
    import previs_prop_compact as compact
    from previs_corridor_camera import _affine


def _regions(mask,scale,minimum,close=1):
    if close>1:
        mask=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((close,close),np.uint8))
    _,_,stats,_ = cv2.connectedComponentsWithStats(mask)
    for x,y,w,h,area in stats[1:][np.argsort(-stats[1:,4])[:50]]:
        if area<minimum:
            break
        yield (x+.5*w)/scale,(y+.5*h)/scale,w/scale,h/scale,area/scale**2


def _frame_regions(image,kinds,inspect_motion):
    h,w = image.shape[:2]
    scale = min(1.,960./max(h,w))
    thumb = cv2.resize(image,None,fx=scale,fy=scale,interpolation=cv2.INTER_AREA)
    b,g,r = cv2.split(thumb.astype(np.int16))
    if 'round' in kinds:
        yield from compact.regions(thumb,scale,h,_regions)
    if 'bottle' in kinds or 'cup' in kinds or inspect_motion:
        neutral = (g>148)&(b>109)&(r>142)&(r-b<78)
        if 'bottle' in kinds:
            for x,y,bw,bh,area in _regions(neutral.astype(np.uint8),scale,16,3):
                if .018*h<bh<.49*h and 1.24*bw<bh<10.*bw and .16<area/(bw*bh)<.90:
                    yield 'bottle',(x,y,bw,bh,area)
        if 'cup' in kinds:
            rim = (g>=189)&(b>129)&(r>=175)&(r-b<89)
            rim = cv2.morphologyEx(rim.astype(np.uint8),cv2.MORPH_OPEN,np.ones((2,2),np.uint8))
            for x,y,bw,bh,area in _regions(rim,scale,18):
                if .012*h<bw<.28*h and .19*bw<bh<1.72*bw and area>.24*bw*bh:
                    yield 'cup',(x,y,bw,bh,area)
        if inspect_motion:
            white = neutral & (g>168)&(b>119)
            for x,y,bw,bh,area in _regions(white.astype(np.uint8),scale,.002*thumb.shape[0]*thumb.shape[1],5):
                if .13*h<bh and .045*w<bw<.42*w and area<.22*w*h:
                    yield 'towel',(x,y,bw,bh,area)
            warm = (g>=128)&(r>=161)&(b>=70)&(g-b>=31)&(r-g<58)&(r-g>0)
            for x,y,bw,bh,area in _regions(warm.astype(np.uint8),scale,.00035*thumb.shape[0]*thumb.shape[1],5):
                if .06*h<bw<.48*h and .36*bw<bh<1.66*bw and .29<area/(bw*bh)<.84:
                    yield 'fan',(x,y,bw,bh,area)
    if kinds.intersection(('generic','bag','phone')):
        # Require actual image corners in a bounded patch. This avoids a
        # fallback that merely attaches a box to any named wrist.
        edges = cv2.Canny(thumb,42,106)
        contours,_=cv2.findContours(edges,cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)
        for contour in sorted(contours,key=cv2.contourArea,reverse=True)[:100]:
            area=cv2.contourArea(contour)
            if area<42:
                break
            corners=cv2.approxPolyDP(contour,.035*cv2.arcLength(contour,True),True)
            if len(corners) not in (4,5,6) or not cv2.isContourConvex(corners):
                continue
            (x,y),(bw,bh),_=cv2.minAreaRect(corners)
            if area<.72*bw*bh or min(bw,bh)<4:
                continue
            for kind in kinds.intersection(('generic','phone','bag')):
                aspect=max(bw,bh)/min(bw,bh)
                if aspect>3.6 or (kind=='phone' and not 1.42<aspect<2.48):
                    continue
                yield kind,(x/scale,y/scale,min(bw,bh)/scale,max(bw,bh)/scale,area/scale**2)


def _chains(rows,stride,scale=1.):
    """One-to-one local propagation. Never recycle an object across a cut."""
    chains=[]
    for t,spots in rows.items():
        possible=[]
        for j,track in enumerate(chains):
            last=track[-1]
            dt=(t-last[0])/stride
            if dt>3:
                continue
            before=last[1:3]
            if len(track)>1 and dt<=1:
                before=before+.37*(before-track[-2][1:3])
            for k,spot in enumerate(spots):
                size=spot[2]/last[3]
                if not .42<size<2.4:
                    continue
                distance=np.linalg.norm(np.array(spot[:2])-before)/max(spot[2],last[3],.6*last[4])
                cost=distance/scale + .7*abs(np.log(size)) + .1*dt
                if cost<1.07+.50*dt:
                    possible.append((cost,j,k))
        used_spots,used_tracks=set(),set()
        for cost,j,k in sorted(possible):
            if k in used_spots or j in used_tracks:
                continue
            chains[j].append(np.array([t,*spots[k]]))
            used_spots.add(k)
            used_tracks.add(j)
        chains.extend([[np.array([t,*spot])] for k,spot in enumerate(spots) if k not in used_spots])
    return [np.array(chunk) for chunk in chains if len(chunk)>=3]


def _arms(people,wh):
    for person in people:
        pose=person['pose']
        for j,side in enumerate(('left','right')):
            wrist=person['hands'][j]
            elbow=pose[:,7+j,:2]
            confidence=pose[:,9+j,2]
            if (confidence>.26).sum()<3:
                continue
            delta=wrist-elbow
            length=np.linalg.norm(delta,axis=1)
            valid=(confidence>.24)&(pose[:,7+j,2]>.1)&(length>8.)
            if valid.sum()<2:
                continue
            # Size in the plane of the arm can be heavily foreshortened.
            reach=np.clip(length,max(8.,np.median(length[valid])*.6),.51*wh[1])
            unit=delta/np.maximum(1.,length[:,None])
            yield dict(person=person,side=side,wrist=wrist,quality=confidence,reach=reach,
                       direction=unit,palm=wrist+.40*reach[:,None]*unit)


def _observed(hand,t):
    return (hand['quality'][t]>.24)


def _prop(shot,hand,hint,t,grip,hub,width,method,package,confidence=.74,identity=None):
    person=hand['person']
    frames=shot['first']+t+1
    keys=[[int(f), *np.round([*g,*h,w,0.],2).tolist()] for f,g,h,w in zip(frames,grip,hub,width)]
    face=[[int(f), *np.round(v,2).tolist()] for f,v in zip(frames,person['face'][t])]
    evidence=dict(method=method,semantic=hint['description'],contact='hold',
                  observed=[int(f) for f in frames],face_inferred=[int(f) for f in frames[~person['visible'][t]]])
    if hint.get('travel'):
        evidence['travel'] = hint['travel']
    return package(shot,person,hint,keys,face,[hand['side']],evidence,confidence,identity)


def _ownership(cost):
    """Find sustained owners; passing hands should not cause a one-frame swap."""
    total=cost[:,0].copy()
    prev=[]
    for col in cost.T[1:]:
        trials=total[:,None]+1.55*(1.-np.eye(len(cost)))
        prev.append(np.argmin(trials,axis=0))
        total=np.min(trials,axis=0)+col
    owner=[int(np.argmin(total))]
    for choices in reversed(prev):
        owner.append(int(choices[owner[-1]]))
    return np.array(owner[::-1])


def _rigid(chains,hands,hint,shot,package,smooth,camera=None):
    kind=hint['kind']
    tracks=[]
    for spots in chains:
        if len(spots)<4:
            continue
        t=spots[:,0].astype(int)
        centre=spots[:,1:3]
        # Compare measured motion at the contact, including the arm and object
        # scale. A body part simply passing by a static item is not evidence.
        size=np.median(spots[:,3])
        if not hands or np.std(spots[:,3])>.48*size:
            continue
        scores=[]
        for hand in hands:
            palm=hand['palm'][t].copy()
            reach=hand['reach'][t]
            if kind=='bag':
                palm[:,1]+=.62*spots[:,4]
            else:
                palm[:,1]-=.19*size
            err=np.linalg.norm(palm-centre,axis=1)/size
            # A visible lip, handle or palm can each be offset by half a cup.
            ratio=size/reach
            limit=(.103,1.14) if kind!='bag' else (.35,3.)
            invalid=~_observed(hand,t)|(ratio<limit[0])|(ratio>limit[1])
            err[invalid]=4.
            scores.append(np.minimum(3.,err))
        cost=np.stack(scores)
        owners=_ownership(cost)
        error=cost[owners,np.arange(len(t))]
        supported=error<1.05
        if supported.sum()<4 or supported.mean()<.65:
            continue
        quality=supported.sum()-.68*error.sum()
        tracks.append((quality,spots,owners,supported,cost))
    results=[]
    for _,spots,owners,supported,cost in sorted(tracks,key=lambda x:-x[0]):
        t=spots[:,0].astype(int)
        diameter=smooth(spots[:,3])
        centre=smooth(spots[:,1:3])
        joined=np.split(np.arange(len(t)),np.flatnonzero(owners[1:]!=owners[:-1])+1)
        confirmed=[]
        for block in joined:
            if supported[block].sum()<3:
                continue
            good=block[supported[block]]
            block=block[(block>=good[0])&(block<=good[-1])]
            slot=owners[block[0]]
            hand=hands[slot]
            # Relative movement, rather than one overlapping image, corroborates
            # that the holder maintains the same grip through the interval.
            residual=centre[good]-hand['palm'][t[good]]
            if np.linalg.norm(np.std(residual,axis=0))>.57*np.median(diameter):
                continue
            # Use only actual witnesses for this owner. A receiver's motion
            # cannot make a briefly adjacent, unrelated hand into the giver.
            anchor = spots[good,1:3].copy()
            if kind=='bag':
                anchor[:,1] -= .62*spots[good,4]
            motion = compact.follow(t[good],anchor,hand['palm'][t[good]],np.median(diameter),
                                    shot,camera,travel=.38,minimum=3 if len(joined)>1 else 4)
            if motion:
                confirmed.append((block,slot,motion))
        identity=None
        parts=[]
        for index,(block,slot,motion) in enumerate(confirmed):
            hand=hands[slot]
            if index+1 < len(confirmed):
                # Overlap the giver and receiver only for a verified transfer.
                # A nearby hand without independent motion cannot prolong a hold.
                last=block[-1]
                next_start=confirmed[index+1][0][0]
                while (last+1<len(t) and last-block[-1]<6 and last<next_start+2
                       and cost[slot,last+1]<1.5):
                    last+=1
                block=np.arange(block[0],last+1)
            grip=centre[block].copy()
            axis=np.column_stack([np.zeros(len(block)),spots[block,4]])
            if kind=='bag':
                grip-=axis*.61
                hub=grip+axis
            else:
                grip+=axis*.18
                hub=grip-axis*.63
            prop=_prop(shot,hand,dict(hint,travel=motion),t[block],grip,hub,diameter[block],
                       'moving_contour_and_palm',package,identity=identity)
            if identity:
                prop['evidence']['contact']='receive'
                parts[-1]['evidence']['contact']='pass'
            else:
                identity=prop['id']
            parts.append(prop)
        results.extend(parts)
        if results:
            break
    return results


def _bottle(rows,hands,hint,shot,package,smooth,stride,camera=None):
    # Transparent containers often give no reliable whole-object mask.
    # Look for consistent narrow neck/shoulder reflections above the hand.
    candidates=[]
    for hand in hands:
        person=hand['person']
        matches=[]
        for t,spots in rows.items():
            if not _observed(hand,t):
                continue
            arm=hand['reach'][t]
            wrist=hand['wrist'][t]
            if arm<20:
                continue
            best=None
            for x,y,w,h,area in spots:
                dx,dy=(np.array([x,y-.47*h])-wrist)/arm
                if not (.70 < -dy < 2.1 and abs(dx)<.92 and .16<h/arm<1.45 and .044<w/arm<.59):
                    continue
                cost=abs(dy+1.34)+.58*abs(dx-hand['direction'][t,0]*.31)+.23*abs(w/arm-.27)
                if best is None or cost<best[0]:
                    best=(cost,t,x,y-.47*h,arm)
            if best:
                matches.append(best)
        if len(matches)<4:
            continue
        matches=np.array(matches)
        for run in np.split(matches,np.flatnonzero(np.diff(matches[:,1])>stride*2.6)+1):
            if len(run)<4:
                continue
            t=run[:,1].astype(int)
            width=np.median(run[:,4])
            residue=run[:,2:4]-hand['wrist'][t]
            if np.linalg.norm(np.std(residue,axis=0))>.45*width or run[:,0].mean()>.49:
                continue
            motion = compact.follow(t,run[:,2:4],hand['wrist'][t],width,shot,camera,
                                    travel=.52,minimum=4)
            if motion:
                candidates.append((motion['distinct']-3.*run[:,0].mean(),hand,run,motion))
    if not candidates:
        return []
    _,hand,run,motion=max(candidates,key=lambda x:x[0])
    t=run[:,1].astype(int)
    grip=hand['wrist'][t]+hand['direction'][t]*run[:,4:5]*.045
    grip[:,1]-=.19*run[:,4]
    return [_prop(shot,hand,dict(hint,travel=motion),t,smooth(grip),smooth(run[:,2:4]),smooth(.54*run[:,4]),
                  'moving_neck_reflection_and_palm',package)]


def _cloth_regions(rows):
    # A forearm passing over a cloth can split its silhouette. Reunite nearby
    # fragments only while their combined span is still plausible.
    merged={}
    for t,visible in rows.items():
        regions=[]
        for x,y,w,h,area in visible:
            corner=np.array([x-w/2,y-h/2])
            end=np.array([x+w/2,y+h/2])
            for j,(lo,hi,total) in enumerate(regions):
                gap=np.maximum(0.,np.maximum(lo,corner)-np.minimum(end,hi))
                if np.linalg.norm(gap)<.42*max(w,h):
                    regions[j]=(np.minimum(lo,corner),np.maximum(end,hi),total+area)
                    break
            else:
                regions.append((corner,end,area))
        merged[t]=[(*((lo+hi)/2.),*(hi-lo),area) for lo,hi,area in regions]
    return merged


def _cloth_chains(rows,stride):
    chains=[]
    for run in _chains(_cloth_regions(rows),stride):
        for j,previous in enumerate(chains):
            if abs(previous[-1,0]-run[0,0])>2*stride or run[-1,0]<=previous[-1,0]:
                continue
            distance=np.linalg.norm(previous[-1,1:3]-run[0,1:3])
            if distance<1.85*max(np.max(previous[-2:,3:5]),np.max(run[:2,3:5])):
                chains[j]=np.vstack([previous[previous[:,0]<run[0,0]],run])
                break
        else:
            chains.append(run)
    return chains


def _cloth_transfer(spots, hands, owners, supported, shot, stride, camera):
    """Verify a transfer before extending any keys through a hand occlusion."""
    t = spots[:,0].astype(int)
    xy, size = spots[:,1:3], spots[:,3:5]
    run = []
    last = None
    for rows in np.split(np.arange(len(t)), np.flatnonzero(np.diff(owners))+1):
        slot = owners[rows[0]]
        hand = hands[slot]
        # A tall merged region can put a wrist several forearms outside its
        # narrow edge while still passing a centre / longest-side test.
        k = t[rows]
        points = np.stack((hand['wrist'][k], hand['palm'][k]))
        gap = np.abs(points-xy[rows]) - .5*size[rows]
        near = np.linalg.norm(np.maximum(gap, 0.), axis=2).min(axis=0) <= .22*hand['reach'][k]
        witnessed = rows[supported[rows] & near]
        for block in np.split(witnessed, np.flatnonzero(np.diff(t[witnessed]) > 2*stride)+1):
            if len(compact._distinct(t[block],shot)) < 3:
                continue
            motion = compact.follow(t[block], xy[block], hand['wrist'][t[block]],
                                    np.median(size[block].max(axis=1)), shot, camera,
                                    travel=.24, minimum=3)
            # A stationary receiver can take a moving cloth. At least one
            # hand on either side of this transfer must travel with it.
            actor = hand['person']['actor']
            if (last is not None and actor != last[1] and (motion or last[2])
                    and t[block[0]] - t[last[0][-1]] <= 2*stride):
                if not run:
                    run.append(last[0])
                run.append(block)
            elif run:
                return run
            last = (block, actor, motion)
    return run


def _fabric(chains,hands,hint,shot,package,smooth,wh,explicit,stride=1,camera=None):
    # A bright sleeve or shirt stays with the body. A passed cloth enters the
    # view, folds, travels independently, then keeps moving with the next hand.
    results=[]
    for spots in chains:
        if len(spots)<6 or np.median(spots[:,5])<.009*wh[0]*wh[1]:
            continue
        t=spots[:,0].astype(int)
        xy=spots[:,1:3]
        travel=np.ptp(xy,axis=0)/wh
        if np.max(travel)<(.19 if explicit else .42):
            continue
        if not explicit and (np.min(travel)<.24 or np.ptp(spots[:,5])<.64*np.median(spots[:,5])):
            continue
        scale=np.maximum(spots[:,3],spots[:,4])
        costs=[]
        for hand in hands:
            palm=np.linalg.norm(xy-hand['palm'][t],axis=1)
            wrist=np.linalg.norm(xy-hand['wrist'][t],axis=1)
            d=np.minimum(palm,wrist)/scale
            d[~_observed(hand,t)]=3.
            d[hand['reach'][t]<.24*scale]=3.
            costs.append(np.minimum(d,2.))
        cost=np.stack(costs)
        owners=_ownership(cost*0.6)
        supported=cost[owners,np.arange(len(t))]<.89
        if supported.mean()<.51 or (not explicit and len(set(owners[supported]))<2):
            continue
        records=[]
        if explicit:
            groups=np.split(np.arange(len(t)),np.flatnonzero(np.diff(owners)!=0)+1)
        else:
            groups=_cloth_transfer(spots,hands,owners,supported,shot,stride,camera)
        for index,rows in enumerate(groups):
            mask=rows[supported[rows]]
            if len(mask)<3:
                continue
            limit=mask[-1]
            if rows[-1]+1<len(t) and (explicit or index+1<len(groups)):
                # Keep the same visible cloth through a short hand occlusion.
                limit=min(len(t)-1,rows[-1]+3,limit+3)
                if not explicit:
                    limit=min(limit,groups[index+1][0])
            rows=np.arange(mask[0],limit+1)
            hand=hands[owners[rows[0]]]
            palm=.55*hand['palm'][t[rows]]+.45*hand['wrist'][t[rows]]
            grip=xy[rows]+np.clip(palm-xy[rows],-.4*spots[rows,3:5],.4*spots[rows,3:5])
            contact_edge=xy[rows,1]-.5*spots[rows,4] <= .075*wh[1]
            if contact_edge.mean()>.52:
                # The giver's hand can lie beyond the crop at a handover.
                # A wrist hallucinated below the cloth must not flip it over.
                grip[:,0]=xy[rows,0]+.27*(grip[:,0]-xy[rows,0])
                grip[:,1]=xy[rows,1]-.36*spots[rows,4]
            hub=2.*xy[rows]-grip
            record=_prop(shot,hand,hint,t[rows],smooth(grip),smooth(hub),smooth(.54*scale[rows]),
                         'foreground_folding_cloth',package,.72,records[0]['id'] if records else None)
            person=hand['person']
            other=int(hand['side']=='left')
            close=np.linalg.norm(person['hands'][other][t[rows]]-grip,axis=1)<.57*scale[rows]
            if np.mean(close&(person['pose'][t[rows],9+other,2]>.24))>.44:
                record['hands'].append(('left','right')[other])
            if records:
                records[-1]['evidence']['contact']='pass'
                record['evidence']['contact']='receive'
            records.append(record)
        if records and (explicit or len(set(p['actor'] for p in records))>=2):
            results.extend(records)
            break
    return results


def _opening(chains,hands,hint,shot,package,smooth,wh,explicit,stride):
    # An opening fan grows radially about one hand. Reject otherwise similar
    # moving patches without a fixed centre or an opening event.
    for spots in sorted(chains,key=lambda s:-s[:,5].max()):
        if len(spots)<3 or np.max(spots[:,5])<.004*wh[0]*wh[1]:
            continue
        t=spots[:,0].astype(int)
        size=np.max(spots[:,3:5],axis=1)
        centre=spots[:,1:3]
        if not explicit and (size[-1]<size[0]*1.5 or spots[-1,5]<2.*spots[0,5]):
            continue
        candidates=[]
        for hand in hands:
            palm=hand['palm'][t]
            offset=centre-palm
            length=np.linalg.norm(offset,axis=1)
            reach=hand['reach'][t]
            if (length<.79*size).mean()<.7 or (_observed(hand,t)).mean()<.8:
                continue
            if np.median(size/reach)>2.6 or np.median(size/reach)<.64:
                continue
            if np.std(palm,axis=0).max()>.17*np.median(size):
                continue
            # A narrow folded fan is held just before it opens.
            candidates.append((np.mean(abs(length/size-.48)),hand))
        if not candidates:
            continue
        _,hand=min(candidates,key=lambda x:x[0])
        before=np.arange(max(0,t[0]-stride*3),t[0],stride)
        before=before[_observed(hand,before)]
        t=np.r_[before,t]
        grip=hand['palm'][t]
        direction=np.median(centre-hand['palm'][t[len(before):]],axis=0)
        direction/=max(1.,np.linalg.norm(direction))
        hub=grip+direction*np.max(size)*.82
        opening=np.r_[np.zeros(len(before)),np.clip(spots[:,5]/np.max(spots[:,5]),0.,1.)]
        prop=_prop(shot,hand,hint,t,smooth(grip),smooth(hub),np.full(len(t),np.max(size)),
                   'radial_expansion_at_palm',package,.71)
        prop['opening']=[[int(f+shot['first']+1),round(float(k),2)] for f,k in zip(t,opening)]
        return [prop]
    return []


def _background(image, people, frame, wh):
    """Mask people and caption margins for an independent camera observation."""
    scale = min(1., 480./max(wh))
    size = tuple(max(1,round(v*scale)) for v in wh)
    gray = cv2.cvtColor(cv2.resize(image,size,interpolation=cv2.INTER_AREA),cv2.COLOR_BGR2GRAY)
    mask = np.zeros_like(gray)
    h,w = gray.shape
    mask[round(.07*h):round(.88*h)] = 255
    for person in people:
        pose = person['pose'][frame]
        visible = pose[pose[:,2]>.24,:2]*scale
        if len(visible):
            pad = max(6., .07*h)
            low = np.floor(visible.min(axis=0)-pad).astype(int)
            high = np.ceil(visible.max(axis=0)+pad).astype(int)
            cv2.rectangle(mask,tuple(low),tuple(high),0,-1)
    return gray,mask


def _pan(previous, current, wh):
    """Convert only a reliable near-translation into original-image pixels."""
    before,mask = previous
    after,next_mask = current
    matrix = _affine(before,after,mask,next_mask)
    h,w = before.shape
    if matrix is None or np.linalg.norm(matrix[:2,:2]-np.eye(2))*max(h,w)>2.:
        return None
    center = np.array([.5*w,.5*h])
    return (matrix[:2,:2]@center+matrix[:2,2]-center)*np.asarray(wh)/[w,h]


def measure(data,shot,hints,people,images,package,smooth,cancel):
    wh=data['width'],data['height']
    kinds={h['kind'] for h in hints}
    inspect_motion=bool(kinds.intersection(('fan','towel'))) or len(people)>=3
    if not hints and not inspect_motion:
        return []
    hands=list(_arms(people,wh))
    if not hands:
        return [(h,[]) for h in hints]
    first=shot['first']
    count=shot['end']-first
    stride=max(1,round(float(data['fps'])/13.))
    indices=set(range(0,count,stride))|{count-1}
    by_kind=defaultdict(lambda:defaultdict(list))
    estimate_pan = bool(kinds-{'fan','towel'}) or (inspect_motion and 'towel' not in kinds)
    camera = {}
    previous = None
    origin = np.zeros(2)
    segment = 0
    for i,image in images(data,first,indices,cancel):
        if estimate_pan:
            current = _background(image,people,i,wh)
            shift = _pan(previous,current,wh) if previous is not None else None
            if shift is None:
                segment += 1
                origin = np.zeros(2)
            else:
                origin = origin + shift
            camera[i] = (segment,origin)
            previous = current
        for kind,spot in _frame_regions(image,kinds,inspect_motion):
            by_kind[kind][i].append(spot)
    result=[]
    processed=set()
    for hint in list(hints)+[dict(kind=k,side='unknown',description='independent_motion')
                            for k in ('towel','fan') if inspect_motion and k not in kinds]:
        kind=hint['kind']
        if kind in processed:
            continue
        processed.add(kind)
        rows=by_kind.get(kind,{})
        if kind=='bottle':
            found=_bottle(rows,hands,hint,shot,package,smooth,stride,camera)
        elif kind=='round':
            found=compact.select(_chains(rows,stride,1.36),hands,hint,shot,package,smooth,_prop,data['fps'],rows,camera)
        elif kind=='towel':
            found=_fabric(_cloth_chains(rows,stride),hands,hint,shot,package,smooth,wh,kind in kinds,stride,camera)
        elif kind=='fan':
            found=_opening(_chains(rows,stride),hands,hint,shot,package,smooth,wh,kind in kinds,stride)
        else:
            found=_rigid(_chains(rows,stride),hands,hint,shot,package,smooth,camera)
        if found or kind in kinds:
            result.append((hint,found))
    return result
