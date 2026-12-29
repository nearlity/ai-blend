"""Fit editable near seat backs from tracked upholstery crossing a measured cabin shot."""

import numpy as np

try:
    from . import blockout_seat
except ImportError:
    import blockout_seat


def _bands(image):
    import cv2
    from scipy.ndimage import gaussian_filter1d

    height, width = image.shape[:2]
    blue, green, red = image.astype(float).transpose(2, 0, 1)
    fabric = ((blue-red > 6) & (blue > green*.97) & (green-red > 1)
              & (red < 118) & (blue > 13) & (blue < 180))
    fabric=blockout_seat.fabric_mask(image,fabric)
    def band(low, high):
        return gaussian_filter1d(fabric[round(low*height):round(high*height)].mean(0), 2)
    score = np.minimum.reduce([band(.04,.85)/.55, band(.055,.18)/.28, band(.18,.45)/.45,
                               band(.47,.73)/.4, band(.73,.88)/.31])
    runs = cv2.morphologyEx((score > 1).astype("uint8")[None], cv2.MORPH_CLOSE, np.ones((1,9),"uint8"))[0]
    edges = np.diff(np.r_[0,runs,0].astype(int))
    bounds=[(a,b) for a,b in zip(np.flatnonzero(edges==1),np.flatnonzero(edges==-1))
            if .037*width<b-a<.23*width]
    # A clipped chair can merge with same-colour wall panels. It still
    # interrupts the measured overhead trim across the top of the picture.
    gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
    cap=gaussian_filter1d(np.quantile(gray[:round(.13*height)],.97,axis=0),2)
    dark=(cap<88)&(band(.10,.79)>.45)&(band(0,.24)>.40)
    strip=cv2.morphologyEx(dark.astype("uint8")[None],cv2.MORPH_CLOSE,np.ones((1,11),"uint8"))[0]
    edges=np.diff(np.r_[0,strip,0].astype(int))
    for a,b in zip(np.flatnonzero(edges==1),np.flatnonzero(edges==-1)):
        if .037*width<b-a<.22*width and all(abs(a+b-x-xx)>.38*(b-a) for x,xx in bounds):
            bounds.append((a,b))
    return fabric,bounds


def _bound_edge(image, center, span, side):
    """Locate a stitched outer edge using persistent colour changes beside the covered face."""
    from scipy.ndimage import gaussian_filter1d
    h,w=image.shape[:2]
    ys=np.rint(h*np.linspace(.15,.32,11)).astype(int)
    pixels=image[ys].astype(float)
    colour=pixels/(pixels.sum(2,keepdims=True)+8.)
    core=colour[:,max(0,round(center-.22*span)):min(w,round(center+.22*span))]
    tone=core.mean((0,1));tone-=tone.mean()
    if np.linalg.norm(tone)<.025:return None
    signal=colour@(tone/np.linalg.norm(tone))
    smooth=gaussian_filter1d(signal,1.5,axis=1)
    positions=np.arange(round(center+side*.32*span),round(center+side*1.38*span),side)
    positions=positions[(positions>.04*span)&(positions<w-.04*span-1)]
    if not len(positions):return None
    off=max(2,round(.055*span));xs=positions
    inside=smooth[:,np.clip(xs-side*off,0,w-1)];outside=smooth[:,np.clip(xs+side*off,0,w-1)]
    diff=inside-outside;strength=np.minimum(.22,np.maximum(0.,diff)).mean(0)
    eligible=np.flatnonzero((strength>.032)&((diff>.024).mean(0)>.58)&(strength>.55*strength.max()))
    if not len(eligible):return None
    return float(xs[eligible[-1]])/w


def _paired_crowns(images, times, centers, span, step):
    """Look for a lower, separately bounded upholstered crown beside a cropped back."""
    height,width=images[0].shape[:2]
    samples=[]
    for t,c in zip(times[::max(1,round(6/step))],centers[::max(1,round(6/step))]):
        if not .07*width<c<.93*width:continue
        image=images[t]
        cloth,_=_bands(image)
        top=max(2,round(.035*height))
        core=cloth[:top,max(0,round(c-.22*span)):min(width,round(c+.22*span))]
        if not core.size or core.mean()<.68:continue
        brightness=image[:round(.16*height)].mean(2)
        choices=[]
        for side in (-1,1):
            limits=sorted((c+side*.49*span,c+side*1.1*span))
            a,b=max(0,round(limits[0])),min(width,round(limits[1]))
            if b-a<.32*span:continue
            part=cloth[:,a:b]
            cap=part[:top].mean(0)<.40
            upholstery=part[round(.17*height):round(.52*height)].mean(0)>.68
            edge=np.max(abs(brightness[3:,a:b]-brightness[:-3,a:b]),axis=0)>13
            xs=np.flatnonzero(cap&upholstery&edge)
            if len(xs)>.16*span and np.ptp(xs)>.2*span:
                choices.append((len(xs),(a+np.median(xs))/width))
        if len(choices)==1:
            samples.append((int(t*step),float(c/width),float(choices[0][1])))
    if len(samples)<4:return None
    # Distinct neighbouring backs open apart, then converge in a tracking shot.
    # Avoid treating a fixed stripe on an individual seat as a second seat.
    ticks,near,far=np.array(samples).T
    if np.ptp(near)<.20 or np.ptp(far-near)<.075:return None
    pair=dict(indices=ticks.astype(int).tolist(),centers=far.round(6).tolist(),cropped_top=.035)
    for side,key in ((-1,'left_edge'),(1,'right_edge')):
        edges=[]
        stride=max(1,round(6/step))
        for t,c in zip(times[::stride],centers[::stride]):
            if not .09*width<c<.91*width:continue
            edge=_bound_edge(images[t],c,span,side)
            if edge is not None:edges.append((int(t*step),round(edge,6)))
        if len(edges)>=4:pair[key]=edges
    return pair


def _follow(images, seed, left, right, direction):
    import cv2

    height, width = images[0].shape[:2]
    span = right-left
    center = .5*(left+right)
    last = images[seed]
    result = {}
    for index in range(seed+direction, len(images) if direction>0 else -1, direction):
        nxt = images[index]
        shifts = []
        for row in (.10,.35,.60,.82):
            y = round(row*height)
            x0, x1 = max(0,round(center-.38*span)), min(width,round(center+.38*span))
            if x1-x0 < 12:
                break
            # Track textured sections independently. The actor in the adjacent
            # chair can occlude a single seat edge but not all four patches.
            patch = last[max(0,y-9):y+10,x0:x1]
            if np.max(patch.std((0,1))) < 4:
                continue
            lo, hi = max(0,x0-round(.046*width)), min(width,x1+round(.046*width))
            match = cv2.matchTemplate(nxt[max(0,y-9):y+10,lo:hi], patch, cv2.TM_CCOEFF_NORMED)[0]
            peak = int(np.argmax(match))
            if match[peak] >= .70:
                shifts.append(lo+peak-x0)
        if len(shifts) < 2:
            break
        delta = float(np.median(shifts))
        agreeing = [s for s in shifts if abs(s-delta)<=max(3,.08*span)]
        if len(agreeing) < 2:
            break
        center += np.median(agreeing)
        result[index] = center
        last = nxt
        if not -.35*span < center < width+.35*span:
            break
    return result


def _outer_trim(image, sides, width):
    """Include a dark, continuous upholstery binding outside the coloured cushion."""
    h,w=image.shape[:2]
    rows=np.linspace(.075,.89,19)
    ys=np.clip(np.rint(h*rows).astype(int),0,h-1)
    colors=image.astype(float)
    for side, sign in ((0,-1),(1,1)):
        anchor=np.interp(rows,np.linspace(.025,.975,9),sides[:,side])
        at=np.clip(np.rint(anchor+sign*.12*width).astype(int),0,w-1)
        inner=colors[ys,at]
        neutral=(inner.max(1)<67)&(inner.max(1)-inner.min(1)<25)
        if np.mean(neutral[rows<.48])<.72 or neutral.mean()<.58:
            continue
        best=None
        for shift in np.linspace(.13,.51,10):
            for slope in (-.26,-.13,0,.13,.26):
                offset=np.clip(shift+slope*(rows-.5),.06,.66)
                center=anchor+sign*width*offset
                inside=np.clip(np.rint(center-sign*.062*width).astype(int),0,w-1)
                outside=np.clip(np.rint(center+sign*.062*width).astype(int),0,w-1)
                foreground=colors[ys,inside]
                edge=np.linalg.norm(foreground-colors[ys,outside],axis=1)
                dark=(foreground.max(1)<72)&(foreground.max(1)-foreground.min(1)<27)
                score=np.mean(np.clip(edge,0,72)*dark)-3*shift
                if dark[:10].mean()>=.68 and (best is None or score>best[0]):
                    best=(score,shift,slope)
        if best and best[0]>15:
            v=np.linspace(.025,.975,9)
            sides[:,side]+=sign*width*np.clip(best[1]+best[2]*(v-.5),.06,.66)
    return sides


def _silhouette(image, center, width):
    import cv2
    h,w = image.shape[:2]
    x0, x1 = max(0,int(center-.9*width)), min(w,int(center+.9*width)+1)
    if x1-x0 < 15 or not x0 < center < x1:
        return None
    patch = image[:,x0:x1].copy()
    y,x = np.mgrid[:h,x0:x1]
    blue,green,red = patch.astype(float).transpose(2,0,1)
    fabric = (blue-red>6) & (blue>=green*.97) & (green-red>1) & (red<135) & (blue>13) & (blue<195)
    if fabric.mean()<.095:
        fabric=_bands(image)[0][:,x0:x1]
    offset = abs(x-center)/width
    sure = (offset<.26) & fabric
    if np.count_nonzero(sure)<.15*width*h:
        return None
    mask = np.full(x.shape,cv2.GC_PR_BGD,np.uint8)
    mask[(offset<.61)&fabric] = cv2.GC_PR_FGD
    mask[sure] = cv2.GC_FGD
    mask[(offset>.80) | ((offset>.42)&((red>1.14*blue)|(green>1.12*blue)))] = cv2.GC_BGD
    mask[:,[0,-1]] = cv2.GC_BGD
    if not np.any(mask==cv2.GC_FGD):
        return None
    # This offline worker also handles single-shot retries; use identical GMM
    # initialization for the same observed frame in both entry points.
    cv2.setRNGSeed(19)
    cv2.grabCut(patch,mask,None,np.zeros((1,65)),np.zeros((1,65)),2,cv2.GC_INIT_WITH_MASK)
    foreground = ((mask == cv2.GC_FGD)|(mask == cv2.GC_PR_FGD)).astype("uint8")
    foreground = cv2.morphologyEx(foreground,cv2.MORPH_CLOSE,np.ones((5,7),"uint8"))
    n, labels, _, _ = cv2.connectedComponentsWithStats(foreground)
    if n<2:
        return None
    label = 1+np.argmax(np.bincount(labels[sure],minlength=n)[1:])
    shape=[]
    for row in np.linspace(.025,.975,9):
        at = round(row*h)
        line = ((labels[max(0,at-2):at+3]==label).mean(0)>.50)
        xs=np.flatnonzero(line)
        if len(xs)<width*.13:
            return None
        shape.append([x0+float(xs[0]),x0+float(xs[-1])])
    return _outer_trim(image,np.asarray(shape),width)


def _candidates(images, cancel):
    height, width = images[0].shape[:2]
    tracks = []
    seeds = np.unique(np.linspace(0,len(images)-1,min(11,len(images))).astype(int))
    for seed in seeds:
        cancel()
        _, bounds = _bands(images[seed])
        for left,right in bounds:
            if left<.015*width or right>.985*width:
                continue
            span = right-left
            center = .5*(left+right)
            points={seed:center}
            for direction in (-1,1):
                points.update(_follow(images,seed,left,right,direction))
            times = np.asarray(sorted(points))
            x = np.asarray([points[i] for i in times])
            travel = abs(x[-1]-x[0])
            if (len(times)<12 or travel<.38*width or np.sum(abs(np.diff(x)))>1.22*travel
                    or (times[0]>3 and min(x[0],width-x[0])>.095*width)
                    or (times[-1]<len(images)-4 and min(x[-1],width-x[-1])>.095*width)):
                continue
            from scipy.ndimage import median_filter
            speed=float(np.quantile(median_filter(abs(np.diff(x)/np.diff(times)),size=5,mode="nearest"),.78))
            tracks.append((speed,travel,span,times,x,seed))
    if not tracks:
        return []
    picked=[]
    for speed,travel,span,times,x,seed in sorted(tracks,key=lambda r:-(r[0]*r[1])):
        if speed<.60*max(t[0] for t in tracks):
            continue
        matches=[]
        for n,group in enumerate(picked):
            previous=group[0]
            at=np.intersect1d(times,previous[3])
            if len(at)<10:
                continue
            distance=abs(np.interp(at,times,x)-np.interp(at,previous[3],previous[4]))
            score=np.percentile(distance,35)/max(span,previous[2])
            if score<.55 and np.median(distance)<max(span,previous[2])*.83:
                matches.append((score,n))
        if matches:
            picked[min(matches)[1]].append((speed,travel,span,times,x,seed))
        else:
            picked.append([(speed,travel,span,times,x,seed)])
    return picked


def _partition_edges(image):
    """Find a tall straight boundary with a broad unbroken panel to its right."""
    import cv2
    from scipy.ndimage import maximum_filter1d

    h,w=image.shape[:2]
    gap=max(2,round(.01*w))
    lab=cv2.cvtColor(image,cv2.COLOR_BGR2LAB).astype(np.float32)
    gradient=np.max(np.abs(lab[:,gap:]-lab[:,:-gap])*[1.,1.3,1.3],axis=2)
    strength=np.mean(gradient>8,axis=0)
    trim=max(3,round(.011*w))
    peaks=(strength>=maximum_filter1d(strength,2*trim+1))&(strength>.36)
    keep=[]
    for x in np.flatnonzero(peaks):
        if not .44*w<x<.949*w:
            continue
        margins=slice(x+round(.034*w),None)
        middle=gradient[round(.23*h):round(.85*h),margins]
        rim=middle[:,:max(2,round(.07*w))]
        if not middle.size or np.mean(middle>7)>.036 or np.mean(rim>7)>.09:
            continue
        interior=lab[round(.20*h):round(.85*h),margins]
        if np.mean(np.max(np.abs(interior[gap:]-interior[:-gap]),axis=2)>7)>.14:
            continue
        # Retain the actual boundary, not a reflection inside the smooth panel.
        keep.append((float((x+gap*.5)/w),float(strength[x])))
    return keep


def _edge_partition(images, step):
    """Track the exposed edge of a fixed full-height slab as it leaves the shot."""
    import cv2

    for mirrored in (False,True):
        coords=[];ticks=[]
        for i in range(0,len(images),max(1,round(3/step))):
            source=images[i]
            thumb=cv2.resize(source,(400,round(400*source.shape[0]/source.shape[1])),interpolation=cv2.INTER_AREA)
            found=_partition_edges(thumb[:,::-1].copy() if mirrored else thumb)
            if not ticks:
                if i>2 or not found:break
                initial=[(x,s) for x,s in found if x<.78 and s>.61]
                if not initial:break
                x=initial[0][0]
            else:
                age=i-ticks[-1]
                if age*step>13:break
                velocity=(coords[-1]-coords[-3])/(ticks[-1]-ticks[-3]) if len(ticks)>2 else 0.
                prediction=coords[-1]+np.clip(velocity,-.001*step,.009*step)*age
                near=[(abs(x-prediction)-s*.045,x) for x,s in found if
                      abs(x-prediction)<.015+.0035*age*step and x>=coords[-1]-.009]
                if not near:continue
                x=min(near)[1]
            ticks.append(i);coords.append(x)
            if x>.925:break
        if (len(ticks)>=8 and coords[-1]-coords[0]>.15 and
                np.mean(np.diff(coords)>=-.004)>.82 and (ticks[-1]-ticks[0])*step>=19):
            return dict(side='LEFT' if mirrored else 'RIGHT',indices=[t*step for t in ticks],
                        edges=[float(1.-x if mirrored else x) for x in coords])
    return None


def detect(shot, source, cancel):
    import cv2
    cap=cv2.VideoCapture(str(source))
    images=[]
    # Analyze a bounded number of source frames; retain absolute film time.
    count=shot["end"]-shot["first"]
    step=max(1,int(np.ceil(count/150)))
    try:
        cap.set(cv2.CAP_PROP_POS_FRAMES,shot["first"])
        for i in range(count):
            cancel()
            if not cap.grab():
                return []
            if i%step==0:
                ok,raw=cap.retrieve()
                if not ok:
                    return []
                h,w=raw.shape[:2]
                images.append(cv2.resize(raw,(640,round(h*640/w)),interpolation=cv2.INTER_AREA))
    finally:
        cap.release()
    if len(images)<12:
        return []
    height,width = images[0].shape[:2]
    rows=[]
    for group in _candidates(images,cancel):
        times=np.unique(np.concatenate([g[3] for g in group]))
        def position(t):
            live=[g for g in group if g[3][0]<=t<=g[3][-1]]
            weights=[1/(1+abs(t-g[5])/(.055*len(images)))**3 for g in live]
            return np.average([np.interp(t,g[3],g[4]) for g in live],weights=weights)
        x=np.array([position(t) for t in times])
        span=float(np.median([g[2] for g in group]))
        measurements=[]
        for t,center in zip(times[::max(1,round(4/step))],x[::max(1,round(4/step))]):
            cancel()
            _, runs = _bands(images[t])
            close=[(abs(.5*(a+b)-center)+.13*abs(b-a-span),a,b) for a,b in runs
                   if (a-.17*span <= center <= b+.17*span) and .40*span < b-a < 1.60*span]
            pick=center
            if close:
                _, a,b=min(close)
                pick=.4*center+.6*(a+b)*.5
            shape=_silhouette(images[t],pick,span)
            if shape is not None:
                measurements.append((t,center,shape))
        middle=[(t,c,sh) for t,c,sh in measurements if .11*width<c<.89*width]
        if len(middle)<5:
            continue
        offsets=np.array([sh-c for _,c,sh in middle])
        nominal=np.median(offsets,axis=0)
        if np.median(abs(offsets-nominal))>.26*span or np.median(nominal[:,1]-nominal[:,0])<.38*span:
            continue
        # Keep the moving measured outline: the oblique view exposes different
        # parts of a near back as it passes the lens. At the border the complete
        # width is inferred from the nearest independently visible samples.
        valid=[(t,c,sh) for t,c,sh in measurements if .06*width<c<.94*width]
        obs=np.asarray([t for t,c,sh in valid]);shape=np.asarray([sh-c for t,c,sh in valid])
        dynamic=np.stack([np.interp(times,obs,shape[:,r,side]) for r in range(9) for side in (0,1)],axis=1).reshape((-1,9,2))
        from scipy.ndimage import gaussian_filter1d,median_filter
        dynamic=gaussian_filter1d(median_filter(dynamic,size=(5,3,1),mode="nearest"),max(1.,1.8/step),axis=0,mode="nearest")
        sample=np.unique(np.r_[np.arange(0,len(times),max(1,round(3/step))),len(times)-1])
        # Different patches can track opposite edges of the same back. Keep
        # one mesh when the measured boundaries coincide over the chair pass.
        duplicated=False
        for existing in rows:
            shared=times[(times*step>=existing["indices"][0])&(times*step<=existing["indices"][-1])]
            if len(shared)<10:
                continue
            global_times=shared*step
            prior=np.asarray(existing["sections"])
            prior_centers=np.asarray(existing["centers"])
            bounds=[]
            for side in (0,1):
                bounds.append(np.interp(global_times,existing["indices"],prior[:,3:6,side].mean(1)+prior_centers)*width)
            indices=np.searchsorted(times,shared)
            left,right=(dynamic[indices,3:6,side].mean(1)+x[indices] for side in (0,1))
            overlap=(np.minimum(bounds[1],right)-np.maximum(bounds[0],left))/np.maximum(1,np.minimum(bounds[1]-bounds[0],right-left))
            if np.mean(overlap>.65)>.24:
                duplicated=True
                break
        if duplicated:
            continue
        row={"indices":(times[sample]*step).tolist(),"centers":(x[sample]/width).round(6).tolist(),
                     "outline":(nominal/width).round(6).tolist(),"sections":(dynamic[sample]/width).round(6).tolist(),
                     "observed":len(middle)}
        pair=_paired_crowns(images,times,x,float(np.median(np.diff(nominal,axis=1))),step)
        if pair:row["paired_crown"]=pair
        rows.append(row)
    foreground=[]
    for row in rows:
        times=np.asarray(row["indices"])
        center=np.asarray(row["centers"])
        slow=False
        for other in rows:
            if other is row:
                continue
            shared=times[(times>=other["indices"][0])&(times<=other["indices"][-1])]
            x=np.interp(shared,times,center)
            ox=np.interp(shared,other["indices"],other["centers"])
            inside=(x>.075)&(x<.91)&(ox>.075)&(ox<.91)
            x=x[inside];ox=ox[inside]
            if len(x)>=5 and abs(ox[-1]-ox[0])>.22 and abs(x[-1]-x[0])<.73*abs(ox[-1]-ox[0]):
                slow=True
                break
        if not slow:
            _continue_offscreen(row,count)
            foreground.append(row)
    if foreground:
        panel=_edge_partition(images,step)
        if panel:foreground[0]["adjacent_partition"]=panel
    return foreground


def _continue_offscreen(row,count):
    # A texture tracker loses a departing back as soon as its core leaves the
    # camera. Keep the last measured edge moving out of frame at its observed speed.
    for reverse in (False,True):
        ticks=np.asarray(row["indices"],int)
        x=np.asarray(row["centers"])
        sections=np.asarray(row["sections"])
        if reverse:
            ticks=count-1-ticks[::-1];x=x[::-1];sections=sections[::-1]
        center=x[-1]
        if ticks[-1]>=count-1 or .105<center<.895:
            continue
        towards=1 if center>.5 else -1
        moving=(x>.07)&(x<.94)&(towards*(center-x)>0)&(abs(center-x)<.30)
        speeds=towards*np.diff(x)/np.diff(ticks)
        near=speeds[moving[:-1]&(speeds>.001)]
        if not len(near):
            continue
        velocity=np.median(near)*towards
        for tick in range(ticks[-1]+1,count):
            new=center+(tick-ticks[-1])*velocity
            shape=sections[-1]
            if new+shape.min()>1.06 or new+shape.max()<-.06:
                break
            at=count-1-tick if reverse else tick
            if reverse:
                row["indices"].insert(0,int(at));row["centers"].insert(0,float(new));row["sections"].insert(0,shape.tolist())
            else:
                row["indices"].append(int(at));row["centers"].append(float(new));row["sections"].append(shape.tolist())


def _chair_profiles(shot, records, width, height):
    """Associate the shell with its own seated occupant across the moving shot."""
    if not records:
        return []
    fps=(shot['end']-shot['first'])/max(.001,shot['end_seconds']-shot['start_seconds'])
    people=[]
    for actor in shot.get('actors',[]):
        profile=actor.get('seated_profile') or actor.get('passenger_exit')
        if not profile or len(profile.get('samples',[]))<4:
            continue
        samples=np.asarray(profile['samples'])
        at=(np.asarray(profile.get('indices',np.arange(len(samples))))+profile['start'])*fps/profile['fps']
        people.append((at,samples,str(actor.get('id',''))))
    profiles=[]
    for seat in records:
        outline=np.asarray(seat['outline'])
        sizes=outline[:,1]-outline[:,0]
        # A straight curtain, window jamb or unbroken wall has no upholstered
        # shoulder or shaped side. Colour and camera motion alone are insufficient.
        shaped=max(np.ptp(sizes),*np.ptp(outline,axis=0))>.105*np.median(sizes)
        options=[]
        t=np.asarray(seat['indices']); x=np.asarray(seat['centers'])
        for at,person,actor_id in people:
            take=(t>=at[0])&(t<=at[-1])&(x>.035)&(x<.965)
            if np.count_nonzero(take)<4:
                continue
            head=np.column_stack([np.interp(t[take],at,v) for v in person[:,:3].T])
            delta=head[:,0]/width-x[take]
            offset=np.median(delta)
            # Ignore passing figures and people in another row: they do not
            # maintain an adjacent head-to-shell offset over the visible interval.
            residual=np.median(abs(delta-offset))
            if not .025<abs(offset)<.235 or residual>.048 or np.mean(delta*offset>0)<.78:
                continue
            top=np.clip(np.median((head[:,1]-.35*head[:,2])/height),.025,.27)
            span=np.clip(3.45*np.median(head[:,2])/height,.91,1.21)
            options.append((abs(offset)+2.5*residual,int(np.sign(offset)),float(top),float(span),actor_id))
        if shaped and options:
            _,side,top,span,actor_id=min(options)
            profiles.append(dict(side=side,top=top,span=span,actor_id=actor_id,evidence='occupant_and_shaped_shell'))
        else:
            profiles.append(None)
    # A second shell may pass after its passenger is cropped offscreen. Its
    # thickness, profiled edge and parallel sweep must agree with an occupied row.
    direct=list(profiles)
    for i,(seat,profile) in enumerate(zip(records,direct)):
        if profile:continue
        t=np.asarray(seat['indices']);x=np.asarray(seat['centers'])
        outline=np.asarray(seat['outline']);sw=np.median(np.diff(outline,axis=1))
        if np.ptp(outline[:,1]-outline[:,0])<.14*sw:continue
        for other,known in zip(records,direct):
            if not known:continue
            ow=np.median(np.diff(np.asarray(other['outline']),axis=1))
            live=(t>=other['indices'][0])&(t<=other['indices'][-1])&(x>.02)&(x<.98)
            if sum(live)<4 or not .62*ow<sw<1.55*ow:continue
            here=x[live];there=np.interp(t[live],other['indices'],other['centers'])
            separation=there-here
            if (.22<abs(np.median(separation))<.70 and np.ptp(here)>.12 and
                    np.ptp(separation)<.7*np.ptp(here) and np.mean(separation*np.median(separation)>0)>.9):
                profiles[i]=dict(known,actor_id='',evidence='parallel_occupied_row')
                break
    return profiles


def _observed_side_profiles(shot, height, cancel):
    try:
        from .previs_reverse_profiles import _observations, _side
    except ImportError:
        from previs_reverse_profiles import _observations, _side

    candidates = []
    for index, actor in enumerate(shot['actors']):
        cancel()
        observation = _observations(shot, actor)
        side = _side(observation, height)
        if side is None:
            continue
        _, start, valid, samples = side
        profile = dict(start=start, fps=observation[2], indices=np.flatnonzero(valid).tolist(),
                       samples=samples[valid].round(3).tolist())
        # Cast IDs can repeat across disjoint tracks in the same shot.
        candidates.append(dict(id=str(index), seated_profile=profile))
    return candidates


def _covered_profile_entry(profile, seat, width, shot_fps):
    """Continue a seated face into a brief cut-in only inside a measured moving back."""
    rate = profile['fps']
    ticks = np.asarray(profile['indices']) + profile['start']
    first = ticks[0]
    if first < 1 or first > .34*rate or len(ticks) < .45*rate:
        return profile
    samples = np.asarray(profile['samples'], dtype=float)
    t = np.arange(min(ticks[-1], first+round(.55*rate))+1)
    seat_time = np.asarray(seat['indices'])*rate/shot_fps
    if seat_time[0] > 0 or seat_time[-1] < t[-1] or 'sections' not in seat:
        return profile
    x = np.asarray(seat['centers'])
    shell = np.asarray(seat['sections'])[:, :3].mean(axis=1)
    lo, hi = [width*np.interp(t,seat_time,x+shell[:,i]) for i in (0,1)]
    later = (ticks > first+.28*rate) & (ticks <= t[-1])
    if not np.any(later) or not lo[first] <= samples[0,0] <= hi[first]:
        return profile
    # Independent face detections must emerge from the same side, growing in
    # visible width, while the occluding shell continues across the lens.
    later_ticks = ticks[later]
    revealed = (samples[later,0] < lo[later_ticks]) if hi[-1] > hi[0] else (samples[later,0] > hi[later_ticks])
    if (np.mean(revealed) < .75 or np.median(samples[later,2]) < 1.18*samples[0,2]
            or abs(lo[first]-lo[0]) < .38*(hi[first]-lo[first])):
        return profile
    prefix = np.repeat(samples[:1],first,axis=0)
    center = (lo+hi)*.5
    offset = samples[0,0]-center[first]
    estimated = center[:first] + np.linspace(0.,offset,first,endpoint=False)
    prefix[:,3] += estimated-prefix[:,0]
    prefix[:,0] = estimated
    return dict(profile,start=0,indices=np.r_[np.arange(first),ticks].tolist(),
                samples=np.vstack((prefix,samples)).round(3).tolist(),covered_entry_frames=int(first))


def _match_observed_occupants(shot, candidates, seats, width, height):
    profiles = _chair_profiles(dict(shot, actors=candidates), seats, width, height)
    observations = {candidate['id']: candidate['seated_profile'] for candidate in candidates}
    fps = (shot['end']-shot['first']) / max(.001, shot['end_seconds']-shot['start_seconds'])
    for profile, seat in zip(profiles,seats):
        if profile and profile['evidence'] == 'occupant_and_shaped_shell':
            index = profile['actor_id']
            actor = shot['actors'][int(index)]
            if not actor.get('seated_profile', {}).get('covered_entry_frames'):
                actor['seated_profile'] = _covered_profile_entry(observations[index],seat,width,fps)
            profile['actor_id'] = str(actor['id'])
            profile['source_person_id'] = actor['source_person_ids'][0]
    return profiles


def refine(data, cancel):
    import json
    from pathlib import Path
    fallback = (data.get('motion_profile') == 'SIMPLIFIED' and data.get('block_model') in ('REFERENCE','RIGIFY')
                and not any(data.get('cast_signature', [])))
    if (not data.get("blockout") or not data.get("enhanced_blockout")
            or not (fallback or any(a.get("seated_profile") for s in data["shots"] for a in s["actors"]))):
        return
    spec=json.loads(Path(data["blockout"]).read_text("utf8"))
    cabin={str(row.get("shot_id")) for row in spec.get("reports",[]) if row.get("cabin_context")}
    changed=False
    for shot in data["shots"]:
        if str(shot["id"]) not in cabin:
            continue
        candidates = []
        if not any(a.get("seated_profile") for a in shot["actors"]):
            if not fallback:
                continue
            candidates = _observed_side_profiles(shot, data["height"], cancel)
            if not candidates:
                continue
        seen=detect(shot,data["source"],cancel)
        panel=seen[0].pop("adjacent_partition",None) if seen else None
        profiles = (_match_observed_occupants(shot, candidates, seen, data["width"], data["height"])
                    if candidates else _chair_profiles(shot, seen, data["width"], data["height"]))
        seen=[dict(seat,chair_profile=profile) for seat,profile in zip(seen,profiles) if profile]
        if seen:
            shot["near_seats"]=seen
            if panel:shot["cabin_partition"]=panel
            else:shot.pop("cabin_partition",None)
            try:
                from .previs_occluded_passer import bridge_occlusion
            except ImportError:
                from previs_occluded_passer import bridge_occlusion
            bridge_occlusion(shot,data["fps"],cancel)
            try:
                from . import previs_seat_camera
            except ImportError:
                import previs_seat_camera
            previs_seat_camera.refine(shot,data["width"],data["fps"],height=data["height"])
            changed=True
    return changed


def _fixed_center(matrices, bounds, centers, preferred, near):
    """Fit one world-space chair from its observed horizontal bearings."""
    right = matrices[:,:3,0]
    up = matrices[:,:3,1]
    forward = -matrices[:,:3,2]
    origins = matrices[:,:3,3]
    visible = np.flatnonzero((centers>.08)&(centers<.92))
    if not len(visible):
        visible = np.arange(len(centers))
    anchor = visible[len(visible)//2]
    rx = bounds[:,0,0]+centers*(bounds[:,1,0]-bounds[:,0,0])
    ry = np.mean(bounds[anchor,:,1])
    basis = np.column_stack([right[anchor], forward[anchor]+ry*up[anchor]])
    planes = right-rx[:,None]*forward
    design = planes[visible]@basis
    target = np.einsum('ij,ij->i',planes[visible],origins[visible]-origins[anchor])
    # Near-static cameras constrain screen position but cannot determine range.
    # Retain the measured silhouette at a fixed foreground depth in that case.
    depth = preferred
    coefficients = np.zeros(2)
    if len(visible)>=3 and np.linalg.cond(design)<1.e4:
        weights = np.ones(len(target))
        for _ in range(3):
            coefficients = np.linalg.lstsq(design*weights[:,None],target*weights,rcond=None)[0]
            residuals = np.abs(design@coefficients-target)
            weights = np.minimum(1.,(np.median(residuals)*2.5+1.e-7)/np.maximum(residuals,1.e-7))
        if coefficients[1]>0.:
            depth = np.clip(coefficients[1],near,preferred*1.22)
    usable = abs(design[:,0])>.2
    lateral = np.median(((target-design[:,1]*depth)[usable])/design[usable,0])
    return anchor,origins[anchor]+basis@np.array([lateral,depth]),float(depth)


def _ground_partition(obj,blockout,shot):
    if not obj or not blockout:return
    for i in (0,1,4,5):
        vertex=obj.data.vertices[i]
        xy=np.array([obj.location.x+vertex.co.x,obj.location.y+vertex.co.y])
        elevation=blockout_seat.ground_level(blockout,shot,xy)
        if elevation is not None:vertex.co.z=elevation-obj.location.z
    obj.data.update()


def _install_partition(scene,camera,record,frames,rigs,number,visibility,blockout,shot):
    import bpy
    from mathutils import Vector

    ticks=record['indices']
    edges=np.array(record['edges'])
    matrices=[];bounds=[];actor_depths=[]
    for tick in ticks:
        scene.frame_set(round(frames[tick]))
        matrix=camera.matrix_world.copy()
        corners=np.asarray(camera.data.view_frame(scene=scene))
        corners=corners[:,:2]/-corners[:,2,None]
        bounds.append([corners.min(0),corners.max(0)])
        matrices.append(np.array(matrix))
        for rig in rigs:
            head=rig.pose.bones.get('head')
            if not rig.hide_render and head:
                depth=-(matrix.inverted()@(rig.matrix_world@head.head)).z
                if depth>camera.data.clip_start:actor_depths.append(depth)
    if not actor_depths:return
    matrices=np.array(matrices);bounds=np.array(bounds)
    near=camera.data.clip_start*1.1
    max_depth=max(near,float(np.quantile(actor_depths,.12))*.92)
    anchor,world,depth=_fixed_center(matrices,bounds,edges,max_depth/1.22,near)
    limits=bounds[anchor]
    width=depth*np.ptp(limits[:,0])*1.25
    height=depth*np.ptp(limits[:,1])*2.4
    direction=1 if record['side']=='RIGHT' else -1
    x=direction*width
    thick=min(width*.02,depth*.025)
    verts=np.array([(u,v,d) for d in (0.,-thick) for u,v in
                    ((0.,-height/2),(x,-height/2),(x,height/2),(0.,height/2))])
    faces=[(0,1,2,3),(4,7,6,5),(0,4,5,1),(1,5,6,2),(2,6,7,3),(3,7,4,0)]
    if direction<0:faces=[tuple(reversed(f)) for f in faces]
    name=f'车厢隔断 {number}'
    mesh=bpy.data.meshes.new(name)
    mesh.from_pydata((verts@matrices[anchor,:3,:3].T).tolist(),[],faces);mesh.update()
    obj=bpy.data.objects.new(name,mesh);scene.collection.objects.link(obj);obj.location=Vector(world)
    from .compat import solid_material
    mesh.materials.append(solid_material(name, (.20,.19,.19,1)))
    obj['octap_previs_fixed_partition']=True
    obj['octap_previs_partition_side']=record['side']
    _ground_partition(obj,blockout,shot)
    visibility([obj],round(frames[0]),round(frames[-1])+1)
    return obj


def _paired_row(record, times, matrices, bounds, middle, width):
    pair=record.get('paired_crown')
    if not pair:return None
    at=np.searchsorted(times,pair['indices']).clip(0,len(times)-1)
    mat=matrices[at]
    right=mat[0,:3,0].copy();right[2]=0.;right/=np.linalg.norm(right)
    away=np.cross([0.,0.,1.],right)
    def project(point):
        ray=point-mat[:,:3,3]
        d=np.einsum('ij,ij->i',ray,-mat[:,:3,2])
        u=np.einsum('ij,ij->i',ray,mat[:,:3,0])/np.maximum(d,.05)
        return (u-bounds[at,0,0])/np.ptp(bounds[at,:,0],axis=1)
    first=project(middle)
    measured=np.array(pair['centers'])-np.interp(pair['indices'],times,record['centers'])
    solutions=[]
    for yaw in np.radians(np.arange(-48,49,2)):
        row=right*np.sin(yaw)+away*np.cos(yaw)
        residual=abs(project(middle+width*1.04*row)-first-measured)
        solutions.append((np.median(residual),np.mean(residual<.046),row))
    error,agree,axis=min(solutions,key=lambda x:x[0])
    return axis if error<.034 and agree>=.60 else None


def _fit_cabin_floor(blockout,shot,hinge,front,model,matrices,bounds,floor,hip_z,other_feet,cropped_top):
    """An independently cropped rigid back and a measured seated hip constrain camera height."""
    if not hip_z:return floor
    # Find the world height of the observed upper edge at the fixed chair's XY.
    cap=hinge-front*model['height']*np.tan(model['recline'])
    v=bounds[:,1,1]-cropped_top*np.ptp(bounds[:,:,1],axis=1)
    planes=matrices[:,:3,1]+v[:,None]*matrices[:,:3,2]
    valid=abs(planes[:,2])>.8
    if not valid.any():return floor
    origins=matrices[valid,:3,3]
    cap_z=origins[:,2]-np.sum((cap[:2]-origins[:,:2])*planes[valid,:2],axis=1)/planes[valid,2]
    shell=np.median(cap_z)-model['height']-model['base']-floor
    pelvis=np.median(hip_z)-.10*model['base']-model['base']-floor
    if min(shell,pelvis)<.075 or abs(shell-pelvis)>.19:return floor
    rise=min(shell,pelvis,model['base']*.66)
    if other_feet:
        rise=min(rise,max(0.,np.percentile(other_feet,12)-floor-.07))
    if rise<.055:return floor
    for row in blockout.get('objects',[]):
        if (str(row.get('shot_id'))==str(shot) and row.get('name')=='地面'
                and row.get('kind')=='BOX' and not any(row.get('rotation',()))
                and not row.get('cabin_seat_floor') and abs(row['location'][2]+row['size'][2]*.5-floor)<.002):
            row['location'][2]+=float(rise)
            row['cabin_seat_floor']=True
            return floor+float(rise)
    return floor


def _cropped_shell_rise(record, axes, hinge, model, matrices, bounds):
    """Find a lower bound on the common floor from the visible top scanline of a rigid back."""
    if record.get('observed', 0) < 8 or not record.get('sections'):
        return 0.
    centers = np.asarray(record['centers'])
    edges = np.asarray(record['sections'])[:, 0]
    exposed = (centers+edges[:, 0] > .035) & (centers+edges[:, 1] < .965)
    if np.count_nonzero(exposed) < 5:
        return 0.
    # The initial scanline of every accepted silhouette is 2.5% from the top.
    # Project its ray onto the top ring. The first visible corner is sufficient.
    matrices, bounds = matrices[exposed], bounds[exposed]
    top = blockout_seat.seat_parts(**model)[0][1][-8:] @ axes.T + hinge
    v = bounds[:, 1, 1] - .025*(bounds[:, 1, 1]-bounds[:, 0, 1])
    plane = matrices[:, :3, 1] + v[:, None]*matrices[:, :3, 2]
    if np.min(plane[:, 2]) < .75:
        return 0.
    delta = matrices[:, None, :3, 3]-top[None]
    rise = np.min(np.einsum('nvd,nd->nv', delta, plane)/plane[:, None, 2], axis=1)
    low, high = np.percentile(rise, [20, 80])
    if low <= .06 or high-low > .36*model['height'] or low > model['base']:
        return 0.
    return float(low)


def align_occupied_floor(scene, blockout, shot_id, furniture, camera, rigs, occupant, floor, rise, frames):
    """Use one shared support for measured cabin seats and respect visible standing feet."""
    from bpy_extras.object_utils import world_to_camera_view
    rows = [row for row in blockout['objects'] if str(row.get('shot_id')) == str(shot_id)]
    slabs = [row for row in rows if row.get('name') == '地面' and row.get('kind') == 'BOX'
             and not any(row.get('rotation',()))]
    if (len(slabs) != 1
            or abs(slabs[0]['location'][2]+.5*slabs[0]['size'][2]-floor) > .002):
        return False
    near = [obj for obj in furniture if obj.get('octap_previs_stationary_seat')]
    if any(abs(obj['octap_previs_seat_floor_z']-floor) > .002 for obj in near):
        return False
    if slabs[0].get('cabin_seat_floor'):
        return rise == 0.
    for frame in frames[::max(1,len(frames)//8)]:
        scene.frame_set(round(frame))
        for rig in rigs:
            if rig == occupant or rig.hide_render:
                continue
            for name in ('left_foot','right_foot'):
                bone = rig.pose.bones.get(name)
                if bone:
                    foot = rig.matrix_world @ bone.head
                    uv = world_to_camera_view(scene,camera,foot)
                    if (uv.z > 0 and .02 < uv.x < .98 and .02 < uv.y < .98
                            and floor-.08 < foot.z < floor+rise+.06):
                        return False
    slabs[0]['location'][2] += rise
    slabs[0]['cabin_seat_floor'] = True
    for row in rows:
        if row.get('seat_model') and abs(row['seat_floor_z']-floor) < .002:
            row['location'] = [*row['location'][:2], row['location'][2]+rise]
            row['seat_origin'] = [*row['seat_origin'][:2], row['seat_origin'][2]+rise]
            row['seat_floor_z'] += rise
    for obj in near:
        obj.location.z += rise
        obj['octap_previs_seat_floor_z'] = floor+rise
    for partition in furniture:
        if partition.get('octap_previs_fixed_partition'):
            _ground_partition(partition,blockout,shot_id)
    return True


def align_revealing_back(scene,camera,front,record,profile,frames,blockout,shot_id):
    """A cropped head reappears through one edge of the same foreground back."""
    from .previs_seat_parallax import reveal_edge
    if not record.get('sections') or not profile.get('indices') or len(record.get('indices',())) < 4:
        return
    ticks = np.asarray(record['indices'])
    measured = np.asarray(record['sections'])
    start = profile.get('start',0)+min(profile['indices'])
    end = profile.get('start',0)+max(profile['indices'])
    step = max(1.,np.median(np.diff(ticks)))
    if ticks[0]+step <= start <= ticks[0]+.22*np.ptp(ticks):
        through = ticks <= start+step
        visible = (ticks >= start) & (ticks <= start+4*step)
        at = 0
    elif ticks[-1]-.22*np.ptp(ticks) <= end <= ticks[-1]-step:
        through = ticks >= end-step
        visible = (ticks <= end) & (ticks >= end-4*step)
        at = -1
    else:
        return
    if min(through.sum(),visible.sum()) < 2:
        return
    mask = through | visible
    centers = np.asarray(record['centers'])
    face = profile['samples'][at][0]/scene.render.resolution_x
    side = int(face > np.interp(start if at==0 else end,ticks,centers))
    matrices,bounds = [],[]
    for tick in ticks[mask]:
        scene.frame_set(round(frames[tick]))
        matrices.append(np.asarray(camera.matrix_world).copy())
        frame = np.asarray(camera.data.view_frame(scene=scene))
        gate = frame[:,:2]/-frame[:,2,None]
        bounds.append([gate.min(axis=0),gate.max(axis=0)])
    matrix = np.asarray(front.matrix_basis)
    model = {k:front['octap_seat_'+k] for k in ('width','height','reach','thickness','recline','base')}
    change = reveal_edge(model,matrix[:3,:3],matrix[:3,3],np.asarray(matrices),np.asarray(bounds),
                         measured[mask,:3]+centers[mask,None,None],through[mask],visible[mask],side)
    if change is not None:
        angle,offset = change
        level = blockout_seat.ground_level(blockout,shot_id,matrix[:2,3]+offset[:2])
        if level is not None and abs(level-front['octap_previs_seat_floor_z']) < .002:
            front.rotation_euler.z += angle
            front.location.x += offset[0]
            front.location.y += offset[1]


def _register_outside_edge(record,layout,hinge,axes,model,times,matrices,bounds):
    """Register one rigid pair against a measured upholstered edge at head height."""
    side=layout['side']
    samples=record['paired_crown'].get('left_edge' if side<0 else 'right_edge',[])
    if not layout.get('actor_id') or len(samples)<4:return hinge
    _,shell,faces=blockout_seat.seat_parts(**model)[0]
    world=shell@axes.T+hinge
    edges=np.vstack([np.column_stack((face,np.roll(face,-1))) for face in faces])
    shifts=[]
    for tick,measured in samples:
        k=min(len(times)-1,np.searchsorted(times,tick));camera=matrices[k]
        local=(world-camera[:3,3])@camera[:3,:3];z=-local[:,2]
        gate=np.ptp(bounds[k],axis=0)
        uv=(local[:,:2]/z[:,None]-bounds[k,0])/gate
        uv[:,1]=1.-uv[:,1]
        a,b=(uv[edges[:,i]] for i in (0,1))
        cross=(a[:,1]<.235)!=(b[:,1]<.235)
        if not cross.any():continue
        a,b=a[cross],b[cross]
        taps=a[:,0]+(.235-a[:,1])/(b[:,1]-a[:,1])*(b[:,0]-a[:,0])
        boundary=taps.min() if side<0 else taps.max()
        shifts.append((measured-boundary)*gate[0]*np.median(z))
    if len(shifts)<4:return hinge
    offset=np.median(shifts)
    if np.mean(np.array(shifts)*offset>0)<.75:return hinge
    right=matrices[0,:3,0].copy();right[2]=0.;right/=np.linalg.norm(right)
    # The outer binding can disappear against hair and dark clothes. Keep this
    # adjustment within one shell half-thickness so the seated pose remains visible.
    limit=.40*model['thickness']
    return hinge+right*np.clip(offset,-limit,limit)


def install(scene, camera, shot, record, frames, rigs, number, visibility, blockout=None):
    import bpy
    from mathutils import Vector

    partition=None
    if number==1 and shot.get("cabin_partition"):
        partition=_install_partition(scene,camera,shot["cabin_partition"],frames,rigs,number,visibility,blockout,shot['id'])
    times=np.asarray(record["indices"],int)
    centers=np.asarray(record["centers"])
    layout=record.get("chair_profile")
    if not layout or 'actor_id' not in layout:
        all_seats=shot.get("near_seats",[])
        layouts=_chair_profiles(shot,all_seats,scene.render.resolution_x,scene.render.resolution_y)
        layout=layouts[number-1] if number<=len(layouts) else None
    if not layout:return
    matrices=[];bounds=[];hips=[];hip_z=[];other_feet=[]
    for i,tick in enumerate(times):
        scene.frame_set(round(frames[tick]))
        corners=np.array(camera.data.view_frame(scene=scene))
        corners=corners[:,:2]/-corners[:,2,None]
        bounds.append([corners.min(0),corners.max(0)])
        matrix=camera.matrix_world.copy()
        matrices.append(np.array(matrix))
        if i%max(1,len(times)//6)==0:
            for rig in rigs:
                bone=rig.pose.bones.get("hips")
                if rig.hide_render:continue
                if bone and str(rig.get('octap_previs_actor',''))==layout.get('actor_id'):
                    hip=rig.matrix_world@bone.head
                    z=-(matrix.inverted()@hip).z
                    if z>camera.data.clip_start:
                        hips.append(z);hip_z.append(hip.z)
                elif record.get('paired_crown'):
                    for name in ('left_foot','right_foot'):
                        foot=rig.pose.bones.get(name)
                        if foot:other_feet.append((rig.matrix_world@foot.head).z)
    matrices=np.array(matrices);bounds=np.array(bounds)
    dimensions=blockout_seat.standard_model()
    height,width,thickness,recline,base=(dimensions[k] for k in ('height','width','thickness','recline','base'))
    angular=height/(np.median(np.ptp(bounds[:,:,1],axis=1))*layout['span'])
    tracked=record.get('camera_depth_m',angular)
    preferred=float(np.clip(tracked,.77*angular,1.32*angular))
    # A single fixed chair cannot follow a noisy monocular actor in depth.
    # Use only a mutually consistent neighbouring hip as a range measurement.
    if hips and np.ptp(np.percentile(hips,[20,80]))<.45*angular:
        preferred=.78*preferred+.22*np.clip(np.median(hips),.85*angular,1.20*angular)
    near=max(camera.data.clip_start*1.10,.80*angular)
    anchor,world,depth=_fixed_center(matrices,bounds,centers,preferred,near)
    limits=bounds[anchor]
    horizontal=depth*np.ptp(limits[:,0])
    outline=np.asarray(record['outline'])
    visible_width=np.median(outline[:,1]-outline[:,0])*horizontal
    # In side views the projected width is the shell thickness plus the
    # visible return of the seat across the row. Its full width lies in depth.
    sine=np.clip((visible_width-thickness)/width,.065,.43)
    cam_right=matrices[anchor,:3,0].copy();cam_right[2]=0.
    cam_right/=max(np.linalg.norm(cam_right),1.e-7)
    away=np.cross([0.,0.,1.],cam_right)
    front=layout['side']*np.sqrt(1.-sine*sine)*cam_right-sine*away
    paired=_paired_row(record,times,matrices,bounds,world,width)
    if paired is not None:
        front=-layout['side']*np.cross([0.,0.,1.],paired)
    axes=blockout_seat.basis(front)
    middle=np.clip((.5-layout['top'])/layout['span'],0.,1.)
    hinge=world+axes[:,1]*(1.-middle)*height*np.tan(recline)
    if blockout is None:return
    floor=blockout_seat.ground_level(blockout,shot['id'],hinge[:2])
    if floor is None:return
    if paired is not None:
        adjacent=hinge+1.04*width*paired
        neighbor_floor=blockout_seat.ground_level(blockout,shot['id'],adjacent[:2])
        if neighbor_floor is None or abs(neighbor_floor-floor)>.025:
            paired=None
        else:
            floor=_fit_cabin_floor(blockout,shot['id'],hinge,front,dimensions,matrices,bounds,
                                  floor,hip_z,other_feet,record['paired_crown']['cropped_top'])
            _ground_partition(partition,blockout,shot['id'])
    hinge[2]=floor+base
    if layout.get('source_person_id') is not None:
        rise = _cropped_shell_rise(record,axes,hinge,dimensions,matrices,bounds)
        if rise:
            prefix = f"shot:{shot['id']}:near:"
            furniture = [o for o in scene.objects if o.get('octap_previs_seat_id','').startswith(prefix)]
            if partition is not None:
                furniture.append(partition)
            if align_occupied_floor(scene,blockout,shot['id'],furniture,camera,rigs,None,floor,rise,frames):
                floor += rise
                hinge[2] = floor+base
    if paired is not None:
        registered=_register_outside_edge(record,layout,hinge,axes,dimensions,times,matrices,bounds)
        levels=[blockout_seat.ground_level(blockout,shot['id'],p[:2]) for p in
                (registered,registered+1.04*width*paired)]
        if all(level is not None and abs(level-floor)<.002 for level in levels):
            hinge=registered
    name=f"近景座椅 {number}"
    mesh=bpy.data.meshes.new(name)
    materials=[("靠背",(.15,.20,.22)),("座垫",(.18,.23,.245)),
               ("头枕",(.19,.235,.25)),("支座",(.085,.095,.10))]
    from .compat import solid_material
    for label,rgb in materials:
        mesh.materials.append(solid_material(name+" · "+label, (*rgb,1)))
    blockout_seat.build_seat_mesh(mesh,**dimensions)
    obj=bpy.data.objects.new(name,mesh);scene.collection.objects.link(obj)
    from mathutils import Matrix
    obj.matrix_world=Matrix(axes.tolist()).to_4x4()
    obj.location=Vector(hinge)
    obj["octap_previs_seat_observation_index"]=number-1
    obj["octap_previs_seat_id"]=f"shot:{shot['id']}:near:{number}"
    obj["octap_previs_near_seat"]=True
    obj["octap_previs_stationary_seat"]=True
    obj["octap_observed_outlines"]=record["observed"]
    obj["octap_previs_seat_evidence"]=layout['evidence']
    obj["octap_previs_seat_floor_z"]=floor
    import json
    obj["octap_previs_seat_track"]=json.dumps({k:record[k] for k in ("indices","centers","outline")},separators=(',',':'))
    for key,value in dimensions.items():obj["octap_seat_"+key]=value
    if paired is not None:
        neighbor=obj.copy();neighbor.data=mesh
        neighbor.name=f"{name} · 相邻座"
        scene.collection.objects.link(neighbor)
        neighbor.location=obj.location+Vector(1.04*width*paired)
        neighbor["octap_previs_seat_id"]=obj["octap_previs_seat_id"]+":adjacent"
        del neighbor["octap_previs_seat_track"]
        neighbor["octap_previs_seat_actor"]=layout.get('actor_id','')
        visibility([neighbor],round(frames[times[0]]),round(frames[times[-1]])+1)
    else:
        obj["octap_previs_seat_actor"]=layout.get('actor_id','')
    visibility([obj],round(frames[times[0]]),round(frames[times[-1]])+1)
    return obj
