"""After release, measure the last visible strip of a cropped stock forearm."""
import numpy as np


def _edge(frame, plate, grid, previous, gate):
    import cv2
    w,h = grid
    # Fit exposure on this half of the image. Include no assumption about hue.
    a,b = (im[::5,w//2::5].reshape(-1,3).astype(float) for im in (plate,frame))
    def spread(values):
        return np.ptp(np.percentile(values,[20,80],axis=0),axis=0)
    gain = np.clip(spread(b)/np.maximum(1.,spread(a)),.72,1.32)
    bias = np.median(b-a*gain,axis=0)
    diff = np.abs(frame-plate*gain-bias).max(2)
    if np.median(diff[:,w//2:])>14.:
        return
    mask = cv2.morphologyEx((diff>25.).astype('uint8'),cv2.MORPH_OPEN,np.ones((3,3),np.uint8))
    count,labels,boxes,_ = cv2.connectedComponentsWithStats(mask)
    candidates = []
    for k,(x,y,dx,dy,area) in enumerate(boxes[1:],1):
        if (x+dx<w-1 or x<.64*w or area<max(12,.00038*h*h) or dy<.04*h
                or y>previous[1]+1.7*gate or y+dy<previous[1]-1.7*gate):
            continue
        yy,xx = np.where(labels==k)
        tip = np.asarray([float(x),np.median(yy[xx<=x+.12*dx])])
        if abs(x-previous[0])<gate and abs(tip[1]-previous[1])<2.2*gate:
            candidates.append((tip,area))
    if len(candidates)==1:
        return candidates[0]


def _tail(images, first, end, fps, tip):
    h,w = images[0].shape[:2]
    gate = max(.04*w,3.8*w/fps)
    plate = np.median(images[-5:],axis=0)
    k = end-first
    start = _edge(images[k],plate,(w,h),tip,.14*w)
    if start is None:
        return
    rows = {end:start}
    for step in (-1,1):
        last = start[0]
        i = k+step
        while 0<=i<len(images)-5:
            nxt = _edge(images[i],plate,(w,h),last,gate)
            if nxt is None or step*(nxt[0][0]-last[0])<-.008*w:
                break
            rows[i+first] = nxt
            last = nxt[0]
            i += step
    times = sorted(rows)
    xy = np.array([rows[t][0] for t in times])
    area = np.array([rows[t][1] for t in times])
    if (end-times[0]<3 or not 2<=times[-1]-end<=.2*fps
            or xy[-1,0]<.93*w or xy[-1,0]-xy[0,0]<.05*w
            or np.mean(np.diff(xy[:,0])>0.)<.70 or area[-1]>.31*max(area)
            or area[-1]>.65*rows[end][1] or times[-1]>=first+len(images)-7):
        return
    for image in images[times[-1]-first+1:times[-1]-first+4]:
        if _edge(image,plate,(w,h),xy[-1],gate) is not None:
            return
    return np.asarray(times), xy


def observe(plan, cap, grid, count, fps, cancel):
    """Only after a verified release and a moving component contiguous with the hand."""
    import cv2
    if not 20.<=fps<=120. or min(grid)<136 or not len(plan['indices']):
        return
    if 'case_uv' in plan:
        try:
            _approach(plan,cap,grid,fps,cancel)
        except (ValueError,cv2.error):
            return
    end = int(plan['indices'][-1])
    release = int(plan['release'] if 'release' in plan else plan['contact_indices'][-1])
    first = max(release+2,end-round(.33*fps))
    last = end+round(.32*fps)+5
    if first>end-3 or last>=count:
        return
    scale = np.asarray(grid)/plan['size']
    tip = plan['axis_uv'][-1,1]*scale
    flip = tip[0]<.5*grid[0]
    if flip:
        tip[0] = grid[0]-tip[0]
    if tip[0]<.80*grid[0] or not .04*grid[1]<tip[1]<.96*grid[1]:
        return
    try:
        frames = []
        if not cap.set(cv2.CAP_PROP_POS_FRAMES,first):
            return
        for i in range(first,last+1):
            cancel()
            ok,frame = cap.read()
            if not ok or abs(cap.get(cv2.CAP_PROP_POS_FRAMES)-i-1)>.5:
                return
            small = cv2.resize(frame,grid,interpolation=cv2.INTER_AREA)
            frames.append(small[:,::-1] if flip else small)
        result = _tail(frames,first,end,fps,tip)
    except (ValueError,cv2.error):
        return
    if result is not None:
        times,xy = result
        if flip:
            xy[:,0] = grid[0]-xy[:,0]
        plan.update(border_times=times,border_uv=xy/scale,border_flip=flip)


def _depart(scene,cam,data,rotations,roots,frames,rays,section):
    """Fit the actual innermost corner after release. Retain the last observed
    orientation relative to the camera during the short incomplete crop."""
    original = rotations,roots,frames
    if any(key not in data for key in ('border_times','border_uv','border_flip','indices','size')):
        return original
    times,uv = data['border_times'],data['border_uv']
    count = len(frames)
    if (times.ndim!=1 or times.dtype.kind not in 'iu' or len(times)<6
            or uv.shape!=(len(times),2) or not np.isfinite(uv).all()
            or np.any(uv<0.) or np.any(uv>data['size']) or not np.all(np.diff(times)==1)
            or times[0]<=data['indices'][0] or len(rays)!=count or len(data['indices'])!=count
            or section.shape!=(8,3) or np.shape(data['border_flip'])!=()):
        return original
    tail = int(times[-1])-int(data['indices'][-1])
    release = int(data['release'] if 'release' in data else data['contact_indices'][-1])
    stop = len(data['door_edge'] if 'door_edge' in data else data['bar_y'])
    if (not 2<=tail<=24 or times[0]<=release+1 or times[-1]>=stop or len(times)-tail<4):
        return original
    w,h = data['size']
    flip = bool(data['border_flip'])
    start = count+tail-len(times)
    poses = np.concatenate((rotations,np.repeat(rotations[-1:],tail,axis=0)))
    loc = np.concatenate((roots,np.repeat(roots[-1:],tail,axis=0)))
    ticks = np.arange(frames[0],frames[-1]+tail+1)
    sign = -1. if flip else 1.
    for j,(x,y) in enumerate(uv):
        i = start+j
        k = min(i,count-1)
        source,ray,depth,basis = rays[k]
        scene.frame_set(int(ticks[i]))
        corners = np.asarray(cam.data.view_frame(scene=scene))
        slopes = corners[:,:2]/-corners[:,2,None]
        lo,hi = slopes.min(0),slopes.max(0)
        camera = np.asarray(cam.matrix_world)
        vertices = section@basis.T@source[:3,:3]+ray*depth
        if np.any(vertices[:,2]>=-.05):
            return original
        plane = lo[0]+(hi[0]-lo[0])*x/w
        dx = sign*np.max(sign*(-plane*vertices[:,2]-vertices[:,0]))
        # Never move an arm back into the shot. Keep all original contact poses.
        if abs(dx)>.19 or (i>=count and sign*dx<=0.):
            return original
        dx = sign*max(0.,sign*dx)
        u = np.clip(j/max(1.,count-start-1),0.,1.)
        delta = np.array([dx*u*u*(3.-2.*u),0.,0.])
        if i>=count:
            dc = camera[:3,:3]@source[:3,:3].T
            poses[i] = dc@rotations[-1]
            loc[i] = camera[:3,3]+dc@(roots[-1]-source[:3,3])
            delta[1] = -(y-uv[count-start-1,1])*(hi[1]-lo[1])*depth/h
        loc[i] += camera[:3,:3]@delta
    if (not np.isfinite(loc).all() or np.linalg.norm(np.diff(loc[start:],axis=0),axis=1).max()>.11):
        return original
    return poses,loc,ticks

def _arrival(images, xy):
    """Observe a short approach from above while the crossbar is still."""
    import cv2
    h,w = images[0].shape[:2]
    a,b,level = xy
    if not .05*h<=level<.24*h or b-a<.05*w:
        return
    left,right = int(max(0,a-.25*(b-a))),int(min(w,b+.25*(b-a)))
    mid = len(images)//3
    refs = [np.median(images[k:k+4],axis=0) for k in (0,mid)]
    arrivals = []
    for i in range(len(images)-1,mid+3,-1):
        diff = np.minimum(*(np.abs(images[i]-ref).max(2) for ref in refs))
        mask = (diff[:round(level)+1,left:right]>28.).astype('uint8')
        mask = cv2.morphologyEx(mask,cv2.MORPH_OPEN,np.ones((3,3),np.uint8))
        _,_,boxes,_ = cv2.connectedComponentsWithStats(mask)
        parts = [(x,y,dx,dy,n) for x,y,dx,dy,n in boxes[1:] if y<=1 and n>=8]
        if not parts:
            break
        lo = min(x for x,*_ in parts)
        hi = max(x+dx for x,y,dx,dy,n in parts)
        if lo<=0 or hi>=right-left or not a<left+.5*(lo+hi)<b:
            return
        arrivals.append([max(y+dy for x,y,dx,dy,n in parts),sum(n for *_,n in parts)])
    if len(arrivals)<4 or len(arrivals)>=len(images)-mid-4:
        return
    depth,area = np.array(arrivals[::-1]).T
    if (depth[0]>.34*level or depth[-1]<.7*level or area[0]>.35*area[-1]
            or (np.diff(depth)<-1).any() or (np.diff(area)<-.05*max(area)).any()):
        return
    return depth[:-1]/depth[-1]


def _approach(plan,cap,grid,fps,cancel):
    import cv2
    stop = int(plan['indices'][0])
    first = stop-round(.25*fps)-4
    if (first<0 or stop!=int(plan['contact_indices'][0])
            or np.ptp(plan['bar_y'][first:stop+1])>.005*plan['size'][1]
            or not cap.set(cv2.CAP_PROP_POS_FRAMES,first)):
        return
    images = []
    for i in range(first,stop+1):
        cancel()
        ok,image = cap.read()
        if not ok or abs(cap.get(cv2.CAP_PROP_POS_FRAMES)-i-1)>.5:
            return
        images.append(cv2.resize(image,grid,interpolation=cv2.INTER_AREA))
    w,h = np.asarray(grid)/plan['size']
    a,b = plan['case_uv'][-2:]*w
    measured = _arrival(images,(a,b,plan['bar_y'][stop]*h))
    if measured is not None:
        plan['arrival_fraction'] = measured


def _approach_pose(scene,cam,data,rotations,roots,frames,rays,section):
    original = rotations,roots,frames
    fraction = data['arrival_fraction']
    if (fraction.ndim!=1 or not 3<=len(fraction)<=min(30,data['indices'][0])
            or not np.isfinite(fraction).all() or np.min(fraction)<0. or np.max(fraction)>1.
            or data['indices'][0]!=data['contact_indices'][0] or section.shape!=(8,3)):
        return original
    source,ray,depth,basis = rays[0]
    vertices = section@basis.T@source[:3,:3]+ray*depth
    if np.any(vertices[:,2]>=-.05):
        return original
    scene.frame_set(int(frames[0]))
    corners = np.asarray(cam.data.view_frame(scene=scene))
    slopes = corners[:,:2]/-corners[:,2,None]
    top = slopes[:,1].max()
    extent = top-np.min(vertices[:,1]/-vertices[:,2])
    if not 0.<extent<.24*np.ptp(slopes[:,1]):
        return original
    poses,loc = [],[]
    ticks = np.arange(frames[0]-len(fraction),frames[0])
    for frame,portion in zip(ticks,fraction):
        scene.frame_set(int(frame))
        camera = np.asarray(cam.matrix_world)
        corners = np.asarray(cam.data.view_frame(scene=scene))
        if np.max(abs(corners[:,:2]/-corners[:,2,None]-slopes))>.002:
            return original
        # Move away from the crossbar following the measured silhouette.
        plane = top-portion*extent
        dy = np.max(-plane*vertices[:,2]-vertices[:,1])
        if not -.0001<dy<.12:
            return original
        dc = camera[:3,:3]@source[:3,:3].T
        poses.append(dc@rotations[0])
        loc.append(camera[:3,3]+dc@(roots[0]-source[:3,3])+camera[:3,1]*max(0.,dy))
    return np.concatenate((poses,rotations)),np.concatenate((loc,roots)),np.r_[ticks,frames]


def finish(scene,cam,data,rotations,roots,frames,rays,section,slopes,rest,side):
    adjustment = _posture(slopes,rays,rest,side,rotations,roots)
    if adjustment is None:
        return rotations,roots,frames
    result = (*adjustment,frames)
    state = scene.frame_current,scene.frame_subframe
    try:
        if 'border_times' in data:
            result = _depart(scene,cam,data,*result,rays,section)
        if 'case_uv' in data and 'arrival_fraction' in data:
            result = _approach_pose(scene,cam,data,*result,rays,section)
        return result if len(result[2])>len(frames) else (rotations,roots,frames)
    finally:
        scene.frame_set(state[0],subframe=state[1])


def _posture(slopes,rays,rest,side,poses,roots):
    """Leave measured elbow and cap fixed. Choose one anatomical shoulder
    orientation for the entire reach instead of changing roll at each tick."""
    from .previs_detail_hand import _align
    from .previs_finish_hinges import readings
    if side not in (0,1) or len(poses)!=len(rays):
        return
    j = 16+side
    k = 17-side
    upper = poses[:,j]@(rest[j+2]-rest[j])
    lower = poses[:,j+2]@(rest[j+4]-rest[j+2])
    length = np.linalg.norm(upper[0])
    if length<.05:
        return
    body = poses[:,0]
    # The unobserved arm hangs beside the body. Its default neutral skin
    # penetrates the trunk at the distal end, so allow slight abduction.
    def turn(m,axis,degrees):
        angle = np.deg2rad(degrees)
        u = axis[:,None,:]
        v = m.transpose(0,2,1)
        return (np.cos(angle)*v+np.sin(angle)*np.cross(u,v)
                +(1.-np.cos(angle))*u*(u*v).sum(2,keepdims=True)).transpose(0,2,1)

    free = turn(body,body[:,:,2],6. if side else -6.)
    camera = np.array([x[0][:3,:3] for x in rays])
    vertical = camera[:,:,1]
    from .previs_deck_contact import _positions
    def out_of_frame(rotations,locations):
        # This is only a prior for a fully cropped body. Its head, trunk,
        # other arm and leg joints must all stay beyond the same side.
        xyz = _positions(rotations,locations,rest)
        origin = np.asarray([ray[0][:3,3] for ray in rays])
        cam = (xyz-origin[:,None,:])@camera
        sign = np.sign(np.median(cam[:,0,0]))
        extent = np.max(slopes[:,0]*sign)
        margin = cam[:,:,0]*sign+cam[:,:,2]*extent
        return np.min(margin[:,j])>.07 and np.min(margin[:,[*range(16),k,k+2,k+4,k+6]])>.13
    if not out_of_frame(poses,roots):
        return
    for amount,near in ((0.,0.),(.2,.62)):
        direction = upper/length-amount*vertical+near*camera[:,:,2]
        direction /= np.linalg.norm(direction,axis=1)[:,None]
        start = poses[:,j] if not amount else np.stack([
            _align(b@(rest[j+2]-rest[j]),target,up)@b
            for b,target,up in zip(body,direction,vertical)])
        chain = np.stack((-direction*length,np.zeros_like(upper),lower),axis=1)
        for roll in (0.,20.,-20.,35.,-35.,45.,-45.):
            choice = turn(start,direction,roll)
            _,bad = readings(chain,choice[:,:,2],1.)
            if bad.any():
                continue
            result = poses.copy()
            result[:,j] = choice
            result[:,k::2] = free[:,None]
            locations = roots+(upper-length*direction)
            if out_of_frame(result,locations):
                return result,locations

