"""Measure the closure of a cropped vehicle door and the arm touching its handle."""
import numpy as np


def _lines(gray):
    import cv2
    lines = cv2.createLineSegmentDetector(0).detect(gray)[0]
    if lines is None:
        return np.empty((0,2,2))
    lines = lines.reshape(-1,2,2)
    return np.where((lines[:,0,0]>lines[:,1,0])[:,None,None],lines[:,::-1],lines)


def _closed(gray):
    """A narrow handle, inclined window sill and a terminating vertical seam."""
    h,w = gray.shape
    lines = _lines(gray)
    delta = lines[:,1]-lines[:,0]
    dx,dy = delta.T
    slope = dy/np.maximum(1.,dx)
    sills = lines[(dx>.39*w)&(slope>.08)&(slope<.85)]
    seams = lines[(abs(dy)>.38*h)&(dx<.32*abs(dy))]
    if not len(sills) or not len(seams):
        return None
    candidates = []
    for line in lines[(dx>.13*w)&(dx<.39*w)&(slope>.06)&(slope<.82)]:
        a,b = line
        x,y = line.mean(0)
        if not (.25*w<x<.85*w and .20*h<y<.76*h):
            continue
        pts = np.rint(a+np.linspace(.2,.8,13)[:,None]*(b-a)).astype(int)
        if pts[:,0].min()<0 or pts[:,0].max()>=w or pts[:,1].min()<.06*h or pts[:,1].max()>.94*h:
            continue
        def sample(offset):
            return gray[pts[:,1]+round(offset*h),pts[:,0]].astype(float)
        # A bright narrow lip over the darker recess, not a long reflection.
        ridge = np.minimum(sample(-.022)-sample(.018),sample(-.022)-sample(-.048))
        if np.median(ridge)<42 or (ridge>23).mean()<.52:
            continue
        for sill in sills:
            p,q = sill
            if p[0]>a[0] or q[0]<b[0]+.05*w:
                continue
            m = (q[1]-p[1])/(q[0]-p[0])
            gap = y-p[1]-m*(x-p[0])
            if not .065*h<gap<.30*h:
                continue
            for edge in seams:
                u,v = edge
                seam_x = u[0]+(y-u[1])*(v[0]-u[0])/(v[1]-u[1])
                if .003*w<a[0]-seam_x<.125*w:
                    base = np.array([seam_x,p[1]+m*(seam_x-p[0])])
                    candidates.append(((b[0]-a[0])*(q[0]-p[0]),np.array([base,q,a,b])))
    return max(candidates,key=lambda pair:pair[0])[1] if candidates else None


def _sweep(gray, closed):
    """Follow the changing edge across the opening until it reaches the stationary seam."""
    import cv2
    h,w = gray[0].shape
    a,b = closed[:2]
    start,stop = round(float(b[0])),round(float(a[0]))
    if start-stop<.30*w or stop<.15*w or start>=w:
        return None
    ref = gray[0]
    values = []
    for frame in gray:
        delta = cv2.absdiff(frame,ref)[round(.12*h):round(.8*h),stop:start]
        profile = cv2.blur((delta>25).mean(0)[None],(max(3,w//60),1))[0]
        moving = np.flatnonzero(profile>.42)
        values.append(stop+int(moving[0]) if len(moving) else start)
    values = np.array([np.median(values[max(0,i-2):i+3]) for i in range(len(values))])
    span = start-stop
    moving = np.where((values<start-.10*span)&(values>stop+.10*span))[0]
    if (len(moving)<5 or np.median(values[:len(values)//8])<start-.10*span
            or np.median(values[-len(values)//8:])>stop+.1*span
            or np.max(values-np.minimum.accumulate(values))>.16*span
            or np.max(-np.diff(values))>.26*span):
        return None
    # Movement must be bounded by an actual tall pillar at several exposures.
    aligned = 0
    for i in moving[::max(1,len(moving)//10)]:
        lines = _lines(gray[i])
        dx,dy = (lines[:,1]-lines[:,0]).T
        edge = (abs(dy)>.29*h)&(dx<.45*abs(dy))
        if np.any(edge&(abs(lines[:,:,0].mean(1)-values[i])<.11*w)):
            aligned += 1
    if aligned<4:
        return None
    return np.minimum.accumulate(values)


def _collapsed(pose):
    wrists = pose[:,9:11]
    visible = (wrists[...,2]>.60).all(1)
    if visible.sum()<5:
        return False
    x = wrists[visible,:,:2]
    return np.quantile(np.linalg.norm(x[:,0]-x[:,1],axis=1),.9)<.025


def _paint_persistence(gray, pose):
    """Stationary point texture must remain *over* the moving reflected wrist."""
    import cv2
    h,w = gray[0].shape
    radius = round(.07*h)
    def highpass(image):
        return cv2.subtract(image,cv2.medianBlur(image,3))
    reference = highpass(gray[-1])
    records = []
    for i in np.flatnonzero((pose[:,9:11,2]>.60).any(1)):
        arm = pose[i,9:11]
        x,y = np.rint(arm[np.argmax(arm[:,2]),:2]*[w,h]).astype(int)
        if not radius<=x<w-radius or not radius<=y<h-radius:
            continue
        box = np.s_[y-radius:y+radius+1,x-radius:x+radius+1]
        known = (reference[box]>12)&(gray[-1][box]<180)
        if known.sum()<9:
            continue
        present = highpass(gray[i])[box]>7
        agreement = (known&present).sum()/known.sum()
        if agreement>.68 and agreement>present.mean()+.42:
            records.append((i,x,y))
    counts = len(records)
    return counts if counts>=7 and np.ptp(np.array(records)[:,1:],axis=0).max()>.10*h else 0


def _roles(poses, gray, closed):
    """One physical wrist, optionally one same-interval reflection on the painted side."""
    h,w = gray[0].shape
    seam,hinge,a,b = closed
    physical,reflections = [],[]
    for k,pose in enumerate(poses):
        if pose.shape!=(len(gray),17,3) or not np.isfinite(pose).all() or not _collapsed(pose):
            return None
        valid = pose[...,2]>.60
        if ((valid[:,:5].sum(1)>=3).any() or (valid[:,[5,6,11,12]].sum(1)>=3).any()
                or valid[:,11:13].any(1).sum()>=2 or (valid[:,13:].sum(1)>=2).sum()>=3):
            return None
        active = np.where(valid[:,9:11].any(1))[0]
        wrist = pose[active,9:11]
        xy = wrist[np.arange(len(active)),wrist[:,:,2].argmax(1),:2]*[w,h]
        center = np.median(xy,axis=0)
        if center[0]>seam[0]:
            dist = np.linalg.norm(xy-b,axis=1)
            if np.sum(dist<.24*h)<5 or np.ptp(xy[:,0])<.13*w or valid[:,:7].any(1).sum()>=3:
                return None
            physical.append((k,active))
        else:
            if np.quantile(xy[:,0],.95)>=seam[0] or not _paint_persistence(gray,pose):
                return None
            reflections.append((k,active))
    if len(physical)!=1 or len(reflections)>1:
        return None
    index,t = physical[0]
    if reflections and len(np.intersect1d(t,reflections[0][1]))<5:
        return None
    return index,t


def _frames(video, count, grid, cancel):
    import cv2
    src = cv2.VideoCapture(str(video))
    try:
        gray = []
        for i in range(count):
            cancel()
            ok,frame = src.read()
            if not ok:
                return None
            gray.append(cv2.cvtColor(cv2.resize(frame,grid),cv2.COLOR_BGR2GRAY))
        return gray
    finally:
        src.release()


def _arm(views, wrist, closed, edge):
    import cv2
    candidates = []
    for name,score,mask in views[0]:
        if name not in ('hand','arm','sleeve'):
            continue
        h,w = mask.shape
        for label,p,m in views[1]:
            if label!=name:
                continue
            shared = mask & m
            agreement = shared.sum()/max(1,(mask|m).sum())
            confidence = np.sqrt(p*score)*agreement
            if agreement<.55 or confidence<.021:
                continue
            pts = np.column_stack(np.where(shared)[::-1])
            if not len(pts) or pts[:,0].min()<closed[0,0]-.03*w:
                continue
            border = np.minimum(w-1-pts[:,0],pts[:,1])
            near = pts[border<.045*h]
            if len(near)<8:
                continue
            origin = np.median(near,0)
            tip = np.median(pts[pts[:,0]<=np.quantile(pts[:,0],.06)],0)
            estimated = name=='sleeve' or (wrist is not None and (
                tip[0]>=wrist[0]-.02*h or tip[1]<wrist[1]-.06*h))
            if estimated:
                if wrist is None or np.min(np.linalg.norm(pts-wrist,axis=1))>.22*h:
                    continue
                # The cuff ends at the wrist. Extend only to the measured
                # door hardware, and only while the wrist stays beside it.
                tip = closed[2:].mean(0)
                if np.linalg.norm(wrist-tip)>.34*h or edge>closed[0,0]+.09*w:
                    continue
                pts = np.vstack([pts,wrist,tip]).astype('int32')
            if origin[0]-tip[0]<.055*w or np.linalg.norm(tip-origin)<.12*h:
                continue
            hull = cv2.convexHull(pts.astype('int32'))[:,0]
            if len(hull)<6:
                continue
            outline = hull[np.arange(64)*len(hull)//64]
            center = np.median(pts,0)
            merit = np.linalg.norm(tip-origin)*confidence**.35*(.60 if estimated else 1.)
            candidates.append((merit,(origin,tip,center,outline,confidence,estimated)))
    return max(candidates,key=lambda q:q[0])[1] if candidates else None


def _motion(rows, edge, closed, grid, size, fps, flip):
    """Hand and door must move together before the handle stays still."""
    if len(rows)<7:
        return None
    times = np.array(sorted(rows))
    if np.max(np.diff(times))>.22*fps:
        return None
    origins,tips,palms,contours,scores,inferred = (np.asarray(a) for a in zip(*(rows[i] for i in times)))
    w,h = grid
    seam,hinge,a,b = closed
    transition = np.flatnonzero(edge>seam[0]+.035*w)
    if not len(transition):
        return None
    close = transition[-1]+1
    push = (times<=close)&~inferred
    line = edge[times[push]]
    tip = tips[push]
    if (len(tip)<3 or line[0]-line[-1]<.10*w or tip[0,0]-tip[-1,0]<.11*w
            or np.std(tip[:,0]-line)>.075*w or np.corrcoef(tip[:,0],line)[0,1]<.88
            or np.any(tip[:,0]<line-.03*w)):
        return None
    pressed = np.linalg.norm(tips-(a+b)/2,axis=1)<.18*h
    locked = np.flatnonzero(pressed&(times>=close))
    direct = locked[~inferred[locked]]
    if len(locked)<3 or not len(direct) or tips[-1,0]<b[0]+.06*w:
        return None
    indices = np.arange(times[0],times[-1]+1)
    from_rows = []
    for x in (origins,tips,palms,contours):
        values = x.astype(float)
        if flip:
            values[...,0] = w-1-values[...,0]
        values *= np.asarray(size)/grid
        flat = np.array([np.interp(indices,times,v) for v in values.reshape(len(times),-1).T])
        from_rows.append(flat.T.reshape((len(indices),*x.shape[1:])))
    origin,tip,center,outline = from_rows
    ratio = np.asarray(size)/grid
    return dict(schema='octap.visible_limb_contour.v1',size=size,indices=indices,
                axis_uv=np.stack([origin,tip],axis=1),wrist_uv=center,outline_uv=outline,
                confidence=np.interp(indices,times,scores),door_edge=edge*ratio[0],
                closed_uv=closed*ratio,door_flip=flip,arm_indices=times,direct_mask=~inferred,
                contact_start=int(times[push][0]),release=int(times[direct[-1]]),closing=int(close))


def _sample(path, count, fps, grid, size, cancel, pose, times, edge, closed, flip):
    import cv2
    if __package__:
        from . import previs_footwear
        from .previs_detail_forearm import _view
    else:
        import previs_footwear
        from previs_detail_forearm import _view
    labels = {'hand','arm','leg','foot','shoe','shoulder','head','car door','car','sleeve','door handle'}
    try:
        model = previs_footwear._model(labels)
    except (ImportError,OSError,ValueError,RuntimeError,IndexError,KeyError,AttributeError):
        return None
    if model is None:
        return None
    first = max(0,int(times[0]-.26*fps))
    step = max(1,round(fps/20))
    first -= first%step
    last = min(count,int(times[-1]+.18*fps))
    wrists = pose[times,9:11]
    uv = wrists[np.arange(len(times)),wrists[:,:,2].argmax(1),:2]*grid
    cap = cv2.VideoCapture(str(path))
    rows = {}
    try:
        cap.set(cv2.CAP_PROP_POS_FRAMES,first)
        for i in range(first,last):
            cancel()
            if not cap.grab():
                return None
            if (i-first)%step:
                continue
            ok,frame = cap.retrieve()
            if not ok:
                return None
            if flip:
                frame = cv2.flip(frame,1)
            try:
                views = [_view(model,frame,grid,mirror) for mirror in (False,True)]
                wrist = None
                if np.min(abs(times-i))<=step and times[0]<=i<=times[-1]:
                    wrist = np.array([np.interp(i,times,axis) for axis in uv.T])
                row = _arm(views,wrist,closed,edge[i])
                if row:
                    rows[i]=row
            except (ValueError, RuntimeError,cv2.error):
                return None
        plan = _motion(rows,edge,closed,grid,size,fps,flip)
        if plan is not None:
            if __package__:
                from . import previs_insert_exit
            else:
                import previs_insert_exit
            previs_insert_exit.observe(plan,cap,grid,count,fps,cancel)
        return plan
    finally:
        cap.release()


def observe(shot, poses, size, boxes, box_size, path, fps, output, cancel):
    """Review unusually large, stationary vehicle shots with no credible body."""
    import cv2
    vehicles = shot.get('vehicle_observations')
    view = shot.get('vehicle_view') or {}
    if (not vehicles or len(vehicles)!=1 or view.get('travel')!='parked'
            or view.get('door') not in ('closing','closed') or not poses or len(poses)>2
            or not (0<fps<=120) or not boxes or min(size)<160 or min(box_size)<32):
        return None
    views = vehicles[0].get('views',())
    count = shot['end']-shot['first']
    if len(views)<6 or not .75*fps<=count<=min(620,12*fps):
        return None
    try:
        extent = np.array([v['box'] for v in views],float)
    except (TypeError,ValueError,KeyError):
        return None
    if extent.shape!=(len(views),4) or not np.isfinite(extent).all() or np.any(extent[:,2:]<=extent[:,:2]):
        return None
    extent /= np.tile(size,2)
    if np.median(np.prod(extent[:,2:]-extent[:,:2],axis=1))<.75:
        return None
    for rows in boxes:
        if (not len(rows) or np.ndim(rows)!=2 or np.shape(rows)[1]!=4 or not np.isfinite(rows).all()
                or np.any(rows[:,2:]<=rows[:,:2])):
            return None
        rect = np.asarray(rows)/np.tile(box_size,2)
        if np.max((np.c_[rect[:,:2],1.-rect[:,2:]]<.035).mean(0))<.9:
            return None
    poses = [np.asarray(p,dtype=float)/[*size,1.] for p in poses]
    if not all(p.shape==(count,17,3) and _collapsed(p) for p in poses):
        return None
    grid = tuple(np.rint(np.asarray(size)*min(1.,384/max(size))).astype(int))
    gray = _frames(path,count,grid,cancel)
    if gray is None:
        return None
    for flip in (False,True):
        if flip:
            gray = [cv2.flip(frame,1) for frame in gray]
            for p in poses:
                p[:,:,0]=1.-p[:,:,0]
        closed = _closed(gray[-1])
        if closed is None:
            continue
        roles = _roles(poses,gray,closed)
        if roles is None:
            continue
        idx,times = roles
        edge = _sweep(gray,closed)
        if edge is None:
            continue
        plan = _sample(path,count,fps,grid,size,cancel,poses[idx],times,edge,closed,flip)
        if plan is None:
            continue
        np.savez_compressed(output,**plan)
        return dict(kind='vehicle_door',mode='AUTO',method='moving_window_and_fixed_paint_texture',
                    observations=str(output),wrist_frames=len(times),arm_index=idx,
                    reflection_frames=[_paint_persistence(gray,p) if j!=idx else 0 for j,p in enumerate(poses)],
                    closure_onset=int(plan['closing']),release_frame=int(plan['release']),
                    contact_range=[int(plan['contact_start']),int(plan['release'])])
    return None


def track(data):
    return dict(closed=data['closed_uv'],edge=data['door_edge'],ends=data['axis_uv'],
                indices=data['indices'],flip=bool(data['door_flip']),release=int(data['release']),
                stop=int(data['closing']))


def _geometry(track,size,slopes):
    """A rigid hinge and constant shell dimensions throughout the close-up."""
    left,bottom = slopes.min(0)
    right,top = slopes.max(0)
    scale = np.array([right-left,bottom-top])/size
    offset = np.array([left,top])
    def ray(uv):
        return np.r_[offset+uv*scale,-1.]
    def project(p):
        return (p[...,:2]/-p[...,2,None]-offset)/scale
    def unit(v):
        return v/np.linalg.norm(v)

    seam,corner,a,b = track['closed']
    # Single-view depth is ambiguous. Set the depth ratio, then normalize
    # the rigid door width instead of changing scale with its screen bounds.
    A,B = ray(seam)*.44,ray(corner)
    unit_scale = 1.04/np.linalg.norm(A-B)
    A,B = A*unit_scale,B*unit_scale
    along = unit(A-B)
    vertical = np.array([-.09,1.,0.])
    up = unit(vertical-along*(vertical@along))
    normal = np.cross(up,along)
    basis = np.stack([along,-up,normal],axis=1)
    def local(uv):
        r = ray(uv)
        return basis.T@(r*((B@normal+.048)/(r@normal))-B)
    grip = np.array([local(a),local(b)])
    grip[:,0] = np.clip(grip[:,0],.10,1.015)
    grip[:,1] = max(.065,grip[:,1].mean())

    def rotations(theta):
        co,si = np.cos(theta[:,None]),np.sin(theta[:,None])
        return np.stack([co*along+si*normal,np.tile(-up,(len(theta),1)),
                         -si*along+co*normal],axis=2)
    angles = np.linspace(0.,.74,181)
    trial = rotations(angles)
    inside = project(B+trial@np.array([1.04,.10,-.092]))[:,0]
    theta = np.interp(track['edge'],np.maximum.accumulate(inside),angles)
    # Once the hand appears, the near end of the handle supplies the
    # exterior constraint. The earlier dark edge is the *inner* door jamb.
    times = track['indices']
    tips = track['ends'][:,1].copy()
    if track['flip']:
        tips[:,0] = size[0]-tips[:,0]
    near = project(B+trial@grip[0])[:,0]
    observed = np.interp(tips[:,0],np.maximum.accumulate(near),angles)
    end = min(times[-1],track['stop']+max(2,int(.13*len(times))))
    transition = np.arange(times[0],end+1)
    if len(transition):
        blend = np.linspace(0.,1.,len(transition))
        theta[transition] = observed[:len(transition)]*(1.-blend**3)
    theta[end:] = 0.
    theta = np.minimum.accumulate(theta)
    # Bounded smoothing keeps the end at rest after latching.
    theta = np.convolve(np.pad(theta,2,mode='edge'),[1/9,2/9,3/9,2/9,1/9],mode='valid')
    turns = rotations(theta)
    return dict(hinge=B,closed=basis,turns=turns,handle=grip,theta=theta)


def _fit(track,size,slopes):
    if 'geometry' not in track:
        track['geometry'] = _geometry(track,size,slopes)
    return track['geometry']


def block_contact(track, i, time, size, slopes, along, section, forward):
    """Place the terminal corner of the original rectangular arm on the exterior grip."""
    from .previs_detail_hand import _axes,_unit
    fit = _fit(track,size,slopes)
    turn = fit['turns'][time]
    sign = np.array([-1.,1.,1.] if track['flip'] else [1.,1.,1.])
    normal = turn[:,2]*sign
    ends = (fit['handle']@turn.T+fit['hinge'])*sign
    target = track['ends'][i,1]
    left,bottom = slopes.min(0)
    right,top = slopes.max(0)
    origin = np.array([left,top])
    scale = np.array([right-left,bottom-top])/size
    screen = (ends[:,:2]/-ends[:,2,None]-origin)/scale
    line = screen[1]-screen[0]
    fraction = np.clip((target-screen[0])@line/max(1.,line@line),.08,.92)
    ratio = ends[1,2]/ends[0,2]
    contact = ends[0]+(ends[1]-ends[0])*fraction/(ratio+fraction*(1.-ratio))
    release = np.clip((time-track['release'])/max(1.,.06*len(track['indices'])),0.,1.)
    point = contact+normal*.014
    if release>0:
        ray = np.r_[origin+scale*target,-1.]
        away = ray*(-point[2]-.055)
        point += release*(away-point)
    axis = _unit([along[0],-along[1],-.28])
    cross = np.cross(axis,normal)
    distal = section@forward>np.median(section@forward)
    center = section[distal].mean(0)
    across = np.linalg.svd(section[distal]-center,full_matrices=False)[2][0]
    rotation = _axes(axis,cross)@_axes(center-section[~distal].mean(0),across).T
    delta = section@rotation.T
    offset = delta[(delta@normal)<np.min(delta@normal)+.002].mean(0)
    wrist = point-offset
    return wrist/-wrist[2],-wrist[2],rotation


def add_door(context,cam,shot,data,track):
    from mathutils import Matrix
    from . import previs_prop_mesh as mesh
    from .previs_scene import _visibility
    scene = context.scene
    col = scene.collection
    root = mesh._root(col,f"镜头 {shot['id']} · 车门近景")
    moving = mesh._root(col,root.name+' · 铰链')
    moving.parent = root
    fixed = mesh._root(col,root.name+' · 车框')
    fixed.parent = root
    first = shot['first']+1
    prior = scene.frame_current
    try:
        scene.frame_set(first)
        corners = np.array(cam.data.view_frame(scene=scene))
        geo = _fit(track,data['size'],corners[:,:2]/-corners[:,2,None])
        moving.location = fixed.location = geo['hinge']
        fixed.rotation_mode = moving.rotation_mode = root.rotation_mode = 'QUATERNION'
        fixed.rotation_quaternion = Matrix(geo['closed']).to_quaternion()
        if track['flip']:
            root.scale.x = -1.
        paint = mesh._material('CarBody','646E7E',.38,.35)
        glass = mesh._material('CarWindow','A6B8C6',.22,.1)
        chrome = mesh._material('DoorGrip','D3D8DF',.32,.42)
        dark = mesh._material('Interior','303845')
        trim = mesh._material('WeatherStrip','262B33')
        def box(parent,name,mat,size,center,bevel=.008):
            return mesh._box(col,parent,name,mat,size,center,bevel)
        box(fixed,'后侧车身',paint,(.65,.94,.085),(1.374,.46,-.043),.012)
        box(fixed,'后侧窗',glass,(.62,.57,.024),(1.394,-.29,-.03))
        box(fixed,'中柱',trim,(.047,.58,.035),(1.065,-.29,-.024))
        box(fixed,'前翼子板',paint,(.81,.90,.08),(-.409,.44,-.041))
        box(fixed,'内舱',dark,(1.24,.86,.60),(.45,.42,-.55),.045)
        box(fixed,'仪表台',paint,(.88,.19,.47),(.34,.154,-.405),.028)
        box(fixed,'仪表台上沿',trim,(.86,.065,.48),(.34,.065,-.415),.021)
        box(fixed,'仪表台饰条',chrome,(.62,.009,.01),(.32,.133,-.18),.003)
        box(fixed,'仪表台屏幕',dark,(.175,.105,.026),(.63,-.005,-.23),.009)
        # The fixed A pillar remains behind the pane as the door rotates.
        from mathutils import Vector
        foot,roof = Vector((.01,.025,-.086)),Vector((.61,-.56,-.225))
        pillar = box(fixed,'前窗立柱',trim,(.095,(roof-foot).length,.092),(foot+roof)*.5,.016)
        pillar.rotation_mode = 'QUATERNION'
        pillar.rotation_quaternion = (roof-foot).to_track_quat('Y','Z')
        box(fixed,'前风挡',glass,(2.65,1.05,.035),(-.21,-.41,-.75),.006)
        box(moving,'侧门板',paint,(1.04,.90,.085),(.52,.44,-.043),.015)
        box(moving,'窗下饰条',chrome,(1.03,.012,.012),(.52,-.005,.002),.003)
        box(moving,'侧窗',glass,(.975,.57,.021),(.508,-.292,-.035))
        box(moving,'门窗边框',trim,(.04,.59,.035),(1.015,-.287,-.03))
        box(moving,'内侧扶手',dark,(.42,.065,.035),(.5,.20,-.10))
        box(moving,'后视镜支架',trim,(.047,.061,.15),(.115,-.019,.064))
        box(moving,'后视镜外壳',paint,(.105,.13,.19),(.109,-.104,.171),.039)
        box(moving,'镜面',glass,(.01,.103,.159),(.161,-.104,.171),.006)
        a,b = geo['handle']
        x,y,z = (a+b)*.5
        length = abs(a[0]-b[0])
        box(moving,'把手凹槽',dark,(length*.72,.064,.006),(x,y,.002),.003)
        box(moving,'外门把手',chrome,(length,.026,.026),(x,y,z),.01)
        for name,t in (('左座',a),('右座',b)):
            box(moving,name,trim,(.029,.030,.043),(t[0],y,.022),.007)
        for i,turn in enumerate(geo['turns']):
            frame = first+i
            scene.frame_set(frame)
            root.location = cam.matrix_world.translation
            root.rotation_quaternion = cam.matrix_world.to_quaternion()
            moving.rotation_quaternion = Matrix(turn).to_quaternion()
            root.keyframe_insert('location',frame=frame)
            root.keyframe_insert('rotation_quaternion',frame=frame)
            moving.keyframe_insert('rotation_quaternion',frame=frame)
        _visibility([root,fixed,moving,*moving.children,*fixed.children],first,first+len(geo['turns']))
    finally:
        scene.frame_set(prior)
