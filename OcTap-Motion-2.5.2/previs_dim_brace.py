"""Reconcile an apparent roll with visible hands bearing on a bright rim."""
import numpy as np


def _estimate(image, patch, pose):
    import cv2
    x, y, width = patch
    h, w = image.shape[:2]
    options = []
    for factor in (.83, 1.12, 1.5):
        scale = 32./max(1.,width*factor)
        for dy in (.05,.4,.75):
            mat = np.array([[scale,0,96-x*scale],[0,scale,44-(y+width*dy)*scale]])
            tile = cv2.warpAffine(image, mat, (192,256))
            xy, sc = pose(tile,bboxes=[[9,7,183,253],[1,1,191,255]])
            valid = np.minimum(sc[0],sc[1])*(np.linalg.norm(xy[1]-xy[0],axis=1)<14)
            points = cv2.transform(xy.mean(0)[None],cv2.invertAffineTransform(mat))[0]
            valid *= ((points[:,0]>=0)&(points[:,0]<w)&(points[:,1]>=0)&(points[:,1]<h))
            if (valid[:5].max()<.25 or abs(points[0,0]-x)>.78*width or
                    not -.35*width < points[0,1]-y < 1.1*width or
                    points[5:7,1].mean()>points[11:13,1].mean()):
                continue
            score = (.3*valid[:5].mean()+.45*valid[[5,6,7,8]].mean()
                     +.4*valid[[9,10]].mean()+.12*valid[[11,12]].mean())
            options.append((score, np.c_[points,valid]))
    return max(options,key=lambda row:row[0]) if options else (0., None)


def _rim(gray, wrist, radius):
    import cv2
    x,y = np.rint(wrist).astype(int)
    h,w = gray.shape
    reach = max(5,round(radius*.56))
    first,last = max(4,y-reach),min(h-5,y+reach)
    half = max(5,round(radius*.32))
    left,right = max(0,x-half),min(w,x+half+1)
    if first>=last or right-left<7:
        return None
    field = cv2.GaussianBlur(gray[first-3:last+4,left:right],(5,5),0).astype(float)
    contrast = field[6:]-field[:-6]
    signal = np.percentile(contrast,60,axis=1)
    levels = np.arange(first,last+1)
    score = signal - .48*np.abs(levels-y)
    idx = int(np.argmax(score))
    if signal[idx]<11 or np.mean(contrast[idx]>5)<.39:
        return None
    return [float(x),float(levels[idx])]


def observe(cap, track, samples, first, fps, pose, cancel):
    """Require incompatible torso solutions and repeated hands independently supported by a rim."""
    import cv2
    fs = np.array([f for f,_ in track])
    if not 4<=len(samples) or not .35*fps<fs[-1]-fs[0]<2.25*fps:
        return None
    tilts = []
    for _,k in samples:
        if k[[5,6,11,12],2].min()<.27:
            continue
        v = k[11:13,:2].mean(0)-k[5:7,:2].mean(0)
        tilts.append(abs(np.arctan2(v[0],v[1])))
    if not tilts or min(tilts)>.55 or max(tilts)<1.05:
        return None
    try:
        from .previs_dark_performer import _LIFT
    except ImportError:
        from previs_dark_performer import _LIFT
    patches = np.array([p for _,p in track])
    observed, confirmed = [], []
    for f in range(int(fs[0]),int(fs[-1]+1)):
        cancel()
        cap.set(cv2.CAP_PROP_POS_FRAMES,first+f)
        ok, raw = cap.read()
        if not ok:
            raise ValueError('暗光动作源视频解码不完整')
        p = np.array([np.interp(f,fs,col) for col in patches.T])
        im = cv2.LUT(raw,_LIFT)
        quality,k = _estimate(im,p,pose)
        if k is None or quality<.27:
            continue
        observed.append((f,k))
        wr = k[9:11]
        if (wr[:,2].min()<.18 or wr[:,2].max()<.25 or
                not .48*p[2]<abs(wr[0,0]-wr[1,0])<4.0*p[2] or
                abs(wr[0,1]-wr[1,1])>.90*p[2] or min(wr[:,1])-p[1]<1.6*p[2]):
            continue
        gray = cv2.cvtColor(im,cv2.COLOR_BGR2GRAY)
        pair = [_rim(gray,xy,p[2]) for xy in wr[:,:2]]
        if all(v is not None for v in pair):
            confirmed.append((f,np.array(sorted(pair,key=lambda a:a[0])),float(p[2])))
    runs = []
    for record in confirmed:
        f,xy,w = record
        if (not runs or f-runs[-1][-1][0] > max(2,.13*fps) or
                np.max(np.linalg.norm(xy-runs[-1][-1][1],axis=1))>1.2*w):
            runs.append([])
        runs[-1].append(record)
    runs = [run for run in runs if len(run)>=3 and run[-1][0]-run[0][0]>=.08*fps]
    if not runs:
        return None
    return observed,runs


def apply(rotations, obs, samples, runs, ix, cameras, rest, fps):
    """Pitch the spine toward the ledge. Keep the supported trunk in its observed vertical plane."""
    from scipy.ndimage import gaussian_filter1d
    from scipy.spatial.transform import Rotation
    try:
        from .previs_deck_contact import _rotate
    except ImportError:
        from previs_deck_contact import _rotate
    times = np.array([f for f,k in samples])
    inputs = np.array([k for f,k in samples])
    marked = np.array([f for run in runs for f,_,_ in run])
    near = np.min(abs(ix[:,None]-marked),axis=1)
    support = np.clip(1.-np.maximum(0.,near-.13*fps)/(.27*fps),0.,1.)
    # A released hand does not imply that the performer's entire body has
    # rolled sideways. Continue the upright solution while actual face,
    # shoulder and hip observations still agree on its vertical plane.
    coherent=times[(inputs[:,5:7,2].mean(1)>.25)&(inputs[:,11:13,2].mean(1)>.14)]
    end=marked.max()
    for f in coherent[coherent>end]:
        if f-end>.23*fps:break
        end=f
    posture=np.maximum(support,np.clip(1.-np.maximum(0.,ix-end)/(.28*fps),0,1)*
                       np.clip((ix-marked.min())/max(1.,.08*fps),0,1))
    # A body width provides a second metric when a small warm hair patch covers
    # only part of the face. The actual nose is slightly below the head centre.
    sizes = np.linalg.norm(inputs[:,5,:2]-inputs[:,6,:2],axis=1)*.44
    for axis in (0,1):
        values = inputs[:,0,axis]-(sizes*.16 if axis==1 else 0.)
        anchor = gaussian_filter1d(np.interp(ix,times,values),max(.7,.035*fps),mode='nearest')
        obs[:,axis] += posture*(anchor-obs[:,axis])
    measured = np.interp(ix,times,sizes)
    # Hands bearing on one ledge rule out metre-scale advances and retreats
    # inferred solely from an intermittently visible patch of hair.
    held = np.median(measured[near<=max(1.,.10*fps)])
    growth=gaussian_filter1d(measured,max(.9,.07*fps),mode='nearest')
    recovered=support*held+(1.-support)*growth
    obs[:,2] += posture*(recovered-obs[:,2])
    out = rotations.copy()
    # A rigid block character carries its entire chest on the pelvis joint.
    # Use the common bearing angle there too, otherwise only its human-rig
    # counterpart bends onto the support.
    angles = {0:63,3:62,6:62,9:62,12:40,13:62,14:62,15:21,1:-58,2:-58,4:48,5:48,7:8,8:8}
    midline=inputs[:,11:13,:2].mean(1)-inputs[:,5:7,:2].mean(1)
    observed_roll=np.arctan2(midline[:,0],midline[:,1]).clip(-.52,.52)
    for i,s in enumerate(posture):
        if s<=0:
            continue
        tilt=np.interp(ix[i],times,observed_roll)
        basis=cameras[i,:3,:3]@Rotation.from_euler('z',tilt).as_matrix()
        for j,deg in angles.items():
            target=basis@Rotation.from_euler('x',deg,degrees=True).as_matrix()
            change=Rotation.from_matrix(target@out[i,j].T)
            out[i,j]=Rotation.from_rotvec(change.as_rotvec()*s).as_matrix()@out[i,j]
        for bone,child,a,b in ((16,18,5,7),(17,19,6,8),(18,20,7,9),(19,21,8,10)):
            seen=(inputs[:,a,2]>.24)&(inputs[:,b,2]>.24)
            if seen.sum()<2:
                continue
            delta=inputs[seen,b,:2]-inputs[seen,a,:2]
            line=np.array([np.interp(ix[i],times[seen],col) for col in delta.T])
            if np.linalg.norm(line)<2:
                continue
            target=basis@np.array([line[0],-line[1],.14*np.linalg.norm(line)])
            turn=_rotate(out[i,bone]@(rest[child]-rest[bone]),target,np.pi)
            out[i,bone]=Rotation.from_rotvec(Rotation.from_matrix(turn).as_rotvec()*s).as_matrix()@out[i,bone]
    return out


def rim_profile(cap, first, mark, run):
    import cv2
    cap.set(cv2.CAP_PROP_POS_FRAMES,first+mark['frame'])
    ok,raw=cap.read()
    if not ok:return []
    gray=cv2.cvtColor(cv2.LUT(raw,np.uint8(255*(np.arange(256)/255)**.38)),cv2.COLOR_BGR2GRAY)
    ends=np.asarray(mark['pixels'],float)
    width=float(np.median([item[2] for item in run]))
    points=list(ends)
    # Trace a contiguous low-frequency edge outwards from each verified palm.
    # A disconnected highlight or a baked-in caption cannot span a missing edge.
    for anchor,direction in zip(ends,(-1,1)):
        xy=anchor.copy()
        for _ in range(10):
            x=xy[0]+direction*max(5.,width*.37)
            if x<3 or x>gray.shape[1]-4:break
            p=_rim(gray,(x,xy[1]),width)
            if p is None or abs(p[1]-xy[1])>.35*width:break
            points.append(np.asarray(p));xy=np.asarray(p)
    return sorted([p.tolist() for p in points])


def plant_native(rig, rotations, roots, ix, mark, fps):
    """Plant actual vertices at the ends of both rigid forearms during the observed grip."""
    from .base_bodies import NAMES, MODEL_TO_BODY
    from .previs_deck_contact import _positions, _rotate
    rest=np.array([rig.data.bones[n].head_local[:] for n in NAMES])@MODEL_TO_BODY
    joints=_positions(rotations,roots,rest)
    ref=int(np.argmin(abs(ix-mark['frame'])))
    tips=[]
    for side in (0,1):
        el,wr=18+side,20+side
        nearby=[]
        for obj in rig.children:
            if obj.type!='MESH':continue
            group=obj.vertex_groups.get(NAMES[el])
            if group is None:continue
            for v in obj.data.vertices:
                if not any(a.group==group.index and a.weight>.90 for a in v.groups):continue
                xyz=np.asarray(obj.matrix_local@v.co)@MODEL_TO_BODY
                if np.linalg.norm(xyz-rest[wr])<.52*np.linalg.norm(rest[el]-rest[wr]):
                    nearby.append(xyz-rest[el])
        if not nearby:return rotations,roots
        verts=np.asarray(nearby)
        tips.append(verts[np.argmin((verts@rotations[ref,el].T)[:,2])])
    contacts=np.array([joints[ref,18+s]+rotations[ref,18+s]@tips[s] for s in (0,1)])
    marked=mark['contact_frames']
    gap=np.maximum.reduce([np.zeros_like(ix),min(marked)-ix,ix-max(marked)-round(.08*fps)])
    weights=np.clip(1.-gap/max(2.,.15*fps),0,1)
    out=rotations.copy();located=roots.copy()
    for i in np.flatnonzero(weights):
        wants=[]
        for side in (0,1):
            sh,el=joints[i,[16+side,18+side]]
            axis=contacts[side]-sh
            reach=np.linalg.norm(el-sh)+np.linalg.norm(tips[side])-.001
            wants.append(axis*max(0.,1.-reach/max(.001,np.linalg.norm(axis))))
        shift=max(wants,key=np.linalg.norm)
        shift*=min(1.,.16/max(.001,np.linalg.norm(shift)))*weights[i]
        located[i]+=shift
        for side in (0,1):
            sh,el=joints[i,[16+side,18+side]]+shift
            upper=el-sh;lower=rotations[i,18+side]@tips[side]
            direction=(el+lower)*(1.-weights[i])+contacts[side]*weights[i]-sh
            distance=max(.001,np.linalg.norm(direction));axis=direction/distance
            a,b=np.linalg.norm(upper),np.linalg.norm(lower)
            length=np.clip(distance,abs(a-b)+.001,a+b-.001)
            along=(a*a-b*b+length*length)/(2*length)
            pole=upper-axis*np.dot(upper,axis)
            if np.linalg.norm(pole)<.001:
                pole=np.cross(axis,[0.,0.,1.])
            bend=axis*along+pole/max(.001,np.linalg.norm(pole))*np.sqrt(max(0.,a*a-along*along))
            out[i,16+side]=_rotate(upper,bend,np.pi)@rotations[i,16+side]
            turn=_rotate(lower,axis*length-bend,np.pi)
            for j in (18+side,20+side,22+side):out[i,j]=turn@rotations[i,j]
    return out,located
