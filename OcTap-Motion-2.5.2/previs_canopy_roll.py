"""Image-plane twist of a visible open canopy from its spoke pattern."""
import cv2
import numpy as np


def _phase(image, key, detector):
    _, _, x, y, diameter, tilt = key
    if tilt < 28. or diameter < 120:
        return None
    # Work at a fixed scale, relative to the observed canopy centre.
    scale = 400. / diameter
    transform = np.array([[scale, 0., 205.-x*scale],[0.,scale,205.-y*scale]])
    crop = cv2.warpAffine(image,transform,(410,410))
    gray = cv2.cvtColor(crop,cv2.COLOR_BGR2GRAY)
    lines = detector.detect(gray)[0]
    if lines is None:
        return None
    p = lines.reshape(-1,2,2)
    delta = p[:,1]-p[:,0]
    length = np.linalg.norm(delta,axis=1)
    direction = delta/np.maximum(1.e-6,length[:,None])
    across = direction[:,::-1]*[-1.,1.]
    mid = p.mean(axis=1)-205.
    keep = (length > 38.) & (np.abs((across*mid).sum(1))<58.) & (np.linalg.norm(mid,axis=1)<178.)
    if keep.sum()<3:
        return None
    # Require a dark narrow rib with visible fabric on both sides.
    strip = p[keep].mean(axis=1)[:,None]+delta[keep,None]*np.linspace(-.38,.38,7)[:,None]
    grid = strip[:,:,None]+across[keep,None,None]*np.arange(-7.,8.)[:,None]
    values = cv2.remap(gray,grid.reshape(-1,15,2).astype('f'),None,cv2.INTER_LINEAR).reshape(-1,7,15)
    contrast = np.minimum(values[:,:,:3].mean(2),values[:,:,-3:].mean(2))-values[:,:,5:10].min(2)
    good = np.median(contrast,axis=1)>17.
    d = delta[keep][good]
    mid = mid[keep][good]
    d *= np.sign((d*mid).sum(1))[:,None]
    angles = np.rad2deg(np.arctan2(-d[:,1],d[:,0]))
    # Paired edges of the same rib contribute only one vote.
    kept = []
    for i in np.argsort(-np.linalg.norm(d,axis=1)):
        if all(abs((angles[i]-other+180)%360-180)>16. for other in kept):
            kept.append(angles[i])
    return np.array(kept) if len(kept)>=4 else None


def _rotation(base, angles, previous):
    diff = (angles[None,:]-base[:,None]-previous+180.)%360.-180.
    shift = diff[np.arange(len(base)),np.argmin(abs(diff),axis=1)]
    inliers = abs(shift)<11.
    if inliers.sum()<4 or inliers.sum() < .55*len(base):
        return None
    # Glancing panel views distort rotation close to the rim. The most
    # legible spokes are the ones crossing the sky above the carrier.
    upper = (abs(shift)<18.) & (base>57.) & (base<123.)
    consensus = move = np.median(shift[inliers])
    if upper.sum()>=1:
        move += .84*np.clip(np.median(shift[upper])-move,-12.,12.)
    return previous+move, previous+consensus


def observe(data, shot, row, cancel):
    """Return [absolute frame, visible counterclockwise radians] relative to first view."""
    if __package__:
        from . import previs_prop_observation as obs, previs_prop_fit as fit
    else:
        import previs_prop_observation as obs, previs_prop_fit as fit
    if row.get('kind') != 'umbrella' or len(row.get('keys',()))<5 or not hasattr(cv2,'createLineSegmentDetector'):
        return []
    start, end = row['first'], row['last']
    fps = float(data['fps'])
    if end-start < max(5,.5*fps):
        return []
    # Sample at the source observation times.
    frames = np.unique([start,*(k[0] for k in row['keys'] if start<k[0]<end),end]).astype(int)
    keys = fit.observe(row['keys'], frames)
    valid = (keys[:,5]>=28.) & (keys[:,4]>=120.)
    if valid.mean() < .78:
        return []
    first = shot['first']
    samples = dict(zip(frames-first-1,keys))
    detector = cv2.createLineSegmentDetector(cv2.LSD_REFINE_NONE)
    base = None
    previous = 0.
    measurements = []
    for i,image in obs._images(data,first,set(samples),cancel):
        angles = _phase(image,samples[i],detector)
        if angles is None:
            continue
        if base is None:
            base = angles
        shift = _rotation(base,angles,previous)
        if shift is not None:
            measurements.append((first+i+1,*shift))
            previous = shift[0]
    if len(measurements)<max(5,.7*len(frames)):
        return []
    observed, angles, consensus = np.array(measurements).T
    if np.diff([start,*observed,end]).max() > .38*fps:
        return []
    ticks = np.arange(start,end+1)
    motion = fit.smooth(np.interp(ticks,observed,angles),fps*.047)
    # A single moving edge or a person crossing the fabric is not a roll.
    if np.ptp(motion)<6. or np.ptp(fit.smooth(consensus,1.3))<4.:
        return []
    motion = np.deg2rad(motion-motion[0])
    return [[int(ticks[i]),round(float(motion[i]),5)] for i in fit.sparse(motion[:,None],np.deg2rad(1.1))]


def _shaft(image,key,detector):
    """Largest narrow pair of straight edges extrapolating to the measured palm."""
    x,y,hx,hy,diameter,_ = key
    scale = 600./diameter
    matrix = np.array([[scale,0.,124.-x*scale],[0.,scale,256.-y*scale]])
    gray = cv2.cvtColor(cv2.warpAffine(image,matrix,(248,232)),cv2.COLOR_BGR2GRAY)
    lines = detector.detect(gray)[0]
    if lines is None:
        return None
    p = lines.reshape(-1,2,2)
    delta = p[:,1]-p[:,0]
    p = p[(abs(delta[:,1])>39.) & (abs(delta[:,0])<.64*abs(delta[:,1]))]
    if len(p)<2:
        return None
    slope = (p[:,1,0]-p[:,0,0])/(p[:,0,1]-p[:,1,1])
    foot = p[:,0,0]-(256.-p[:,0,1])*slope-124.
    lo,hi = p[:,:,1].min(1),p[:,:,1].max(1)
    overlap = np.minimum(hi[:,None],hi)-np.maximum(lo[:,None],lo)
    distance = abs(foot[:,None]-foot+(slope[:,None]-slope)*120.)
    valid = ((abs(slope[:,None]-slope)<.052) & (distance>2.) & (distance<14.)
             & (overlap>33.) & (abs(foot[:,None]+foot)<95.))
    if not valid.any():
        return None
    prior = np.clip((hx-x)/max(y-hy,60.),-.58,.58)
    score = overlap-115.*abs((slope[:,None]+slope)*.5-prior)-.45*abs(foot[:,None]+foot)
    i,j = np.unravel_index(np.argmax(np.where(valid,score,-np.inf)),valid.shape)
    return float((slope[i]+slope[j])*.5)


def _shafts(data,shot,row,cancel,obs,fit):
    if not hasattr(cv2,'createLineSegmentDetector'):
        return []
    first = shot['first']
    samples = {key[0]-first-1:key[1:] for key in row['keys'] if key[5]>=160.}
    if len(samples)<4:
        return []
    detector = cv2.createLineSegmentDetector(cv2.LSD_REFINE_NONE)
    measured = []
    for i,image in obs._images(data,first,set(samples),cancel):
        m = _shaft(image,samples[i],detector)
        if m is not None:
            measured.append((first+i+1,m))
    if len(measured)<max(4,.32*len(samples)):
        return []
    f,m = np.array(measured).T
    median = np.array([np.median(m[max(0,i-2):i+3]) for i in range(len(m))])
    mask = np.abs(median-m)<.095
    fps = float(data['fps'])
    if mask.sum()<4 or np.diff([row['first'],*f[mask],row['last']]).max()>fps*.95:
        return []
    ticks = np.arange(row['first'],row['last']+1)
    values = fit.smooth(np.interp(ticks,f[mask],m[mask]),fps*.115)
    return [[int(ticks[i]),round(float(values[i]),5)] for i in fit.sparse(values[:,None],.012)]
