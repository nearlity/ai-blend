"""Native-frame analysis of hard cuts and gradual transitions."""
from pathlib import Path
import numpy as np

SCHEMA='octap-shots-1'
MINIMUM_SHOT_SECONDS=.4


class ReferenceFrames:
    """Read the requested display frame, including media with unreliable seek indices."""

    def __init__(self, path, timestamps, cancel):
        import cv2
        self.path = str(path)
        self.timestamps = timestamps
        self.cancel = cancel
        self.capture = cv2.VideoCapture(self.path)
        self.next_index = 0
        self.sequential = len(timestamps) < 2

    def read(self, index):
        import cv2
        index = int(index)
        self.cancel()
        if not self.sequential and self.next_index != index:
            if self.capture.set(cv2.CAP_PROP_POS_FRAMES, index):
                ok, image = self.capture.read()
                if ok and self._matches_timestamp(index):
                    self.next_index = index + 1
                    return image
            print(f'参考帧 {index + 1} 无法准确跳转，改为从片头顺序解码。', flush=True)
            self.sequential = True
            self.next_index = None
        if self.next_index is None or index < self.next_index:
            self.capture.release()
            self.capture = cv2.VideoCapture(self.path)
            self.next_index = 0
        while self.next_index < index:
            if self.next_index % 24 == 0:
                self.cancel()
            if not self.capture.grab():
                break
            self.next_index += 1
        if self.next_index == index:
            ok, image = self.capture.read()
            if ok:
                self.next_index += 1
                return image
        raise ValueError(f'无法读取第 {index + 1} 帧，顺序解码停在第 {self.next_index + 1} 帧。'
                         '请从原素材重新导出 MP4 后重试。')

    def _matches_timestamp(self, index):
        import cv2
        times = self.timestamps
        expected = times[index] - times[0]
        gaps = [abs(times[i] - times[index]) for i in (index-1, index+1) if 0 <= i < len(times)]
        actual = self.capture.get(cv2.CAP_PROP_POS_MSEC) / 1000
        return abs(actual - expected) < min(gaps) / 2

    def release(self):
        self.capture.release()


def feature_discontinuity(score,ratio,features,matched):
    # A few shared background features can survive a genuine change of view.
    # Only a strong isolated image jump with abundant texture uses a relative
    # match threshold. Blurred frames and sustained motion are not sufficient.
    if features<100:return False
    return matched<=2 or (score>=45 and ratio>=2.5 and features>=150 and matched/features<.02)


def _moving_exposure(a, b):
    """Distinguish a dropped/repeated exposure in a pan from a true edit."""
    import cv2
    a, b = (cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) if f.ndim==3 else f for f in (a,b))
    points = cv2.goodFeaturesToTrack(a, 400, .004, 9)
    if points is None or len(points) < 52:
        return False
    nxt, ok, residual = cv2.calcOpticalFlowPyrLK(a,b,points,None)
    if nxt is None:
        return False
    prev, back, _ = cv2.calcOpticalFlowPyrLK(b,a,nxt,None)
    if prev is None:
        return False
    error = np.linalg.norm((prev-points).reshape(-1,2),axis=1)
    use = (ok.ravel()!=0)&(back.ravel()!=0)&(error<1.2)&(residual.ravel()<16.)
    if use.sum() < max(40,.49*len(use)):
        return False
    # Prevent a shared logo or a single foreground object from bridging a cut.
    src = points[use].reshape(-1,2)
    if cv2.contourArea(cv2.convexHull(src)) < .49*a.size:
        return False
    travel = np.linalg.norm(nxt[use].reshape(-1,2)-src,axis=1)
    return bool(1. < np.median(travel) < a.shape[1]*.12)


def _same_view(a,b,ka,kb,pairs):
    """Check a weak color spike against the geometry and brightness of both views."""
    import cv2
    if len(pairs)<35:return False
    x=np.float32([ka[m.queryIdx].pt for m in pairs])
    y=np.float32([kb[m.trainIdx].pt for m in pairs])
    affine,inliers=cv2.estimateAffinePartial2D(x,y,method=cv2.RANSAC,ransacReprojThreshold=2.)
    if affine is None:return False
    keep=inliers.ravel().astype(bool)
    height,width=a.shape[:2]
    if keep.sum()<35 or keep.mean()<.75 or min(np.ptp(x[keep],axis=0)/[width,height])<.38:
        return False
    if np.max(abs(affine[:,:2]-np.eye(2)))>.08 or np.linalg.norm(affine[:,2])>.10*width:
        return False
    old=cv2.warpAffine(a if a.ndim==2 else cv2.cvtColor(a,cv2.COLOR_BGR2GRAY),affine,(width,height),borderMode=cv2.BORDER_REPLICATE)
    new=b if b.ndim==2 else cv2.cvtColor(b,cv2.COLOR_BGR2GRAY)
    if np.quantile(cv2.absdiff(old,new),.90)<=12:
        return True
    # A moving performer can occupy a substantial part of a dark interior.
    # Check the remaining textured regions away from captions and logos.
    core=np.s_[height//4:3*height//4, width//10:9*width//10]
    previous,current=old[core],new[core]
    if min(previous.std(),current.std())<8 or np.corrcoef(previous.flat,current.flat)[0,1]<.85:
        return False
    correlations=[]
    for left,right in zip(np.array_split(previous,4,axis=1),np.array_split(current,4,axis=1)):
        for a_tile,b_tile in zip(np.array_split(left,2),np.array_split(right,2)):
            if min(a_tile.std(),b_tile.std())>5:
                correlations.append(np.corrcoef(a_tile.flat,b_tile.flat)[0,1])
    return sum(value>.84 for value in correlations)>=max(3,.5*len(correlations))


def _registered_motion(a, b):
    """Confirm a moving view across a weak spike, including repeated exposures.

    Match in both directions, then require a small motion that explains *both*
    the centre and the periphery. A static set or a moving logo isn't enough.
    """
    import cv2
    old, new = (cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) for image in (a, b))
    h, w = old.shape
    x = cv2.goodFeaturesToTrack(old, 400, .003, 8)
    if x is None or len(x) < 36:
        return False
    q, ok, residual = cv2.calcOpticalFlowPyrLK(old, new, x, None)
    if q is None:
        return False
    y, back, _ = cv2.calcOpticalFlowPyrLK(new, old, q, None)
    if y is None:
        return False
    loop = np.linalg.norm((y - x).reshape(-1, 2), axis=1)
    use = (ok.ravel() != 0) & (back.ravel() != 0) & (loop < 1.5) & (residual.ravel() < 20)
    if use.sum() < max(30, .23 * len(x)):
        return False
    M, mask = cv2.estimateAffinePartial2D(x[use], q[use], ransacReprojThreshold=3.)
    if M is None or mask.sum() < max(22, .22 * use.sum()):
        return False
    src = x[use][mask.ravel() != 0].reshape(-1, 2)
    if cv2.contourArea(cv2.convexHull(src)) < .105 * h * w:
        return False
    motion = np.linalg.norm(src @ M[:, :2].T + M[:, 2] - src, axis=1)
    if not 1.5 < np.median(motion) < .14 * min(w,h) or np.max(abs(M[:, :2]-np.eye(2)))>.115:
        return False
    registered = cv2.warpAffine(old, M, (w,h), borderMode=cv2.BORDER_REPLICATE)
    err = cv2.absdiff(registered, new)
    if err.mean() > .74 * cv2.absdiff(old, new).mean() or np.quantile(err, .85) > 23:
        return False
    good = centre = count = 0
    for i, (s, t) in enumerate(zip(np.array_split(registered, 4), np.array_split(new, 4))):
        for j, (left, right) in enumerate(zip(np.array_split(s, 4, axis=1), np.array_split(t, 4, axis=1))):
            if max(left.std(), right.std()) < 6:
                continue
            count += 1
            if min(left.std(), right.std()) >= 4 and np.corrcoef(left.flat, right.flat)[0,1] > .77:
                good += 1
                centre += int(i in (1,2) and j in (1,2))
    return good >= max(7, .74 * count) and centre >= 2


def _registered_color_change(a,b,sift):
    """A global tint can move the colour histogram without changing the shot."""
    import cv2
    # A signed change in chroma must agree over most of the frame, not just
    # a moving garment, a subtitle or one bright patch in the background.
    delta=b.astype(np.float32)-a
    delta-=delta.mean(axis=2,keepdims=True)
    tint=np.median(delta,axis=(0,1))
    strength=np.linalg.norm(tint)
    if strength<14. or np.mean(delta@(tint/strength)>10.)<.65:
        return False
    # A static set can survive an edit between performances. Require the
    # luminance structure to persist throughout the image, including people.
    old,new=(cv2.cvtColor(image,cv2.COLOR_BGR2GRAY) for image in (a,b))
    informative=0
    for row,other in zip(np.array_split(old,3),np.array_split(new,3)):
        for left,right in zip(np.array_split(row,4,axis=1),np.array_split(other,4,axis=1)):
            levels=left.std(),right.std()
            if max(levels)<8.:
                continue
            if min(levels)<4. or np.corrcoef(left.flat,right.flat)[0,1]<.80:
                return False
            informative+=1
    if informative<8:
        return False
    ka,da=sift.detectAndCompute(a,None)
    kb,db=sift.detectAndCompute(b,None)
    if da is None or db is None or min(len(ka),len(kb))<100:
        return False
    matcher=cv2.BFMatcher()
    def reliable(x,y):
        return {m.queryIdx:m for m,n in matcher.knnMatch(x,y,k=2) if m.distance<.70*n.distance}
    reverse=reliable(db,da)
    pairs=[m for m in reliable(da,db).values()
           if m.trainIdx in reverse and reverse[m.trainIdx].trainIdx==m.queryIdx]
    if len(pairs)<max(75,.25*min(len(ka),len(kb))):
        return False
    x=np.float32([ka[m.queryIdx].pt for m in pairs])
    y=np.float32([kb[m.trainIdx].pt for m in pairs])
    h,w=old.shape
    steady=np.linalg.norm(x-y,axis=1)<.012*min(w,h)
    return bool(steady.mean()>=.80 and cv2.contourArea(cv2.convexHull(x[steady]))>=.45*w*h
                and _same_view(a,b,ka,kb,pairs))


def _fixed_display_change(a, b, sift, flanks):
    """A lit panel changes content inside a continuously registered shot."""
    import cv2
    # Require a compact patch, an unchanged exterior and the same fine
    # pixel lattice on both sides. A bright shirt or static logo is not enough.
    def gray(frame):
        return cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
    def blur(frame):
        return cv2.GaussianBlur(frame,(9,9),1.75)
    old,new=gray(a),gray(b)
    left,right=blur(old),blur(new)
    delta=cv2.absdiff(left,right)
    change=(delta>28).astype(np.uint8)
    if not .065<=change.mean()<=.34:
        return False
    closed=cv2.morphologyEx(change,cv2.MORPH_CLOSE,np.ones((9,9),np.uint8))
    contours,_=cv2.findContours(closed,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return False
    region=max(contours,key=cv2.contourArea)
    hull=cv2.convexHull(region)
    area=cv2.contourArea(hull)
    if not .08*old.size<=area<=.36*old.size or cv2.contourArea(region)<.82*area:
        return False
    h,w=old.shape
    x,y,width,height=cv2.boundingRect(hull)
    if min(width,height)<96 or width>.90*w or height>.90*h:
        return False
    inside=cv2.fillConvexPoly(np.zeros_like(change),hull,1)
    exterior=cv2.dilate(inside,np.ones((15,15),np.uint8))==0
    if (change[exterior].sum()>.001*old.size or np.median(delta[inside!=0])<45.
            or np.mean(delta[exterior]>20)>.008):
        return False
    # Mutual matches must span the scene, not just the edge of the panel.
    mask=exterior.astype(np.uint8)*255
    ka,da=sift.detectAndCompute(old,mask)
    kb,db=sift.detectAndCompute(new,mask)
    if da is None or db is None or min(len(ka),len(kb))<80:
        return False
    matcher=cv2.BFMatcher()
    def reliable(m,n):
        return {p.queryIdx:p.trainIdx for p,q in matcher.knnMatch(m,n,k=2)
                if p.distance<.70*q.distance}
    reverse=reliable(db,da)
    pairs=[(ka[i].pt,kb[j].pt) for i,j in reliable(da,db).items() if reverse.get(j)==i]
    if len(pairs)<max(50,.30*min(len(ka),len(kb))):
        return False
    p,q=np.float32(pairs).transpose(1,0,2)
    steady=np.linalg.norm(p-q,axis=1)<2.
    if steady.mean()<.92 or cv2.contourArea(cv2.convexHull(p[steady]))<.36*old.size:
        return False
    # Exclude wipes and moving occluders by checking the exposures just
    # before and after the proposed split in the original stationary frame.
    before,after=map(gray,flanks())
    pre,post=blur(before),blur(after)
    for u,v in ((pre,post),(left,right)):
        first,last=u[exterior],v[exterior]
        if (min(first.std(),last.std())<10. or np.corrcoef(first,last)[0,1]<.97
                or np.mean(cv2.absdiff(first,last)>24.)>.01):
            return False
    # A persistent LED array has the same local high-frequency peaks despite
    # changing brightness. Allow perspective to change periods across tiles.
    texture=np.stack([f.astype(np.float32)-g for f,g in
                      ((before,pre),(old,left),(new,right),(after,post))])
    window=np.outer(np.hanning(32),np.hanning(32))
    freq2=np.fft.fftfreq(32)[:,None]**2+np.fft.rfftfreq(32)[None,:]**2
    total=matches=0
    for row in range(0,h-31,32):
        for col in range(0,w-31,32):
            if inside[row:row+32,col:col+32].mean()<.95:
                continue
            total+=1
            tile=texture[:,row:row+32,col:col+32]
            power=(np.abs(np.fft.rfft2(tile*window))**2).reshape(4,-1)
            if (np.any(power.max(1)<.055*power.sum(1)) or
                    np.any(freq2.ravel()[power.argmax(1)]<.20**2)):
                continue
            unit=power/np.maximum(1.e-10,np.linalg.norm(power,axis=1,keepdims=True))
            if np.min((unit[1:]*unit[:-1]).sum(1))>.60:
                matches+=1
    if matches<max(10,.70*total):
        return False
    # A person can appear in front of a still recognisable display. Reject a
    # local loss of the lattice wherever both sides contain structured detail.
    for row in range(0,h-31,16):
        for col in range(0,w-31,16):
            patch=np.s_[row:row+32,col:col+32]
            if not inside[patch].all() or min(left[patch].std(),right[patch].std())<8.:
                continue
            tile=texture[1:3,row:row+32,col:col+32]
            u,v=(np.abs(np.fft.rfft2(tile*window))**2).reshape(2,-1)
            if u@v<.30*max(1.e-10,np.linalg.norm(u)*np.linalg.norm(v)):
                return False
    return True



def source_timestamps(path, cancel=lambda:None):
    """Read presentation timestamps, including B-frames and variable-rate media.

    OpenCV's first POS_MSEC can be negative even when presentation starts at
    zero. FFmpeg showinfo exposes decoded presentation order without CFR resampling.
    """
    import imageio_ffmpeg,subprocess,re
    command=[imageio_ffmpeg.get_ffmpeg_exe(),'-hide_banner','-loglevel','level+info','-xerror','-copyts','-i',str(path),
        '-map','0:v:0','-an','-sn','-vf','scale=32:-2,showinfo','-vsync','0','-f','null','-']
    process=subprocess.Popen(command,stdout=subprocess.DEVNULL,stderr=subprocess.PIPE,
        creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    times=[];tail=[];first_error='';truncation=''
    try:
        for raw in iter(process.stderr.readline,b''):
            cancel();line=raw.decode('utf8','replace');tail=(tail+[line])[-12:]
            if '[error]' in line or '[fatal]' in line:
                first_error=first_error or line.strip()
                # Some demuxers report a truncated packet stream and still exit zero.
                if 'file ended prematurely' in line.lower() or 'partial file' in line.lower():
                    truncation=line.strip()
            match=re.search(r'\bn:\s*\d+\s+pts:.*?pts_time:([-+\deE.]+)',line)
            if match:times.append(float(match.group(1)))
        if process.wait()!=0 or truncation:
            raise ValueError('视频解码失败，无法读取完整时间轴：'+(truncation or first_error or ''.join(tail))[-300:])
    except BaseException:
        process.terminate();process.wait();raise
    finally:process.stderr.close()
    if len(times)<2 or not np.isfinite(times).all() or (np.diff(times)<=0).any():raise ValueError('视频时间戳不连续')
    return times


def _dark_layout(image, histogram):
    """Retain a small exposure-independent layout when most colour falls in the first bin."""
    if histogram[0] < .65:
        return None
    import cv2
    h,w=image.shape[:2]
    interior=image[h//6:5*h//6,w//12:w-w//12]
    gray=cv2.cvtColor(interior,cv2.COLOR_BGR2GRAY)
    layout=cv2.resize(np.log1p(gray.astype(np.float32)),(24,14),interpolation=cv2.INTER_AREA).ravel()
    layout-=layout.mean()
    magnitude=np.linalg.norm(layout)
    return layout/magnitude if magnitude>2. else None


def _distinct_dark_views(layouts, i):
    if layouts is None or i<3 or i+3>len(layouts):
        return False
    six=layouts[i-3:i+3]
    if any(v is None for v in six):
        return False
    left,right=np.asarray(six[:3]),np.asarray(six[3:])
    pairs=np.triu_indices(3,1)
    # A flash or moving occluder may change one frame. Only override histogram
    # flash suppression if a distinct composition persists on both sides.
    return (min(np.mean((left@left.T)[pairs]),np.mean((right@right.T)[pairs]))>.63
            and np.max(left@right.T)<.30)


def boundaries(scores, histograms, timestamps, *, minimum_seconds=MINIMUM_SHOT_SECONDS, discontinuities=(), continuous=(), dark_layouts=None):
    scores=np.asarray(scores,float);histograms=np.asarray(histograms,float)
    candidates=[];n=len(scores);flashes=set()
    for i in range(1,n-1):
        if scores[i]<20:continue
        for j in (1,2):
            back=min(n-1,i+j)
            if scores[back]>20 and .5*np.abs(histograms[back]-histograms[i-1]).sum()<.10:
                flashes.update(range(i,back+1))
    for i in range(1,n-1):
        neighbors=[scores[j] for j in range(max(1,i-2),min(n,i+3)) if j!=i]
        ratio=scores[i]/max(1,float(np.mean(neighbors)))
        histogram=.5*float(np.abs(histograms[i]-histograms[i-1]).sum())
        # A flash followed by the same composition is not a new shot.
        if i in continuous or scores[i]<18 or not (ratio>=3 or histogram>=.62 or (i in discontinuities and ratio>=1.5)):
            continue
        if i not in flashes or _distinct_dark_views(dark_layouts,i):
            candidates.append((i,float(scores[i]),float(ratio),histogram))
    chosen=[]
    for row in sorted(candidates,key=lambda r:r[1],reverse=True):
        i=row[0]
        if all(abs(timestamps[i]-timestamps[j[0]])>=minimum_seconds for j in chosen):chosen.append(row)
    return sorted(chosen)


def _inlier_count(first, second, matcher):
    import cv2
    ka,da=first
    kb,db=second
    if da is None or db is None or min(len(ka),len(kb))<4:
        return 0
    pairs=[a for a,b in matcher.knnMatch(da,db,k=2) if a.distance<.70*b.distance]
    if len(pairs)<4:
        return 0
    x=np.float32([ka[m.queryIdx].pt for m in pairs])
    y=np.float32([kb[m.trainIdx].pt for m in pairs])
    affine,keep=cv2.estimateAffinePartial2D(x,y,method=cv2.RANSAC,ransacReprojThreshold=2.)
    return int(keep.sum()) if affine is not None else 0


def _short_view_changes(path,scores,histograms,timestamps,cuts,cancel,*,ignored=()):
    """Recover a short insert only when both views persist on their own sides."""
    import cv2
    existing=[timestamps[frame] for frame,*_ in cuts]
    candidates=[]
    for i in range(3,len(scores)-3):
        if i in ignored or scores[i]<39:
            continue
        # Keep the normal shot spacing. Splitting a tiny foreground insert
        # next to an established cut can discard the only solved body pose.
        if any(abs(timestamps[i]-time)<MINIMUM_SHOT_SECONDS for time in existing):
            continue
        neighbors=[scores[j] for j in (i-2,i-1,i+1,i+2)]
        ratio=scores[i]/max(1.,float(np.mean(neighbors)))
        if ratio>=2.15:
            candidates.append((i,float(scores[i]),ratio,.5*float(np.abs(histograms[i]-histograms[i-1]).sum())))
    if not candidates:
        return cuts
    cap=cv2.VideoCapture(str(path))
    sift=cv2.SIFT_create(nfeatures=800)
    matcher=cv2.BFMatcher()
    additional=[]
    try:
        for candidate in candidates:
            cancel()
            i=candidate[0]
            if additional and timestamps[i]-timestamps[additional[-1][0]]<MINIMUM_SHOT_SECONDS:
                continue
            cap.set(cv2.CAP_PROP_POS_FRAMES,i-2)
            features=[]
            for _ in range(5):
                ok,image=cap.read()
                if not ok:
                    break
                h,w=image.shape[:2]
                small=cv2.resize(image,(512,max(32,round(h*512/w))))
                features.append(sift.detectAndCompute(small,None))
            if len(features)!=5:
                continue
            left=_inlier_count(features[0],features[1],matcher)
            right=max(_inlier_count(features[2],features[3],matcher),
                      _inlier_count(features[3],features[4],matcher))
            if min(left,right)<5 or max(left,right)<35:
                continue
            # A shared set across even one pair also catches flash, brief blur,
            # foreground occlusion and a return to the original camera view.
            limit=min(3,.15*min(left,right))
            if any(_inlier_count(features[a],features[b],matcher)>limit
                   for a,b in ((0,2),(1,2),(1,3),(0,4))):
                continue
            additional.append(candidate)
    finally:
        cap.release()
    return sorted([*cuts,*additional])


def _closing_view_change(path, scores, histograms, timestamps, cuts, cancel):
    """Keep a terminal exposure when it has strong evidence of a new view."""
    last = len(scores) - 1
    if last < 3 or scores[last] < 50:
        return None
    if cuts and timestamps[last] - timestamps[cuts[-1][0]] < MINIMUM_SHOT_SECONDS:
        return None
    ratio = scores[last] / max(1., np.mean(scores[last-2:last]))
    histogram = .5 * np.abs(histograms[last] - histograms[last-1]).sum()
    if ratio < 3 or histogram < .25:
        return None

    import cv2
    sift = cv2.SIFT_create(nfeatures=800)
    matcher = cv2.BFMatcher()
    reader = ReferenceFrames(path, timestamps, cancel)
    features = []
    try:
        for i in range(last-2, last+1):
            image = reader.read(i)
            h,w = image.shape[:2]
            small = cv2.resize(image, (512,max(32,round(h*512/w))))
            features.append(sift.detectAndCompute(small, None))
    finally:
        reader.release()
    # Reject untextured last frames and abrupt exposure changes in the same view.
    if len(features[-1][0]) < 48 or _inlier_count(features[0], features[1], matcher) < 35:
        return None
    if any(_inlier_count(prior, features[-1], matcher) > 3 for prior in features[:2]):
        return None
    return last, float(scores[last]), float(ratio), float(histogram)


def _opening_exposure_ramp(path, cuts, timestamps, cancel):
    """Verify an apparent short opening against a continuing gradual exposure rise."""
    if not cuts:
        return None
    cut = cuts[0][0]
    if cut < 2 or timestamps[cut] - timestamps[0] >= MINIMUM_SHOT_SECONDS:
        return None
    import cv2
    stop = cuts[1][0] if len(cuts)>1 else len(timestamps)
    later = np.searchsorted(timestamps, timestamps[cut] + np.array([.04, .08, .12, .16]))
    indices = sorted({0, cut-1, cut, *(int(i) for i in later if cut < i < stop)})
    images = {}
    levels = {}
    capture = cv2.VideoCapture(str(path))
    try:
        for i in indices:
            cancel()
            capture.set(cv2.CAP_PROP_POS_FRAMES, i)
            ok, frame = capture.read()
            if not ok:
                return None
            height,width = frame.shape[:2]
            small = cv2.resize(frame,(512,max(32,round(512*height/width))),interpolation=cv2.INTER_AREA)
            gray = cv2.cvtColor(small,cv2.COLOR_BGR2GRAY)
            h,w = gray.shape
            core = gray[h//12:h-h//12,w//12:w-w//12]
            low,high = np.percentile(core,[5,96])
            levels[i] = float(high)
            images[i] = np.clip((core.astype(np.float32)-low) * (255/max(float(high-low),1.)),0,255).astype('uint8')
    finally:
        capture.release()
    first, before, after = levels[0],levels[cut-1],levels[cut]
    if first > .55*after or min(before-first, after-before) < max(5.,.08*after):
        return None
    witness = next((i for i in indices if i>cut and levels[i]-after >= max(6.,.12*after)),None)
    if witness is None or levels[witness]-first<24 or any(levels[i]<after-4 for i in indices if cut<i<witness):
        return None
    sift = cv2.SIFT_create(nfeatures=600)
    features = {i:sift.detectAndCompute(images[i],None) for i in (cut-1,cut,witness)}
    matcher = cv2.BFMatcher()
    def pairs(da,db):
        return {pair[0].queryIdx:pair[0] for pair in matcher.knnMatch(da,db,k=2)
                if len(pair)==2 and pair[0].distance < .70*pair[1].distance}
    counts = []
    for left,right in ((cut-1,cut),(cut,witness)):
        ka,da = features[left]
        kb,db = features[right]
        if min(len(ka),len(kb))<35 or da is None or db is None:
            return None
        forward,reverse = pairs(da,db),pairs(db,da)
        mutual = [m for m in forward.values() if m.trainIdx in reverse and reverse[m.trainIdx].trainIdx==m.queryIdx]
        if not _same_view(images[left],images[right],ka,kb,mutual):
            return None
        counts.append(len(mutual))
    return dict(frame=int(cut),samples=[0,cut-1,cut,witness],high_luma=[first,before,after,levels[witness]],mutual_matches=counts)




def analyze(path, *, cancel=lambda:None, progress=lambda *_:None):
    import cv2
    progress(0.,'读取镜头时间轴')
    pts=source_timestamps(path,cancel)
    timestamps=[v-pts[0] for v in pts]
    cap=cv2.VideoCapture(str(path))
    if not cap.isOpened():raise ValueError('无法打开视频')
    fps=float(cap.get(cv2.CAP_PROP_FPS))
    width,height=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if __package__:
        from .shot_transitions import GradualEdits
    else:
        from shot_transitions import GradualEdits
    edits = GradualEdits(1./float(np.median(np.diff(pts))) if len(pts)>1 else 30.)
    scores=[];histograms=[];dark_layouts=[];previous=None
    try:
        while True:
            cancel();ok,frame=cap.read()
            if not ok:break
            small=cv2.resize(frame,(320,max(32,round(height*320/width))))
            edits.add(len(scores),small)
            hsv=cv2.cvtColor(small,cv2.COLOR_BGR2HSV).astype(np.float32)
            histogram=cv2.calcHist([small],[0,1,2],None,[8,8,8],[0,256]*3).ravel().astype(float)
            histograms.append(histogram/max(1,histogram.sum()))
            dark_layouts.append(_dark_layout(small,histograms[-1]))
            if previous is None:scores.append(0.)
            else:
                delta=np.abs(hsv-previous)
                delta[:,:,0]=np.minimum(delta[:,:,0],180-delta[:,:,0])*255/180
                scores.append(float(delta.mean()))
            previous=hsv
            if len(scores)%30==0:progress(min(.95,len(scores)/len(timestamps)),'解析镜头')
    finally:cap.release()
    if len(scores)<2:raise ValueError('视频帧数不足')
    # Container frame counts can include the hidden preroll of an MP4 edit
    # or just estimate a VFR stream. Compare the two actual decodes.
    if len(scores)!=len(timestamps):
        raise ValueError(f'画面与时间戳数量不一致（画面 {len(scores)} 帧，时间戳 {len(timestamps)} 帧）')
    # Fast action on both sides of a short insert can suppress the contrast
    # ratio. Require abundant texture but almost no matching visual features
    # before considering such a weak cut; blur alone is insufficient evidence.
    discontinuities=[];continuous=set();lighting=set();refs=ReferenceFrames(path,timestamps,cancel);sift=cv2.SIFT_create(nfeatures=800)
    try:
        for i in range(1,len(scores)-1):
            neighbors=[scores[j] for j in range(max(1,i-2),min(len(scores),i+3)) if j!=i]
            ratio=scores[i]/max(1,float(np.mean(neighbors)))
            histogram=.5*float(np.abs(histograms[i]-histograms[i-1]).sum())
            weak_spike=18<=scores[i]<45 and ratio>=3 and histogram<.08
            color_spike=(scores[i]>=18 and ratio>=3 and histogram>=.08
                         and i>=2 and i+2<len(scores) and scores[i+1]<.55*scores[i])
            motion_spike=18<=scores[i]<39 and ratio>=3 and histogram<.22
            if not (motion_spike or weak_spike or color_spike) and (scores[i]<30 or not 1.5<=ratio<3):continue
            a,b=refs.read(i-1),refs.read(i)
            size=(512,max(32,round(height*512/width)))
            a,b=cv2.resize(a,size),cv2.resize(b,size)
            if motion_spike and _registered_motion(a,b):
                continuous.add(i)
                continue
            if color_spike:
                def flanks():
                    return (cv2.resize(refs.read(j),size) for j in (i-2,i+1))
                if _registered_color_change(a,b,sift) or _fixed_display_change(a,b,sift,flanks):
                    lighting.add(i)
                    continuous.add(i)
                continue
            if (weak_spike and min(neighbors)<1.5 and max(neighbors)>.55*scores[i]
                    and _moving_exposure(a,b)):
                continuous.add(i)
                continue
            ka,da=sift.detectAndCompute(a,None);kb,db=sift.detectAndCompute(b,None)
            if min(len(ka),len(kb))<100 or da is None or db is None:continue
            matched=[pair for pair in cv2.BFMatcher().knnMatch(da,db,k=2) if len(pair)==2 and pair[0].distance<.7*pair[1].distance]
            if weak_spike and _same_view(a,b,ka,kb,[pair[0] for pair in matched]):
                continuous.add(i)
            elif feature_discontinuity(scores[i],ratio,min(len(ka),len(kb)),len(matched)):discontinuities.append(i)
    finally:refs.release()
    cuts=boundaries(scores,histograms,timestamps,discontinuities=discontinuities,continuous=continuous,dark_layouts=dark_layouts)
    cuts=_short_view_changes(path,scores,histograms,timestamps,cuts,cancel,ignored=lighting)
    opening = _opening_exposure_ramp(path,cuts,timestamps,cancel)
    if opening is not None:
        # Restore hard cuts that competed with the opening exposure for the same time window.
        frame = opening['frame']
        continuous.add(frame)
        cuts = boundaries(scores,histograms,timestamps,discontinuities=discontinuities,
                          continuous=continuous,dark_layouts=dark_layouts)
        cuts = _short_view_changes(path,scores,histograms,timestamps,cuts,cancel,ignored=lighting|{frame})
    closing = _closing_view_change(path,scores,histograms,timestamps,cuts,cancel)
    if closing is not None:
        cuts.append(closing)
    gradual = edits.finish(cuts, timestamps, MINIMUM_SHOT_SECONDS)
    for event in gradual:
        i = event['frame']
        cuts.append((i,scores[i],0.,float(.5*np.abs(histograms[i]-histograms[i-1]).sum())))
    cuts.sort()
    # Coherent entries across a fixed background can create spurious spikes.
    # Never override an independently established dissolve or wipe.
    repeated = False
    if cuts and not gradual and 2 <= timestamps[-1] <= 90 and len(cuts) <= 12:
        if __package__:
            from . import previs_suspended_crop as arc
        else:
            import previs_suspended_crop as arc
        if arc.analyze(path, fps, len(scores), cancel):
            repeated = True
            cuts.clear()
    intervals=[0]+[row[0] for row in cuts]+[len(scores)]
    step=float(np.median(np.diff(timestamps)))
    end_time=timestamps[-1]+step
    shots=[dict(id=str(i+1),first=a,end=b,start_seconds=timestamps[a],
                end_seconds=timestamps[b] if b<len(scores) else end_time)
           for i,(a,b) in enumerate(zip(intervals,intervals[1:]))]
    return dict(schema=SCHEMA,source=str(Path(path).resolve()),fps=fps,frames=len(scores),width=width,height=height,
                timestamps_s=timestamps,source_pts_s=pts,duration=end_time,shots=shots,
                detection=dict(policy='adaptive-hsv-background-13',gradual=gradual,repeated_entry=repeated,opening_exposure=opening,continuous_spikes=sorted(continuous),cuts=[dict(frame=i,score=s,ratio=r,histogram=h) for i,s,r,h in cuts],
                               camera_estimated=False),scores=scores)


def validate(value):
    if value.get('schema')!=SCHEMA:raise ValueError('镜头数据版本不匹配')
    times=np.asarray(value['timestamps_s'],float)
    if len(times)!=value['frames'] or not np.isfinite(times).all() or (np.diff(times)<=0).any():raise ValueError('镜头时间轴无效')
    previous=0
    for shot in value['shots']:
        if shot['first']!=previous or not previous<shot['end']<=len(times):raise ValueError('镜头范围不连续')
        previous=shot['end']
    if previous!=len(times):raise ValueError('镜头范围不完整')
    return value


def edit(value, operation, index, frame=None):
    import copy
    result=copy.deepcopy(validate(value));shots=result['shots']
    if not 0<=index<len(shots):raise ValueError('请选择镜头')
    if operation=='SPLIT':
        row=shots[index]
        if not row['first']<frame<row['end']:raise ValueError('当前帧需位于镜头内部')
        left=dict(row,end=frame,end_seconds=result['timestamps_s'][frame])
        right=dict(row,first=frame,start_seconds=result['timestamps_s'][frame])
        # The old midpoint may lie outside either edited interval.
        left.pop('thumbnail',None);right.pop('thumbnail',None)
        shots[index:index+1]=[left,right]
    elif operation=='MERGE':
        if index+1>=len(shots):raise ValueError('已是最后一个镜头')
        shots[index:index+2]=[dict(shots[index],end=shots[index+1]['end'],end_seconds=shots[index+1]['end_seconds'])]
    else:raise ValueError('未知镜头操作')
    clock=result.get('exposure_clock')
    if clock:
        from fractions import Fraction
        tick=Fraction(*clock['time_base'])
        bounds=clock['pts_ticks']+[clock['end_tick']]
        for row in shots:
            row['source_start_seconds']=float(bounds[row['first']]*tick)
            row['source_end_seconds']=float(bounds[row['end']]*tick)
    for i,row in enumerate(shots):row['id']=str(i+1)
    result.pop('scene_continuity',None)
    result['manually_edited']=True
    return validate(result)
