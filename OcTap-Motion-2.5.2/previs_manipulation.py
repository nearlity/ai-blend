"""Independent hand observations for cropped manipulation, never finger geometry."""
import json
import subprocess
import sys
from pathlib import Path
import numpy as np


def _detect(config):
    import cv2
    import mediapipe as mp
    from finger_worker import hand_landmarker_options,hand_model_buffer
    options = hand_landmarker_options(mp,hand_model_buffer(config['model']))
    options.num_hands = 2
    options.min_hand_detection_confidence = .28
    options.min_hand_presence_confidence = .32
    cv2.setNumThreads(1)
    cap = cv2.VideoCapture(config['source'])
    hits = []
    try:
        with mp.tasks.vision.HandLandmarker.create_from_options(options) as solver:
            for i in range(config['count']):
                ok,image = cap.read()
                if not ok:
                    break
                if i%config['stride'] and i+1<config['count']:
                    continue
                h,w = image.shape[:2]
                if max(w,h)>720:
                    scale = 720/max(w,h)
                    image = cv2.resize(image,None,fx=scale,fy=scale,interpolation=cv2.INTER_AREA)
                result = solver.detect(mp.Image(image_format=mp.ImageFormat.SRGB,
                                                  data=cv2.cvtColor(image,cv2.COLOR_BGR2RGB)))
                for landmarks in result.hand_landmarks:
                    uv = np.array([[p.x,p.y] for p in landmarks])
                    if np.isfinite(uv).all() and np.max(np.ptp(uv,axis=0))>.045:
                        hits.append([i,uv.round(5).tolist()])
    finally:
        cap.release()
    return hits


def _probe(video, count, fps):
    try:
        from . import hand_runtime
    except ImportError:
        import hand_runtime
    py, model = hand_runtime.python_path(),hand_runtime.model_path()
    if not py.is_file() or not model.is_file():
        return []
    cfg = dict(source=str(video),count=count,model=str(model),stride=max(1,round(fps/15)))
    try:
        result = subprocess.run([str(py),'-E','-s','-B',str(Path(__file__).resolve())],
            input=json.dumps(cfg).encode(),stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,
            timeout=40,check=True,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        return json.loads(result.stdout)
    except (OSError,subprocess.SubprocessError,ValueError):
        return []


def _witnesses(directory):
    rows = []
    for path in sorted(directory.glob('person-*-source-pose.npz')):
        with np.load(path,allow_pickle=False) as archive:
            if 'keypoints' not in archive or 'measured_joints' not in archive:
                return []
            q = archive['keypoints'].copy()
            measured = archive['measured_joints'].astype(bool)
            q[~measured] = 0
            # A sustained shoulder pair or a face with a torso beats a crop.
            ok = q[:,:,2]>.35
            shoulders = ok[:,5:7].all(1)
            face = ok[:,:5].sum(1)>=3
            if shoulders.mean()>.25 or (face&ok[:,5:7].any(1)).mean()>.20:
                return []
            rows.append(q)
    if not rows or max((q[:,9:11,2]>.38).any(1).mean() for q in rows)<.14:
        return []
    return rows


def _trace(bars, n, fps):
    try:
        from .previs_insert_motion import _smooth
    except ImportError:
        from previs_insert_motion import _smooth
    if len(bars)<min(5,n*.4):
        return []
    result = []
    groups = np.split(sorted(bars),np.where(np.diff(sorted(bars))>max(3,round(.28*fps)))[0]+1)
    for g in groups:
        if len(g)<min(4,n*.4):
            continue
        a = np.array([bars[i] for i in g],float)
        a[:,4] = np.median(a[:,4])
        x = np.arange(g[0],g[-1]+1)
        line = np.array([np.interp(x,g,col) for col in a.T]).T
        # Remove isolated excursions, keep supported reversals.
        pad = np.pad(line,((1,1),(0,0)),mode='edge')
        line = np.median(np.stack((pad[:-2],pad[1:-1],pad[2:])),axis=0)
        for _ in range(max(1,round(fps*.17))):
            line = _smooth(line)
        result.append(dict(kind='block',start=int(g[0]),points=line.round(2).tolist()))
    return result


def _wrist_pair(rows,hits,wh,orig,shapes,count,fps):
    # The wrist trace is often considerably stronger than torso reconstruction.
    # Keep event timing from the source and hand direction from local landmarks.
    width,height = wh
    base = shapes[0]
    angle = np.radians(base['angle'])
    tangent = np.array([np.cos(angle),np.sin(angle)])
    normal = np.array([-tangent[1],tangent[0]])
    center = np.array(base['center'])
    observed = {}
    for f,hand in hits:
        points = np.asarray(hand)*wh
        wrist = points[0]
        tip = np.mean(points[[8,12,16]],0)
        if np.linalg.norm(tip-wrist)>.03*height:
            observed.setdefault(f,[]).append((wrist,tip))
    row = max(rows,key=lambda q:(q[:,9:11,2]>.4).mean())
    paired = (row[:,9:11,2]>.38).all(1)
    if paired.mean()<.35:
        return []
    wrists = row[:,9:11,:2]*wh/np.array(orig)
    if np.median(np.linalg.norm(wrists[paired,0]-wrists[paired,1],axis=1))<.055*width:
        return []
    reach = np.median([np.linalg.norm(y-x) for pairs in observed.values() for x,y in pairs]) if observed else .12*height
    reach = np.clip(reach,.07*height,.19*height)
    directions = [{},{}]
    points = [{},{}]
    for i in range(count):
        j = min(len(row)-1,round(i*len(row)/count))
        if not paired[j]:
            continue
        for side,idx in enumerate(np.argsort(wrists[j]@tangent)):
            p = wrists[j,idx]
            points[side][i] = p
            if i in observed:
                a,b = min(observed[i],key=lambda ab:np.linalg.norm(ab[0]-p))
                if np.linalg.norm(a-p)<reach*.85:
                    directions[side][i] = (b-a)/np.linalg.norm(b-a)
    arms = []
    for side in range(2):
        votes = directions[side]
        centers = points[side]
        facing = -np.sign(np.median([(p-center)@normal for p in centers.values()]))*normal
        armside = np.median(list(votes.values()),axis=0) if votes else facing
        aim = .55*armside+.45*facing
        observations = {}
        for i,p in centers.items():
            vector = aim
            if votes:
                bias = np.array([np.interp(i,list(votes),v) for v in np.asarray(list(votes.values())).T])
                vector = .55*aim+.45*bias
            unit = vector/max(np.linalg.norm(vector),1.e-6)
            tip = p+unit*reach*.90
            # A forearm may enter diagonally. Keep the palm end on the keys.
            start = p-aim*height*.4+(.12 if side else -.10)*height*tangent
            observations[i]=[*start,*tip,.51*reach]
        trace = _trace(observations,count,fps)
        if not trace:
            return []
        arms.extend(trace)
    return arms


def _edge_pair(frames, hits, fps):
    """Use actual crop-entry edges to preserve identity when hands cross or touch."""
    import cv2
    h,w = frames[0].shape[:2]
    background = np.median(np.stack(frames[::max(1,len(frames)//23)]),0).astype('uint8')
    color = cv2.cvtColor(background,cv2.COLOR_BGR2Lab).astype(float)
    outer = np.median(np.concatenate([color[:,0],color[:,-1],color[0],color[-1]]),axis=0)
    anchors = {i:[] for i in range(4)}
    for f,hand in hits:
        wrist = np.array(hand[0])
        distances = [wrist[0],1-wrist[0],wrist[1],1-wrist[1]]
        if min(distances)<.20:
            anchors[int(np.argmin(distances))].append(wrist*[w,h])
    active = sorted(anchors,key=lambda i:-len(anchors[i]))[:2]
    if min(len(anchors[e]) for e in active)<2:
        return []
    seeds = np.array([np.median(anchors[e],axis=0) for e in active])
    yy,xx = np.indices((h,w))
    dist = np.stack([(xx-x)**2+(yy-y)**2 for x,y in seeds])
    bars = [{},{}]
    for i,im in enumerate(frames):
        lab = cv2.cvtColor(im,cv2.COLOR_BGR2Lab).astype(np.float32)
        delta = lab-outer
        # Reject both the flat support colour and the strongly contrasting sheet.
        chroma = np.linalg.norm(delta[:,:,1:],axis=2)
        mask = (np.linalg.norm(delta,axis=2)>27)&(chroma>15)&(chroma<68)
        # Thin lettering and the bright boundary of a surface do not lead to a wrist.
        mask = cv2.morphologyEx(mask.astype('uint8'),cv2.MORPH_OPEN,np.ones((7,7),'uint8'))
        mask = cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((11,11),'uint8'))
        mask = cv2.morphologyEx(mask,cv2.MORPH_OPEN,np.ones((5,5),'uint8'))
        n,labels,stats,_ = cv2.connectedComponentsWithStats(mask)
        for k,e in enumerate(active):
            candidates = []
            for j in range(1,n):
                if stats[j,4]<.012*w*h:
                    continue
                region = labels==j
                if np.min(dist[k][region])>(.40*min(h,w))**2:
                    continue
                if np.min(dist[1-k][region])<(.24*min(h,w))**2:
                    region &= dist[k]<dist[1-k]
                y,x = np.where(region)
                if len(x)<.01*w*h:
                    continue
                u = (x,w-1-x,y,h-1-y)[e]
                if np.min(u)>.13*min(h,w):
                    continue
                top = np.percentile(u,93)
                proximal,distal = u<np.min(u)+.18*(top-np.min(u)),u>=top
                def point(selection):
                    return np.array([np.median(x[selection]),np.median(y[selection])])
                start,tip = point(proximal),point(distal)
                gap = np.linalg.norm(start-tip)
                if gap<.08*min(h,w):
                    continue
                width = np.clip(.55*len(x)/gap,.07*min(h,w),.20*min(h,w))
                candidates.append((len(x),[*start,*tip,width]))
            if candidates:
                bars[k][i] = max(candidates,key=lambda item:item[0])[1]
    if min(map(len,bars))<.60*len(frames):
        return []
    return [t for b in bars for t in _trace(b,len(frames),fps)]



def _uncertain(shot,height):
    if (not shot.get('actors') or any(shot.get(k) for k in (
            'local_motion','detail_proxy','hand_detail','footwear_detail','partials',
            'edge_reach','detail_view','vehicle_view','object_tracks','held_props'))):
        return False
    n = shot['end']-shot['first']
    for actor in shot['actors']:
        fit = actor.get('quality') or {}
        if ((fit.get('median_error_px') or 0)<.045*height and
                (fit.get('unobserved_frames') or 0)<.55*n):
            return False
    return 4<=n<=900


def _slice(tracks,lo,hi):
    for t in tracks:
        start = t['start']
        a,b = max(lo,start),min(hi,start+len(t['points']))
        if b>a:
            yield dict(kind=t['kind'],start=a-lo,points=t['points'][a-start:b-start])


def _recover(group,data,cancel):
    try:
        from . import previs_manipulated_surface as surface, previs_local_subject as subject
        from .previs_insert_geometry import validate
    except ImportError:
        import previs_manipulated_surface as surface, previs_local_subject as subject
        from previs_insert_geometry import validate
    frames = [f for _,_,part,_ in group for f in part]
    n = len(frames)
    h,w = frames[0].shape[:2]
    # Prefer a measured support. Free moving grips rely on their own local evidence.
    sample = np.stack(frames[::max(1,n//21)]).astype(np.int16)
    low,high = np.percentile(sample,[15,85],axis=0)
    stable = ((high-low).max(2)<32).mean()
    if min(w,h)<48:
        return
    cancel()
    shapes,sections = surface.detect(frames) if stable>=.12 else ([],None)
    free = sections is None and not shapes and len(group)==1 and subject.possible(group[0][3])
    if not free and sections is None and (not shapes or len(group)>1):
        return
    fps = data['fps']
    hits = []
    if n==data.get('frames') and group[0][0]['first']==0 and data.get('source'):
        hits = _probe(data['source'],n,fps)
    else:
        offset = 0
        for _,directory,part,_ in group:
            cancel()
            hits.extend((f+offset,uv) for f,uv in _probe(directory/'input.mp4',len(part),fps))
            offset+=len(part)
    cancel()
    if len({i for i,_ in hits})<max(4,.08*n/max(1,round(fps/15))):
        return
    if free:
        tracks = subject.observe(frames,group[0][3],hits,(data['width'],data['height']),fps,cancel)
    elif sections is not None:
        tracks = _edge_pair(frames,hits,fps)
    else:
        tracks = _wrist_pair(group[0][3],hits,np.array([w,h]),(data['width'],data['height']),shapes,n,fps)
    observed = np.zeros(n,int)
    for t in tracks:
        observed[t['start']:t['start']+len(t['points'])]+=1
    if not (2<=len(tracks)<=30) or (observed>=2).mean()<.50 or (observed==0).any():
        return
    if sections is not None:
        tracks.append(dict(kind='sheet',start=0,points=sections.astype(np.int32).tolist()))
    # Split continuous evidence back at the original boundaries. Keep the
    # normal solve and camera files intact, commit only complete observations.
    offset = 0
    pending = []
    for shot,directory,part,_ in group:
        cancel()
        count = len(part)
        plan = dict(size=[w,h],shapes=shapes,manipulation=True,
                    tracks=list(_slice(tracks,offset,offset+count)))
        validate(plan,count)
        with np.load(shot['camera'],allow_pickle=False) as archive:
            camera = dict(archive)
        camera['camera_to_world'][:] = camera['camera_to_world'][0].copy()
        if 'intrinsics_frames' in camera:
            camera['intrinsics_frames'][:] = camera['intrinsics']
        target = directory/'contact-view.npz'
        np.savez_compressed(target,**camera)
        pending.append((shot,plan,str(target)))
        offset+=count
    for shot,plan,path in pending:
        shot.update(actors=[],local_motion=plan,camera=path,contact_groups=[],stage_roles={})
        shot.setdefault('limitations',[]).append('近景按可见前臂和持物轴线还原，画外姿态和纵深待确认' if free else
                                                  '近景按可见手腕与接触面还原，画外姿态和纵深待确认')


def collect(data,folder,cancel,retake=None):
    if (data.get('block_model')!='REFERENCE' or data.get('motion_profile')!='SIMPLIFIED'
            or not data.get('include_blockout',True) or any(data.get('cast_signature') or ())
            or data.get('held_prop_mode')!='AUTO'):
        return
    try:
        from .previs_insert_motion import _read
    except ImportError:
        from previs_insert_motion import _read
    group = []
    for shot in data['shots']:
        if retake is not None and int(shot['id'])!=int(retake):
            continue
        if not _uncertain(shot,data['height']):
            continue
        directory = Path(folder)/f"shot-{int(shot['id']):02d}"
        rows = _witnesses(directory)
        if not rows:
            continue
        count = shot['end']-shot['first']
        frames = [im for _,im in _read(directory/'input.mp4',count,cancel)]
        if len(frames)!=count:
            continue
        if group:
            prev = group[-1][2][-1]
            if (group[-1][0]['end']!=shot['first'] or prev.shape!=frames[0].shape or
                    shot['end']-group[0][0]['first']>900 or
                    (np.abs(prev.astype(np.int16)-frames[0]).max(2)<20).mean()<.35):
                _recover(group,data,cancel)
                group = []
        group.append((shot,directory,frames,rows))
    if group:
        _recover(group,data,cancel)


if __name__=='__main__':
    print(json.dumps(_detect(json.load(sys.stdin.buffer))))
