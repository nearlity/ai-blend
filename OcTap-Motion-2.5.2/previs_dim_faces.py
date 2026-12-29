"""Track independently visible faces when an underexposed shot loses its body solve."""
import hashlib
from pathlib import Path

import cv2
import numpy as np


MODEL = Path(__file__).with_name('assets')/'face_detection_yunet_2023mar.onnx'
LIFT = np.uint8(255*(np.arange(256)/255)**.49)


def _face_detector():
    # OpenCV's native Windows path reader may reject a Unicode Blender profile.
    weights = np.frombuffer(MODEL.read_bytes(), dtype=np.uint8)
    return cv2.FaceDetectorYN.create('onnx', weights, np.empty(0, np.uint8),
                                     (320,320), .58, .3, 2000)


def _detect(model, image, *, include_eyes=False):
    """Detect at normal and enlarged scale. Map the five landmarks back to source pixels."""
    h,w = image.shape[:2]
    found = []
    for factor in (1., 1.5):
        scale = min(1., 720./w)*factor
        source = cv2.resize(image,None,fx=scale,fy=scale)
        hh,ww = source.shape[:2]
        y,x = round(.18*hh),round(.07*ww)
        out_w = ((ww+2*x+31)//32)*32
        out_h = ((hh+2*y+31)//32)*32
        src = cv2.copyMakeBorder(source,y,out_h-hh-y,x,out_w-ww-x,cv2.BORDER_CONSTANT,
                                 value=(40,40,40))
        model.setInputSize((out_w,out_h))
        _,hits = model.detect(src)
        if hits is None:
            continue
        for row in hits:
            px,py,dx,dy = row[:4]
            points = (row[4:14].reshape(5,2)-[x,y])/scale
            cx,cy = (px+.5*dx-x)/scale,(py+.39*dy-y)/scale
            d = dx/scale
            eyes = points[1]-points[0]
            if not (0<cx<w and 0<cy<h and max(12.,.028*h)<d<.7*w
                    and .18*d<np.linalg.norm(eyes)<.7*d
                    and -.1*d < points[2,1]-points[:2,1].mean() < .75*d
                    and points[3:,1].mean()>points[:2,1].mean()+.15*d):
                continue
            yaw = np.clip((points[2,0]-points[:2,0].mean())/d*2.7,-.98,.98)
            bearing=[cx,cy,d,np.arctan2(eyes[1],eyes[0]),yaw,row[-1]]
            if include_eyes:
                bearing.extend(points[:2].mean(axis=0))
            found.append(np.array(bearing))
    best = []
    for candidate in sorted(found,key=lambda r:-r[5]):
        if all(np.linalg.norm(candidate[:2]-p[:2])>.48*min(p[2],candidate[2]) for p in best):
            best.append(candidate)
    return best


def _link(tracks, f, observations, max_gap):
    pairs = []
    for i,track in enumerate(tracks):
        last,p = track[-1]
        gap = f-last
        if gap>max_gap:
            continue
        velocity = np.zeros(2)
        if len(track)>1:
            old,q = track[-2]
            velocity = (p[:2]-q[:2])/(last-old)
        for j,row in enumerate(observations):
            dist = np.linalg.norm(row[:2]-p[:2]-velocity*min(gap,2))/max(p[2],row[2])
            scale = abs(np.log(p[2]/row[2]))
            if dist<.83+.12*min(gap,4) and scale<.67:
                pairs.append((dist+.75*scale,i,j))
    matched,used = set(),set()
    for _,i,j in sorted(pairs):
        if i not in matched and j not in used:
            tracks[i].append((f,observations[j]))
            matched.add(i)
            used.add(j)
    tracks.extend([[(f,p)] for j,p in enumerate(observations) if j not in used])


def _sample_body(image, face, pose):
    """A face-guided crop still has to agree across two torso/limb estimates."""
    cx,cy,d = face[:3]
    mat = cv2.getRotationMatrix2D((cx,cy),np.degrees(face[3]),32./d)
    mat[:,2] += [96-cx,36-cy]
    roi = cv2.warpAffine(image,mat,(192,256))
    xy,score = pose(roi,bboxes=[[8,6,184,252],[0,0,192,256]])
    xy_mean = xy.mean(0)
    confidence = score.min(0)*(np.linalg.norm(xy[1]-xy[0],axis=1)<14.)
    if np.linalg.norm(xy_mean[0]-[96,39])>19 or confidence[0]<.29:
        return None
    source = cv2.transform(xy_mean[None],cv2.invertAffineTransform(mat))[0]
    h,w = image.shape[:2]
    confidence *= (source[:,0]>=0)&(source[:,1]>=0)&(source[:,0]<w)&(source[:,1]<h)
    return np.c_[source,confidence]


def _read(cap, native_first, f):
    cap.set(cv2.CAP_PROP_POS_FRAMES,native_first+int(f))
    ok,img = cap.read()
    return cv2.LUT(img,LIFT) if ok else None


def terminal_portrait(cap, native_first, track, entry, entry_anchor, fps, bridge=None):
    """Corroborate a drifting warm patch with a visible face on both sides of a handover."""
    try:from .previs_short_face import _follow
    except ImportError:from previs_short_face import _follow
    end = track[-1][0]
    distance = entry-end
    if not 0 < distance <= .45*fps or not MODEL.is_file() or not hasattr(cv2,'FaceDetectorYN'):
        return []
    model = _face_detector()
    def detect(frame):
        image = _read(cap,native_first,frame)
        return (_detect(model,image) if image is not None else []), image
    arrivals,_ = detect(entry)
    arrivals = [p for p in arrivals if p[5]>=.65 and np.linalg.norm(p[:2]-entry_anchor)<.58*p[2]]
    if len(arrivals)!=1:
        return []
    arrival = arrivals[0]
    faces, image = detect(end)
    # At a busy transition, a plausible face alone does not identify the previous performer.
    faces = [p for p in faces if p[5]>=.63 and .62<p[2]/arrival[2]<1.6
             and np.linalg.norm(p[:2]-arrival[:2])<max(p[2],arrival[2])*(.60+.26*distance)]
    if len(faces)!=1:
        return []
    face = faces[0][:4]
    actual = [(end,face.copy())]
    before = cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
    for frame in range(end-1,max(track[0][0]-1,end-round(.46*fps)),-1):
        im = _read(cap,native_first,frame)
        if im is None:break
        after = cv2.cvtColor(im,cv2.COLOR_BGR2GRAY)
        face = _follow(before,after,face)
        if face is None:break
        actual.append((frame,face.copy()))
        before = after
    actual.reverse()
    centers = dict(track)
    agrees = sum(f in centers and np.linalg.norm(p[:2]-centers[f][:2])<.52*p[2] for f,p in actual)
    if len(actual)<max(4,.14*fps) or agrees<2:
        return []
    if bridge is not None and distance>1:
        # Only fill the bearing of an existing body hold if the two detected faces
        # also bound a short, visually continuous path. Do not extend visibility.
        anchors = {end:actual[-1][1][:4],entry:arrival[:4]}
        gray = {}
        for f in range(end,entry+1):
            frame = _read(cap,native_first,f)
            if frame is None:return actual
            gray[f] = cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
            if f not in anchors:
                along = (f-end)/distance
                expected = (1-along)*anchors[end]+along*anchors[entry]
                hits = [p for p in _detect(model,frame) if p[5]>=.63 and .67<p[2]/expected[2]<1.5
                        and np.linalg.norm(p[:2]-expected[:2])<.70*expected[2]]
                if len(hits)>1:return actual
                if hits:anchors[f]=hits[0][:4]
        for seed in tuple(sorted(anchors)):
            for step in (-1,1):
                f = seed
                while end<f+step<entry and f+step not in anchors:
                    pose = _follow(gray[f],gray[f+step],anchors[f])
                    if pose is None:break
                    f += step
                    anchors[f] = pose
        ticks = np.array(sorted(anchors))
        vals = np.asarray([anchors[f][:3] for f in ticks])
        gap = np.diff(ticks)
        speed = np.linalg.norm(np.diff(vals[:,:2],axis=0),axis=1)/gap
        if (gap.max() <= max(2,round(.14*fps)) and np.all(speed<.65*np.minimum(vals[1:,2],vals[:-1,2]))):
            vals[:,2] *= 1.09
            fs = np.arange(end,entry+1)
            bridge.update(first=int(end),entry=int(entry),observed=ticks.tolist(),
                          framing=np.stack([np.interp(fs,ticks,col) for col in vals.T],axis=1).tolist())
    return actual


def _extend(cap, track, native_first, a, b, fps):
    """Verify short entries and exits by tracking face texture in the real adjoining frame."""
    try:from . import previs_short_face
    except ImportError:import previs_short_face
    for start,bound,step in ((0,a,-1),(-1,b-1,1)):
        f,face = track[start]
        im = _read(cap,native_first,f)
        if im is None:continue
        gray = cv2.cvtColor(im,cv2.COLOR_BGR2GRAY)
        for _ in range(max(1,round(.16*fps))):
            if f==bound:break
            f += step
            im = _read(cap,native_first,f)
            if im is None:break
            nxt = cv2.cvtColor(im,cv2.COLOR_BGR2GRAY)
            flow = previs_short_face._follow(gray,nxt,face[:4])
            if flow is None:break
            face = np.r_[flow,face[4],0.]
            if step<0:track.insert(0,(f,face))
            else:track.append((f,face))
            gray = nxt


def _edge_companions(cap, first, begin, stop, pose, faces, fps, detector, cancel):
    """Recover separately detected torsos whose faces are cropped above a wide frame."""
    im = _read(cap,first,begin)
    if im is None:return []
    h,w = im.shape[:2]
    if w/h<2.65 or not any(p[1]<.42*p[2] for _,p in faces):return []
    boxes = detector().predict(im,imgsz=640,conf=.52,classes=[0],device='cpu',verbose=False)[0].boxes
    recovered = []
    for box in boxes.xyxy.cpu().numpy():
        x,y,X,Y = box
        width = X-x
        if not (y<.07*h and .27*h<width<1.3*h and Y>.55*h
                and all(not x-.18*width<p[0]<X+.18*width for f,p in faces)):
            continue
        center = .5*(x+X)
        span = max(Y-y,.94*h)
        prev = prev_joints = None
        samples,track = [],[]
        for f in range(begin,stop):
            cancel()
            img = _read(cap,first,f)
            if img is None:break
            gray = cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)
            if prev_joints is not None:
                pts = prev_joints[prev_joints[:,2]>.28,:2].astype(np.float32)
                if len(pts)>=3:
                    nxt,ok,_ = cv2.calcOpticalFlowPyrLK(prev,gray,pts[:,None,:],None)
                    if ok is not None and ok.sum()>=3:
                        delta = (nxt[:,0]-pts)[ok[:,0]>0]
                        center += np.clip(np.median(delta[:,0]),-.35*width,.35*width)
            scale = 167./max(span,.94*width)
            mat = np.array([[scale,0,96-center*scale],[0,scale,124-.4*span*scale]])
            roi = cv2.warpAffine(img,mat,(192,256))
            pp,score = pose(roi,bboxes=[[7,5,185,250],[0,0,192,256]])
            points = cv2.transform(pp.mean(0)[None],cv2.invertAffineTransform(mat))[0]
            conf = score.min(0)*(np.linalg.norm(pp[1]-pp[0],axis=1)<15)
            conf *= (points[:,0]>0)&(points[:,0]<w)&(points[:,1]>0)&(points[:,1]<h)
            kp = np.c_[points,conf]
            prev,prev_joints = gray,kp
            shoulders,hips = points[5:7].mean(0),points[11:13].mean(0)
            across = np.linalg.norm(points[5]-points[6])
            if (min(conf[5:7])>.26 and .28*width<across<1.15*width
                    and abs(shoulders[0]-center)<.65*width):
                d = .61*across
                axis = hips-shoulders
                if axis[1]>.48*d:
                    face = shoulders-axis/max(1.,np.linalg.norm(axis))*.9*d
                    if conf[0]>.39 and points[0,1]>.4*d:
                        face = .50*face+.50*(points[0]-[0,.18*d])
                    track.append([f,[float(face[0]),float(face[1]),float(d),0.,0.,0.]])
                    samples.append([f,kp.tolist()])
            if (not track and f-begin>=.14*fps) or (track and f-track[-1][0]>.16*fps):break
        if (len(track)>=max(5,.28*fps) and track[0][0]<=begin+1 and
                sum(max(np.asarray(k)[11:13,2])>.38 for f,k in samples)>=3):
            recovered.append(dict(track=track,samples=samples,edge_body=True))
    return recovered


def _measure(cap, first, free, cuts, fps, checkpoint, cancel, *, original_source=True):
    from rtmlib import RTMPose
    from scipy.ndimage import label
    model = _face_detector()
    accepted = []
    pose = None
    body_detector = None
    def detector():
        nonlocal body_detector
        if body_detector is None:
            from ultralytics import YOLO
            body_detector = YOLO(str(checkpoint.parents[1]/'yolo/yolov8x.pt'))
        return body_detector
    for low,high in zip([0,*cuts],[*cuts,len(free)]):
        parts,nparts = label(free[low:high])
        for j in range(1,nparts+1):
            ff = np.flatnonzero(parts==j)+low
            if len(ff)<3:continue
            a,b = int(ff[0]),int(ff[-1]+1)
            tracks=[]
            cap.set(cv2.CAP_PROP_POS_FRAMES,first+a)
            for f in range(a,b):
                cancel()
                ok,img = cap.read()
                if not ok:break
                _link(tracks,f,_detect(model,cv2.LUT(img,LIFT)),max(2,round(.23*fps)))
            for track in tracks:
                strong = [f for f,p in track if p[-1]>=.77]
                needed=max(3,round(.14*fps))
                def supported(rows):
                    return (len(rows)>=needed and sum(p[-1]>=.77 for _,p in rows)>=needed
                            and len(rows)>=.51*(rows[-1][0]-rows[0][0]+1)
                            and np.percentile([p[-1] for _,p in rows],60)>=.77)
                supplemented=False
                if not supported(track):
                    if not original_source or len(track)<needed:continue
                    try:from . import previs_dim_source_evidence
                    except ImportError:import previs_dim_source_evidence
                    track=previs_dim_source_evidence.confirm_face(cap,first,track,model,_detect,LIFT,fps,cancel)
                    if not supported(track):continue
                    strong=[f for f,p in track if p[-1]>=.77]
                    supplemented=True
                if pose is None:pose = RTMPose(str(checkpoint),device='cpu')
                samples = []
                stride = 1 if len(track)<=.38*fps else max(1,round(.13*fps))
                for f,p in track[::stride]:
                    cancel()
                    im = _read(cap,first,f)
                    body = _sample_body(im,p,pose) if im is not None else None
                    if body is not None:samples.append((f,body))
                # The same face must also lie at a native pose-model head in at least
                # two separate images. Single-frame signals and printed scenery fail.
                if (len(samples)<2 or not any(np.max(kp[[5,6],2])>=.33 for f,kp in samples)):
                    continue
                original = [_read(cap,first,f) for f in (strong[0],strong[len(strong)//2],strong[-1])]
                if any(im is None for im in original) or all(np.array_equal(original[0],im) for im in original[1:]):
                    continue
                if not supplemented:_extend(cap,track,first,a,b,fps)
                accepted.append(dict(track=[[int(f),p.tolist()] for f,p in track],
                                     samples=[[int(f),kp.tolist()] for f,kp in samples]))
                # A wide crop can retain a companion's entire torso despite
                # clipping the eyes. Require a separate person box and measured
                # shoulders and hips over time before inserting that rig.
                if not supplemented and (checkpoint.parents[1]/'yolo/yolov8x.pt').is_file():
                    accepted.extend(_edge_companions(cap,first,track[0][0],b,pose,track,fps,detector,cancel))
    distinct = []
    # The body pass and the adjacent face pass can see the same performer
    # when they enter a little farther into frame. Keep the measured face.
    for item in sorted(accepted,key=lambda r:(bool(r.get('edge_body')),-len(r['track']))):
        if item.get('edge_body'):
            rows = dict(item['track'])
            duplicate = False
            for old in distinct:
                other = dict(old['track'])
                overlap = sorted(rows.keys()&other.keys())
                if len(overlap)<2:continue
                delta = [np.linalg.norm(np.subtract(rows[f][:2],other[f][:2]))/
                         max(1.,min(rows[f][2],other[f][2])) for f in overlap]
                if np.median(delta)<.78:
                    duplicate = True
                    break
            if duplicate:continue
        distinct.append(item)
    return distinct


def _bake(out, item, ordinal, color, bodies, cameras, Ks, fps):
    from scipy.ndimage import gaussian_filter1d,median_filter
    from scipy.spatial.transform import Rotation
    try:from . import previs_geometry as geom,previs_portrait_framing as framing
    except ImportError:import previs_geometry as geom,previs_portrait_framing as framing
    tick = np.array([f for f,p in item['track']])
    obs = np.array([p for f,p in item['track']])
    bodies2d = [(f,np.asarray(kp)) for f,kp in item['samples']]
    ix = np.arange(tick[0],tick[-1]+1)
    shape = np.stack([np.interp(ix,tick,col) for col in obs.T],axis=1)
    shape[:,:5] = gaussian_filter1d(shape[:,:5],max(.48,.024*fps),axis=0,mode='nearest')
    shape[:,2] = median_filter(shape[:,2],size=3,mode='nearest')*1.09
    rest = bodies['joints'][0]@geom.MODEL_TO_BODY
    head = bodies['vertices'][0][[332,2800,6260,583,4071]]@geom.MODEL_TO_BODY
    camera_basis = cameras[ix,:3,:3]
    face_basis = camera_basis@Rotation.from_euler('zy',np.c_[-shape[:,3],shape[:,4]]).as_matrix()
    # If only shoulders are seen, keep the unobserved body low. The connected
    # neck compensates for body pitch so the face remains on its observed bearing.
    torso = np.mean([np.max(kp[11:13,2]) for _,kp in bodies2d])
    pitch = 0. if item.get('edge_body') else np.clip((.40-torso)/.16,0,1)*1.16
    lower = np.mean([np.max(kp[13:17,2]) for _,kp in bodies2d])
    centered = np.all(np.abs(shape[:,:2]-Ks[ix,:2,2])<Ks[ix,:2,2]*[.83,.70],axis=1)
    if torso<.25 and lower<.17 and centered.mean()>.8 and not item.get('edge_body'):
        # The lower torso and both legs are continuously lost even as the face
        # moves well inside the picture. Keep their projection behind the upper
        # silhouette and retain the observed head and arm directions independently.
        pitch = np.deg2rad(85.)
    basis = camera_basis@Rotation.from_euler('x',pitch).as_matrix()
    rot = np.repeat(basis[:,None],24,axis=1)
    rot[:,15] = face_basis
    for j,child in ((1,4),(2,5),(4,7),(5,8),(16,18),(17,19),(18,20),(19,21)):
        arm = j>=16
        direction = rest[child]-rest[j]
        neutral = np.array([np.sign(direction[0])*.19,-1.,.24]) if arm else direction/np.linalg.norm(direction)
        i,k = {1:(11,13),2:(12,14),4:(13,15),5:(14,16),16:(5,7),17:(6,8),18:(7,9),19:(8,10)}[j]
        measures = [(f,kp[k,:2]-kp[i,:2]) for f,kp in bodies2d if min(kp[i,2],kp[k,2])>.37]
        aim = np.einsum('tij,j->ti',basis,neutral)
        if measures:
            times = np.array([f for f,v in measures])
            heading = np.unwrap([np.arctan2(-v[1],v[0]) for _,v in measures])
            phi = gaussian_filter1d(np.interp(ix,times,heading),max(1.,fps*.05))
            near = np.abs(ix[:,None]-times).min(1)
            strength = np.clip(1-near/(.3*fps),0,1)
            measured = np.einsum('tij,tj->ti',camera_basis,np.c_[np.cos(phi),np.sin(phi),np.full(len(ix),.16)])
            aim = (1-strength[:,None])*aim + strength[:,None]*measured
        for row,target in enumerate(aim):
            local_target = basis[row].T@target
            turn = Rotation.align_vectors([local_target/np.linalg.norm(local_target)],[direction/np.linalg.norm(direction)])[0]
            rot[row,j] = basis[row]@turn.as_matrix()
    roots = framing.frame_roots(rot,rest,head.mean(0),np.ptp(head[:,0])*1.25,shape[:,:3],cameras[ix],Ks[ix])
    path = out/f'dim-face-{int(ix[0])}-{ordinal}.npz'
    np.savez_compressed(path,indices=ix,root_positions=roots,world_rotations=rot,portrait_framing=shape[:,:3])
    return dict(id=str(color),color_id=str(color),kind='BASE_1',schematic=True,dim_face=True,data=str(path),
                presence={'visible_range':[int(ix[0]),int(ix[-1])+1]},
                quality=dict(median_error_px=None,source_face_frames=int(np.sum(obs[:,-1]>0)),body_samples=len(bodies2d),
                             unobserved_frames=len(ix)-len(bodies2d),mode='source face and independently measured body; hidden pose approximate'))


def recover(folder, out, actors, bodies, cameras, Ks, fps, cancel, *, source, first):
    try:
        from . import people_low_light,previs_dim_camera
        from .runtime import runtime_root
        from .storage import read_json,atomic_json
    except ImportError:
        import people_low_light,previs_dim_camera
        from runtime import runtime_root
        from storage import read_json,atomic_json
    free = np.ones(len(cameras),bool)
    colors = []
    for actor in actors:
        with np.load(actor['data'],allow_pickle=False) as motion:ix = motion['indices']
        if len(ix):
            free[ix[0]:ix[-1]+1] = False
            colors.append((int(actor.get('color_id',actor['id'])),int(ix[0]),int(ix[-1])))
    if free.sum()<3 or not MODEL.is_file() or not hasattr(cv2,'FaceDetectorYN'):return []
    folder,out = Path(folder),Path(out)
    checkpoint = runtime_root()/'models/checkpoints/rtmpose/rtmpose-m.onnx'
    if not checkpoint.is_file():return []
    cap = cv2.VideoCapture(str(folder/'input.mp4'))
    try:
        if people_low_light.exposure(cap,len(free)) is None:return []
        media = folder/'input.mp4'
        native_first = 0
        if source:
            original = cv2.VideoCapture(str(source))
            if (original.isOpened() and original.get(7)>=first+len(free) and abs(original.get(5)-fps)<.02
                    and all(cap.get(k)==original.get(k) for k in (3,4))):
                cap.release()
                cap,media,native_first = original,Path(source),int(first)
            else:original.release()
        cuts = sorted(previs_dim_camera.inner_cuts(folder/'input.mp4'))
        stat = media.stat()
        sig = hashlib.sha256(repr((str(media.resolve()),stat.st_size,stat.st_mtime_ns,native_first,cuts,float(fps))).encode()+free.tobytes())
        cache = out/('dim-face-observations-v3-'+sig.hexdigest()[:20]+'.json')
        records = read_json(cache,None)
        if records is None:
            records = _measure(cap,native_first,free,cuts,fps,checkpoint,cancel,
                               original_source=bool(source and media==Path(source)))
            atomic_json(cache,records)
    finally:cap.release()
    result = []
    for item in sorted(records,key=lambda r:-len(r['track'])):
        a,b = item['track'][0][0],item['track'][-1][0]
        overlapping = {color for color,lo,hi in colors if a<=hi and b>=lo}
        nearest = sorted(colors,key=lambda c:min(abs(c[1]-b),abs(a-c[2])))
        color = next((c for c,_,_ in nearest if c not in overlapping),None)
        if color is None:color = next(i for i in range(1,len(colors)+2) if i not in overlapping)
        result.append(_bake(out,item,len(result),color,bodies,cameras,Ks,fps))
        colors.append((color,a,b))
    return result
