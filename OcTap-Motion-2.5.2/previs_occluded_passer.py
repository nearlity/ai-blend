"""Recover a selected standing performer seen again behind independently solved seated profiles."""

import json
from pathlib import Path

import cv2
import numpy as np

try:
    from .previs_identity import similarity
    from .previs_reverse_profiles import folder
except ImportError:
    from previs_identity import similarity
    from previs_reverse_profiles import folder


def _read(path):
    try:
        return json.loads(path.read_text("utf8"))
    except (OSError, ValueError):
        return {}


def _bounds(track):
    if len(track.get("runs", [])) != 1:
        return None
    row = track["runs"][0]
    bounds = np.asarray(row.get("boxes", []), dtype=float)
    if bounds.ndim != 2 or bounds.shape[1] < 4:
        return None
    bounds = bounds[:, :4]
    observed = np.asarray(row.get("observed", [True]*len(bounds)), dtype=bool)
    if len(bounds) < 8 or len(bounds) != len(observed) or observed.mean() < .65:
        return None
    return row["first"], bounds, observed


def _overlaps(actor, indices):
    with np.load(actor["data"], allow_pickle=False) as solved:
        return bool(np.intersect1d(solved["indices"], indices).size)


def _edge_tracks(shot, size, fps):
    part = folder(shot)
    rows = _read(part / "people-detections.json")
    info = _read(part / "people.json")
    if not isinstance(rows, list) or not rows or not info.get("fps") or not all(info.get(k) for k in ("width","height")):
        return []
    w, h = size
    scale = np.tile(np.array(size) / [info["width"], info["height"]], 2)
    grouped = {}
    for tick, detections in enumerate(rows):
        for row in detections:
            grouped.setdefault(str(row["id"]), []).append((tick, np.asarray(row["box"]) * scale))
    result = []
    for sid, sequence in grouped.items():
        ticks, boxes = zip(*sequence)
        box = np.asarray(boxes)
        if len(box) < .6 * len(rows) or ticks[0] > .35 * info["fps"] or len(rows)-1-ticks[-1] > .35 * info["fps"]:
            continue
        side = 1 if np.median(box[:, 0]) > np.median(w - box[:, 2]) else -1
        gap = w-box[:, 2] if side == 1 else box[:, 0]
        extent = (box[:, 2]-box[:, 0])/w
        good = (gap < .035*w) & (box[:, 3] > .91*h) & (box[:, 1] < .5*h) & (extent > .16) & (extent < .56)
        if good.mean() >= .75:
            result.append((sid, side, np.array(ticks)*fps/info["fps"], box))
    return result


def _source_layers(shot, fps, detector, cancel):
    try:
        from . import previs_dim_faces
    except ImportError:
        import previs_dim_faces
    part = folder(shot)
    archive = part/"da3-raw.npz"
    if not archive.is_file():
        return []
    cap = cv2.VideoCapture(str(part/"input.mp4"))
    result = []
    try:
        rate = cap.get(cv2.CAP_PROP_FPS)
        if rate <= 0:
            return []
        with np.load(archive, allow_pickle=False) as raw:
            for idx, depth in zip(raw["indices"], raw["depth"]):
                cancel()
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
                ok, image = cap.read()
                if not ok:
                    return []
                faces = previs_dim_faces._detect(detector, image, include_eyes=True)
                result.append((round(float(idx)*fps/rate), depth.astype("f4"), faces, image.shape[1::-1]))
    finally:
        cap.release()
    return result


def _edge_head(box, depth, size, side):
    # Measure the cropped silhouette on its side of the frame. Relative depth need
    # not place hair in front of skin; require separation from its own background.
    width, height = size
    h, w = depth.shape
    if side < 0:
        depth = depth[:, ::-1]
        box = np.array([width-box[2], box[1], width-box[0], box[3]])
    l, t, r, b = box * [w/width, h/height, w/width, h/height]
    bw, bh = r-l, b-t
    def patch(x, y):
        a = int(np.clip(x, 2, w-3))
        b = int(np.clip(y, 2, h-3))
        return float(np.median(depth[b-2:b+3, a-2:a+3]))
    foreground = patch(l+.68*bw, t+.43*bh)
    if t > .09*h:
        background = patch(l+.58*bw, t-.12*bh)
    else:
        background = patch(l-.06*bw, .15*h)
    gap = abs(background-foreground)
    if gap < .12*max(.01, foreground):
        return None
    yy, xx = np.indices(depth.shape)
    mask = ((abs(depth-foreground) <= max(.06*foreground,.5*gap)) &
            (xx > l-.04*bw) & (yy >= max(0,t-.15*bh))).astype("uint8")
    _, components = cv2.connectedComponents(mask)
    component = components[int(np.clip(t+.43*bh,0,h-1)),int(np.clip(l+.68*bw,0,w-1))]
    if not component:
        return None
    region = components == component
    edges = []
    for row in region[int(t+.20*bh):int(t+.57*bh)]:
        x = np.flatnonzero(row)
        if len(x) > .08*w:
            edges.append((x[0], x[-1]))
    if len(edges) < .13*bh:
        return None
    left, right = np.median(edges, axis=0)
    cx = (left+right)*.5
    top = np.flatnonzero(region[:,int(cx)])
    if not len(top):
        return None
    span = (right-left)*width/w
    if not .12*width < span < .56*width:
        return None
    x = cx*width/w
    y = top[0]*height/h + (.28 if top[0]<.025*h else .50)*span
    return [x if side>0 else width-x, y, span]


def _series(ticks, values, count):
    return np.column_stack([np.interp(np.arange(count), ticks, col) for col in np.asarray(values).T])


def _back_observations(entry, layers, size, count, texture=None):
    _, side, at, boxes = entry
    width, height = size
    ticks, heads = [], []
    for k, depth, faces, src_size in layers:
        if not 0<=k<count:continue
        pos = np.array([np.interp(k, at, col) for col in boxes.T])
        head = _edge_head(pos,depth,size,side)
        if head is None:
            continue
        # Another well-resolved face across the foreground silhouette and no
        # frontal face inside the edge region distinguish an over-shoulder view.
        face_x = [(f[0]/src_size[0]*width, f[2]/src_size[0]*width) for f in faces]
        if not any(side*(head[0]-x) > .45*head[2]+.14*diameter and diameter>.065*width for x,diameter in face_x):
            continue
        if any(abs(x-head[0]) < .38*head[2] and diameter>.095*width for x,diameter in face_x):
            continue
        ticks.append(k)
        heads.append(head)
    if len(ticks)<max(3,.6*len(layers)) or ticks[0]>.26*count or ticks[-1]<.75*(count-1):
        if not texture or not ticks or not layers:
            return None
        shot,fps,cancel=texture
        # On alternating cameras a neighbouring exposure can supply the depth
        # contour; follow real hair texture in this cut to verify every missing exposure.
        if count>4*fps or sum(any(side*(f[0]/sz[0]-.5)<0 and f[2]>.09*sz[0] for f in faces)
                                for _,_,faces,sz in layers)<.7*len(layers):
            return None
        try:from .previs_short_face import _follow
        except ImportError:from previs_short_face import _follow
        cap=cv2.VideoCapture(str(folder(shot)/'input.mp4'))
        sequence=[]
        try:
            if abs(cap.get(cv2.CAP_PROP_FPS)-fps)>.02:return None
            scale=min(1.,480/width)
            for _ in range(count):
                cancel()
                ok,im=cap.read()
                if not ok:return None
                sequence.append(cv2.resize(cv2.cvtColor(im,cv2.COLOR_BGR2GRAY),
                    (round(width*scale),round(height*scale)),interpolation=cv2.INTER_AREA))
        finally:cap.release()
        seed=ticks[len(ticks)//2]
        measured={k:np.asarray(head)*scale for k,head in zip(ticks,heads)}
        for step in (-1,1):
            prev=measured[seed]
            for k in range(seed+step,-1 if step<0 else count,step):
                cancel()
                fit=_follow(sequence[k-step],sequence[k],np.r_[prev,0.])
                if fit is None:return None
                if k in measured and np.linalg.norm(fit[:2]-measured[k][:2])>.20*prev[2]:return None
                prev=measured.setdefault(k,fit[:3])
                bx=np.array([np.interp(k,at,col) for col in boxes.T])*scale
                if prev[0]<bx[0]-.1*prev[2] or prev[0]>bx[2]+.1*prev[2]:return None
        return np.array([measured[k]/scale for k in range(count)])
    from scipy.ndimage import median_filter
    heads=np.asarray(heads); ticks=np.asarray(ticks)
    typical=median_filter(heads[:,2],size=5,mode="mirror")
    reliable=heads[:,2]<1.32*typical
    if reliable.sum()<3:
        return None
    return _series(ticks[reliable],heads[reliable],count)


def _reverse_layers(layers, size, edge, count):
    """Sample the visible head and the separate sleeve on the opposite edge of a countershot."""
    width, height = size
    heads, strokes, ticks, faces = [], [], [], []
    for k, z, detected, src_size in layers:
        frontal = [f for f in detected if f[2]>.16*src_size[0] and
                   edge*(f[0]/src_size[0]-.5)<.04]
        if len(frontal)==1:
            f = frontal[0]
            faces.append((k, np.array([f[0]/src_size[0], f[1]/src_size[1], f[3], f[4]])))
    if len(faces)<max(3,.45*len(layers)) or faces[0][0]>.15*count:
        return None
    times, values = zip(*faces)
    face = _series(times,values,count)
    for k, z, _, _ in layers:
        h,w = z.shape
        if k>=count:
            continue
        fx, fy, roll, yaw = face[k]
        if edge<0:
            z=z[:,::-1];fx=1-fx
        xx,yy=np.meshgrid((np.arange(w)+.5)/w,(np.arange(h)+.5)/h)
        def median_in(mask):
            return float(np.median(z[mask]))
        near=median_in((abs(xx-fx)<.045)&(abs(yy-np.clip(fy,.15,.65))<.045))
        sleeve=median_in((xx>.91)&(xx<.98)&(yy>.32)&(yy<.56))
        far=float(np.percentile(z[(xx>.50)&(xx<.88)&(yy<.38)],85))
        if not near*1.20<sleeve<far*.85:
            continue
        mask=((z < near+.33*(far-near)) & (xx<.72)).astype('uint8')
        n,lab,st,_=cv2.connectedComponentsWithStats(mask)
        seed=lab[min(h-1,max(0,int(fy*h))),min(w-1,max(0,int(fx*w)))]
        if not seed:
            continue
        head=lab==seed
        # A cropped skull's horizontal extent comes from multiple rows above
        # the collar. Only use the source width, never the combined person box.
        sides=[]
        for row in head[int(.16*h):int(.60*h)]:
            x=np.flatnonzero(row)
            if len(x)>.16*w:
                sides.append((x[0],x[-1]))
        if len(sides)<.25*h:
            continue
        left,right=np.median(sides,axis=0)/w
        if not .22<right-left<.72:
            continue
        # Observe the actual visible sleeve boundary and width on both halves.
        arm=(z<(sleeve+far)*.5) & ~head & (xx>.44)
        n,lab,stats,_=cv2.connectedComponentsWithStats(arm.astype('uint8'))
        candidates=[i for i in range(1,n) if stats[i,0]+stats[i,2]>=w-2 and stats[i,4]>.075*w*h]
        if not candidates:
            continue
        arm=lab==max(candidates,key=lambda i:stats[i,4])
        cols=[];thickness=[]
        for x in np.arange(round(.47*w),w-2,max(1,w//55)):
            ys=np.flatnonzero(arm[:,x])
            if len(ys)>.09*h:
                cols.append((x*width/w, np.median(ys)*height/h))
                thickness.append((ys[-1]-ys[0])*height/h)
        if len(cols)<8:
            continue
        centerline=np.asarray(cols)
        dx,dy=centerline[0]-centerline[-1]
        length=np.hypot(dx,dy)
        if length<.22*width:
            continue
        wrist=centerline[0]
        elbow=centerline[len(centerline)//2]
        boundary=np.flatnonzero(arm[:max(1,round(.025*h))].any(0))
        if len(boundary)>=max(2,.025*w) and np.median(boundary)*width/w>elbow[0]:
            upper_end=np.array([np.median(boundary)*width/w,0.])
        else:
            upper_end=centerline[-1]
        upper=elbow-upper_end
        upper/=max(np.linalg.norm(upper),1e-6)
        fore=wrist-elbow
        fore/=max(np.linalg.norm(fore),1e-6)
        span=(right-left)*width
        mask_y=np.flatnonzero(head[:,min(w-1,int((right+left)*.5*w))])
        if not len(mask_y):
            continue
        cy=(mask_y[0]+mask_y[-1])*.5/h*height
        cx=(left+right)*.5*width
        heads.append([cx if edge>0 else width-cx, cy, span, roll, yaw])
        strokes.append([wrist[0] if edge>0 else width-wrist[0],wrist[1],edge*fore[0],fore[1],
                        np.median(thickness)*abs(dx)/length,edge*upper[0],upper[1]])
        ticks.append(k)
    if len(ticks)<max(4,.72*len(layers)) or ticks[0]!=0 or ticks[-1]<count-2:
        return None
    return _series(ticks,heads,count), _series(ticks,strokes,count)


def recover_countershot(data, output, cancel, context_shots=None):
    """Recover a cropped actor only with independent evidence on both sides of a cut."""
    try:
        from . import previs_dim_faces
        from .previs_crop_continuity import write_extension
    except ImportError:
        import previs_dim_faces
        from previs_crop_continuity import write_extension
    if data.get("motion_profile")!="SIMPLIFIED" or data.get("block_model") not in ('REFERENCE','RIGIFY'):
        return
    active={str(s["id"]):s for s in data["shots"]}
    shots=[active.get(str(s["id"]),s) for s in (context_shots or data["shots"])]
    size=data["width"],data["height"]; fps=data["fps"];detector=None
    for before,mid,after in zip(shots,shots[1:],shots[2:]):
        if not any(str(s['id']) in active for s in (before,mid,after)) or before['end']!=mid['first'] or mid['end']!=after['first']:
            continue
        bookends=[{str(a['id']) for a in s['actors'] if not a.get('support') and not a.get('schematic')}
                  for s in (before,after)]
        if len(bookends[0])!=2 or bookends[0]!=bookends[1] or len(mid['actors'])<2:
            continue
        edges=[_edge_tracks(s,size,fps) for s in (before,mid,after)]
        if any(len(group)!=1 for group in edges):
            continue
        left,middle,right=[group[0] for group in edges]
        if left[1]!=right[1] or left[1]==middle[1]:
            continue
        def cropped(s,raw_id):
            return [a for a in s['actors'] if a.get('source_person_ids')==[raw_id] and not a.get('schematic')]
        prior,current,following=[cropped(s,edge[0]) for s,edge in zip((before,mid,after),(left,middle,right))]
        if not (len(prior)==len(current)==len(following)==1) or prior[0]['id']!=following[0]['id']:
            continue
        if not any(a['id']==prior[0]['id'] for a in mid['actors'] if a is not current[0]):
            continue
        for shot,individual,entry in zip((before,mid,after),(prior[0],current[0],following[0]),(left,middle,right)):
            if str(shot['id']) not in active or individual.get('edge_framing'):continue
            pose=folder(shot)/('person-'+entry[0]+'-source-pose.npz')
            if not pose.is_file():continue
            with np.load(pose,allow_pickle=False) as track:
                if 'keypoints' not in track:continue
                wrists=track['keypoints'][:,9:11]
            if (wrists.ndim!=3 or wrists.shape[2]<3 or not len(wrists) or
                    ((wrists[:,:,2]>.5)&(wrists[:,:,1]<.92*size[1])).any()):continue
            if detector is None:detector=previs_dim_faces._face_detector()
            samples=_back_observations(entry,_source_layers(shot,fps,detector,cancel),size,shot['end']-shot['first'],
                                       texture=(shot,fps,cancel))
            if samples is not None:
                individual['edge_framing']=dict(kind='back',side=-entry[1],samples=samples.round(3).tolist())
    for previous, current in zip(shots, shots[1:]):
        write_back=str(previous["id"]) in active
        write_reverse=str(current["id"]) in active
        if not (write_back or write_reverse):
            continue
        back_cast=[a for a in previous["actors"] if not (a.get("schematic") and a.get("edge_framing",{}).get("kind")=="back")]
        if previous["end"]!=current["first"] or len(back_cast)!=1 or len(current["actors"])!=2:
            continue
        main=back_cast[0]
        write_back=write_back and len(back_cast)==len(previous["actors"])
        write_reverse=write_reverse and not any(a.get("edge_framing") for a in current["actors"])
        if not (write_back or write_reverse):
            continue
        same=[a for a in current["actors"] if a["id"]==main["id"]]
        if len(same)!=1 or any(a.get("schematic") or a.get("support") for a in [main,*current["actors"]]):
            continue
        partner=next(a for a in current["actors"] if a is not same[0])
        back_count=previous["end"]-previous["first"]; count=current["end"]-current["first"]
        if min(count,back_count)<.8*fps or main.get("edge_framing"):
            continue
        edges=[row for row in _edge_tracks(previous,size,fps) if row[0] not in main.get("source_person_ids",[])]
        if len(edges)!=1:
            continue
        sid,edge,_,_=edges[0]
        if detector is None:
            detector=previs_dim_faces._face_detector()
        backs=_back_observations(edges[0],_source_layers(previous,fps,detector,cancel),size,back_count)
        if backs is None:
            continue
        reverse=_reverse_layers(_source_layers(current,fps,detector,cancel),size,edge,count)
        if reverse is None:
            continue
        frontal,stroke=reverse
        source_ids=main.get("source_person_ids",[])
        if len(source_ids)!=1:
            continue
        pose_path=folder(previous)/("person-"+source_ids[0]+"-source-pose.npz")
        if not pose_path.is_file():
            continue
        with np.load(pose_path,allow_pickle=False) as obs:
            hands=obs["keypoints"][-max(6,round(.65*fps)):,9:11]
        if hands.ndim!=3 or hands.shape[2]<3:
            continue
        available=hands[:,:,2]>.55
        hand_toward=np.where(available,edge*hands[:,:,0],np.nan)
        if not available.any(axis=0).all():
            continue
        which=int(np.argmax(np.nanmedian(hand_toward,axis=0)))
        if available[:,which].mean()<.5 or abs(np.diff(np.nanmedian(hand_toward,axis=0))[0])<.08*size[0]:
            continue
        with np.load(partner["data"],allow_pickle=False) as donor:
            ix=donor["indices"]
            if not len(ix) or ix[0]!=0 or np.any(np.diff(ix)!=1) or count-1-ix[-1]>.55*fps:
                continue
            last=int(ix[-1])
        with np.load(previous["camera"],allow_pickle=False) as archive:
            cams=archive["camera_to_world"][:back_count]
        if len(cams)!=back_count:
            continue
        if write_reverse and last<count-1:
            tail=np.arange(last,count)
            bounds=[[float(x-d/2),float(y-d/2),float(x+d/2),float(y+d/2)] for x,y,d in frontal[tail,:3]]
            partner["countershot_source"]=dict(data=partner["data"],presence=partner.get("presence",{}).copy())
            write_extension(partner,current,output,[(tail,frontal[tail,:2],bounds)],[0,last+1],"countershot_outline")
        if write_reverse:
            partner["edge_framing"]=dict(kind="face",samples=frontal.round(3).tolist())
            same[0]["edge_framing"]=dict(kind="sleeve",stroke=stroke.round(3).tolist(),first=0,
                                        side=("left","right")[which],torso_edge=("right" if edge>0 else "left"))
        if not write_back:
            continue
        dest=Path(output)/("shot-"+str(previous["id"]))/"edge-shoulder.npz"
        dest.parent.mkdir(exist_ok=True,parents=True)
        np.savez_compressed(dest,indices=np.arange(back_count),world_rotations=np.repeat(cams[:,None,:3,:3],24,axis=1),
                            root_positions=cams[:,:3,3]-2*cams[:,:3,2])
        previous.setdefault("framing_actor_count",len(previous["actors"]))
        previous["actors"].append(dict(id=partner["id"],color_id=partner.get("color_id",partner["id"]),kind=partner["kind"],
            data=str(dest),raw=str(folder(previous)/"people-detections.json"),source_person_ids=[sid],
            schematic=True,complete_partial=True,quality={"mode":"visible cropped back; unseen posture inferred"},
            edge_framing=dict(kind="back",side=-edge,samples=backs.round(3).tolist())))


def _opponent_color(image):
    b, g, r = image.astype(float).transpose(2, 0, 1)
    return np.stack(((r+g+b)/3, g-r, g-b), axis=-1)


def _prefix(video, frame, box, profiles, fps, cancel):
    """Trace the visible coat towards the previous occlusion, excluding the foreground head and torso."""
    cap = cv2.VideoCapture(str(video))
    frames = []
    first = max(0, frame-round(.9*fps))
    try:
        if frame < 0 or not cap.isOpened():
            return []
        cap.set(cv2.CAP_PROP_POS_FRAMES, first)
        for _ in range(first, frame+1):
            cancel()
            ok, im = cap.read()
            if not ok:
                return []
            h, w = im.shape[:2]
            scale = min(1., 640/w)
            frames.append(cv2.resize(im, (round(w*scale), round(h*scale)), interpolation=cv2.INTER_AREA))
    finally:
        cap.release()
    h, w = frames[0].shape[:2]
    left, _, right, _ = np.rint(box*scale).astype(int)
    span = right-left
    center = (left+right)*.5
    yy, xx = np.mgrid[round(.02*h):round(.48*h), :w]
    ref = _opponent_color(frames[-1])[round(.09*h):round(.47*h), round(left+.3*span):round(right-.3*span)]
    if not ref.size:
        return []
    color = np.median(ref, axis=(0, 1))
    prev, velocity, history = center, 0., []
    for i, im in enumerate(reversed(frames)):
        colors = _opponent_color(im)[round(.02*h):round(.48*h)]
        mask = (np.abs(colors-color) < [max(20, .7*color[0]), 4.8, 6]).all(2) & (colors[:, :, 0] > 5)
        occluders=[]
        for record in profiles:
            at = np.array(record["indices"])+record["start"]
            if not at[0] <= frame-i <= at[-1]:
                continue
            x, y, head, cx, _ = [np.interp(frame-i, at, col)*scale for col in np.asarray(record["samples"]).T]
            occluders.append((x,head))
            mask &= ((xx-x)**2/(.46*head)**2+(yy-y)**2/(.64*head)**2 > 1)
            mask &= (yy < y+.42*head) | (abs(xx-cx) > .87*head)
        density = np.convolve(mask.mean(0), np.ones(5)/5, mode="same")
        active = (density > .16) & (np.abs(np.arange(w)-prev) < .98*span)
        closed = cv2.morphologyEx(active.astype("uint8")[None], cv2.MORPH_CLOSE, np.ones((1, 7), "uint8"))[0]
        edges = np.diff(np.r_[0, closed, 0].astype(int))
        choices = []
        for a, b in zip(np.flatnonzero(edges==1), np.flatnonzero(edges==-1)):
            mid = (a+b)*.5
            if .07*span < b-a < 1.5*span and (i or left < mid < right):
                choices.append((abs(mid-prev-velocity)-.30*(b-a), a, b))
        if not choices and history and occluders:
            # A collar-sized sliver can remain above a seated forehead after the
            # tall-column garment detector has lost most of the coat.
            upper=mask[:max(1,round(.19*h))].mean(0)
            edge=np.diff(np.r_[0,(np.convolve(upper,np.ones(3)/3,mode="same")>.21),0].astype(int))
            prior_edges=np.array(history[-1][2:])*scale
            for a,b in zip(np.flatnonzero(edge==1),np.flatnonzero(edge==-1)):
                if not .045*span<b-a<.65*span or min(abs(.5*(a+b)-x) for x,_ in occluders)>.9*span:
                    continue
                residual=abs(.5*(a+b)-np.mean(prior_edges))
                if residual<max(7,.14*span):
                    choices.append((residual,a,b))
        if not choices:
            break
        _, a, b = min(choices)
        mid = (a+b)*.5
        if i == 0:
            initial, offset = b-a, center-mid
            other = np.r_[density[max(0,left-span):left], density[right:min(w,right+span)]]
            if initial < .38*span or not len(other) or density[a:b].mean() < max(.30, 4.0*other.mean()):
                return []
        elif abs(mid+offset-prev) > max(22, .32*span):
            break
        x = mid+offset
        if b-a < .65*initial:
            centers=(a+.5*initial+offset,b-.5*initial+offset)
            nearby=[(abs(fx-mid),fx) for fx,head in occluders if abs(fx-mid)<.85*head+.6*initial]
            # The hidden part lies toward the overlapping seated actor. Moving
            # the entire body into the exposed sliver reverses the occlusion.
            anchor=min(nearby)[1] if nearby else prev+velocity
            x=min(centers,key=lambda v:abs(v-anchor))
        velocity, prev = .5*velocity+.5*(x-prev), x
        history.append((frame-i, x/scale, a/scale, b/scale))
    return history


def refine(data, output, cancel, context_shots=None):
    shots = {s["id"]: s for s in (context_shots or [])}
    shots.update({s["id"]: s for s in data["shots"]})
    if not shots or data.get("people_focus") != "KEY" or not any(
            a.get("seated_profile") for s in data["shots"] for a in s["actors"]):
        return
    ordered = sorted(shots.values(), key=lambda s:s["first"])
    current = {s["id"] for s in data["shots"]}
    fps, width, height = data["fps"], data["width"], data["height"]
    cast = _read(folder(data["shots"][0]).parent/"cast-evidence.json")
    nodes = cast.get("nodes", [])
    identity = {(str(nodes[i]["shot"]), str(nodes[i]["track"])): str(g+1)
                for g, group in enumerate(cast.get("groups", [])) for i in group if 0 <= i < len(nodes)}
    donors = []
    for shot in ordered:
        part = folder(shot)
        manifest = _read(part/"people.json")
        rate = manifest.get("fps", 30)
        tracks = {str(t["id"]): t for t in manifest.get("tracks", [])}
        banks = _read(part/"composition-v6"/"appearance.json")
        vectors = {k: np.asarray([s["vector"] for s in rows]) for k, rows in banks.items() if rows}
        represented = set()
        for actor in shot["actors"]:
            represented.update(actor.get("source_person_ids", []))
            if len(actor.get("source_person_ids", [])) != 1 or actor.get("schematic"):
                continue
            sid = actor["source_person_ids"][0]
            bounds = _bounds(tracks[sid]) if sid in tracks else None
            if bounds is None or sid not in vectors or actor.get("seated_profile"):
                continue
            _, boxes, _ = bounds
            if (np.median(boxes[:, 1]) < .04*height and np.median(boxes[:, 3]) > .88*height
                    and .08*width < np.median(boxes[:, 2]-boxes[:, 0]) < .23*width):
                donors.append((identity.get((shot["id"], sid)), shot, actor, vectors[sid]))
        profiles = [a["seated_profile"] for a in shot["actors"] if a.get("seated_profile")]
        if shot["id"] not in current or not profiles:
            continue
        for sid in tracks.keys()-represented:
            bounds = _bounds(tracks[sid])
            if bounds is None or sid not in vectors:
                continue
            start, boxes, seen = bounds
            extent = boxes[:, 2]-boxes[:, 0]
            if (np.mean((boxes[:, 1] < .07*height) & (boxes[:, 3] > .74*height)) < .76
                    or not .08*width < np.median(extent) < .23*width):
                continue
            gid = identity.get((shot["id"], sid))
            options = [(similarity(vectors[sid], v), donor, actor) for group, donor, actor, v in donors
                       if group == gid and gid is not None]
            if not options:
                continue
            score, donor, actor = max(options, key=lambda o: o[0])
            rivals = [similarity(vectors[sid], vectors[t]) for t in represented
                      if t in vectors and identity.get((shot["id"], t)) != gid]
            if score < .64 or not rivals or score-max(rivals) < .075:
                continue
            prefix = _prefix(part/"people-input.mp4", start, boxes[0], profiles, rate, cancel)
            if len(prefix) < 3:
                continue
            bounds_at = {start+i: (.5*(box[0]+box[2]), extent[i]) for i,box in enumerate(boxes)}
            for tick, x, _, _ in prefix[1:]:
                bounds_at[tick] = (x, extent[0])
            ticks = np.array(sorted(bounds_at))
            lo = max(0, int(np.ceil(ticks[0]*fps/rate)))
            end = min(shot["end"]-shot["first"], int(np.ceil((ticks[-1]+1)*fps/rate)))
            ix = np.arange(lo,end)
            if not len(ix):
                continue
            if any(a["id"]==actor["id"] and _overlaps(a, ix)
                   for a in shot["actors"]):
                continue
            xy = np.asarray([bounds_at[t] for t in ticks])
            centers, widths = [np.interp(ix*rate/fps, ticks, c) for c in xy.T]
            # Widths near an occlusion can describe a sleeve only. The known
            # full-coat observations retain the standing figure's physical scale.
            diameter = .41*np.percentile(widths, 70)
            targets = np.column_stack((centers, np.full(len(ix), -.72*diameter), np.full(len(ix), diameter)))
            with np.load(actor["data"]) as raw, np.load(donor["camera"]) as oldcam, np.load(shot["camera"]) as camera:
                anchor = min(len(raw["indices"])-1, len(raw["indices"])//2)
                previous = oldcam["camera_to_world"][raw["indices"][anchor], :3, :3]
                rel = previous.T @ raw["world_rotations"][anchor]
                cams = camera["camera_to_world"][ix]
                rotation = cams[:,None,:3,:3] @ rel
                roots = cams[:,:3,3] - 2.6*cams[:,:3,2]
            dest = Path(output)/("shot-"+str(shot["id"]))/(str(sid)+"-passer.npz")
            dest.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(dest,indices=ix,world_rotations=rotation,root_positions=roots)
            shot["actors"].append(dict(id=actor["id"], color_id=actor["color_id"], kind=actor["kind"],
                    schematic=True,complete_partial=True, data=str(dest), raw=str(part/"people-detections.json"),
                    source_person_ids=[sid],presence={"visible_range":[int(ix[0]),int(ix[-1])+1]},
                    occluded_passer={"framing":targets.round(3).tolist(), "match":round(score,4),
                                    "donor_shot":donor["id"], "prefix":[list(row) for row in prefix]},
                    quality={"mode":"tracked coat behind seated foreground; hidden joints approximate"}))


def _correct_visible_boxes(shot, actor, track, rate, fps, width):
    info=actor["occluded_passer"]
    start,boxes,_=track
    original=np.asarray(info["framing"])
    first=actor["presence"]["visible_range"][0]
    observed=np.array([.5*(b[0]+b[2]) for b in boxes])
    widths=boxes[:,2]-boxes[:,0]
    full=np.percentile(widths,70)
    good=np.flatnonzero(widths>=.86*full)
    if len(good)<5:
        return
    corrections=[]
    for i in np.flatnonzero(widths<.82*full):
        local=round((start+i)*fps/rate)
        ix=local-first
        if not 0<=ix<len(original):
            continue
        reference=np.interp(i,good,observed[good])
        x=observed[i]
        for seat in shot["near_seats"]:
            at=seat["indices"]
            if not at[0]<=local<=at[-1]:
                continue
            sections=np.asarray(seat["sections"])
            left,right=[width*np.interp(local,at,np.asarray(seat["centers"])+sections[:,3:6,side].mean(1)) for side in (0,1)]
            # The leading edge of the moving chair truncates the box. Recover
            # the center from its exposed opposite edge at the known full width.
            if left<reference and right>reference-.40*full and x>reference:
                restored=boxes[i,2]-.5*full
            elif right>reference and left<reference+.40*full and x<reference:
                restored=boxes[i,0]+.5*full
            else:
                continue
            if abs(restored-reference)<.24*full and abs(restored-reference)<abs(x-reference):
                original[ix,0]=restored
                corrections.append(int(local))
                break
    if corrections:
        info["framing"]=original.round(3).tolist()
        info["partially_occluded_boxes"]=corrections


def bridge_occlusion(shot, fps, cancel):
    """Bridge a reidentified mover only where an observed foreground back crosses his path."""
    from tempfile import NamedTemporaryFile
    import os

    part=folder(shot)
    manifest=_read(part/"people.json")
    width,height=manifest.get("width",0),manifest.get("height",0)
    tracks={str(r["id"]):r for r in manifest.get("tracks",[])}
    if not width or not height or not shot.get("near_seats"):
        return
    rate=manifest.get("fps",30)
    for actor in shot["actors"]:
        info=actor.get("occluded_passer")
        if not info or info.get("bridge"):
            continue
        receiver=_bounds(tracks.get(actor["source_person_ids"][0],{}))
        if receiver is not None:
            _correct_visible_boxes(shot,actor,receiver,rate,fps,width)
        if str(info.get("donor_shot"))!=str(shot["id"]):
            continue
        donor=next((r for r in shot["actors"] if r is not actor and r["id"]==actor["id"] and not r.get("schematic")),None)
        if donor is None or len(donor.get("source_person_ids",[]))!=1:
            continue
        bounds=_bounds(tracks.get(donor["source_person_ids"][0],{}))
        if bounds is None:
            continue
        with np.load(donor["data"],allow_pickle=False) as prior:
            last=int(prior["indices"][-1])
        with np.load(actor["data"],allow_pickle=False) as solved:
            indices=solved["indices"]
            rotations,roots=solved["world_rotations"],solved["root_positions"]
        missing=np.arange(last+1,int(indices[0]))
        if not 2<=len(missing)<=.78*fps:
            continue
        start,boxes,_=bounds
        ix=min(len(boxes)-1,max(0,round(last*rate/fps)-start))
        tail=boxes[max(0,ix-7):ix+1]
        full_width=np.median(tail[:,2]-tail[:,0])
        left=np.array([.5*(tail[-1,0]+tail[-1,2]),-.44*.49*full_width,.49*full_width])
        right=np.asarray(info["framing"][0])
        if abs(left[0]-right[0])>.67*full_width or not .52<right[2]/left[2]<1.65:
            continue
        targets=np.linspace(left,right,len(missing)+2)[1:-1]
        overlaps=np.zeros(len(missing),dtype=float)
        for seat in shot["near_seats"]:
            key=seat["indices"]
            s=np.asarray(seat["sections"])
            bounds_x=[width*np.interp(missing,key,np.asarray(seat["centers"])+s[:,3:5,j].mean(1)) for j in (0,1)]
            overlaps=np.maximum(overlaps,np.minimum(bounds_x[1],targets[:,0]+.5*full_width)
                      -np.maximum(bounds_x[0],targets[:,0]-.5*full_width))
        if np.mean(overlaps>.24*full_width)<.22:
            continue
        # Confirm the same coat is still exposed during the gap, independently
        # of the foreground seat and the separately measured seated face.
        cap=cv2.VideoCapture(str(part/"people-input.mp4"))
        evidence=0
        try:
            seed=max(0,ix-min(ix,round(.48*rate)))
            cap.set(cv2.CAP_PROP_POS_FRAMES,start+seed)
            ok,frame=cap.read()
            if not ok:
                continue
            scale=frame.shape[1]/width
            a,_,b,_=boxes[seed]*scale
            patch=_opponent_color(frame)[round(.10*frame.shape[0]):round(.44*frame.shape[0]),round(.68*a+.32*b):round(.32*a+.68*b)]
            if not patch.size:
                continue
            coat=np.median(patch,axis=(0,1))
            profiles=[r["seated_profile"] for r in shot["actors"] if r.get("seated_profile")]
            for t,target in zip(missing,targets):
                cancel()
                cap.set(cv2.CAP_PROP_POS_FRAMES,round(t*rate/fps))
                ok,frame=cap.read()
                if not ok:
                    break
                h,w=frame.shape[:2];center=target[0]*scale;span=full_width*scale
                lo=max(0,round(center-.62*span));hi=min(w,round(center+.62*span))
                if lo>=hi:
                    continue
                color=_opponent_color(frame[:round(h*.47),lo:hi])
                mask=(abs(color-coat)<[max(17,.62*coat[0]),3.7,5.4]).all(2)&(color[:,:,0]>7)
                yy,xx=np.mgrid[:mask.shape[0],lo:hi]
                for p in profiles:
                    tick=t*p.get("fps",30)/fps
                    keys=np.asarray(p["indices"])+p["start"]
                    if keys[0]<=tick<=keys[-1]:
                        hx,hy,diam,_,_=[np.interp(tick,keys,col)*scale for col in np.asarray(p["samples"]).T]
                        mask&=((xx-hx)/(.54*diam))**2+((yy-hy)/(.67*diam))**2>1
                n,_,stats,_=cv2.connectedComponentsWithStats(mask.astype("uint8"))
                evidence+=int(n>1 and np.max(stats[1:,4])>.012*span*h)
        finally:
            cap.release()
        if evidence<max(3,len(missing)*.32):
            continue
        tail_frames=np.arange(int(indices[-1])+1,shot["end"]-shot["first"])
        if 0<len(tail_frames)<=.13*fps:
            x=info["framing"][-1][0]
            covered=any(np.all((width*np.interp(tail_frames,seat["indices"],np.asarray(seat["centers"])+np.asarray(seat["sections"])[:,3,0])<x)
                          &(width*np.interp(tail_frames,seat["indices"],np.asarray(seat["centers"])+np.asarray(seat["sections"])[:,3,1])>x))
                        for seat in shot["near_seats"] if seat["indices"][0]<=tail_frames[0]<=seat["indices"][-1])
            if covered:
                indices=np.r_[indices,tail_frames]
                rotations=np.concatenate((rotations,np.repeat(rotations[-1:],len(tail_frames),axis=0)))
                roots=np.concatenate((roots,np.repeat(roots[-1:],len(tail_frames),axis=0)))
                info["framing"].extend([info["framing"][-1]]*len(tail_frames))
                actor["presence"]["visible_range"][1]=int(indices[-1])+1
        original=Path(actor["data"])
        dest=original.with_name(original.stem+"-seat-occlusion.npz")
        with NamedTemporaryFile(dir=dest.parent,suffix=".npz",delete=False) as temp:
            tmp=Path(temp.name)
        try:
            np.savez_compressed(tmp,indices=np.r_[missing,indices],
                    world_rotations=np.concatenate((np.repeat(rotations[:1],len(missing),axis=0),rotations)),
                    root_positions=np.concatenate((np.repeat(roots[:1],len(missing),axis=0),roots)))
            os.replace(tmp,dest)
        finally:
            tmp.unlink(missing_ok=True)
        actor["data"]=str(dest)
        info["framing"]=targets.round(3).tolist()+info["framing"]
        info["bridge"]={"indices":[int(missing[0]),int(missing[-1])],"coat_frames":evidence}
        actor["presence"]["visible_range"][0]=int(missing[0])
