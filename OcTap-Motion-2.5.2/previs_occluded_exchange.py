"""Separate a persistent far face from a nearer head and sleeve crossing it."""
from pathlib import Path
import numpy as np


def _face_samples(frames,points,start,end,size,classifier):
    import cv2
    measured={}
    for i in range(start,end):
        k=points.get(i)
        if k is None or k[1:3,2].min()<.65:continue
        im=frames[i];scale=im.shape[1]/size[0]
        eyes=k[1:3,:2].mean(0)*scale
        gray=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY)
        matches=[]
        for x,y,w,h in classifier.detectMultiScale(gray,1.08,4,minSize=(round(.08*im.shape[1]),)*2):
            if np.linalg.norm(eyes-[x+.50*w,y+.39*h])<.235*w:
                matches.append(np.array([x+.5*w,y+.45*h,1.15*w])/scale)
        if len(matches)==1:measured[i]=matches[0]
    return measured


def _garment_edge(frames, first, length, side, hue, size, sleeve):
    """Measure the continuous patch of the same sleeve at the entry edge."""
    import cv2

    measured = []
    for index in range(first - length, first):
        mask = sleeve._mask_and_band(frames[index], hue)
        if side < 0:
            mask = mask[:, ::-1].copy()
        h, w = mask.shape
        mask[:round(.40*h)] = 0
        mask[round(.94*h):] = 0
        band = slice(int(.93*w), int(.99*w))
        count, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
        touching = [label for label in range(1, count)
                    if np.count_nonzero(labels[:, band] == label) > .035*h*w*.06]
        if not touching:
            return []
        region = labels == max(touching, key=lambda label: stats[label, cv2.CC_STAT_AREA])
        rows = np.flatnonzero(region[:, band].mean(1) > .55)
        runs = np.split(rows, np.flatnonzero(np.diff(rows) > 1) + 1)
        run = max(runs, key=len)
        if len(run) < .065*h:
            return []
        x = .96
        # Keep only the measured width at the border. A sleeve crossing the
        # entire image should not pull the body into the middle of the frame.
        inside = max(x - .12, np.quantile(np.nonzero(region)[1], .05) / w)
        if side < 0:
            x, inside = 1.-x, 1.-inside
        measured.append([x*size[0], run[0]*size[1]/h, inside*size[0]])
    return np.round(measured, 3).tolist()


def recover(shot,folder,data,output,cancel):
    import cv2
    try:
        from . import previs_cut_continuity as cc,previs_foreground_pass as fg,previs_within_shot as within
        from . import previs_cropped_sleeve as sleeve
        from .previs_crop_continuity import write_extension
        from .previs_geometry import sample_rotations
        from .storage import read_json
    except ImportError:
        import previs_cut_continuity as cc,previs_foreground_pass as fg,previs_within_shot as within
        import previs_cropped_sleeve as sleeve
        from previs_crop_continuity import write_extension
        from previs_geometry import sample_rotations
        from storage import read_json
    actors=shot['actors']
    fronts=[a for a in actors if a.get('presence',{}).get('reacquired_head')]
    rears=[a for a in actors if a.get('presence',{}).get('reverse_angle_head')]
    if len(fronts)!=1 or len(rears)!=1 or fronts[0].get('exchange'):return
    front,rear=fronts[0],rears[0]
    partial=[a['cropped_sleeve'] for a in actors if a.get('cropped_sleeve') and a.get('color_id')==front.get('color_id')]
    if len(partial)!=1:return
    fps=data['fps'];size=np.array([data['width'],data['height']]);folder=Path(folder)
    rear_first,rear_end=within._window(rear)
    if not .7*fps<rear_first<3.2*fps or within._window(front)[0]!=0:return
    manifest=read_json(folder/'people.json',{}) or {};rate=manifest.get('fps',0)
    if rate<=0:return
    results=[]
    for track in manifest.get('tracks',[]):
        for j,run in enumerate(track['runs'],1):
            result=read_json(folder/f"person-{track['id']}-{j}"/'result.json',{}) or {}
            if result.get('review_data_path'):
                results.append(dict(result,person_id=track['id'],first=run['first'],end=run['end']))
    ids=[a.get('source_person_ids',[]) for a in (front,rear)]
    if any(len(row)!=1 for row in ids):return
    cap=cv2.VideoCapture(str(folder/'input.mp4'))
    try:
        limit=min(rear_end-1,rear_first+round(1.4*fps))
        frames=within._read(cap,0,limit,fps,cancel)
    finally:cap.release()
    if len(frames)!=limit+1:return
    cuts=within._cuts(frames)
    if any(t<=rear_first for t in cuts):return
    end=min(cuts,default=limit+1)
    if end-rear_first<.35*fps or end==limit+1:return
    kp=[{i:k for i in range(end) if (k:=cc._joint_sample(results,who[0],round(i*rate/fps))) is not None} for who in ids]
    classifier=cv2.CascadeClassifier(str(Path(cv2.data.haarcascades)/'haarcascade_frontalface_default.xml'))
    if classifier.empty():return
    early=_face_samples(frames,kp[0],0,rear_first,size,classifier)
    late=_face_samples(frames,kp[1],rear_first,end,size,classifier)
    if len(early)<5 or len(late)<4:return
    a=max(early);b=min(late)
    if not .2*fps<=b-a<=1.35*fps or end-max(late)>.35*fps:return
    if (np.linalg.norm(early[a][:2]-late[b][:2])>.24*size[0]
            or not .72<early[a][2]/late[b][2]<1.45):return
    # The original pose crop now gives a different shoulder and two ears
    # on the near side of the visible, independently measured distant face.
    anchors={}
    for i in late:
        k=kp[0].get(i)
        if k is None:continue
        ears=k[3:5];w=abs(ears[0,0]-ears[1,0])*1.39
        mid=ears[:,:2].mean(0);shoulders=k[5:7,:2].mean(0)
        if (1.02*late[i][2]<w<1.72*late[i][2] and abs(mid[0]-late[i][0])>.52*w
                and abs(shoulders[0]-mid[0])<.45*w and .35*w<shoulders[1]-mid[1]<.89*w):
            anchors[i]=np.r_[mid-[0,.10*w],w]
    if len(anchors)<3:return
    anchor=sorted(anchors)[len(anchors)//2];scale=frames[0].shape[1]/size[0];head=anchors[anchor]*scale
    path={anchor:head/scale};direction=1 if head[0]<late[anchor][0]*scale else -1
    # Follow the near head back until it is outside the image. It must
    # cross in front of the same (larger than half visible) far face.
    velocity=0.;border=frames[0].shape[1]
    for i in range(anchor-1,-1,-1):
        cancel();r=fg._match(frames[i+1],frames[i],head,velocity)
        if r is None or r[0]<.66:break
        prev=head;head=r[1];velocity=head[0]-prev[0]
        if abs(velocity)>.28*head[2]:break
        path[i]=head/scale
        if (direction>0 and head[0]>border+.43*head[2]) or (direction<0 and head[0]<-.43*head[2]):break
    first=min(path)
    if (first>=rear_first or first<1 or
            direction*(path[first][0]-path[anchor][0])<.35*size[0]):return
    if direction>0 and path[first][0]<size[0]+.27*path[first][2]:return
    if direction<0 and path[first][0]>-.27*path[first][2]:return
    for i in range(anchor+1,end):
        r=fg._match(frames[i-1],frames[i],path[i-1]*scale,0.)
        if r is None or r[0]<.62:return
        path[i]=r[1]/scale
    # A passing arm can hide facial texture before the first frontal match.
    # Calibrate the still-visible eye/ear constellation against that match.
    first_face=min(early)
    if first_face>.22*fps:
        offsets=np.array([v[:2]-kp[0][t][1:3,:2].mean(0) for t,v in early.items()])
        diam=np.median([v[2] for v in early.values()])
        prefix={}
        for i in range(first_face):
            pts=kp[0].get(i)
            if pts is None or pts[1:3,2].mean()<.48:continue
            eye=pts[1:3,:2].mean(0);ear=pts[3:5,:2].mean(0)
            if abs(eye[0]-ear[0])>.37*diam or abs(eye[1]-ear[1])>.26*diam:continue
            prefix[i]=np.r_[eye+np.median(offsets,axis=0),diam]
        if len(prefix)<.65*first_face:return
        early.update(prefix)
    samples={**early,**late};keys=np.array(sorted(samples));values=np.asarray([samples[t] for t in keys])
    if keys[0]>.22*fps or np.max(np.diff(keys))>1.65*fps:return
    far=np.column_stack([np.interp(np.arange(end),keys,col) for col in values.T])
    overlap=[i for i in path if abs(path[i][0]-far[i,0])<.48*path[i][2]]
    if len(overlap)<3:return
    # The first few frames already contain the near person's sleeve. Verify
    # it along the screen edge using the garment observed on the reverse angle.
    strokes={};tone=partial[0]['hue']
    for i in range(first):
        sample=frames[i] if direction<0 else frames[i][:,::-1]
        row=sleeve._axis_sample(sample,tone)
        if row is None:continue
        _,quality,tip,along,span=row
        if direction>0:
            tip=tip.copy();tip[0]=sample.shape[1]-tip[0];along=along.copy();along[0]*=-1
        strokes[i]=(np.r_[tip/scale,along,span/scale],quality)
    if len(strokes)<.65*first or sum(v[1]>.035 for v in strokes.values())<.27*first:return
    sk=np.array(sorted(strokes));sv=np.array([strokes[t][0] for t in sk])
    stroke=np.column_stack([np.interp(np.arange(first),sk,col) for col in sv.T])
    from scipy.ndimage import median_filter,gaussian_filter1d
    if first-sk[-1]<=.3*fps and sv[-1,1]>.82*size[1] and len(sk)>5:
        slope=np.polyfit(sk[-5:], sv[-5:,1],1)[0]
        if 0<slope<.13*size[1]:
            pending=np.arange(sk[-1]+1,first)
            stroke[pending,1]+=slope*(pending-sk[-1])
    stroke=gaussian_filter1d(median_filter(stroke,size=(3,1),mode='nearest'),.8,axis=0,mode='nearest')
    # Require measured cloth at the edge even when no clean cuff can be
    # isolated. Avoid filling another person's offscreen entrance.
    for i in range(min(sk[0],first)):
        m=sleeve._mask_and_band(frames[i],tone)
        if np.mean(m[:,-m.shape[1]//4:] if direction>0 else m[:,:m.shape[1]//4])<.03:return
    with np.load(front['data'],allow_pickle=False) as source:
        if not np.array_equal(source['indices'][:first],np.arange(first)):return
    descending=np.arange(rear_first,-1,-1);centers=far[descending,:2]
    bounds=np.rint(np.c_[centers-far[descending,2,None]*.6,centers+far[descending,2,None]*.6]).astype(int)
    write_extension(rear,shot,Path(output)/'exchange',[(descending,centers,bounds.tolist())],[rear_first,rear_end],'occluded_exchange')
    if not rear.get('presence',{}).get('occluded_exchange'):return
    with np.load(rear['data'],allow_pickle=False) as z:pose=dict(z)
    with np.load(front['data'],allow_pickle=False) as source:
        src=source['indices']
        for key in ('world_rotations','block_rotations'):
            if key not in pose or key not in source:continue
            pose[key][:first]=source[key][np.searchsorted(src,np.arange(first))]
            pose[key][first:rear_first]=sample_rotations([first-1,rear_first],pose[key][[first-1,rear_first]],np.arange(first,rear_first))
    np.savez_compressed(rear['data'],**pose)
    rear.setdefault('occluded_faces',[]).append(dict(first=0,head=far.round(3).tolist(),cut_entry=True,frontal_frames=keys.tolist()))
    front['exchange']=dict(first=first,head=[path[t].round(3).tolist() for t in range(first,end)],
                           sleeve=dict(first=0,side='right' if direction>0 else 'left',stroke=stroke.round(4).tolist()),
                           blend_frames=min(first,round(.28*fps)),verified_sleeves=sk.tolist(),face_overlap=overlap)
    join = front['exchange']['blend_frames']
    edge = _garment_edge(frames, first, join, direction, tone, size, sleeve)
    if edge:
        front['exchange']['garment_edge'] = edge


def _garment_mesh(rig, rest, names, model_to_body):
    mesh = next((obj for obj in rig.children if obj.type == 'MESH' and obj.vertex_groups.get('left_upper_arm')), None)
    if mesh is None:
        return None
    groups = {g.index: names.index(g.name) for g in mesh.vertex_groups if g.name in names}
    bones = np.array([groups.get(max(v.groups, key=lambda g:g.weight).group, 0) if v.groups else 0
                      for v in mesh.data.vertices])
    local = np.array([v.co[:] for v in mesh.data.vertices]) @ model_to_body - rest[bones]
    body = {3, 6, 9, 13, 14, 16, 17, 18, 19, 20, 21, 22, 23}
    edges = np.array([e.vertices[:] for e in mesh.data.edges
                      if all(bones[v] in body for v in e.vertices)], dtype=int)
    return (bones, local, edges) if len(edges) else None


def _keep_cloth_at_edge(root, posed, rest, geometry, view, intrinsic, width, observed):
    """Project the rigid garment and correct the root when it slips out of the crop."""
    from .previs_geometry import PARENTS

    bones, local, edges = geometry
    joints = np.zeros_like(rest)
    for joint in range(1, len(rest)):
        parent = PARENTS[joint]
        joints[joint] = joints[parent] + posed[parent] @ (rest[joint] - rest[parent])
    world = root + joints[bones] + np.einsum('vij,vj->vi', posed[bones], local)
    camera = (world - view[:3, 3]) @ view[:3, :3]
    depth = -camera[:, 2]
    edges = edges[np.all(depth[edges] > .001, axis=1)]
    if not len(edges):
        return root
    xy = camera[:, :2] * [1., -1.] / np.maximum(depth[:, None], .001)
    xy = xy * intrinsic[[0, 1], [0, 1]] + intrinsic[:2, 2]
    x, expected_top, inside = observed
    points = np.unique(edges)
    nearest = points[np.argmin(xy[points, 0])] if x > width/2 else points[np.argmax(xy[points, 0])]
    dx = min(0., inside-xy[nearest, 0]) if x > width/2 else max(0., inside-xy[nearest, 0])
    dx = np.clip(dx, -.25*width, .25*width) * depth[nearest] / intrinsic[0, 0]
    xy[:, 0] += dx * intrinsic[0, 0] / np.maximum(depth, .001)
    root = root + view[:3, 0]*dx
    lines = xy[edges]
    crosses = (lines[:, 0, 0] <= x) != (lines[:, 1, 0] <= x)
    if not crosses.any():
        return root
    lines = lines[crosses]
    fraction = (x-lines[:, 0, 0]) / (lines[:, 1, 0]-lines[:, 0, 0])
    y = lines[:, 0, 1] + fraction*(lines[:, 1, 1]-lines[:, 0, 1])
    chosen = y.argmin()
    z1, z2 = depth[edges[crosses][chosen]]
    z = z1 + fraction[chosen]*(z2-z1)
    rise = np.clip(y[chosen] - expected_top, 0., 1.9*intrinsic[1, 2])
    return root + view[:3, 1]*(rise*z/intrinsic[1, 1])


def fit(rig,actor,indices,rotations,roots,cameras,ks,width):
    from . import base_bodies,previs_deck_contact,previs_cropped_dialogue as dialogue,previs_cropped_sleeve
    exchange=actor['exchange'];start=exchange['first'];head=np.asarray(exchange['head'])
    rot,root=previs_cropped_sleeve.fit(rig,{'cropped_sleeve':exchange['sleeve']},indices,rotations,roots,cameras,ks,width)
    join=exchange.get('blend_frames',0)
    use=(indices>=start-join)&(indices<start+len(head))
    if use.any():
        cams=cameras[use];basis=dialogue._basis(cams,-.96,.18 if exchange['sleeve']['side']=='right' else -.18)
        old=rot[use];posed=basis[:,None]@old[:,9,None].transpose(0,1,3,2)@old
        posed[:,[3,6,9,12,13,14,15]]=basis[:,None]
        # The reliable near-side cues are a rear head and shoulders. Wrists
        # belonging to the face behind them must not raise this actor's arms.
        rest=np.array([rig.data.bones[n].head_local[:] for n in base_bodies.NAMES])@base_bodies.MODEL_TO_BODY
        for side in (0,1):
            chain=[16+side,18+side,20+side,22+side]
            for joint,child in zip(chain,chain[1:]):
                vec=rest[child]-rest[joint];vec/=np.linalg.norm(vec)
                aimed=previs_deck_contact._rotate(vec,np.array([0.,-1.,0.]),np.pi)
                posed[:,joint]=basis@aimed
            posed[:,chain[-1]]=posed[:,chain[-2]]
        timeline=indices[use]-start
        target=head[np.maximum(0,timeline)].copy()
        if join:
            # The head was tracked beyond the edge; extend its exit velocity
            # only across the still-visible cuff-to-shoulder handoff.
            delta=(head[min(3,len(head)-1)]-head[0])/min(3,len(head)-1)
            target[timeline<0,:2]+=timeline[timeline<0,None]*delta[:2]
        placed=dialogue._frame(rig,posed,cams,ks[use],target)
        if join:
            from mathutils import Matrix
            edge = exchange.get('garment_edge', [])
            cloth = _garment_mesh(rig, rest, base_bodies.NAMES, base_bodies.MODEL_TO_BODY) if len(edge) == join else None
            for i in np.flatnonzero(timeline<0):
                weight=1.+timeline[i]/join
                weight=weight*weight*(3.-2.*weight)
                row=np.flatnonzero(use)[i]
                for j in range(len(posed[i])):
                    a=Matrix(rot[row,j].tolist()).to_quaternion()
                    b=Matrix(posed[i,j].tolist()).to_quaternion()
                    posed[i,j]=np.array(a.slerp(b,weight).to_matrix())
                placed[i]=(1.-weight)*root[row]+weight*placed[i]
                if cloth is not None:
                    placed[i] = _keep_cloth_at_edge(placed[i], posed[i], rest, cloth, cams[i], ks[row],
                                                    width, edge[int(timeline[i])+join])
        rot[use]=posed;root[use]=placed
    return rot,root
