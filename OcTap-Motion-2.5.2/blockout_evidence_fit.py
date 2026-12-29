"""Source-supported, editable objects for a registered previs view."""

import numpy as np

try:
    from .blockout_spec import primitive
except ImportError:
    from blockout_spec import primitive


def _linear(rgb):
    rgb = np.asarray(rgb,dtype=float)/255.
    return np.where(rgb<=.04045,rgb/12.92,((rgb+.055)/1.055)**2.4).clip(.01,.94).tolist()


def _axes(cam):
    f = -cam[:2,2].copy()
    f /= max(1.e-6,np.linalg.norm(f))
    return f,np.array([f[1],-f[0]])


def _ray(cam, lens, x, y):
    return cam[:3,:3] @ np.array([(x-lens[0,2])/lens[0,0],(lens[1,2]-y)/lens[1,1],-1.])


def _background_limit(rows, cam, xy):
    """A placed object must sit before the existing wall, not in the next room."""
    point = np.r_[xy,0.]
    d = np.dot(cam[:3,3]-point,cam[:3,2])
    walls = [np.dot(cam[:3,3]-row['location'],cam[:3,2]) for row in rows
             if row.get('name') in ('室内远墙','走廊端墙','内景后墙')]
    return min([1.]+[(z-.5)/d for z in walls if d>.1 and z>.5])


def _image_witness(img, mask, box, building):
    """Reject featureless plates, actor-dominated samples and plain walls."""
    import cv2
    h,w = mask.shape
    x,y,u,v = np.rint(box*[w,h,w,h]).astype(int)
    if min(u-x,v-y)<8:
        return None
    known = mask[y:v,x:u]
    if known.mean()<.45:
        return None
    crop = img[y:v,x:u]
    gray = cv2.cvtColor(crop,cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray,26,78)
    if np.std(gray[known])<9. or np.mean(edges[known]>0)<.025:
        return None
    if building:
        # The detector alone only gives a broad extent. A repeating grid
        # of actual inset windows is independent evidence of a facade.
        dark = (gray<np.median(gray[known])*.72)&known
        _,_,stats,_ = cv2.connectedComponentsWithStats(dark.astype('uint8'))
        holes = [(i,j,a,b) for i,j,a,b,area in stats[1:] if a>=2 and .06*(v-y)<b<.42*(v-y)
                 and .2<=a/b<=1.7 and area>.5*a*b and j>0 and i>0]
        aligned = [p for p in holes if sum(abs(p[1]-q[1])<.06*(v-y) for q in holes)>=3]
        if len(aligned)<3:
            return None
    else:
        aligned = []
    color = np.median(crop[known],axis=0)[::-1]
    return color,[[i/(u-x),j/(v-y),a/(u-x),b/(v-y)] for i,j,a,b in aligned]


def _estimate(track, rows, shots, cams, lenses, size, floor, actors):
    try:
        from .blockout_library_fit import part_row
    except ImportError:
        from blockout_library_fit import part_row
    kind = track[0][1]
    building = kind=='building'
    part = {'chair':'furniture.chair','table':'furniture.diningTable'}.get(kind)
    w,h = size
    points,heights,colors,observed,proof = [],[],[],[],[]
    for t,subject,box,_ in track:
        if t not in shots or kind!=subject or box[3]-box[1]<.11:
            continue
        witness = _image_witness(*shots[t],box,building)
        if witness is None:
            continue
        c,K = cams[t],lenses[t]
        x,y,u,v = box
        ray = _ray(c,K,.5*(x+u)*w,v*h)
        if ray[2]>=-.015 or c[2,3]-floor<.15:
            continue
        dist = (floor-c[2,3])/ray[2]
        height = (v-y)*h*dist/K[1,1]
        if not .65<dist<48. or not (.5<height<18. if building else .36<height<1.4):
            continue
        points.append(c[:2,3]+ray[:2]*dist)
        heights.append(height)
        colors.append(witness[0])
        observed.append(t)
        proof.append((box,witness[1],dist))
    if len(set(observed))<2:
        return
    xy = np.median(points,axis=0)
    z = float(np.median(heights))
    if np.max(np.linalg.norm(np.asarray(points)-xy,axis=1))>max(.30,.24*z,.04*np.median([p[2] for p in proof])):
        return
    i = len(observed)//2
    cam,lens = cams[observed[i]],lenses[observed[i]]
    box,holes,dist = proof[i]
    forward,right = _axes(cam)
    yaw = float(np.arctan2(forward[0],-forward[1]))
    ratio = _background_limit(rows,cam,xy)
    if ratio<.61:
        return
    xy = cam[:2,3]+ratio*(xy-cam[:2,3])
    color = _linear(np.median(colors,axis=0))
    if building:
        # Place the facade on the actor side of the measured backdrop, at
        # its observed bearing. Reproject the retained source height below.
        back = [float(np.dot(cam[:3,3]-o['location'],cam[:3,2]))
                for o in rows if o['name']=='远景轮廓']
        if back:
            ratio = min(1.,(min(back)-1.)/dist)
            if ratio<.50:
                return
            xy = cam[:2,3]+ratio*(xy-cam[:2,3])
            z *= ratio
        # A dark aperture must be observed again at the same facade location.
        holes = [p for p in holes if sum(any(np.max(np.abs(np.subtract(p,q)))<.035
                                           for q in others) for _,others,_ in proof)>=2]
        if len(holes)<3:
            return
        extent = (box[2]-box[0])*w*dist*ratio/lens[0,0]
        if not 1.5<extent<40. or not 1.75<z<15.:
            return
        depth = min(.9,.15*extent)
        dims = [extent,depth,z]
        center = [*xy,floor+.5*z]
        row = primitive('BOX','Building',location=center,size=dims,rotation=[0.,0.,yaw],color=color)
    else:
        # Preserve stock dimensions. Scale only within ordinary furniture
        # variation. A crop at the lower image edge gives only a lower bound.
        scale = np.clip(z*ratio/(.905 if kind=='chair' else .76),.82,1.18) if box[3]<.97 else 1.
        row = part_row(part,'observed-'+kind,[*xy,floor],yaw,scale=float(scale),color=color)
        if not row:
            return
        dims = row['size']
        row['location'][2] += .5*dims[2]
        expected = dims[2]*lens[1,1]/(dist*ratio*h)
        if not .55*expected<(box[3]-box[1])<1.7*expected:
            return
    if len(actors):
        rel = np.asarray(actors)[:,:2]-xy
        if np.any((abs(rel@forward)<.5*dims[1]+.42)&(abs(rel@right)<.5*dims[0]+.42)):
            return
    # Check bearings again after clamping depth or using a stock part.
    for t,_,bbox,_ in track:
        if t not in shots:
            continue
        c,K = cams[t],lenses[t]
        x,y,zcam = c[:3,:3].T @ (np.asarray(row['location'])-c[:3,3])
        if zcam>=-.25:
            return
        projected = np.array([(K[0,2]-K[0,0]*x/zcam)/w,(K[1,2]+K[1,1]*y/zcam)/h])
        middle = .5*(bbox[:2]+bbox[2:])
        if np.any(abs(projected-middle)>np.maximum(.08,.45*(bbox[2:]-bbox[:2]))):
            return
    row.update(source='repeated_object_projection',source_frames=observed)
    return row,holes,forward,right


def _behind_subjects(row, actors, cams):
    """Keep the entire footprint beyond every observed body at its own exposure."""
    x,y,z = row['size']
    c,s = np.cos(row['rotation'][2]),np.sin(row['rotation'][2])
    corners = np.array([[c*u-s*v,s*u+c*v,w] for u in (-x,x) for v in (-y,y) for w in (-z,z)])*.5
    corners += row['location']
    for times,roots in actors:
        if len(times)!=len(roots) or np.any(times<0) or np.any(times>=len(cams)):
            return False
        axis = -cams[times,:3,2]
        sep = np.min(axis@corners.T,axis=1)-np.sum(axis*roots,axis=1)
        if not np.all(sep>.40):
            return False
    return True


def fixtures(shot, view, observation, rows, cams, intrinsics, size, people, video, fps, cancel):
    """Reconstruct only a repeatedly detected static part in this background view."""
    import cv2
    try:
        from .blockout_fit import exclusion, _sample_frames
    except ImportError:
        from blockout_fit import exclusion, _sample_frames
    if (not rows or rows[0]['kind']!='BOX' or rows[0]['name']!='地面'
            or any(a.get('support') for a in shot.get('actors',()))):
        return [],[]
    labels = {str(x).strip().lower() for x in (observation.get('layout') or {}).get('landmarks') or ()}
    candidates = []
    for item in view.get('visible',()):
        asset = item.get('asset')
        if not isinstance(asset,str) or not asset or any(o.get('set_asset')==asset for o in rows):
            continue
        track = []
        for sample in item.get('samples',()):
            kind = sample.get('kind')
            if kind not in ('chair','table','building') or not {kind,kind+'s'}&labels:
                continue
            try:
                box = np.asarray(sample.get('box',()),float)
                t = int(sample.get('frame',-1))-int(shot['first'])-1
                conf = float(sample.get('confidence',0))
            except (TypeError,ValueError,OverflowError):
                continue
            if (0<=t<len(cams) and box.shape==(4,) and np.isfinite(box).all()
                    and np.all((0<=box)&(box<=1)) and (box[2:]>box[:2]).all() and .35<=conf<=1.):
                track.append((t,kind,box,conf))
        if len({v[0] for v in track})>=2 and len({v[1] for v in track})==1:
            candidates.append((asset,track))
    if not candidates or len(candidates)>8:
        return [],[]
    selected = sorted({t for _,track in candidates for t,_,_,_ in track})
    if len(selected)>32:
        return [],[]
    capture = cv2.VideoCapture(str(video))
    shots = {}
    try:
        for _,t,img in _sample_frames(capture,selected,cancel):
            h,w = img.shape[:2]
            if (w,h)!=tuple(size):
                continue
            valid = exclusion(people or {},t,fps,w,h)
            if max(w,h)>960:
                factor = 960./max(w,h)
                target = (max(1,round(w*factor)),max(1,round(h*factor)))
                img = cv2.resize(img,target,interpolation=cv2.INTER_AREA)
                valid = cv2.resize(valid,target,interpolation=cv2.INTER_NEAREST)
            shots[t] = img,valid>0
    finally:
        capture.release()
    actors,tracks = [],[]
    for a in shot.get('actors',()):
        if not a.get('data'):
            return [],[]
        with np.load(a['data'],allow_pickle=False) as bundle:
            if 'indices' not in bundle or 'root_positions' not in bundle:
                return [],[]
            tracks.append((bundle['indices'],bundle['root_positions']))
            actors.extend(tracks[-1][1])
    lenses = np.broadcast_to(intrinsics,(len(cams),3,3))
    result,records = [],[]
    floor = rows[0]['location'][2]+.5*rows[0]['size'][2]
    for asset,track in candidates:
        hit = _estimate(track,rows,shots,cams,lenses,size,floor,actors)
        if not hit:
            continue
        row,holes,forward,right = hit
        if not _behind_subjects(row,tracks,cams) or any(r.get('set_asset')==asset for r in result):
            continue
        if any(np.linalg.norm(np.subtract(row['location'][:2],r['location'][:2]))<.65 for r in result):
            continue
        row.update(set_asset=asset,id='fixture-'+str(len(result)))
        result.append(row)
        records.append(dict(asset=asset,kind=track[0][1],samples=row['source_frames'],window_count=len(holes)))
        if holes:
            width,depth,height = row['size']
            for index,(x,y,u,v) in enumerate(sorted(holes)[:12]):
                pos = np.array(row['location'])
                pos[:2] += right*(x+.5*u-.5)*width-forward*(.5*depth+.014)
                pos[2] += (.5-y-.5*v)*height
                result.append(primitive('BOX','窗列',location=pos.tolist(),size=[u*width,.02,v*height],
                                        rotation=row['rotation'],color=[.038,.052,.071],
                                        set_asset=f'{asset}/pane/{index}',source='repeated_window_grid'))
    return result,records


def _seams(img, known, vp):
    """Separately measure long floor seams and their surrounding surface."""
    import cv2
    h,w = known.shape
    vx,vy = vp
    mask = np.zeros_like(known)
    mask[max(0,int(vy+.07*h)):int(.67*h)] = True
    region = img[known&mask].astype(float)
    if len(region)<.04*h*w:
        return
    b,g,r = region.T
    wood = (r>120)&(g>85)&(r>b+16)&(r>g+3)&(g>b+4)
    if wood.mean()<.22:
        return
    edges = cv2.Canny(img,36,90)
    edges[~known] = 0
    lines = cv2.HoughLinesP(edges,1,np.pi/180,max(8,round(h*.042)),minLineLength=h*.09,maxLineGap=h*.02)
    hits = []
    for x,y,u,v in lines[:,0] if lines is not None else ():
        dx,dy = u-x,v-y
        if abs(dy)<h*.055 or abs(dx)>1.8*abs(dy) or min(y,v)<vy-.01*h or max(y,v)>.78*h:
            continue
        slope = dx/dy
        if abs(x+slope*(vy-y)-vx)>.085*w:
            continue
        near = x+slope*(.63*h-y)
        if .01*w<near<.99*w and abs(near-vx)>.02*w:
            hits.append(float(near/w))
    if hits:
        return hits,np.median(region[wood],axis=0)[::-1],np.percentile(region,16,axis=0)[::-1]


def _offsets(scans):
    """Consolidate the two edges of a seam. Each frame has one vote."""
    votes = {t:np.array(row[0]) for t,row in scans.items()}
    offsets = []
    for center in sorted(x for hits in votes.values() for x in hits):
        if offsets and center-offsets[-1]<.075:
            continue
        matches = [float(x[np.argmin(abs(x-center))]) for x in votes.values() if min(abs(x-center))<.03]
        if len(matches)>=max(3,.27*len(scans)):
            offsets.append(float(np.median(matches)))
    return offsets


def lane_surface(samples, cameras, intrinsics, floor, layout, corridor, enclosure):
    """Disambiguate repeated seams from enclosing walls; leave genuine openings alone."""
    if (corridor.get('kind')!='PERSPECTIVE_CORRIDOR' or corridor.get('ceiling_panels')
            or any(corridor.get('doorway_spans_px',())) or len(samples)<3):
        return [],{}
    labels = {str(v).strip().lower() for v in layout.get('landmarks') or ()}
    if not labels&{'bowling alley','bowling lanes','lanes'}:
        return [],{}
    vp = corridor['vanishing_px']
    scans = {}
    for t,img,_,known in samples:
        measured = _seams(img,known,vp)
        if measured:
            scans[t] = measured
    offsets = _offsets(scans)
    if len(offsets)<3 or offsets[-1]-offsets[0]<.21 or len(scans)<max(3,.4*len(samples)):
        return [],{}
    h,w = samples[0][-1].shape
    t = min(scans,key=lambda i:abs(i-corridor['frame']))
    cam = cameras[t]
    lens = intrinsics[t] if intrinsics.ndim==3 else intrinsics
    ray = _ray(cam,lens,w*.5,h*.63)
    if ray[2]>=-.025 or cam[2,3]-floor<.15:
        return [],{}
    shell,proof = enclosure()
    wall = next((o for o in shell if o['name']=='室内远墙'),None)
    if wall is None:
        return [],{}
    forward = _ray(cam,lens,*vp)[:2]
    forward /= max(np.linalg.norm(forward),1.e-5)
    right = np.array([forward[1],-forward[0]])
    yaw = float(np.arctan2(-forward[0],forward[1]))
    # Near the horizon a small pitch error can put the floor intersection
    # outside the room. Constrain the depth by both sides of the measured wall.
    normal,_ = _axes(cameras[len(cameras)//2])
    end = (wall['location'][:2]-cam[:2,3])@normal
    distance = min((floor-cam[2,3])/ray[2],.48*end)
    width = w*distance/lens[0,0]*np.dot(right,cam[:2,0])
    if not .8<width<25.:
        return [],{}
    if forward@normal<.70 or end<2.:
        return [],{}
    far = end-.08-.5*width*abs(right@normal)
    length = min((far-distance*(ray[:2]@normal))/(forward@normal),2.5*distance)
    if not 1.<distance<36. or length<1.5:
        return [],{}
    extend_sides(shell,cameras,intrinsics,w)
    xy = cam[:2,3]+distance*ray[:2]+.5*length*forward
    color = _linear(np.median([row[1] for row in scans.values()],axis=0))
    dark = _linear(np.median([row[2] for row in scans.values()],axis=0))
    # A thin, grounded insert spans the observed floor. Never install another
    # full-height obstacle in place of the corridor or cover the approach.
    surface = primitive('BOX','Lanes',size=[width,length,.006],location=[*xy,floor-.001],
                        rotation=[0.,0.,yaw],color=color,source='converging_floor_seams')
    vertices,faces = [],[]
    for x in offsets:
        start = len(vertices)
        for dx,dy in ((-.5,-.5),(.5,-.5),(.5,.5),(-.5,.5)):
            vertices.append([(x-.5)*width+dx*min(.12,.02*width),dy*length,0.])
        faces.append([start+i for i in range(4)])
    seams = primitive('HULL','球道分隔',vertices=vertices,faces=faces,location=[*xy,floor+.005],
                      rotation=[0.,0.,yaw],color=dark,source='converging_floor_seams')
    displays,detail = [],{}
    if labels&{'monitors','screens','televisions'}:
        displays,detail = _monitor_row(samples,cameras,lens,t,shell,floor)
    return [surface,seams,*shell,*displays],dict(kind='CONVERGING_FLOOR_SEAMS',frame=t,confirmations=sorted(scans),
                                vanishing_px=vp,offsets=offsets,depth_limits=[distance,distance+length],
                                enclosure=proof,display_row=detail)


def extend_sides(shell, cameras, intrinsics, w):
    """Continue the measured wall and ceiling to the frustum edges after removing sidewalls."""
    wall = next(row for row in shell if row['name']=='室内远墙')
    normal,axis = _axes(cameras[len(cameras)//2])
    limits = []
    for cam,K in zip(cameras,np.broadcast_to(intrinsics,(len(cameras),3,3))):
        d = (wall['location'][:2]-cam[:2,3])@normal
        for u in (0,w):
            ray = _ray(cam,K,u,K[1,2])[:2]
            if ray@normal<.55:
                return
            limits.append((cam[:2,3]+ray*d/(ray@normal))@axis)
    for row in shell:
        corners = np.asarray(row['vertices'])+row['location']
        a = corners[:,:2]@axis
        lo,hi = min(min(limits)-.2,min(a)),max(max(limits)+.2,max(a))
        corners[:,:2] += (np.where(a<a.mean(),lo,hi)-a)[:,None]*axis
        center = corners.mean(axis=0)
        row.update(location=center.tolist(),vertices=(corners-center).tolist())


def insert_wall(rows, samples, cameras, intrinsics, layout, shot):
    """A close object or its shadow is not another wall behind the animated prop."""
    if (not (shot.get('hand_detail') or {}).get('prop_insert') or shot.get('actors')
            or shot.get('partials') or shot.get('vehicle_observations')
            or layout.get('camera')!='static' or layout.get('far_boundary')!='wall'
            or layout.get('ceiling')!='implied' or len(samples)<4):
        return
    shell = [p for p in rows if p['name']!='背景占位']
    if (len(shell)!=3 or len(shell)==len(rows)
            or {p['name'] for p in shell}!={'地面','室内天花','室内远墙'}):
        return
    if len({s[0] for s in samples})<4:
        return
    votes = []
    for t, image, _, known in samples:
        h,w = known.shape
        if min(h,w)<32 or image.shape!=(h,w,3):
            return
        gray = image.astype(float).mean(2)
        grad = np.abs(np.gradient(gray)).max(axis=0)
        # Whichever side the hand enters, both flanks must be smooth.
        for band in (slice(0,w//3),slice(-w//3,None)):
            valid = known[:,band].astype(bool)
            if (valid.mean()<.53 or np.mean(grad[:,band][valid]>9.)>.025
                    or np.ptp(np.percentile(gray[:,band][valid],[5,95]))>80):
                break
        else:
            votes.append(int(t))
    # Missing observations while the hand crosses a flank are allowed only
    # if the clear views span both ends of the shot.
    if (len(votes)<max(4,.75*len(samples)) or votes[0]!=samples[0][0]
            or votes[-1]!=samples[-1][0]):
        return
    try:from .blockout_room import _height_above_frame
    except ImportError:from blockout_room import _height_above_frame
    wall,top = (next(p for p in shell if p['name']==n) for n in ('室内远墙','室内天花'))
    forward,_ = _axes(cameras[len(cameras)//2])
    rear = float(np.dot(wall['location'][:2],forward))
    peak = _height_above_frame(cameras,intrinsics,w,forward,rear)
    if peak is None or not np.isfinite(peak) or peak>top['location'][2]+1.5:
        return
    extend_sides([wall,top],cameras,intrinsics,w)
    corners = np.asarray(wall['vertices'])+wall['location']
    rim = max(peak,top['location'][2],corners[:,2].max())
    top['location'][2]=float(rim)
    corners[corners[:,2]>corners[:,2].mean(),2]=rim
    center = corners.mean(0)
    wall.update(location=center.tolist(),vertices=(corners-center).tolist())
    return shell,votes


def _wall_quad(mask, rect):
    """Recover a rectangular mass, excluding narrow tails joined at the floor."""
    x,y,w,h = rect
    grid = mask[y:y+h,x:x+w]
    hits = grid.any(1)
    left = grid.argmax(1)
    right = w-1-grid[:,::-1].argmax(1)
    solid = np.flatnonzero(hits & (right-left>.62*w))
    if len(solid)<.48*h:
        return
    lo,hi = int(solid[0]),int(solid[-1])
    if hi-lo<.48*h or len(solid)<.77*(hi-lo):
        return
    mid = solid[len(solid)//4:3*len(solid)//4]
    u,v = int(np.median(left[mid])),int(np.median(right[mid]))
    if v-u<.6*w:
        return
    edges = []
    for col in (u,v):
        band = grid[:,max(0,col-w//10):min(w,col+w//10+1)]
        if not np.all(band.any(0)):
            return
        top = max(int(np.median(band.argmax(0))),lo-round(.24*h))
        base = min(h-1-int(np.median(band[::-1].argmax(0))),hi+round(.05*h))
        if base-top<.43*h:
            return
        edges.append((top,base))
    (a,b),(c,d) = edges
    if max(abs(a-c),abs(b-d))>.40*h:
        return
    return np.int32([[u,a],[u,b],[v,d],[v,c]])+[x,y]


def wall_regions(rows, samples, cameras, intrinsics, layout):
    """A cut-out in one silhouette must not become a hole shaped like the actor."""
    if (len(rows)!=4 or sorted(r['name'] for r in rows)!=sorted(('地面','背景占位','室内远墙','室内天花'))
            or layout.get('space')!='room' or layout.get('camera')!='static'
            or layout.get('far_boundary')!='wall' or len(samples)<4):
        return
    first = samples[0][0]
    cam = cameras[first]
    k = intrinsics if intrinsics.ndim==2 else intrinsics[first]
    if (not np.allclose(cameras, cam, atol=.02) or not np.allclose(intrinsics,k,atol=.01)
            or abs(cam[2,2])>.07):
        return
    wall, silhouette = (next(r for r in rows if r['name']==n) for n in ('室内远墙','背景占位'))
    if silhouette.get('kind')!='HULL' or len(silhouette.get('vertices',()))<14:
        return
    h,w = samples[0][1].shape[:2]
    def project(row):
        local = (np.asarray(row['vertices'])+row['location']-cam[:3,3])@cam[:3,:3]
        z = -local[:,2]
        if (z<=.1).any():
            return
        return local[:,:2]*[k[0,0],-k[1,1]]/z[:,None]+k[:2,2],z
    a,b = project(wall),project(silhouette)
    if not a or not b:
        return
    depth = float(a[1].min())
    near = float(b[1].min())
    profile = b[0][:len(b[0])//2]
    top,base = a[0][:,1].min(),a[0][:,1].max()
    span = base-top
    if (not .85*depth < near < depth-.04 or not .25*h<span<.98*h
            or np.ptp(profile[:,0])<.79*w or np.ptp(profile[:,1])<.60*span):
        return
    # Only replace a connected hull with a deep interior notch, never an intact feature.
    v=profile[:,1]
    if np.max(v-np.maximum(np.minimum.accumulate(v),np.minimum.accumulate(v[::-1])[::-1])) < .35*span:
        return
    import cv2
    if any(im.shape!=(h,w,3) or mask.shape!=(h,w) for _,im,_,mask in samples):
        return
    # Register small residual rotations on the wall plane. A moving camera
    # must not smear separated foreground people into a single relief.
    quad = np.float32([[0,0],[w,0],[w,h],[0,h]])
    corners = cam[:3,3]+depth*np.array([_ray(cam,k,u,v) for u,v in quad])
    pixels_by_view, masks = [],[]
    for t,image,_,mask in samples:
        local = (corners-cameras[t,:3,3])@cameras[t,:3,:3]
        if np.min(-local[:,2])<.10:
            return
        uv = local[:,:2]*[k[0,0],-k[1,1]]/(-local[:,2:])+k[:2,2]
        if np.max(np.abs(uv-quad))>.04*min(h,w):
            return
        matrix = cv2.getPerspectiveTransform(uv.astype('float32'),quad)
        pixels_by_view.append(cv2.warpPerspective(image,matrix,(w,h)))
        masks.append(cv2.warpPerspective(mask.astype('uint8'),matrix,(w,h),flags=cv2.INTER_NEAREST))
    gray = np.stack([cv2.cvtColor(im,cv2.COLOR_BGR2GRAY) for im in pixels_by_view])
    known = np.array(masks,dtype=bool)
    band = (np.arange(h)>top+.01*span)&(np.arange(h)<base-.04*span)
    known[:,~band]=False
    if known.sum()<.15*span*w*len(samples):
        return
    low,high = np.percentile(gray[known],(20,80))
    if high-low<55:
        return
    vote = known & (gray<low+.44*(high-low))
    stable = (vote.sum(0)>=max(3,len(samples)*.45))&(vote.sum(0)>=.85*known.sum(0))
    r = max(1,round(min(w,span)*.008))
    stable = cv2.morphologyEx(stable.astype('uint8'),cv2.MORPH_OPEN,np.ones((2*r+1,2*r+1),'uint8'))
    contours,_ = cv2.findContours(stable,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    out, frames = [],{}
    for contour in sorted(contours,key=cv2.contourArea,reverse=True)[:6]:
        x,y,width,height = cv2.boundingRect(contour)
        if (not .12*w<width<.70*w or height<.15*span or y>top+.55*span
                or cv2.contourArea(contour)<.038*w*span):
            continue
        feature = np.zeros((h,w),'uint8')
        cv2.drawContours(feature,[contour],-1,1,cv2.FILLED)
        poly = _wall_quad(feature,(x,y,width,height))
        if poly is None:
            continue
        inside = np.zeros((h,w),'uint8')
        cv2.fillPoly(inside,[poly.astype('int32')],1)
        pixels = inside.astype(bool)
        if np.mean(known[:,pixels].sum(0)>=3)<.90:
            continue
        times = [int(t) for i,(t,*_) in enumerate(samples) if vote[i,pixels].mean()>=.45]
        if len(set(times))<3:
            continue
        color = np.median([np.median(pixels_by_view[i][pixels & vote[i]],axis=0) for i,(t,*_) in enumerate(samples)
                           if t in times],axis=0)
        # Thin relief sits strictly between the old, actor-cleared envelope and rear wall.
        rays = np.array([_ray(cam,k,u,v) for u,v in poly])
        verts = np.vstack([cam[:3,3]+rays*d for d in (depth-.03,depth-.014)])
        center = verts.mean(0)
        n = len(poly)
        faces = [list(range(n)),list(range(2*n-1,n-1,-1))]
        faces.extend([[i,i+n,(i+1)%n+n,(i+1)%n] for i in range(n)])
        row = primitive('HULL','背景结构面',vertices=(verts-center).tolist(),faces=faces,
                        location=center.tolist(),size=[1,1,1],color=_linear(color[::-1]))
        out.append(row)
        frames[row['id']] = times
    if len(out)<2:
        return
    shell = [r for r in rows if r is not silhouette]
    extend_sides([r for r in shell if r is not rows[0]],cameras,intrinsics,w)
    return shell+out,frames


def _displays(img,mask):
    """Small, aligned cool backlit rectangles with internal contrast."""
    import cv2
    h,w=mask.shape
    hsv=cv2.cvtColor(img,cv2.COLOR_BGR2HSV)
    candidate=((hsv[:,:,0]>82)&(hsv[:,:,0]<138)&(hsv[:,:,1]>70)&(hsv[:,:,2]>140)&mask)
    candidate[int(.38*h):]=False
    closed=cv2.morphologyEx(candidate.astype('uint8'),cv2.MORPH_CLOSE,np.ones((3,3),'uint8'))
    stats=cv2.connectedComponentsWithStats(closed)[2]
    result=[]
    for x,y,dx,dy,n in stats[1:]:
        if n<.004*w*h:
            continue
        pixels=closed[y:y+dy,x:x+dx]
        rows=np.flatnonzero(np.mean(pixels,axis=1)>.42)
        cols=np.flatnonzero(np.mean(pixels,axis=0)>.42)
        if not len(rows) or not len(cols):
            continue
        x,y=x+cols.min(),y+rows.min()
        dx,dy=1+np.ptp(cols),1+np.ptp(rows)
        n=closed[y:y+dy,x:x+dx].sum()
        if not (y>0 and .08*w<dx<.32*w and dy>.05*h and 1.2<dx/dy<2.3 and n>.58*dx*dy):
            continue
        roi=hsv[y:y+dy,x:x+dx]
        if not candidate[y:y+dy,x:x+dx].any():
            continue
        if np.ptp(roi[:,:,2])<60:
            continue
        rgb = np.median(img[y:y+dy,x:x+dx][candidate[y:y+dy,x:x+dx]],axis=0)[::-1]
        result.append((np.array([x,y,dx,dy],float),rgb))
    return result


def _monitor_row(samples, cameras, lens, t, shell, floor):
    try:
        from .blockout_spec import mesh_parts
    except ImportError:
        from blockout_spec import mesh_parts
    top = next((o for o in shell if o['name']=='室内天花'),None)
    if not top or np.ptp(cameras[:,:3,:3],axis=0).max()>.025 or np.ptp(cameras[:,:3,3],axis=0).max()>.10:
        return [],{}
    observations = {tick:_displays(img,valid) for tick,img,_,valid in samples}
    base = max(observations.values(),key=len)
    if not 3<=len(base)<=8:
        return [],{}
    boxes,colors,frames = [],[],set()
    for box,_ in base:
        matches = [(f,x,rgb) for f,items in observations.items() for x,rgb in items
                   if np.max(abs(x-box))<.23*box[3]]
        if len(set(f for f,_,_ in matches))<max(3,.35*len(samples)):
            continue
        boxes.append(np.median([x for _,x,_ in matches],axis=0))
        colors.extend(rgb for _,_,rgb in matches)
        frames.update(f for f,_,_ in matches)
    if (len(boxes)<3 or np.ptp([b[1] for b in boxes])>.35*np.median([b[3] for b in boxes])
            or np.ptp([b[2] for b in boxes])>.25*np.median([b[2] for b in boxes])):
        return [],{}
    cam = cameras[t]
    forward,right = _axes(cam)
    origin = cam[:3,3]
    ceiling = top['location'][2]
    wall = next(o for o in shell if o['name']=='室内远墙')
    back = (wall['location'][:2]-origin[:2])@forward
    all_verts,all_faces = [],[]
    for x,y,w,h in boxes:
        ray = _ray(cam,lens,x+.5*w,y)
        if ray[2]<.05:
            return [],{}
        depth = (ceiling-origin[2])/ray[2]
        width,height = w*depth/lens[0,0],h*depth/lens[1,1]
        if not .48<width<2.8 or not .25<height<1.6 or not 1.<depth<back-.3 or ceiling-height-floor<2.2:
            return [],{}
        center = origin+ray*depth
        center[2] -= height*.5
        _,verts,faces = mesh_parts(dict(kind='BOX',size=[width,.065,height]))[0]
        shift = len(all_verts)
        all_faces.extend([[shift+i for i in face] for face in faces])
        all_verts.extend([center+np.r_[right*dx+forward*dy,dz] for dx,dy,dz in verts])
    center = np.mean(all_verts,axis=0)
    row = primitive('HULL','Monitors',vertices=(np.asarray(all_verts)-center).tolist(),faces=all_faces,
                    location=center.tolist(),color=_linear(np.median(colors,axis=0)),source='repeated_display_row')
    # A display can switch from a dark image to a light one. Preserve the
    # measured colours on the screens, independently of the room lighting.
    tones = {}
    for tick,img,_,mask in samples:
        pixels = []
        for x,y,w,h in np.round(boxes).astype(int):
            crop = img[y:y+h,x:x+w][mask[y:y+h,x:x+w]]
            if len(crop)>=.72*w*h:
                pixels.append(np.median(crop,axis=0)[::-1])
        if len(pixels)>=3:
            tones[tick] = _linear(np.median(pixels,axis=0))
    if 2<=len(tones)<=32:
        row['tone_samples'] = sorted(tones.items())
    return [row],dict(samples=sorted(frames),rectangles=[b.tolist() for b in boxes])
