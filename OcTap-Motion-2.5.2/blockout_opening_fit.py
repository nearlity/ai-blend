"""Attach static doors and windows only to measured indoor boundaries.

The worker already has masked colour/depth frames, independently tracked objects,
and metric body joints. Never infer a door from a semantic label or an opening
alone. Preserve dynamic entrances and stock fixtures.
"""
import numpy as np

try:
    from .blockout_spec import primitive
except ImportError:
    from blockout_spec import primitive


def _segments(image, visible):
    import cv2
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    raw = cv2.createLineSegmentDetector().detect(gray)[0]
    h, w = gray.shape
    up, across = [], []
    if raw is not None:
        lines = raw[:, 0].astype(float)
        dx, dy = abs(lines[:, 2]-lines[:, 0]), abs(lines[:, 3]-lines[:, 1])
        for seg in lines[((dy > .13*h) & (dx < .15*dy)) | ((dx > .052*w) & (dy < .83*dx))]:
            a, b = seg.reshape(2, 2)
            x, y = np.rint(np.linspace(a, b, 15)).astype(int).T
            valid = visible[y.clip(0, h-1), x.clip(0, w-1)]
            if not valid.all():
                # A passerby can hide one end of a jamb. Keep only its longest
                # uninterrupted background segment, never bridge a person.
                runs = np.flatnonzero(np.diff(np.r_[0,valid,0])).reshape(-1,2)
                if not len(runs):
                    continue
                start,end = max(runs, key=lambda run: run[1]-run[0])
                if end-start < 8:
                    continue
                a,b = np.linspace(a,b,len(valid))[[start,end-1]]
            if abs(b[1]-a[1]) > abs(b[0]-a[0]):
                up.append((a, b) if a[1] < b[1] else (b, a))
            else:
                across.append((a, b) if a[0] < b[0] else (b, a))
    return gray, up, across


def _patch(depth, valid, center, radius):
    x, y = np.rint(center).astype(int)
    if not (0 <= x < depth.shape[1] and 0 <= y < depth.shape[0]):
        return np.nan
    box = np.s_[max(0,y-radius):y+radius+1, max(0,x-radius):x+radius+1]
    values = depth[box][valid[box]]
    if len(values) < radius or not np.isfinite(values).all():
        return np.nan
    return float(np.median(values))


def _open(gray, up, across, depth, known):
    # A receding lower edge of a partly open door, a depth break at its
    # free upright, a return edge behind it and an independent threshold.
    h, w = gray.shape
    hits = []
    for a, b in across:
        heel, tip = (a, b) if a[1] > b[1] else (b, a)
        span = abs(heel[0]-tip[0])
        sign = np.sign(tip[0]-heel[0])
        if not (.075*w < span < .33*w and .25*span < heel[1]-tip[1] < .8*span
                and .52*h < heel[1] < .90*h):
            continue
        if not any(np.linalg.norm(bottom-tip) < .14*span and (bottom[1]-top[1]) > .165*h
                   for top, bottom in up):
            continue
        if not any(abs(q[0]-heel[0]) < .48*span and heel[1]-q[1] < .30*h
                   and p[1] < heel[1]-.28*h for p,q in up):
            continue
        for lo, hi in across:
            start, end = (lo, hi) if sign > 0 else (hi, lo)
            width = (end[0]-heel[0])*sign
            if not (np.linalg.norm(start-tip) < .14*span and 1.35*span < width < 2.8*span
                    and .18*(width-span) < end[1]-tip[1] < .85*(width-span)):
                continue
            sills = []
            for left, right in across:
                near, far = (left, right) if sign > 0 else (right, left)
                run = abs(far[0]-near[0])
                if not (.34*width < run < 1.13*width and abs(far[1]-near[1]) < .22*run
                        and (near[0]-heel[0])*sign > -.10*width and (far[0]-end[0])*sign < .1*width):
                    continue
                slope = (far[1]-near[1])/(far[0]-near[0])
                y0 = near[1]+(heel[0]-near[0])*slope
                y1 = near[1]+(end[0]-near[0])*slope
                if abs(y0-heel[1]) < .13*width and end[1]+.06*width < y1 < end[1]+.53*width:
                    sills.append((run, y0, y1))
            if not sills:
                continue
            _, y0, y1 = max(sills)
            # Both jamb edges need support independent of the two diagonals.
            if not any(abs(q[0]-end[0]) < .18*width and q[1] > y1-.37*h
                       and p[1] < y1-.31*h for p,q in up):
                continue
            offset = np.array([0., -.17*h])
            near = _patch(depth, known, heel+offset, 4)
            leaf = _patch(depth, known, .53*heel+.47*tip+offset, 4)
            rim = _patch(depth, known, np.array([end[0]+.13*width*sign,y1])+offset, 5)
            if not (near > .5 and rim > .5 and 1.045*near < leaf < 1.45*near and leaf > 1.10*rim):
                continue
            hits.append((np.array([[heel[0],y0], [end[0],y1], tip]), sign))
    return hits[0] if len(hits) == 1 else None


def _detections(view, kind):
    tracks = []
    for obj in view.get('visible', ()):
        by_frame = {}
        for item in obj.get('samples', ()):
            try:
                if item.get('kind') != kind or not float(item.get('confidence',0)) >= .50:
                    continue
                box = np.asarray(item.get('box',()),float)
                tick = int(item['frame'])
            except (ValueError, TypeError, KeyError, OverflowError):
                continue
            if (box.shape == (4,) and np.all((box > .025) & (box < .975))
                    and tick>=0 and np.all(box[2:]-box[:2] > .12)):
                by_frame[tick] = box
        if len(by_frame) >= 2:
            frames = sorted(by_frame)
            tracks.append((np.array(frames), np.array([by_frame[t] for t in frames])))
    return tracks[0] if len(tracks) == 1 else None


def _framed(gray, up, across, depth, known, expected, window):
    h, w = gray.shape
    x, y, r, b = expected*[w, h, w, h]
    width, height = r-x, b-y
    if not .32 < width/height < (2.5 if window else .93):
        return None
    pair = []
    for side in (x, r):
        lines = [(p,q) for p,q in up if abs(p[0]-side) < .14*width
                 and abs(y-p[1]) < .13*height and q[1]-p[1] > .45*height
                 and abs(q[0]-side) < .21*width and q[1] < b+.105*height]
        if not lines:
            return None
        pair.append(min(lines,key=lambda line: abs(line[0][0]-side) + .25*abs(line[1][1]-b)))
    (p,q),(u,v) = pair
    if max(q[1], v[1]) < b-.10*height:
        return None
    for level in ([y, b] if window else [y]):
        bars = [(a,z) for a,z in across if abs(a[1]-level) < .11*height and abs(z[1]-level) < .11*height]
        full = any(z[0]-a[0] > .56*width and abs(a[0]-x) < width*.3 and abs(z[0]-r) < width*.3
                   for a,z in bars)
        # A narrow mullion often splits both horizontal rails at the centre.
        if not full and not (window and any(
                abs(a[0]-x)<.10*width and abs(f[0]-r)<.10*width and
                abs(m[0]-.5*(x+r))<.09*width and abs(n[0]-.5*(x+r))<.09*width
                and abs(m[1]-n[1])<.05*height for a,m in bars for n,f in bars)):
            return None
    # A genuine continuous panel must have depth support on both sides and
    # across the middle. A recessed passage through empty space must stay open.
    def between(frac, scale):
        return ((1-frac)*p+frac*u)*(1-scale)+((1-frac)*q+frac*v)*scale
    z = [_patch(depth,known,between(f,.23),4) for f in (.04,.5,.96)]
    if not (np.all(np.isfinite(z)) and min(z)>.5 and max(z)<min(z)*1.11):
        return None
    # A bright pane must have a measured sill AND an internal divider.
    # A wall picture / ordinary dark mirror gets no window based on its label.
    if window:
        roi = np.s_[round(y+.12*height):round(b-.12*height),round(x+.1*width):round(r-.1*width)]
        valid = known[roi]
        if not valid.any() or valid.mean()<.67 or np.median(gray[roi][valid]) < 155:
            return None
    # Detect a vertical internal stile, without assuming a double door.
    yy = np.linspace(.14,.42,24)
    pos = np.array([between(.5,t) for t in yy])
    delta = max(2, round(width*.032))
    xx = np.rint(pos[:,0]).astype(int)[:,None]+np.arange(-2*delta,2*delta+1)
    yy = np.rint(pos[:,1]).astype(int)[:,None]
    if np.min(xx)<0 or np.max(xx)>=w or np.min(yy)<0 or np.max(yy)>=h:
        return None
    strip = gray[yy,xx].astype(float)
    ridge = (strip[:,:-2*delta]+strip[:,2*delta:])*.5-strip[:,delta:-delta]
    seam = bool(np.max(np.mean(ridge>3,axis=0))>.62 and known[yy,xx].mean()>.68)
    if window and not seam:
        return None
    low = np.array([q,v]).copy()
    low[:,1] = np.maximum(low[:,1],b-.012*height)
    return np.vstack([low,p,u]), float(np.median(z)), seam



def _solution(records, lenses, cameras, basis, origin, width, height, window, opened):
    # Convert direct observations to one wall-local metric basis. The door
    # threshold is allowed to be raised only when its actual edge was seen.
    votes = []
    for t, hit in records:
        uv = hit[0]
        xyz = np.c_[uv,np.ones(len(uv))] @ np.linalg.inv(lenses[t]).T
        rays = (xyz*[1,-1,-1]) @ cameras[t,:3,:3].T @ basis.T
        eye = (cameras[t,:3,3]-origin) @ basis.T
        if min(rays[:,1]) < .5 or eye[1] >= -.5:
            continue
        if not (opened or window):
            if max(rays[:2,2]) >= -.08:
                continue
            dist = np.mean(-eye[2]/rays[:2,2])
            if not .80 < dist/hit[1] < 1.20:
                continue
            plane = np.mean(eye[1]+rays[:2,1]*dist)
            if not -1.75 < plane < -.14:
                continue
        else:
            plane = 0.
            if window and not .75 < (-eye[1]/np.mean(rays[:,1]))/hit[1] < 1.30:
                continue
        points = eye + rays*((plane-eye[1])/rays[:,1:2])
        left, right = sorted(points[:2,0])
        bottom = float(points[:2,2].mean())
        if opened:
            if abs(points[0,2]-points[1,2]) > .23 or not -.04 < bottom < .32:
                continue
            top = height
            hinge = points[0,0]
            dx = (points[2,0]-hinge)*hit[1]
            slope = rays[2,0]*hit[1]/rays[2,1]
            radius = right-left
            delta = (1+slope**2)*radius**2-dx**2
            if delta <= 0:
                continue
            depth = (np.sqrt(delta)-dx*slope)/(1+slope**2)
            angle = np.arctan2(depth,dx+depth*slope)
            if not .45 < angle < 1.46:
                continue
            angle *= hit[1]
            bottom = max(0.,bottom)
        else:
            if abs(points[0,2]-points[1,2]) > .18:
                continue
            if not window:
                bottom = 0.
            left = .5*(left+points[2,0])
            right = .5*(right+points[3,0])
            top = float(points[2:,2].mean())
            angle = 0.
        if not (.09 < left < right < width-.09 and top <= height+.005):
            continue
        if window:
            if not (.42 < bottom and .4 < top-bottom < 2.0 and .36 < right-left < 2.4):
                continue
        elif not (.61 < right-left < 1.85 and 1.73 < top-bottom < 2.65):
            continue
        votes.append((t,[left,right,plane,bottom,top,angle]))
    if len(votes) < 3:
        return None
    values = np.asarray([v for _,v in votes])
    pose = np.median(values,axis=0)
    if not np.all(np.abs(values-pose) < np.array([.13,.13,.18,.11,.11,.13])):
        return None
    idx = [int(t) for t,_ in votes]
    if idx[-1]-idx[0] < .24*len(cameras):
        return None
    confirmed = {t for t,hit in records if t in idx and not opened and hit[2]}
    return pose,idx,len(confirmed)>=2


def _surface_color(samples, records, frames, opened):
    # Use only visible interior pixels. Keep a neutral clay fallback when
    # the panel is mostly concealed or measured colours disagree.
    hits = {t:hit[0] for t,hit in records}
    palette = []
    for t,img,_,known,visible in samples:
        if t not in frames:
            continue
        uv = hits[t]
        if opened:
            at = .66*uv[0]+.34*uv[2]-[0.,.18*len(img)]
        else:
            at = .29*(.68*uv[0]+.32*uv[1])+.71*(.68*uv[2]+.32*uv[3])
        x,y = np.rint(at).astype(int)
        box = np.s_[max(0,y-4):y+5,max(0,x-4):x+5]
        pixels = img[box][known[box]&visible[box]]
        if len(pixels)>=32:
            palette.append(np.median(pixels[:,::-1],axis=0)/255.)
    if len(palette)>=2:
        rgb = np.median(palette,axis=0)
        if np.max(np.linalg.norm(palette-rgb,axis=1)) < .23:
            return np.clip(((rgb+.055)/1.055)**2.4,.065,.78).tolist()
    return [.38,.38,.38]


def _frame(pose, opening, window, double, ceiling, origin, basis, color):
    left,right,plane,bottom,top,angle = pose
    span = right-left
    trim = min(.061,.055*span)
    vertices, faces = [], []
    def member(x, y, dx, dy, thick, lo, hi):
        vec = np.array([dx,dy])
        half = np.array([-dy,dx])*.5*thick/np.linalg.norm(vec)
        start = np.array([x,y])
        ring = [start-half,start+vec-half,start+vec+half,start+half]
        base = len(vertices)
        vertices.extend([[*xy,z] for z in [lo,hi] for xy in ring])
        for face in ((0,3,2,1),(4,5,6,7),(0,1,5,4),(1,2,6,5),(2,3,7,6),(3,0,4,7)):
            faces.append([base+i for i in face])

    high = min(ceiling,top)
    start = bottom+trim if window else bottom
    cap = high-trim
    # Retain a narrow reveal to the room envelope instead of a floating panel.
    depth = .115 if opening else (.061 if window else -plane+.05)
    center = plane-.052+.5*depth
    for x in (left-trim,right):
        member(x,center,trim,0,depth,start,cap-.002)
    member(left-trim,center,span+2*trim,0,depth,cap,high-.002)
    if window:
        member(left-trim,center,span+2*trim,0,depth,bottom,start-.002)
    if opening:
        if bottom > .02:
            member(left,-.012,span,0,.205,0,bottom-.002)
        direction = 1 if angle>0 else -1
        step = span-.033
        hinge = left+.017 if angle>0 else right-.017
        member(hinge,.036,step*np.cos(angle)*direction,step*abs(np.sin(angle)),.033,start+.01,cap-.004)
    else:
        count = 2 if double else 1
        for part in range(count):
            member(left+.004+part*span/count,plane-.017,span/count-.008,0,.025,start+.006,cap-.004)
        if double:
            member((left+right)*.5-.011,plane-.038,.022,0,.014,start+.006,cap-.004)
    verts = np.array(vertices) @ basis + origin
    center = (verts.min(0)+verts.max(0))*.5
    name = '窗框与窗扇' if window else ('半开门与门框' if opening else ('双扇门与门框' if double else '门扇与门框'))
    return primitive('HULL',name,location=center.tolist(),vertices=(verts-center).tolist(),faces=faces,
                     size=np.ptp(verts,axis=0).tolist(),source='measured_room_opening',
                     color=color)


def _recess(wall, pose, origin, basis, width, height):
    # Replace only the interior of the synthetic, flat, four-corner far wall.
    # Its ID, exterior boundary, world transform, material and camera stay fixed.
    left,right = pose[:2]
    rail = min(.061,.055*(right-left))
    strips = [(0,left,0,height),(right,width,0,height),(left,right,height-rail,height)]
    verts,faces = [],[]
    for a,b,lo,hi in strips:
        faces.append(list(range(len(verts),len(verts)+4)))
        verts.extend([[a,0.,lo],[b,0.,lo],[b,0.,hi],[a,0.,hi]])
    return dict(wall,vertices=(np.asarray(verts)@basis+origin-wall['location']).tolist(),faces=faces)


def fit(shot, view, layout, rows, report, samples, lenses, cameras, bodies):
    """Return a complete replacement list and evidence, or None (no mutation)."""
    if (layout.get('setting')!='indoor' or layout.get('space') not in ('room','hallway')
            or layout.get('framing')!='wide' or layout.get('camera')!='static'
            or not samples or len(samples)<3 or not bodies or len(bodies)!=len(shot.get('actors',()))
            or any(shot.get(k) for k in ('stack_contact','detail_proxy','hand_detail','vehicle_observations'))
            or report.get('registered_from') or report.get('entrance_door') or len(rows)>298
            or report.get('enclosure',{}).get('source')!='semantic_room_and_masked_depth'):
        return None
    old = [str((r.get('set_part') or {}).get('id','')).lower() for r in rows]
    labels = {str(k).lower() for k in (layout.get('landmarks') or ())}
    door = (bool(labels & {'door','doorway'}) and 'furniture.door' not in old
            and not any(r['kind']=='DOOR' or '门' in r['name'] or r.get('swing') for r in rows))
    window = (bool(labels & {'window','windows'}) and 'furniture.window' not in old
              and not any(r['kind']=='MIRROR' or '窗' in r['name'] or '镜' in r['name'] for r in rows))
    door_track = _detections(view,'door') if door else None
    window_track = _detections(view,'window') if window else None
    openings = report.get('structures',{}).get('openings',())
    if not ((door and openings) or window_track):
        return None
    index = [i for i,row in enumerate(rows) if row['name']=='室内远墙' and row['kind']=='HULL']
    if len(index)!=1:
        return None
    wall = rows[index[0]]
    if (wall.get('faces')!=[[0,1,2,3]] or len(wall.get('vertices',[]))!=4
            or any(wall.get('rotation',())) or wall.get('sample_range')):
        return None
    points = np.array(wall['vertices'])+wall['location']
    origin = points[0]
    width, height = np.linalg.norm(points[[1,3]]-origin,axis=1)
    if not (width>1.2 and height>1.8 and np.isfinite(points).all()):
        return None
    axis = (points[1]-origin)/width
    up = np.array([0.,0.,1.])
    basis = np.stack([axis,np.cross(up,axis),up])
    if (abs(axis[2])>1e-6 or not np.allclose(points[[2,3]],points[[1,0]]+up*height)
            or np.min(-cameras[:,:3,2]@basis[1]) < .86):
        return None
    lenses = np.broadcast_to(lenses,(len(cameras),3,3))
    if not np.isfinite(cameras).all() or not np.isfinite(lenses).all() or np.any(np.abs(np.linalg.det(lenses))<1e-8):
        return None
    open_hits, closed_hits, window_hits = [], [], []
    for t,image,z,known,visible in samples:
        gray, uprights, across = _segments(image,visible)
        if door and openings:
            hit = _open(gray,uprights,across,z,known)
            if hit:
                open_hits.append((t,hit))
        for is_window,track,buffer in ((False,door_track,closed_hits),(True,window_track,window_hits)):
            if not track or not (is_window or openings):
                continue
            target = np.array([np.interp(t,track[0],values) for values in track[1].T])
            hit = _framed(gray,uprights,across,z,known,target,is_window)
            if hit:
                buffer.append((t,hit))
    if len(open_hits)>=2 and len(closed_hits)>=2:
        return None  # a changing leaf or unrelated openings need their own solver
    output = list(rows)
    proof = []
    occupied = []
    for records,is_window,opened in ((open_hits,False,True),(closed_hits,False,False),(window_hits,True,False)):
        if (not is_window and proof) or len(records)<3:
            continue
        solution = _solution(records,lenses,cameras,basis,origin,width,height,is_window,opened)
        if not solution:
            continue
        pose,frames,double = solution
        left,right,plane,bottom,top,angle = pose
        if any(left<hi+.16 and right>lo-.16 for lo,hi in occupied):
            continue
        color = _surface_color(samples,records,frames,opened)
        row = _frame(pose,opened,is_window,double,height,origin,basis,color)
        xyz = (np.array(row['vertices'])+row['location']-origin) @ basis.T
        lo,hi = xyz.min(0),xyz.max(0)
        if (not np.isfinite(xyz).all() or lo[0]<0 or hi[0]>width or lo[2]<-.001 or hi[2]>height+.001):
            continue
        joints = np.concatenate([np.asarray(body).reshape(-1,3) for body in bodies])
        if not len(joints):
            continue
        gap = float(lo[1]-np.max((joints-origin)@basis[1]))
        if not gap>.25:
            continue
        # Do not cut through existing structure or move a previously fitted item.
        blocked, backing = False, False
        for other in rows:
            if other is wall or other['name'] in ('地面','室内天花'):
                continue
            local = (np.array(other['location'])-origin)@basis.T
            if other['kind']=='HULL' and not any(other.get('rotation',())):
                corners = np.asarray(other['vertices'])@basis.T+local
                low,high = corners.min(0),corners.max(0)
                # Never expose an empty void by cutting the synthetic rear plane.
                if (low[1] > hi[1]+.025 and low[0] < left and high[0] > right
                        and low[2] < bottom and high[2] > top and not other.get('sample_range')):
                    backing = True
            else:
                radius = .5*np.linalg.norm(other.get('size',[1.,1.,1.]))
                low,high = local-radius,local+radius
            if np.all(high>lo-.025) and np.all(low<hi+.025):
                blocked = True
                break
        if blocked or (opened and not backing):
            continue
        if opened:
            output[index[0]] = _recess(wall,pose,origin,basis,width,height)
        names=['左框','右框','上框']
        if is_window:
            names.append('下框')
        if opened and bottom>.02:
            names.append('门槛')
        if double:
            names+=['左扇','右扇','中缝']
        else:
            names.append('窗扇' if is_window else '门扇')
        row['edit_regions']=[[name,8,frames] for name in names]
        output.append(row)
        occupied.append((left,right))
        proof.append(dict(kind='window' if is_window else 'door',frames=frames,opened=opened,
                          width=float(right-left),height=float(top-bottom),sill=float(bottom),
                          angle=float(angle),body_clearance=float(gap),double_panel=bool(double)))
    return (output,proof) if proof else None
