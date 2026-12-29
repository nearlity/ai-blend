"""Fit open lattice, posts and lintel from repeated openings in the RGB footage."""
import numpy as np

try:
    from .blockout_structure import _meshes
except ImportError:
    from blockout_structure import _meshes


def _openings(image, known):
    import cv2
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    smooth = cv2.GaussianBlur(gray, (0, 0), 4)
    dark = ((gray.astype(float) < smooth.astype(float) - 6) & known).astype('uint8')
    contours, _ = cv2.findContours(dark, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    cells = []
    for contour in contours:
        x, y, width, height = cv2.boundingRect(contour)
        if not (4 <= width <= w*.07 and 5 <= height <= h*.18 and y < h*.55 and .45*height < width < 1.65*height):
            continue
        if not .28 < cv2.contourArea(contour)/(height*width) < .76:
            continue
        shape = cv2.approxPolyDP(contour, .09*min(width, height)+.5, True).reshape(-1, 2) - [x, y]
        if not 4 <= len(shape) <= 7:
            continue
        # A diamond has its four extrema near the middle of each side.
        extrema = (shape[np.argmin(shape[:, 1]), 0]/width, shape[np.argmax(shape[:, 1]), 0]/width,
                   shape[np.argmin(shape[:, 0]), 1]/height, shape[np.argmax(shape[:, 0]), 1]/height)
        if all(.15 < value < .85 for value in extrema):
            cells.append([x+width/2, y+height/2, width, height])
    return np.array(cells, dtype=float).reshape(-1, 4)


def _lattice(cells, image=None):
    best = []
    # The rows of a receding porch tilt in the image. Evaluate candidate
    # directions from neighbouring centres rather than assuming level rows.
    for x, y, width, height in cells:
        delta=cells[:,:2]-[x,y]
        similar=np.max(abs(np.log(cells[:,2:]/[width,height])),axis=1)<.40
        near=similar & (delta[:,0]>.75*width) & (delta[:,0]<2.65*width)
        slopes=[0.,*(delta[near,1]/delta[near,0])]
        for slope in slopes:
            if abs(slope)>.32:continue
            candidates=cells[similar & (abs(delta[:,1]-delta[:,0]*slope)<.29*height)]
            candidates=candidates[np.argsort(candidates[:,0])]
            gaps=np.diff(candidates[:,0])
            cuts=np.flatnonzero((gaps<.63*width)|(gaps>2.3*width))+1
            for row in np.split(candidates,cuts):
                if len(row)<=max(2,len(best)):continue
                pitch=np.diff(row[:,0])
                if np.max(abs(pitch-np.median(pitch)))<.46*width:
                    best=row
    if 3 <= len(best) < 6 and image is not None:
        # Blurred recesses can lose one corner at the contour threshold. Check
        # additional cells directly against their image rather than completing
        # a regular grid beyond the end of a visible panel.
        import cv2
        gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
        xy=best[:,:2]
        step=np.median(np.diff(xy,axis=0),axis=0)
        width,height=np.median(best[:,2:],axis=0)
        rx,ry=max(2,round(width*.65)),max(2,round(height*.58))
        x,y=np.rint(xy[len(xy)//2]).astype(int)
        h,w=gray.shape
        if rx<=x<w-rx and ry<=y<h-ry:
            patch=gray[y-ry:y+ry+1,x-rx:x+rx+1]
            added=[]
            if patch.std()>10:
                for edge,sign in ((xy[0],-1),(xy[-1],1)):
                    for n in range(1,6):
                        cx,cy=np.rint(edge+sign*n*step).astype(int)
                        margin=max(2,round(.23*width))
                        if not (rx+margin<=cx<w-rx-margin and ry+margin<=cy<h-ry-margin):break
                        search=gray[cy-ry-margin:cy+ry+margin+1,cx-rx-margin:cx+rx+margin+1]
                        _,score,_,offset=cv2.minMaxLoc(cv2.matchTemplate(search,patch,cv2.TM_CCOEFF_NORMED))
                        if score<.77:break
                        added.append([cx+offset[0]-margin,cy+offset[1]-margin,width,height])
            if added:
                cells=np.vstack((cells,added));best=np.vstack((best,added))
    if len(best)<6:return None
    widths = np.median(best[:, 2:], axis=0)
    center = np.median(best[:, :2], axis=0)
    # Recover separated panels of the same measured lattice scale.
    selected = cells[(np.max(abs(np.log(cells[:, 2:]/widths)), axis=1) < .42)
                     & (abs(cells[:, 1]-center[1]) < 2.6*widths[1])]
    return selected


def _profile(image, known):
    import cv2
    h, w = known.shape
    lattice = _lattice(_openings(image, known),image)
    if lattice is None:
        return None
    lines = cv2.createLineSegmentDetector().detect(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY))[0]
    if lines is None:
        return None
    lines = lines[:, 0]
    dx, dy = (lines[:, 2:]-lines[:, :2]).T
    centers = (lines[:, 2:]+lines[:, :2])/2
    cell_h = np.median(lattice[:, 3])
    # Find a long supporting beam along the bottom edge of the observed lattice.
    options = []
    for (x, y, xx, yy), delta_x, delta_y in zip(lines, dx, dy):
        if abs(delta_x) < .09*w or abs(delta_y) > .32*abs(delta_x):
            continue
        slope = delta_y/delta_x
        intercept = y-slope*x
        below = intercept+slope*lattice[:, 0]-lattice[:, 1]
        supported = (below >= .2*cell_h) & (below <= 3*cell_h)
        if supported.sum() < 6 or np.ptp(lattice[supported, 0]) < w*.09:
            continue
        similar = (abs(dy-slope*dx) < .04*abs(dx)) & (abs(centers[:, 1]-slope*centers[:, 0]-intercept) < .35*cell_h)
        weight = min(1., abs(dx[similar]).sum()/w) * min(32, supported.sum())
        options.append((weight, slope, intercept, similar))
    if not options:
        return None
    _, slope, intercept, along = max(options, key=lambda v:v[0])
    cell_w = np.median(lattice[:, 2])
    use = (lattice[:, 1] < slope*lattice[:, 0]+intercept) & (lattice[:, 1] > slope*lattice[:, 0]+intercept-4*cell_h)
    lattice = lattice[use]
    if len(lattice) < 6:
        return None
    left = min(lines[along][:, [0, 2]].min(), lattice[:, 0].min()-cell_w/2)
    right = max(lines[along][:, [0, 2]].max(), lattice[:, 0].max()+cell_w/2)
    if right-left < w*.20:
        return None
    # Pair both sides of each post at the beam. Use the near-vertical edge slopes
    # themselves so a slight perspective convergence is retained.
    edges = []
    for x1,y1,x2,y2 in lines:
        if y1 > y2:
            x1,x2,y1,y2 = x2,x1,y2,y1
        if y2-y1 < .07*h or abs(x2-x1) > .18*(y2-y1):
            continue
        m = (x2-x1)/(y2-y1)
        at_beam = (x1+m*(intercept-y1))/(1-m*slope)
        base = slope*at_beam+intercept
        if left-cell_w <= at_beam <= right+cell_w and y1 < base+2.5*cell_h and y2 > base-2.8*cell_h:
            edges.append((float(at_beam),float(m),float(y2-y1)))
    # Single isolated dark shapes in lettering should not join the lattice rows.
    xs=np.sort(lattice[:,0])
    supported=xs[np.searchsorted(xs,xs+2.4*cell_w)-np.searchsorted(xs,xs-2.4*cell_w)>=5]
    groups=np.split(supported,np.flatnonzero(np.diff(supported)>2.5*cell_w)+1)
    groups=[g for g in groups if len(g)>=5]
    posts=[]
    plaque=None
    gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
    gy,gx=np.mgrid[:h,:w]
    for first,second in zip(groups,groups[1:]):
        l,r=first[-1]+.50*cell_w,second[0]-.50*cell_w
        gap=r-l
        if gap<=cell_w*.72:continue
        if gap < 6*cell_w:
            edge_candidates=[e for e in edges if l-cell_w*.5<e[0]<r+cell_w*.5]
            edge_l=[e for e in edge_candidates if e[0]<(l+r)/2]
            edge_r=[e for e in edge_candidates if e[0]>(l+r)/2]
            if edge_l and edge_r:
                x1=np.median([e[0] for e in edge_l]);x2=np.median([e[0] for e in edge_r])
                posts.append((float(x1),float(x2),float(np.median([e[1] for e in edge_candidates]))))
        elif gap < .44*w:
            inside=(gx>l)&(gx<r)&(gy<slope*gx+intercept-.36*cell_h)&(gy>max(0,lattice[:,1].min()-.45*cell_h))
            if inside.any() and np.mean(gray[inside]<70)>.72:
                plaque=(float(l),float(r))
    return dict(cells=lattice,panels=[(float(g[0]-cell_w/2),float(g[-1]+cell_w/2)) for g in groups],beam=(float(left),float(right),float(slope),float(intercept)),
                posts=posts,plaque=plaque,width=float(cell_w),height=float(cell_h))


def fit(samples, cameras, matrices, floor, far, video, cancel=lambda:None):
    import cv2
    if len(samples) < 2:
        return [], {}
    gh,gw = samples[0][2].shape
    if gh < 32 or gw < 64:
        return [], {}
    views=[]
    cap=cv2.VideoCapture(str(video))
    try:
        for index in np.unique(np.linspace(0,len(samples)-1,min(5,len(samples))).round().astype(int)):
            cancel()
            frame,_,depth,known=samples[index]
            cap.set(cv2.CAP_PROP_POS_FRAMES,frame)
            ok,img=cap.read()
            if not ok:continue
            rgb=cv2.resize(img,(gw*2,gh*2),interpolation=cv2.INTER_AREA)
            mask=cv2.resize(known.astype('uint8'),(gw*2,gh*2),interpolation=cv2.INTER_NEAREST)>0
            views.append((frame,depth,rgb,mask))
    finally:
        cap.release()
    seen=[]
    for frame,depth,rgb,mask in views:
        cancel()
        # Detection boxes extend over background above shoulders. Recover only
        # pixels whose actual RGB values persist at separated times in this cut.
        votes=np.zeros(mask.shape,np.uint8)
        for other,_,image,_ in views:
            if abs(other-frame)>=2:
                delta=cv2.absdiff(rgb,image)
                votes+=(np.max(delta,axis=2)<13)
        stable=cv2.morphologyEx((votes>=2).astype('uint8'),cv2.MORPH_OPEN,np.ones((3,3),'uint8'))>0
        obs=_profile(rgb,mask|stable)
        if obs is None and mask.mean() < .56:
            # A long architectural edge on visible background can border a
            # lattice that is entirely inside a coarse person rectangle.
            candidate=_profile(rgb,np.ones_like(mask))
            if candidate:
                l,r,m,b=candidate['beam']
                xs=np.arange(max(0,int(l)),min(mask.shape[1],int(r)+1))
                ys=np.clip(np.rint(m*xs+b).astype(int),0,mask.shape[0]-1)
                if len(xs) and (mask|stable)[ys,xs].mean()>.21:
                    obs=candidate
        if obs is not None:seen.append((frame,depth,obs))
    if len(seen)<2:return [],{}
    best=max(seen,key=lambda r:(len(r[2]['posts']),r[2]['plaque'] is not None,len(r[2]['cells'])))
    f,depth,obs=best
    # Reject unrelated patterns in different corners / at different scales.
    if not any(g!=f and abs(np.log(other['width']/obs['width']))<.4
               and abs(other['beam'][2]-obs['beam'][2])<.13
               and abs(other['beam'][3]-obs['beam'][3])<.22*gh for g,_,other in seen):
        return [],{}
    cells=obs['cells']
    z=depth[np.clip(np.rint(cells[:,1]/2).astype(int),0,gh-1), np.clip(np.rint(cells[:,0]/2).astype(int),0,gw-1)]
    z=z[np.isfinite(z)&(z>.1)]
    if not len(z):return [],{}
    d=max(float(np.median(z)),float(far)+.35,.8)
    k=matrices[f] if matrices.ndim==3 else matrices
    inv=np.linalg.inv(k);cam=cameras[f]
    def world(x,y,z):
        return cam[:3,:3]@((inv@[x/2,y/2,1])*z*[1,-1,-1])+cam[:3,3]
    def plate(coords,z,thick):
        front=np.asarray([world(x,y,z) for x,y in coords]);return front,front-cam[:3,2]*thick
    l,r,m,b=obs['beam'];ww,hh=obs['width'],obs['height']
    y=lambda x:m*x+b
    thick=max(.05,.018*d);rows=[]
    def quad(l,r,top,bottom):
        return [(l,y(l)+top),(r,y(r)+top),(r,y(r)+bottom),(l,y(l)+bottom)]
    rows+=list(_meshes('门廊横梁',[plate(quad(l,r,-.12*hh,.46*hh),d,thick*2)],[.51,.49,.45]))
    # Work in image coordinates relative to the lintel. Each measured screen
    # panel clips both diagonal families, leaving real openings between slats.
    rise = max(hh, float(np.percentile(y(cells[:, 0])-cells[:, 1]+cells[:, 3]/2, 95)))
    slats = []
    for left, right in obs['panels']:
        if right-left < ww:
            continue
        top, bottom = -rise, -.12*hh
        if y((left+right)/2)-rise < gh*.16:
            top = min(top, -max(y(left), y(right))-1)
        span = bottom-top
        if span <= 0:
            continue
        pitch = max(ww*1.24, (right-left)/72)
        half = max(.52, .085*ww)
        for direction in (ww/hh, -ww/hh):
            for origin in np.arange(left-abs(direction)*span, right+abs(direction)*span+pitch, pitch):
                bounds = sorted((top+(left-origin)/direction, top+(right-origin)/direction))
                low, high = max(top,bounds[0]), min(bottom,bounds[1])
                if high-low < 1:
                    continue
                x0, x1 = origin+direction*(low-top), origin+direction*(high-top)
                # Cap both faces at the panel edges, including the half-width.
                corners = [(np.clip(u+off,left,right),v) for u,v,off in
                           ((x0,low,-half),(x0,low,half),(x1,high,half),(x1,high,-half))]
                slats.append(plate([(u,y(u)+v) for u,v in corners],d+thick*.25,thick*.4))
    rows.extend(_meshes('门廊格栅',slats,[.44,.43,.40]))
    columns=[]
    for x1,x2,slope in obs['posts']:
        top=y((x1+x2)/2)-rise
        if top < gh*.16:
            top = min(top, -1.)
        points=np.array([world(x1,top,d),world(x2,top,d)])
        # Extend to the common floor, keeping posts upright in world space.
        lower=points.copy();lower[:,2]=np.minimum(floor,points[:,2]-.15)
        face=np.stack([*points,lower[1],lower[0]])
        columns.append((face,face-cam[:3,2]*thick*2))
    if columns:rows+=list(_meshes('门廊立柱',columns,[.47,.46,.43]))
    if obs['plaque'] is not None:
        x1,x2=obs['plaque'];rise=max(.8*hh, np.percentile(y(cells[:,0])-cells[:,1],90)+hh*.5)
        rows+=list(_meshes('横匾',[plate(quad(x1,x2,-rise,-.12*hh),d-.3*thick,thick)],[.28,.28,.27]))
    return rows,dict(lattice_frame=int(f),confirmed_frames=[int(s[0]) for s in seen],
                     measured_cells=len(cells),posts=len(columns),plaque=obs['plaque'] is not None,
                     reference_depth=d,beam=[l/2,r/2,m,b/2],post_centers=[(a+b)/4 for a,b,_ in obs['posts']])
