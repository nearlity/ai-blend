"""Fit receding hallway walls from a shared image vanishing point and repeated openings."""
import numpy as np


def _lines(image, known):
    import cv2
    h, w = known.shape
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    enhanced = cv2.createCLAHE(2., (6, 4)).apply(gray)
    detected = cv2.createLineSegmentDetector().detect(enhanced)[0]
    if detected is None:
        return gray, np.empty((0, 4)), []
    diagonals, verticals = [], []
    for segment in detected[:, 0]:
        a, b = segment[:2], segment[2:]
        delta = b - a
        length = np.linalg.norm(delta)
        if length < max(6., .07 * h):
            continue
        pixels = np.rint(a + np.linspace(.04, .96, 11)[:, None] * delta).astype(int)
        if known[pixels[:, 1].clip(0, h-1), pixels[:, 0].clip(0, w-1)].mean() < .83:
            continue
        dx, dy = np.abs(delta)
        if dx < max(1.8, dy * .14) and dy > .12 * h:
            verticals.append((float((a[0]+b[0])*.5), float(min(a[1],b[1])), float(max(a[1],b[1]))))
        elif dx > .027 * w and .19 * dx < dy < 3.8 * dx and length > .04 * w:
            diagonals.append(segment.astype(float))
    return gray, np.asarray(diagonals).reshape(-1, 4), verticals


def _vanishing(lines, shape):
    h, w = shape
    if len(lines) < 3:
        return []
    start, end = lines[:, :2], lines[:, 2:]
    directions = end - start
    lengths = np.linalg.norm(directions, axis=1)
    normals = directions[:, [1,0]] * [1,-1] / lengths[:, None]
    constant = np.sum(normals * start, axis=1)
    centers = (start + end) * .5
    candidates = {}
    for i in range(len(lines)):
        for j in range(i):
            mat = normals[[i,j]]
            if abs(np.linalg.det(mat)) < .32:
                continue
            pt = np.linalg.solve(mat, constant[[i,j]])
            if not .10*w < pt[0] < .92*w or not .05*h < pt[1] < 1.10*h:
                continue
            cell = tuple(np.rint(pt/3).astype(int))
            if cell in candidates:
                continue
            near = (np.abs(normals@pt - constant) < max(2.4,.009*w)) & (np.abs(centers[:,0]-pt[0]) > .033*w)
            left, right = near & (centers[:,0]<pt[0]), near & (centers[:,0]>=pt[0])
            if not left.any() or not right.any():
                continue
            weight = min(lengths[left].sum(), lengths[right].sum()) + .28*lengths[near].sum()
            candidates[cell] = (float(weight),pt,near)
    return sorted(candidates.values(), key=lambda v:v[0], reverse=True)[:16]


def _ceiling_panels(gray, known, vp):
    import cv2
    h,w = gray.shape
    smooth = cv2.GaussianBlur(gray.astype('f'), (0,0), 3.2)
    mask = (gray > max(55.,np.percentile(gray[known],75))) & (gray-smooth > 13) & known
    _,_,stats,centers = cv2.connectedComponentsWithStats(mask.astype('uint8'))
    parts = []
    for (x,y,bw,bh,area),(cx,cy) in zip(stats[1:],centers[1:]):
        if not (2 <= bw <= .24*w and 1 <= bh <= .10*h and 1.6 <= bw/bh <= 18 and area>=.35*bw*bh):
            continue
        if cy > vp[1]-2 or abs(cx-vp[0]) > (.40*(vp[1]-cy)+4):
            continue
        parts.append((float(cx),float(cy),int(bw),int(bh)))
    parts.sort(key=lambda x:x[1])
    best=[]
    for j,a in enumerate(parts):
        groups=[a]
        for b in parts[j+1:]:
            prev=groups[-1]
            scale=(vp[1]-b[1])/(vp[1]-a[1])
            if b[1]-prev[1] < 2 or scale <= 0 or not .50 <= b[2]/max(1.,a[2]*scale) <= 1.75:
                continue
            x=vp[0]+(a[0]-vp[0])*scale
            if abs(b[0]-x) < max(3.,.11*(vp[1]-b[1])) and b[2]<=prev[2]+1:
                groups.append(b)
        if len(groups)>len(best):
            best=groups
    return best if len(best)>=3 and best[0][2] >= 1.5*best[-1][2] else []


def _jambs(verticals, vp, w, h):
    groups=[]
    for x,top,bottom in sorted(verticals):
        if abs(x-vp[0]) < .026*w:
            continue
        if groups and x-groups[-1][0] <= 2.7:
            old=groups[-1]
            groups[-1]=((x+old[0])*.5,min(top,old[1]),max(bottom,old[2]))
        else:
            groups.append((x,top,bottom))
    return [[q for q in groups if sign*(q[0]-vp[0])>0] for sign in [-1,1]]



def _baseboards(lines, sides, vp, shape):
    h,w=shape
    near=[]
    for i,sign in enumerate((-1,1)):
        family=[]
        for x,y,a,b in lines:
            cx=.5*(x+a);cy=.5*(y+b)
            slope=(b-y)/(a-x)
            if sign*(cx-vp[0])>.11*w and cy>vp[1]+.15*h and sign*slope>.35:
                family.append((slope,np.hypot(a-x,b-y)))
        if not family:
            return None
        slope=float(max(family,key=lambda v:v[1])[0])
        aligned=[q for q in sides[i] if abs(q[2]-(vp[1]+slope*(q[0]-vp[0])))<.14*h and q[2]-q[1]>.20*h]
        near.append((slope,len(family),aligned))
    if min(item[1] for item in near)<1 or sum(item[1] for item in near)<3:
        return None
    good=max(near,key=lambda v:len(v[2]))[2]
    if len(good)<3 or np.ptp([v[0] for v in good])<.10*w:
        return None
    if max(map(len,sides))<7:
        return None
    return [item[0] for item in near]

def _observation(image,known):
    import cv2
    gray,lines,verticals=_lines(image,known)
    h,w=gray.shape
    if len(verticals)<5 or len(lines)<3:
        return None
    # When no ceiling modules are visible, posts of a railing can mimic doors.
    # A closed wall must also present large continuous areas of plain surface.
    blur=cv2.GaussianBlur(gray.astype('f'),(0,0),2.2)
    texture_floor=max(6.,.05*np.ptp(np.percentile(gray[known],[5,95])))
    flat_wall=np.mean(abs(gray[known]-blur[known])>texture_floor)<.17
    best=None
    for weight,pt,near in _vanishing(lines,(h,w)):
        if weight < .27*w:
            continue
        sides=_jambs(verticals,pt,w,h)
        if max(map(len,sides))<4 or sum(map(len,sides))<6:
            continue
        panels=_ceiling_panels(gray,known,pt)
        boards = _baseboards(lines[near],sides,pt,(h,w)) if not panels and flat_wall else None
        if not panels and boards is None:
            continue
        score=weight*(1+min(len(panels),7)*.16)
        if best is None or score>best['score']:
            best=dict(vp=pt,score=score,sides=sides,panels=panels,lines=lines[near],boards=boards)
    return best


def _edge_slope(observation, sign, upper, default):
    vx, vy = observation['vp']
    values = []
    for x, y, a, b in observation['lines']:
        if sign * ((x+a)/2-vx) <= 0:
            continue
        slope = (b-y)/(a-x)
        if sign*slope*(-1 if upper else 1) < .17:
            continue
        values.append((abs(slope), np.hypot(a-x, b-y)))
    if not values:
        return default
    # The outer ceiling/wall boundary is above the nearer door lintels.
    if upper:
        return max(v[0] for v in values if v[1] >= .35*max(t[1] for t in values))
    return max(values, key=lambda v: v[1])[0]


def _openings(side, gray, mask, vp, sign, upper, lower):
    """Pair two measured upright jambs only when the intervening slab differs from the wall."""
    h, w = gray.shape
    vx, vy = vp
    jambs = sorted(side, key=lambda q: abs(q[0]-vx))
    candidates = []
    for i, (xi, ti, bi) in enumerate(jambs[:-1]):
        di = abs(xi-vx)
        for j in range(i+1, min(len(jambs), i+4)):
            xj, tj, bj = jambs[j]
            dj = abs(xj-vx)
            width = dj-di
            if not max(3., .065*dj) <= width <= .54*dj or min(bi-ti,bj-tj) < max(.135*h,.18*di):
                continue
            top = max(ti, tj, vy-upper*di)
            bottom = min(bi, bj, vy+lower*di)
            if bottom-top < max(5.,.14*di):
                continue
            y0 = max(0,int(top+.12*(bottom-top)))
            y1 = min(h,int(bottom-.08*(bottom-top))+1)
            inner, outer = sorted([xi,xj])
            def band(a,b):
                l,r = max(0,int(np.rint(a))), min(w,int(np.rint(b))+1)
                if y1<=y0 or r<=l:
                    return None
                valid=mask[y0:y1,l:r]
                if valid.mean()<.65:
                    return None
                return float(np.median(gray[y0:y1,l:r][valid]))
            core=band(inner+.25*width,outer-.25*width)
            adjacent=[v for v in (band(inner-.44*width,inner-.12*width),band(outer+.12*width,outer+.44*width)) if v is not None]
            if core is None or not adjacent:
                continue
            contrast=max(abs(v-core) for v in adjacent)
            if contrast < max(8., .075*(core+20.)):
                continue
            # A true jamb continues to separate two surfaces down the wall.
            # A thin handrail or the edge of a pool of light cannot establish an opening.
            evidence=[]
            grow=max(2,min(5,round(width*.14)))
            for x in (inner,outer):
                ix=int(round(x))
                l=max(0,ix-grow-1);r=min(w,ix+grow+2)
                if ix-1<=l or ix+2>=r:
                    break
                A=gray[y0:y1,l:ix-1]
                B=gray[y0:y1,ix+2:r]
                valid=(mask[y0:y1,l:ix-1].mean(axis=1)>.65)&(mask[y0:y1,ix+2:r].mean(axis=1)>.65)
                if valid.sum()<4:
                    break
                delta=np.median(A[valid],axis=1)-np.median(B[valid],axis=1)
                evidence.append(float(max(np.mean(delta>=5.),np.mean(delta<=-5.))))
            if len(evidence)!=2 or min(evidence)<.55:
                continue
            # Clipped tops cannot measure a lintel. Use the other visible jamb,
            # or an upper bound below the ceiling when both lintels leave frame.
            ratios=[(vy-t)/d for d,t in ((di,ti),(dj,tj)) if t>2]
            rise=float(np.clip(np.median(ratios) if ratios else .74*upper,.14*upper,.94*upper))
            score=contrast*np.sqrt(width)*min(1.,(bottom-top)/(.30*h))
            candidates.append((score,di,dj,rise,core))
    selected=[]
    for _, a,b,rise,value in sorted(candidates,reverse=True):
        if any(min(b,y)-max(a,x)>-.015*max(b,y) for x,y,_,_ in selected):
            continue
        selected.append((a,b,rise,value))
        if len(selected)>=4:
            break
    return sorted(selected)


def _wall_measurements(image,known,obs):
    import cv2
    h,w=image.shape[:2]
    vx,vy=obs['vp']
    gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
    edges=[]
    openings=[]
    for i,sign in enumerate((-1,1)):
        upper=_edge_slope(obs,sign,True,None)
        lower=_edge_slope(obs,sign,False,None)
        edges.append([upper,lower])
    for i in range(2):
        for j in range(2):
            if edges[i][j] is None:
                # Opposite wall provides the measured pitch when a foreground body hides one edge.
                edges[i][j]=edges[1-i][j] or (.95 if j==0 else .60)
        side=obs['sides'][i]
        if obs['boards']:
            side=[j for j in side if abs(j[2]-(vy+obs['boards'][i]*(j[0]-vx)))<.14*h and j[2]-j[1]>.20*h]
        openings.append(_openings(side,gray,known,obs['vp'],(-1,1)[i],*edges[i]) if len(side)>=3 else [])
    return edges,openings


def _indoor_edges(image, known):
    """Two converging wall bases. A second view must independently confirm them."""
    gray, lines, verticals = _lines(image, np.ones_like(known))
    h, w = gray.shape
    # A tracked rectangle can cover the middle of a long straight wall edge.
    # Retain a line only if a contiguous part is actually seen outside the mask.
    if not len(lines):return None
    pixels=np.rint(lines[:,None,:2]+(lines[:,None,2:]-lines[:,None,:2])*np.linspace(.02,.98,17)[None,:,None]).astype(int)
    visible=known[pixels[:,:,1].clip(0,h-1),pixels[:,:,0].clip(0,w-1)]
    lines=lines[np.lib.stride_tricks.sliding_window_view(visible,5,axis=1).all(axis=-1).any(axis=1)]
    verticals=[(x,a,b) for x,a,b in verticals if known[max(0,int(a)):min(h,int(b)+1),int(np.clip(x,0,w-1))].mean()>.4]
    for score, vp, near in _vanishing(lines, gray.shape):
        if len(verticals) < 2 or score < .22*w or not .10*h < vp[1] < .83*h:
            continue
        candidates = lines[near]
        midpoint = (candidates[:, :2] + candidates[:, 2:]) * .5
        delta = candidates[:, 2:] - candidates[:, :2]
        slope = delta[:, 1] / delta[:, 0]
        lower = (midpoint[:, 1] > vp[1]+.06*h) & (np.linalg.norm(delta,axis=1) > .05*w)
        if all(np.any(lower & (sign*(midpoint[:,0]-vp[0])>.05*w) & (sign*slope>.25))
               for sign in (-1,1)):
            return dict(vp=vp, score=score, sides=_jambs(verticals,vp,w,h), panels=[],
                        lines=candidates, boards=None)
    return None


def fit(views, cameras, scaled, floor, background_depth, actor_points=(), layout=None):
    """Build a static shell following the vanishing rays of observed near and far openings."""
    try:
        from .blockout_spec import primitive
    except ImportError:
        from blockout_spec import primitive
    rows=[]
    for t,image,z,known in views:
        obs=None
        if known.sum()>=100:
            obs=_indoor_edges(image,known) if layout else _observation(image,known)
        if obs is not None:
            rows.append((int(t),image,known,obs))
    if not rows:
        return [],{}
    middle=(views[0][0]+views[-1][0])*.5
    ranked=sorted(rows,key=lambda v:v[3]['score']/(1+.16*abs(v[0]-middle)/max(1,len(cameras))),reverse=True)
    for t,image,known,obs in ranked:
        h,w=image.shape[:2]
        vx,vy=obs['vp']
        confirms=[r[0] for r in rows if np.linalg.norm((r[3]['vp']-obs['vp'])/[w,h])<.21]
        if layout:
            confirms=[r[0] for r in rows if np.linalg.norm((r[3]['vp']-obs['vp'])/[w,h])<.085]
        if len(set(confirms))<2 and (layout or len(obs['panels'])<5 or min(map(len,obs['sides']))<5):
            continue
        edges,openings=_wall_measurements(image,known,obs)
        if layout or sum(map(len,openings))>=2:
            break
    else:
        return [],{}
    cam=cameras[min(t,len(cameras)-1)]
    k=scaled if scaled.ndim==2 else scaled[min(t,len(scaled)-1)]
    inverse=np.linalg.inv(k)
    def world(x,y,depth):
        return cam[:3,3]+cam[:3,:3]@((inverse@[x,y,1.])*[depth,-depth,-depth])
    roots=np.asarray(actor_points,dtype=float).reshape(-1,3)
    distances=-(roots-cam[:3,3])@cam[:3,2]
    valid=distances[np.isfinite(distances)&(distances>0)]
    near=max(1.4,float(background_depth)+.15,float(valid.max())+.45 if len(valid) else 0.)
    radius=max(vx,w-vx)*1.1
    # The near section and its receding far section are outside observed door jambs.
    far=near*min(30.,max(11.,radius/max(4.,min((a for side in openings for a,_,_,_ in side),default=radius)))*1.25)
    if layout:
        # Scale the image-space floor against grounded people. Their animation and the
        # camera stay fixed. If no foot is available, the masked depth supplies its gauge.
        q=roots.copy()
        if len(q):q[:,2]=floor
        local=(q-cam[:3,3])@cam[:3,:3]
        pix=(local*[1,-1,-1])@k.T
        coeff=pix[:,1]-vy*pix[:,2]
        inside=(pix[:,2]>.1)&(pix[:,0]>0)&(pix[:,0]<w*pix[:,2])&(coeff>.05*h*pix[:,2])
        depth=next((z for frame,_,z,_ in views if frame==t),None)
        if depth is None:return [],{}
        yy,xx=np.indices((h,w))
        slopes=np.where(xx<vx,edges[0][1],edges[1][1])
        floor_mask=known & (yy>vy+abs(xx-vx)*slopes) & (yy>vy+h*.12) & (yy<h*.88)
        valid_depth=np.isfinite(depth)&(depth>.05)
        samples=(depth*(yy-vy))[floor_mask & valid_depth]
        if not inside.any() and samples.size<24:return [],{}
        factor=float(np.median(coeff[inside]) if inside.any() else np.median(samples))
        near=factor/max(h*1.12-vy,1.)
        # The two wall-foot slopes may be asymmetric in an oblique view.
        radii=[factor/(near*max(.08,edge[1])) for edge in edges]
        far_samples=depth[known & valid_depth & (abs(xx-vx)<.16*w) & (abs(yy-vy)<.14*h)]
        if far_samples.size<12:return [],{}
        measured=float(np.percentile(far_samples,85))
        if inside.any() and samples.size>=24:
            measured*=factor/max(float(np.median(samples)),1e-6)
        far=max(near*1.5,measured,float(background_depth)+.3,float(valid.max())+.45 if valid.size else 0.)
        # Do not end the hall in front of a visible recess. When the end is hidden,
        # keep the estimated closure within the uncertainty around the vanishing point.
        jamb_depths=[radii[i]*near/a for i,side in enumerate(openings) for a,_,_,_ in side if a>1]
        if jamb_depths:far=max(far,1.08*max(jamb_depths))
        if layout.get('far_boundary')!='wall':
            spread=np.median([np.linalg.norm(r[3]['vp']-obs['vp']) for r in rows if r[0] in confirms])
            unresolved=max(.035*w,2*spread)
            far=max(far,min(near*25,max(radii)*near/unresolved))
        if not .05<near<far<250:return [],{}
    else:
        radii=[radius,radius]
    names=('左侧廊墙','右侧廊墙','走廊天花','走廊端墙','门洞内壁','门框与墙脚线','顶面灯板','走廊深处地面')
    palette=([.39,.40,.42],[.49,.50,.51],[.25,.26,.28],[.34,.35,.37],
             [.18,.19,.21],[.26,.27,.29],[3.,3.,3.],[.52,.53,.54])
    quads=[[] for _ in names]
    def wall(side,d,fraction,inset=0.):
        sign=(-1,1)[side]
        r=radii[side]*near/d
        up,low=edges[side]
        return world(vx+sign*(1+inset)*r,vy+((1-fraction)*low-fraction*up)*r,d)
    def wall_quad(group,i,a,b,low,high,inset=0.):
        quads[group].append([wall(i,a,low,inset),wall(i,b,low,inset),wall(i,b,high,inset),wall(i,a,high,inset)])
    for i in range(2):
        up,lo=edges[i]
        cursor=near
        for a,b,rise,_ in reversed(openings[i]):
            front,back=radii[i]*near/b,radii[i]*near/a
            if front>=far or back<=near:continue
            front,back=max(front,near),min(back,far)
            height=(lo+rise)/(lo+up)
            wall_quad(i,i,cursor,front,0.,1.)
            wall_quad(i,i,front,back,height,1.)
            wall_quad(4,i,front,back,0.,height,.055)
            for endpoint in (front,back):
                quads[5].append([wall(i,endpoint,0.),wall(i,endpoint,height),
                                 wall(i,endpoint,height,.055),wall(i,endpoint,0.,.055)])
            quads[5].append([wall(i,front,height),wall(i,back,height),
                             wall(i,back,height,.055),wall(i,front,height,.055)])
            cursor=back
        wall_quad(i,i,cursor,far,0.,1.)
        # Small rails follow the observed wall-floor perspective into the distance.
        if _edge_slope(obs,(-1,1)[i],False,None) is not None:
            wall_quad(5,i,near,far,.008,.028,-.003)
    quads[2].append([wall(0,near,1.),wall(1,near,1.),wall(1,far,1.),wall(0,far,1.)])
    if not layout or layout.get('far_boundary') not in ('opening','continues'):
        quads[3].append([wall(0,far,0.),wall(1,far,0.),wall(1,far,1.),wall(0,far,1.)])
    # The support floor is horizontal beneath the cast. The inferred corridor
    # recedes towards a different image horizon when the original camera fit
    # is level. Continue the floor there instead of occluding all distant openings.
    front=np.array([wall(i,near,0.) for i in range(2)])
    rear=np.array([wall(i,far,0.) for i in range(2)])
    if not layout:
        rear[:,2]+=floor-front[:,2]
        front[:,2]=floor
    quads[7].append([front[0],front[1],rear[1],rear[0]])
    # Intersect the four measured panel corners with the reconstructed ceiling.
    # Offset towards the interior to keep the editable coplanar meshes from flickering.
    reference=wall(0,near,1.)
    normal=np.cross(wall(1,near,1.)-reference,wall(0,far,1.)-reference)
    length=np.linalg.norm(normal)
    if length>.0001:
        normal/=length
        if normal@(cam[:3,3]-reference)<0:
            normal=-normal
        for px,py,pw,ph in obs['panels']:
            poly=[]
            for dx,dy in ((-.5,-.5),(.5,-.5),(.5,.5),(-.5,.5)):
                direction=world(px+dx*pw,py+dy*ph,1.)-cam[:3,3]
                div=normal@direction
                d=(normal@(reference-cam[:3,3]))/div if abs(div)>1e-7 else 0.
                if not near<=d<=far:
                    break
                poly.append(cam[:3,3]+d*direction+normal*.002*near)
            if len(poly)==4:
                quads[6].append(poly)
    objects=[]
    for name,color,faces in zip(names,palette,quads):
        for batch in range(0,len(faces),32):
            polygons=np.asarray(faces[batch:batch+32]).copy()
            for poly in polygons:
                normal=np.cross(poly[1]-poly[0],poly[2]-poly[0])
                if normal@(cam[:3,3]-poly.mean(axis=0))<0:
                    poly[:]=poly[::-1]
            verts=polygons.reshape(-1,3)
            center=verts.mean(axis=0)
            objects.append(primitive('HULL',name,location=center.tolist(),size=[1.,1.,1.],
                                     vertices=(verts-center).tolist(),faces=[list(range(i,i+4)) for i in range(0,len(verts),4)],
                                     color=color))
            if max(color)>1:objects[-1]['backlit']=True
    report=dict(kind='PERSPECTIVE_CORRIDOR',frame=t,sample_size=[w,h],confirmations=confirms,
                vanishing_px=np.round(obs['vp'],2).tolist(),ceiling_panels=len(quads[6]),
                depth_limits=[near,far],wall_slopes=edges,floor_join_xy=front[:,:2].tolist(),floor_end_xy=rear[:,:2].mean(axis=0).tolist(),
                doorway_spans_px=[[[round(vx+s*a,1),round(vx+s*b,1)] for a,b,_,_ in side]
                                  for s,side in zip((-1,1),openings)])
    if layout:
        report['enclosure']=dict(setting='indoor', ceiling=layout.get('ceiling','unknown'),
                                 far_boundary=layout.get('far_boundary','unknown'),
                                 rear_is_estimate=layout.get('far_boundary')=='unknown',
                                 floor_scale='actor_support' if inside.any() else 'depth',
                                 source='semantic_hallway_and_repeated_wall_edges')
    return objects,report


def incompatible_cast(report, tracks, fps):
    """Reject weak perspective walls contradicted by a sustained, wider cast.

    Test in the floor basis, allowing an oblique axis. People briefly
    passing a door or standing outside the extent are not a contradiction.
    """
    if (report.get('kind')!='PERSPECTIVE_CORRIDOR' or report.get('ceiling_panels')
            or not report.get('enclosure') or len(tracks)<4):
        return 0
    front = np.asarray(report.get('floor_join_xy', ()), float)
    rear = np.asarray(report.get('floor_end_xy', ()), float)
    if front.shape!=(2,2) or rear.shape!=(2,):
        return 0
    across = front[1]-front[0]
    along = rear-front.mean(0)
    basis = np.stack([across,along])
    if not np.isfinite(basis).all() or abs(np.linalg.det(basis))<.25:
        return 0
    inverse = np.linalg.inv(basis)
    margin = .32*np.linalg.norm(inverse[:,0])
    times = {}
    for frames, roots in tracks:
        u,v = ((np.asarray(roots)[:,:2]-front[0])@inverse).T
        for f,x,y in zip(frames,u,v):
            if not (.02<y<.98 and np.isfinite(x)):
                continue
            bucket = 0 if x < -margin else 2 if x > 1+margin else 1
            times.setdefault(int(f),[0,0,0])[bucket] += 1
    run = best = 0
    last = None
    for f,(left,middle,right) in sorted(times.items()):
        if left and right and middle>=2:
            run = run+1 if last==f-1 else 1
            best = max(best,run)
            last = f
    return best if best>=max(5,round(fps*.4)) else 0


def trim_ground(ground, report):
    """Retain the original rectangular support up to the seam of the distant hallway floor."""
    left,right=np.asarray(report['floor_join_xy'],dtype=float)
    direction=right-left
    normal=np.array([-direction[1],direction[0]])
    if normal@(np.asarray(report['floor_end_xy'])-left)<0:
        normal=-normal
    center=np.asarray(ground['location'])
    half=np.array(ground['size'])*.5
    xy=center[:2]+np.array([[-1,-1],[1,-1],[1,1],[-1,1]])*half[:2]
    poly=[]
    for a,b in zip(xy,np.roll(xy,-1,axis=0)):
        da=normal@(a-left);db=normal@(b-left)
        if da<=0:poly.append(a)
        if (da<0<db) or (db<0<da):
            poly.append(a+(b-a)*da/(da-db))
    if len(poly)<3:return
    n=len(poly)
    points=np.asarray(poly)-center[:2]
    ground.update(kind='HULL',size=[1.,1.,1.],vertices=[[float(x),float(y),float(-half[2])] for x,y in points]+
                  [[float(x),float(y),float(half[2])] for x,y in points],
                  faces=[list(reversed(range(n))),list(range(n,2*n))]+[[i,(i+1)%n,(i+1)%n+n,i+n] for i in range(n)])
