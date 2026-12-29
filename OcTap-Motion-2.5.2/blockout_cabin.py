"""Fit repeated seat backs and glazed bays from persistent outlines in a shallow interior."""
import numpy as np

try:
    from .blockout_structure import _meshes
    from . import blockout_seat, blockout_glazed_reveal
    from .blockout_spec import primitive
except ImportError:
    from blockout_structure import _meshes
    import blockout_seat, blockout_glazed_reveal
    from blockout_spec import primitive


def _runs(bits):
    edges = np.diff(np.r_[False, bits, False].astype(int))
    return list(zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)))


def _fabric(image):
    blue,green,red=image.astype(float).transpose(2,0,1)
    blue_cloth=(green-red>7)&(blue-red>12)&(blue>=green*.94)&(blue<157)&(red<99)&(green>19)
    return blockout_seat.fabric_mask(image,blue_cloth)


def _seat_edges(fabric, rect):
    """Trace the two shell sides. Straight rectangular panes have no change of section."""
    x,y,xx,yy=rect
    w=xx-x; h=yy-y; profiles=[]
    a=max(0,int(x-.30*w)); b=min(fabric.shape[1],int(xx+.30*w))
    for t in (.07,.16,.29,.46,.65,.82):
        row=round(y+t*h)
        mask=fabric[max(0,row-1):row+2,a:b].mean(0)>.45
        runs=[(lo+a,hi+a) for lo,hi in _runs(mask) if lo+a<.5*(x+xx)<hi+a]
        if runs:profiles.append(runs[0])
    return np.asarray(profiles,dtype=float)


def _cushion_side(fabric, rect):
    """Identify a horizontal extension of the same upholstery below the back."""
    x,y,xx,yy=rect
    h,w=fabric.shape; bw=xx-x;bh=yy-y
    strength=[]
    for start,end in ((x-.82*bw,x-.10*bw),(xx+.10*bw,xx+.82*bw)):
        a,b=max(0,round(start)),min(w,round(end))
        lo,hi=max(0,round(yy-.25*bh)),min(h,round(yy+.19*bh))
        if b-a<.3*bw or hi-lo<4:
            strength.append(0.);continue
        line=fabric[max(0,y):hi,a:b].mean(1)
        above=np.median(line[:max(1,round(.48*bh))])
        runs=_runs(line[lo-y:]>.61)
        score=max((min(1.,(v-u)/max(2.,.065*bh)) for u,v in runs if v-u>=2),default=0.)
        strength.append(score*max(0.,1.-above))
    return int(np.sign(strength[1]-strength[0])) if max(strength)>.57 and abs(strength[1]-strength[0])>.31 else 0


def _seats(image, background):
    import cv2
    from scipy.ndimage import gaussian_filter1d
    from scipy.signal import find_peaks

    h, w = background.shape
    fabric = _fabric(image)
    sides = np.r_[0:int(.32*w), int(.68*w):w]
    if fabric[:, sides].mean() < .38 or np.mean(fabric[:, sides] & background[:, sides]) < .065:
        return []
    gray = cv2.GaussianBlur(cv2.cvtColor(image,cv2.COLOR_BGR2GRAY),(3,3),0)
    vertical = abs(cv2.Sobel(gray,cv2.CV_32F,1,0))
    horizontal = abs(cv2.Sobel(gray,cv2.CV_32F,0,1))
    edges = (vertical > 18) & (vertical > 1.04*horizontal) & (cv2.dilate(fabric.astype('uint8'),np.ones((3,5),'uint8')) > 0)
    score = gaussian_filter1d(edges[int(.05*h):int(.9*h)].mean(0), 1.)
    peaks, _ = find_peaks(score, distance=max(3,round(.024*w)), prominence=.055, height=.14)
    candidates = []
    # Separate neighbouring panels along persistent side seams. Require broad,
    # connected upholstery between seams, including a visible part beyond any person.
    for left, right in _runs(gaussian_filter1d(fabric.mean(0),2.) > .44):
        boundaries = [left]
        for seam in sorted((p for p in peaks if left+.07*w < p < right-.064*w), key=lambda p:-score[p]):
            if min(abs(seam-x) for x in [*boundaries,right]) > .067*w:
                boundaries.append(int(seam))
        boundaries.sort()
        for x, xx in zip(boundaries, [*boundaries[1:],right]):
            if not .05*w < xx-x < .4*w:
                continue
            segment = fabric[:,x:xx]
            rows = _runs(gaussian_filter1d(segment.mean(1),1.) > .49)
            if not rows:
                continue
            y, yy = max(rows,key=lambda a:a[1]-a[0])
            if yy-y < .31*h or not .41 < (yy-y)/(xx-x) < 4.2:
                continue
            if np.sum(segment & background[:,x:xx]) < .04*(yy-y)*(xx-x):
                continue
            # Reject isolated flat blue rectangles (e.g. a painted wall).
            if np.count_nonzero(edges[y:yy,max(0,x-3):min(w,xx+3)]) < .83*(yy-y):
                continue
            shell=_seat_edges(fabric,(x,y,xx,yy))
            if (len(shell)<3 or np.max(np.ptp(shell,axis=0))<max(1.5,(xx-x)*.055)) and not _cushion_side(fabric,(x,y,xx,yy)):
                continue
            candidates.append((x, y, xx, yy))
    return candidates if len(candidates) >= 2 and np.ptp([r[0] for r in candidates]) > w*.25 else []


def _bays(image, *, confirm_window_row=False):
    import cv2
    h,w = image.shape[:2]
    gray = cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
    # Window highlights form a repeated row above darker glass and between
    # opaque piers. A ceiling light on its own does not describe a window.
    bright = (gray > max(96.,float(np.quantile(gray,.89)))).astype('uint8')
    if confirm_window_row:
        column_edges = np.abs(np.diff(image.astype(float), axis=1)).mean(axis=2)
    contours,_ = cv2.findContours(bright,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    caps = []
    for c in contours:
        x,y,bw,bh = cv2.boundingRect(c)
        if not (.018*w < bw < .22*w and .10*h < y < .83*h and bh < .19*h and bw >= 1.7*bh):
            continue
        px = x+bw//2
        start = y+bh
        if h-start < .10*h:
            continue
        if confirm_window_row:
            # A highlight can establish a cabin only when the glass beneath
            # has a jamb. Burned-in lettering and ceiling strips have caps too.
            left = max(0, x - round(.30 * bw))
            right = min(w - 1, x + round(1.30 * bw))
            jamb = column_edges[y + round(.11*h):y + round(.28*h), left:right]
            if bw < 3.5 * bh or not jamb.size or np.quantile(jamb.mean(axis=0), .93) < 3.0:
                continue
        strip = gray[start:min(h,start+int(.25*h)),max(0,px-bw//4):px+max(2,bw//4)]
        if strip.size and np.median(strip) + 27 < np.mean(gray[y:y+bh,x:x+bw]):
            caps.append((x,y,x+bw,y+bh))
    families = []
    for a in caps:
        group = sorted([b for b in caps if abs(b[1]-a[1]) < .064*h and abs(np.log((b[2]-b[0])/(a[2]-a[0]))) < .85])
        if len(group)<2:
            continue
        clean = [group[0]]
        for b in group[1:]:
            if b[0]-clean[-1][2] > .015*w:
                clean.append(b)
        if len(clean)>=2 and clean[-1][2]-clean[0][0] > .23*w:
            families.append(clean)
    if not families:
        return []
    row = max(families,key=lambda g:(len(g), (g[-1][2]-g[0][0])))
    panes = []
    for x,y,xx,yy in row:
        bw = xx-x
        center=(xx+x)//2
        band=gray[yy:,max(0,center-int(bw*.36)):min(w,center+max(2,int(bw*.36)))]
        if band.shape[0]<4:
            continue
        bright_edge = max(53.,np.percentile(gray[y:yy,x:xx],65)*.68)
        stretches = _runs(band.mean(1)<bright_edge)
        valid=[(a,b) for a,b in stretches if a <= .12*h and b-a > .12*h]
        if valid:
            _,bottom=max(valid,key=lambda v:v[1]-v[0])
            panes.append((max(0,x-.12*bw),y,min(w,xx+.12*bw),yy+bottom))
    return panes if len(panes)>=2 else []


def interior_evidence(image):
    import cv2
    h,w=image.shape[:2]
    small=cv2.resize(image,(320,max(1,round(h*320/w))),interpolation=cv2.INTER_AREA)
    return bool(_seats(small,np.ones(small.shape[:2],bool)) and _bays(small, confirm_window_row=True))


def compatible_shots(counts):
    # One well-observed shot anchors the interior. Adjacent fragmentary shots
    # may use the same family only where their own repeated geometry is seen.
    anchors=[i for i,count in enumerate(counts) if count >= 2]
    corroborated=[i for i,count in enumerate(counts) if count and any(abs(i-j)<=2 for j in anchors)]
    return {i for i in range(len(counts)) if any(abs(i-j)<=2 for j in corroborated)}


def open_exterior(layout):
    """Require an explicit open setting before vetoing a cabin candidate."""
    return (isinstance(layout, dict) and layout.get('setting') == 'outdoor' and layout.get('ceiling') == 'open'
            and layout.get('space') in {'natural', 'open_ground'})


def _aisle_trim(strips, width, height):
    """Two bright shelf edges that converge above the same central aisle."""
    sides = [[], []]
    for x, y, xx, yy in strips:
        if xx < x:
            x, y, xx, yy = xx, yy, x, y
        slope = (yy-y)/(xx-x)
        side = int(slope < 0)
        mid = .5*(x+xx)/width
        if (.12 < abs(slope) < .52 and xx-x > .13*width
                and (mid < .39 if side == 0 else mid > .61)):
            sides[side].append((xx-x, slope, y-slope*x))
    if not all(sides):
        return None
    left, right = (max(side) for side in sides)
    center = (right[2]-left[2])/(left[1]-right[1])
    if not .31*width < center < .69*width or not .30*height < center*left[1]+left[2] < 1.10*height:
        return None
    return left, right, center


def fit(samples,cameras,matrices,floor,far,*,video=None,cancel=lambda:None,actor_protection=None):
    import cv2
    if len(samples)<2:
        return [],{}
    observed=[]
    for i in np.unique(np.linspace(0,len(samples)-1,min(7,len(samples))).astype(int)):
        t,img,depth,mask=samples[i]
        seats=_seats(img,mask)
        bays=_bays(img)
        strips=[]
        gray=cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)
        h,w=gray.shape
        if bays:
            lines=cv2.createLineSegmentDetector().detect(gray)[0]
            if lines is not None:
                for x,y,xx,yy in lines[:,0]:
                    if abs(xx-x) > .14*w and max(y,yy) < .57*h and abs(yy-y)<abs(xx-x)*.49:
                        ix,iy=int((x+xx)/2),int((y+yy)/2)
                        if np.max(gray[max(0,iy-2):iy+3,max(0,ix-1):ix+2])>134:
                            if all(abs((a+c)/2-ix)>w*.06 or abs((b+d)/2-iy)>h*.045 for a,b,c,d in strips):
                                strips.append(tuple(map(float,(x,y,xx,yy))))
        if seats or (bays and strips):
            observed.append((t,seats,bays,strips,depth))
    if len(observed)<2:
        return [],{}
    # Independent frames must agree on the family of seat backs or glazed bays.
    confirmed_seats=sum(bool(s) for _,s,b,k,z in observed)>=2
    confirmed_bays=sum(bool(b and k) for _,s,b,k,z in observed)>=2
    if not confirmed_seats and not confirmed_bays:
        return [],{}
    t,seats,bays,strips,depth=max(observed,key=lambda o:bool(o[1])*confirmed_seats*4+min(4,len(o[1]))*confirmed_seats+min(5,len(o[2]))*confirmed_bays)
    seats=seats if confirmed_seats else []
    bays=bays if confirmed_bays else []
    strips=strips[:6] if bays else []
    if not seats and not bays:
        return [],{}
    h,w=depth.shape
    K=matrices[t] if matrices.ndim==3 else matrices
    inv=np.linalg.inv(K);cam=cameras[t]
    def pos(x,y,z):
        return cam[:3,:3] @ ((inv @ [x,y,1])*[z,-z,-z])+cam[:3,3]
    def solid(coords,z,thick):
        front=np.array([pos(x,y,z) for x,y in coords])
        return front,front-cam[:3,2]*thick
    depth_ok=depth[np.isfinite(depth)&(depth>.1)]
    if not len(depth_ok):return [],{}
    base=max(1.,far+.45,float(np.median(depth_ok)))
    def rounded(x,y,xx,yy):
        rx=(xx-x)*.12;ry=min((yy-y)*.16,rx)
        return [(x,y+ry),(x+rx*.35,y+ry*.30),(x+rx,y),(xx-rx,y),(xx-rx*.35,y+ry*.30),(xx,y+ry),(xx,yy),(x,yy)]
    image=next(img for tick,img,_,_ in samples if tick==t)
    cloth=_fabric(image)
    rows=[]
    lateral=bool(bays) and not _aisle_trim(strips,w,h)
    measurements=[]
    for rect in seats:
        x,y,xx,yy=rect
        side=_cushion_side(cloth,rect) if lateral else 0
        shell=_seat_edges(cloth,rect)
        if lateral and not side and len(shell)>=4:
            # A reclining side shell leans away from the seat's open end.
            edges=shell.mean(1)
            drift=np.median(edges[-2:])-np.median(edges[:2])
            if abs(drift)>.075*(xx-x):
                side=int(np.sign(drift))
        measurements.append((rect,side))
    for rect,side in measurements:
        x,y,xx,yy=rect
        if lateral and not side:
            continue
        front=(side*cam[:3,0]-.22*cam[:3,2]) if lateral else cam[:3,2]
        model=blockout_seat.standard_model()
        bounds=np.array([[-K[0,2]/K[0,0],(K[1,2]-h)/K[1,1]],
                         [(w-K[0,2])/K[0,0],K[1,2]/K[1,1]]])
        rect=[x/w,y/h,xx/w,yy/h]
        hinge=blockout_seat.grounded_hinge(cam,bounds,rect,model,front,floor)
        facing=blockout_seat.basis(front)[:2,1].tolist()
        verts,faces=blockout_seat.hull_geometry(model,facing)
        rows.append(primitive('HULL','侧向座椅' if lateral else '座椅',
                              location=hinge.tolist(),vertices=verts,faces=faces,color=[.25,.31,.33],
                              seat_model=model,seat_origin=hinge.tolist(),seat_floor_z=float(floor),seat_facing=facing,
                              seat_observation=dict(tick=int(t),rect=rect,facing=side,view='SIDE' if lateral else 'FRONT')))
    if rows:
        far_chair=max(np.dot(np.asarray(r['location'])-cam[:3,3],-cam[:3,2]) for r in rows)
        base=max(base,(far_chair+blockout_seat.standard_model()['reach']*1.25)/1.3)
    # The interior is anchored by a separate shot with both rows of seats
    # and window highlights. Extend its far shell outside the camera sweep.
    z=base*1.85
    rows.extend(_meshes('舱壁',[solid([(-w,-h),(2*w,-h),(2*w,2*h),(-w,2*h)],z,.035*z)],[.38,.42,.43]))
    measured = []
    if bays:
        z=base*1.3
        if lateral:
            measured=blockout_glazed_reveal.measure(samples,t,video,cancel)
        # Recess the glass behind its frame so the openings read in parallax.
        frames=[];glass=[]
        for row in measured:
            shape,rim,thickness=blockout_glazed_reveal.polygons(row)
            for band in rim:
                frames.append(solid(band,z,z*thickness/K[0,0]))
            glass.append(solid(shape,z+z*thickness/K[0,0],.001*z))
        for x,y,xx,yy in bays:
            if any(v['bbox'][0]<(x+xx)/2<v['bbox'][2] and abs(y-v['bbox'][1])<.09*h for v in measured):
                continue
            frames.append(solid(rounded(x-2,y-2,xx+2,yy+2),z,.032*z))
            glass.append(solid(rounded(x,y,xx,yy),z-.004*z,.004*z))
        rows.extend(_meshes('窗框',frames,[.53,.55,.55]))
        rows.extend(_meshes('车窗',glass,[.21,.26,.28]))
        rails=[solid([(x,y-.8),(xx,yy-.8),(xx,yy+.8),(x,y+.8)],z,.025*z) for x,y,xx,yy in strips]
        rows.extend(_meshes('顶棚饰条',rails,[.69,.69,.67]))
        rows.extend(_meshes('窗间壁板',[solid([(-w,-h),(w*2,-h),(w*2,h*2),(-w,h*2)],z+.04*z,.045*z)],[.41,.42,.42]))
    aisle = _aisle_trim(strips, w, h)
    confirmed_racks = bool(aisle and sum(_aisle_trim(r[3], w, h) is not None for r in observed) >= 2)
    aisle_volume=None
    if confirmed_racks:
        left, right, center = aisle
        trim, shelves = [], []
        for side, (_, slope, intercept) in enumerate((left, right)):
            outer = 1.25*w if side else -.25*w
            inner = center + (.085 if side else -.085)*w
            edge = np.array([[outer, slope*outer+intercept], [inner, slope*inner+intercept]])
            for group, top, bottom in ((trim, [-.012*h, -.004*h], [.012*h, .004*h]),
                                       (shelves, [.012*h, .004*h], [.095*h, .025*h])):
                shifted = lambda j, dy: pos(edge[j, 0], edge[j, 1]+dy[j], base*(1.04 if j == 0 else 1.24))
                front = np.array([shifted(0, top), shifted(1, top), shifted(1, bottom), shifted(0, bottom)])
                group.append((front, front-cam[:3, 2]*.012*base))
        rows.extend(_meshes('行李架饰边', trim, [.72, .74, .73]))
        rows.extend(_meshes('行李架底面', shelves, [.29, .35, .36]))
        try:from . import blockout_cabin_long_walls
        except ImportError:import blockout_cabin_long_walls
        if blockout_cabin_long_walls.enabled():
            try:from . import blockout_cabin_aisle
            except ImportError:import blockout_cabin_aisle
            _,guide=blockout_cabin_aisle.fit(samples,observed,t,cameras,matrices,base,far,floor,_aisle_trim,actor_protection)
            trial=blockout_cabin_long_walls.fit(video,samples,observed,t,cameras,matrices,
                        floor,rows,guide.get('source_edges'),cancel,actor_protection)
            if trial is not None:
                rows,detail=trial
                aisle_volume=dict(detail,accepted=True,components=[dict(id=r['id'],name=r['name'],aisle_surface=r['aisle_surface'])
                                          for r in rows if r.get('aisle_surface')])
            else:
                aisle_volume=dict(accepted=False,reason='unconfirmed_longitudinal_window_walls',components=[],ceiling_status='unresolved')
    return rows,dict(seating_frame=int(t),seat_outlines=len(seats),glazed_bays=len(bays),trim_count=len(strips),
                     aisle_shelves=confirmed_racks,**({'aisle_volume':aisle_volume} if aisle_volume else {}),measured_window_reveals=measured,confirmed_frames=[int(r[0]) for r in observed])
