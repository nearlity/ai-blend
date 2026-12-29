"""Recover broad dark-scene solids from recurring silhouette and depth evidence."""

import cv2
import numpy as np

try:
    from .blockout_spec import primitive
except ImportError:
    from blockout_spec import primitive


def _register(ref, source, valid):
    """Return the source-to-reference affine fit; unsupported views do not vote."""
    points = cv2.goodFeaturesToTrack(source, 160, .012, 4, mask=valid.astype('uint8'))
    if points is None or len(points) < 7:
        return None
    dest, status, _ = cv2.calcOpticalFlowPyrLK(source, ref, points, None, winSize=(19, 19), maxLevel=3)
    if dest is None:
        return None
    back, valid_back, _ = cv2.calcOpticalFlowPyrLK(ref, source, dest, None, winSize=(19, 19), maxLevel=3)
    if back is None:
        return None
    good = (status.ravel() > 0) & (valid_back.ravel() > 0) & (np.linalg.norm(points-back, axis=2).ravel() < 1.8)
    if good.sum() < 6:
        return None
    affine, inliers = cv2.estimateAffinePartial2D(points[good], dest[good], ransacReprojThreshold=2.2)
    if affine is None or inliers.sum() < max(6, good.sum()*.48):
        return None
    if not .73 < np.linalg.norm(affine[0,:2]) < 1.4:
        return None
    support=points[good,0][inliers.ravel()>0]
    if np.ptp(support,axis=0)[0]<source.shape[1]*.11 or np.ptp(support,axis=0)[1]<source.shape[0]*.14:
        return None
    return affine


def _consensus(samples, anchor):
    # Gamma lifts gradients only for registration. Silhouettes and shades use
    # the original luma; a single transient limb cannot create a permanent rock.
    ref_t, ref, _, ref_known = samples[anchor]
    h, w = ref.shape
    lift = np.rint(255*(np.arange(256)/255)**.5).astype('uint8')
    ref_lift = cv2.LUT(ref, lift)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(9,9))
    ref_env = ref_known & (cv2.dilate(np.uint8(ref > 70),kernel)==0)
    evidence = [np.where(ref_known, ref, np.nan)]
    frames = [ref_t]
    for i, (t, gray, _, known) in enumerate(samples):
        if i == anchor:
            continue
        natural = known & (cv2.dilate(np.uint8(gray > 70),kernel)==0)
        affine = _register(ref_lift, cv2.LUT(gray, lift), natural)
        if affine is None:
            continue
        warped = cv2.warpAffine(gray, affine, (w,h))
        usable = cv2.warpAffine(known.astype('uint8'), affine, (w,h), flags=cv2.INTER_NEAREST) > 0
        stable = usable & ref_env & (cv2.dilate(np.uint8(warped > 70),kernel)==0)
        lit = cv2.blur(np.float32(ref>5),(7,7))>.50
        other_lit = cv2.blur(np.float32(warped>5),(7,7))>.50
        union = stable & (lit | other_lit)
        if np.count_nonzero(lit & other_lit & stable) < .34*max(1,union.sum()):
            continue
        agree = stable & (ref > 5)
        if agree.sum() < .035*w*h or np.median(np.abs(warped[agree].astype(float)-ref[agree])) > 10:
            continue
        # Two nearly black unrelated views can have little absolute luma
        # error. They must also agree on the location of illuminated ridges.
        contours=(cv2.Canny(ref_lift,18,48)>0)&agree
        other=cv2.Canny(cv2.LUT(warped,lift),18,48)
        if contours.sum()<16 or np.mean(cv2.dilate(other,np.ones((5,5),'uint8'))[contours]>0)<.50:
            continue
        evidence.append(np.where(usable, warped, np.nan))
        frames.append(t)
    if len(frames) < 2:
        return None
    counts = np.sum(np.isfinite(evidence),axis=0)
    # Use the lower of the middle observations. This suppresses moving bright
    # subjects, and leaves a region dark when it was never seen behind them.
    values = np.sort(np.where(np.isfinite(evidence), evidence, 256), axis=0)
    field = np.take_along_axis(values, np.maximum(0, (counts-1)//2)[None], axis=0)[0]
    field[counts < 2] = 0
    # A registered background cannot brighten a measured dark patch in the anchor.
    field[ref_known] = np.minimum(field,2.*cv2.GaussianBlur(ref.astype(np.float32),(5,5),1.)+2)[ref_known]
    return field.astype('uint8'), frames


def _evidence_areas(field):
    """Score the registered views before fitting any surface detail."""
    h,w = field.shape
    smooth = cv2.medianBlur(field, 3)
    # A constant frame-edge title is not environmental geometry. Graphics
    # have already been masked in the samples, and high-luma remnants cannot
    # seed the dark-scene segmentation.
    visible = smooth[(smooth > 4) & (smooth < 82)]
    if visible.size < .07*h*w:
        return []
    # A broad gradient or the edge of a dark doorway is insufficient. Look
    # for internal ridges in several resolved surfaces, away from mask edges.
    lifted = np.uint8((smooth/255.)**.5*255)
    interior = cv2.erode(np.uint8(smooth>4),np.ones((3,3),'uint8')) > 0
    ridges = (cv2.Canny(lifted,15,50)>0) & interior
    if ridges.mean() < .005 or ridges.sum() < .035*interior.sum():
        return []
    levels = np.unique(np.rint([1,max(4,np.percentile(visible,10)*.68),
                                np.percentile(visible,43),np.percentile(visible,78)]).astype(int))
    regions = []
    for tier, level in enumerate(levels):
        binary = cv2.morphologyEx(np.uint8((smooth >= level) & (smooth < 86)), cv2.MORPH_CLOSE, np.ones((3,3),'uint8'))
        binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(5,5)))
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for contour in sorted(contours,key=cv2.contourArea,reverse=True):
            area = cv2.contourArea(contour)
            if area < h*w*(.008 if tier == 0 else .005):
                break
            x,y,bw,bh = cv2.boundingRect(contour)
            if bh < .065*h or bw < .022*w or bw*bh > .86*w*h:
                continue
            # Near black is trustworthy only as a large connected support,
            # with a brighter shoulder. Ignore isolated compression noise.
            if tier==0 and (area < .033*w*h or bh < .23*h):
                continue
            region = np.zeros(field.shape,'uint8')
            cv2.drawContours(region,[contour],0,1,-1)
            inside = region > 0
            if np.mean(binary[inside]) < .65:
                continue
            if tier==0 and np.mean(smooth[inside]>6) < .09:
                continue
            hull = cv2.convexHull(contour)
            if area > .79*cv2.contourArea(hull):
                contour = hull
            # Boundary simplification removes isolated pixel stair-steps but
            # retains sloping slabs and the setbacks between adjacent blocks.
            epsilon = max(1.6, .006*w)
            while True:
                polygon = cv2.approxPolyDP(contour, epsilon, True)[:,0,:]
                if len(polygon) <= 16:
                    break
                epsilon *= 1.3
            if len(polygon) < 3:
                continue
            if any(np.count_nonzero(prev & inside) > .86*np.count_nonzero(prev | inside) for prev,_ in regions):
                continue
            regions.append((inside, area))
    return sorted((area for _, area in regions), reverse=True)[:16]


def _backdrop(front, back):
    vertices = np.vstack([front, back])
    center = vertices.mean(0)
    faces = [[0, 1, 2, 3], [7, 6, 5, 4]]
    for i in range(4):
        j = (i + 1) % 4
        faces.append([j, i, i+4, j+4])
    return primitive('HULL', '深处岩壁', location=center.tolist(),
                     vertices=(vertices-center).tolist(), faces=faces,
                     color=[.00065, .00065*1.015, .00065*1.02])


def _surface_regions(field):
    """Keep separate masses and a small number of broad, brighter shoulders."""
    h,w=field.shape
    smooth=cv2.GaussianBlur(field,(5,5),1.3)
    visible=smooth[(smooth>4)&(smooth<82)]
    if not len(visible):
        return []
    levels=np.unique(np.maximum([2,6,12],np.percentile(visible,[8,48,82]).round()).astype(int))
    kernel=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(5,5))
    regions=[]
    for tier,threshold in enumerate(levels):
        binary=np.uint8((smooth>=threshold)&(smooth<86))
        binary=cv2.morphologyEx(binary,cv2.MORPH_CLOSE,kernel)
        binary=cv2.morphologyEx(binary,cv2.MORPH_OPEN,kernel)
        contours,_=cv2.findContours(binary,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
        for contour in sorted(contours,key=cv2.contourArea,reverse=True):
            area=cv2.contourArea(contour)
            if area < h*w*(.014 if tier==0 else .015):
                break
            x,y,ww,hh=cv2.boundingRect(contour)
            if ww<.045*w or hh<.10*h or area>.78*w*h:
                continue
            mask=np.zeros_like(binary)
            cv2.drawContours(mask,[contour],0,1,-1)
            inside=mask>0
            level=float(np.median(smooth[inside]))
            if np.mean(binary[inside])<.76:
                continue
            # A slightly brighter copy of the same solid makes a distracting
            # second silhouette; reserve an overlay for a substantial light face.
            if any(np.count_nonzero(old & inside)>.72*inside.sum() and
                   (level<oldlevel*1.85+3 or inside.sum()>.62*old.sum())
                   for _,_,old,oldlevel,_ in regions):
                continue
            if tier and not any(np.any(old&inside) for _,_,old,_,_ in regions) and area<.034*h*w:
                continue
            epsilon=max(1.8,.012*w)
            while True:
                poly=cv2.approxPolyDP(contour,epsilon,True)[:,0,:]
                if len(poly)<=12:break
                epsilon*=1.4
            if len(poly)>=3:
                regions.append((tier,poly,inside,level,area))
    return sorted(regions,key=lambda r:r[-1],reverse=True)[:6]


def _silhouette_slab(poly, project, plane, thickness, shade):
    # Broad planar front faces preserve the measured silhouette in Studio mode.
    # Sub-pixel depth differences in a dark wall don't support interior facets.
    z=plane(poly)
    front=project(poly,z)
    back=project(poly,z+thickness)
    vertices=np.vstack((front,back))
    n=len(poly)
    # The contour is clockwise in source pixel coordinates (downward Y).
    faces=[list(range(n)),list(reversed(range(n,2*n)))]
    faces.extend([i,(i+n),(i+1)%n+n,(i+1)%n] for i in range(n))
    center=vertices.mean(0)
    return primitive('HULL','岩壁轮廓',location=center.tolist(),vertices=(vertices-center).tolist(),
                     faces=faces,color=[shade,shade*1.015,shade*1.02])


def fit(samples,cameras,matrices,far,visible_masks=None,extra=(),*,surface_samples=None,neighbors=None):
    try:from . import blockout_depth_surface
    except ImportError:import blockout_depth_surface
    surfaces,evidence=blockout_depth_surface.fit(surface_samples if surface_samples is not None else samples,cameras,matrices,far,visible_masks,neighbors=neighbors or (lambda:extra))
    if surfaces:
        broad,previous=_broad_surfaces(samples,cameras,matrices,far,visible_masks,extra)
        if broad and previous.get('measured_solids',0)>=evidence['measured_solids']:
            full=surface_samples if surface_samples is not None else samples
            current=blockout_depth_surface.outline_agreement(surfaces,full,cameras,matrices,visible_masks)
            fallback=blockout_depth_surface.outline_agreement(broad,full,cameras,matrices,visible_masks)
            if fallback>=current:
                previous['surface_selection']={'retained_broad_iou':fallback,'detail_iou':current}
                return broad,previous
        return surfaces,evidence
    return _broad_surfaces(samples,cameras,matrices,far,visible_masks,extra)


def _broad_surfaces(samples,cameras,matrices,far,visible_masks,extra):
    prepared = []
    for t,img,depth,known in samples:
        gray = cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)
        h,w = gray.shape
        center = gray[int(h*.12):int(h*.87),int(w*.09):int(w*.91)]
        median, shoulder, high = np.percentile(center,[50,76,96])
        if median > 8 or shoulder > 29 or not 8 < high < 86:
            continue
        valid = known & np.isfinite(depth) & (depth > .1)
        if valid.mean() < .09:
            continue
        visible = visible_masks.get(t,valid) if visible_masks else valid
        prepared.append((t,gray,depth,visible))
    if not prepared or len(prepared) < .55*len(samples):
        return [],{}
    # Prefer views with the most non-overlay background structure. A solid
    # black frame has low optical evidence even if its DA3 confidence is high.
    scores = [np.mean(known & (gray>7) & (gray<74)) for _,gray,_,known in prepared]
    # Additional images vote for stable contours; only a directly measured
    # depth view may anchor a piece of geometry.
    prepared.extend((t,cv2.cvtColor(img,cv2.COLOR_BGR2GRAY),None,vis) for t,img,_,vis in extra)
    best=None
    for candidate in np.argsort(scores)[::-1]:
        consensus = _consensus(prepared,candidate)
        if consensus is None:
            continue
        field, frames = consensus
        areas = _evidence_areas(field)
        coverage=sum(areas)/(h*w)
        if len(areas) >= 3 and coverage>.11:
            rank=min(1.,coverage)*min(5.,len(frames))**.7
            if best is None or rank>best[0]:
                best=(rank,candidate,frames,field)
    if best is None:
        return [],{}
    _,anchor,frames,field=best
    t,_,depth,_ = prepared[anchor]
    known = next(mask for frame,_,_,mask in samples if frame == t)
    intrinsics = matrices[t] if matrices.ndim == 3 else matrices
    inv = np.linalg.inv(intrinsics)
    cam = cameras[t]
    zlo,zmid,zhi = np.percentile(depth[known],[8,50,93])
    if zhi < 1.009*zlo:
        return [],{}
    base = max(float(far)+.80,float(zmid),.95)
    def project(xy,z):
        uv = np.column_stack([xy,np.ones(len(xy))])
        return ((uv@inv.T)*[1,-1,-1]*np.broadcast_to(z,(len(xy),))[:,None])@cam[:3,:3].T+cam[:3,3]
    bounds = np.array([[-.28*w,-.30*h],[-.28*w,1.30*h],[1.28*w,1.30*h],[1.28*w,-.30*h]])
    # Keep the unmeasured void behind the measured silhouettes. The studio
    # display alone should separate the opening, recesses and lit rock faces.
    focal = float(intrinsics[0, 0])
    backdrop = base*(1.72+.94*(bounds[:,0]+.28*w)/focal)
    objects = [_backdrop(project(bounds, backdrop), project(bounds, backdrop+base*.05))]
    recessed = 0
    regions = _surface_regions(field)
    if not regions:
        return [],{}
    for tier, poly, inside, level, _ in regions:
        measure = known & inside
        yy,xx = np.where(measure)
        if len(xx) < 18:
            surface = np.array([0.,0.,zhi])
            recessed += 1
        else:
            ids = np.linspace(0,len(xx)-1,min(360,len(xx))).astype(int)
            raw = depth[yy[ids],xx[ids]]
            features = np.column_stack([xx[ids]/w,yy[ids]/h,np.ones(len(ids))])
            surface = np.linalg.lstsq(features, np.clip(raw,*np.percentile(raw,[12,88])),rcond=None)[0]
        # Underexposed contours give weak metric depth. Keep their shoulders
        # behind the cast, and put the least resolved backing farther away.
        left = poly[:,0].min()
        def plane(xy):
            offset = (xy[:,0] - left) / focal
            if tier == 0:
                return base*(1.57+.47*offset)
            metric=np.column_stack([xy[:,0]/w,xy[:,1]/h,np.ones(len(xy))])@surface
            delta=np.clip((metric-zmid)/zmid,-.045,.045)*.34
            return base*(1.42+delta+.007*(4-tier)+max(0.,8.-level)*.032*offset)
        srgb = np.clip((level/255.)**.56,.055,.53)
        shade=float(((srgb+.055)/1.055)**2.4)
        if tier == 0:
            shade *= .6
        pixel_size=base*1.42/focal
        thickness=pixel_size*min(22.,max(3.,np.sqrt(inside.sum())*.13))
        obj = _silhouette_slab(poly, project, plane, thickness, shade)
        if obj:
            objects.append(obj)

    if len(objects) < 2:
        return [],{}
    return objects,dict(kind='DARK_ROCK_VOLUMES',relief_frame=int(t),confirmed_frames=list(map(int,frames)),
                        surface_method='broad_silhouettes',
                        measured_solids=len(objects)-1,recessed_contours=recessed,
                        silhouette_coverage=round(float(np.mean(field>4)),3))
