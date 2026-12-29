"""Bounded single-plane rectification, without Blender or an inference runtime.

Image arrays and source UVs both start at the bottom left. A rectangle/lasso
is a search region, never proof of four plane corners. Automatic fitting needs
four long image/alpha edges; an explicitly drawn four-corner polygon bypasses
that inference. Neither case recovers a hidden face or a metric aspect ratio.
"""

import math

import numpy as np

from .cutout import normalize_path, points_in_domain, rasterize_path


VERSION = 1
MAX_PREVIEW_SIDE = 320
UNIT_QUAD = np.asarray(((0., 0.), (1., 0.), (1., 1.), (0., 1.)))


def _cross(a, b):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def _quad(points):
    points = np.asarray(points, dtype=float)
    if points.shape != (4, 2) or not np.isfinite(points).all():
        raise ValueError('透视校正需要四个有限角点')
    if np.any((points < 0.) | (points > 1.)):
        raise ValueError('透视角点必须在图片内')
    edges = np.roll(points, -1, axis=0) - points
    lengths = np.linalg.norm(edges, axis=1)
    turns = _cross(edges, np.roll(edges, -1, axis=0))
    if np.min(lengths) < 1e-5 or not (np.all(turns > 1e-8) or np.all(turns < -1e-8)):
        raise ValueError('四个角点必须沿边界依次排列，不能交叉、凹折或重合')
    area = abs(float(np.sum(_cross(points, np.roll(points, -1, axis=0))))) / 2.
    extent = np.ptp(points, axis=0)
    if area < 1e-6 or area / max(float(np.prod(extent)), 1e-12) < .12:
        raise ValueError('该面过窄或透视角度过大，请重新圈选四角')
    if np.min(abs(turns) / (lengths * np.roll(lengths, -1))) < .08:
        raise ValueError('该面接近侧视，无法可靠校正')
    if turns[0] < 0:
        points = points[::-1]
    # Choose a stable lower edge regardless of the click's starting corner.
    mid = (points + np.roll(points, -1, axis=0)) * .5
    bottom = int(np.argmin(mid[:, 1]))
    return np.roll(points, -bottom, axis=0)


def transform_uv(points, matrix):
    """Apply a projective map to an (..., 2) UV array, refusing infinity."""
    points, matrix = np.asarray(points, float), np.asarray(matrix, float)
    if points.shape[-1:] != (2,) or matrix.shape != (3, 3):
        raise ValueError('透视坐标或变换尺寸无效')
    if not np.isfinite(points).all() or not np.isfinite(matrix).all():
        raise ValueError('透视坐标必须为有限值')
    flat = points.reshape(-1, 2)
    projected = np.column_stack((flat, np.ones(len(flat)))) @ matrix.T
    if np.any(abs(projected[:, 2]) < 1e-10):
        raise ValueError('透视变换接近无穷远，请重新圈选四角')
    return (projected[:, :2] / projected[:, 2, None]).reshape(points.shape)


def _homography(source):
    rows, target = [], []
    for (x, y), (u, v) in zip(source, UNIT_QUAD):
        rows.extend(((x, y, 1., 0., 0., 0., -u*x, -u*y),
                     (0., 0., 0., x, y, 1., -v*x, -v*y)))
        target.extend((u, v))
    rows = np.asarray(rows)
    if np.linalg.cond(rows) > 1e9:
        raise ValueError('透视变换不稳定，请重新圈选四角')
    forward = np.r_[np.linalg.solve(rows, target), 1.].reshape(3, 3)
    backward = np.linalg.inv(forward)
    backward /= backward[2, 2]
    if not np.allclose(transform_uv(source, forward), UNIT_QUAD, atol=1e-7):
        raise ValueError('透视变换校验失败')
    return forward, backward


def _sample(array, x, y):
    h, w = array.shape[:2]
    x, y = np.clip(x, 0., w-1.), np.clip(y, 0., h-1.)
    x0, y0 = np.floor(x).astype(int), np.floor(y).astype(int)
    x1, y1 = np.minimum(x0+1, w-1), np.minimum(y0+1, h-1)
    tx, ty = x-x0, y-y0
    return ((1.-ty)*((1.-tx)*array[y0, x0] + tx*array[y0, x1])
            + ty*((1.-tx)*array[y1, x0] + tx*array[y1, x1]))


def _preview(array, path):
    """Crop before resampling: a small selected face retains its edge evidence."""
    h, w = array.shape[:2]
    low, high = np.min(path, axis=0), np.max(path, axis=0)
    x0, y0 = np.maximum(0, np.floor(low * (w, h)).astype(int)-2)
    x1, y1 = np.minimum((w, h), np.ceil(high * (w, h)).astype(int)+2)
    cropped = array[y0:y1, x0:x1]
    if min(cropped.shape[:2]) < 8:
        raise ValueError('所选面像素过少，请扩大圈选')
    factor = min(1., MAX_PREVIEW_SIDE / max(cropped.shape[:2]))
    sh, sw = (max(8, int(round(size*factor))) for size in cropped.shape[:2])
    xx, yy = np.meshgrid((np.arange(sw)+.5)*(x1-x0)/sw-.5,
                         (np.arange(sh)+.5)*(y1-y0)/sh-.5)
    if cropped.ndim == 3:
        sampled = np.stack([_sample(cropped[..., c], xx, yy) for c in range(3)], axis=-1)
    else:
        sampled = _sample(cropped, xx, yy)
    rect = np.asarray((x0/w, y0/h, (x1-x0)/w, (y1-y0)/h))
    local_path = (path-rect[:2])/rect[2:]
    return sampled, local_path, rect


def _line(gx, gy, mask, bounds, side, *, candidates=1, band=.32, refine=False, cache=None):
    """Vote for a long, approximately upright edge near one selection side."""
    from .perspective_batch import sample_pair
    x0, y0, x1, y1 = bounds
    vertical = side in ('left', 'right')
    a0, a1, b0, b1 = (x0, x1, y0, y1) if vertical else (y0, y1, x0, x1)
    span, run = a1-a0, b1-b0
    lower = side in ('left', 'bottom')
    t = np.linspace(.12, .88, 65)
    cache_key=(side,candidates,band)
    cached=None if cache is None else cache.get(cache_key)
    if cached is None:
        centers = np.linspace(a0,a0+band*span,37) if lower else np.linspace(a1-band*span,a1,37)
        tilts = np.linspace(-.38*span, .38*span, 35)
        center, tilt = np.meshgrid(centers, tilts)
        center, tilt = center.ravel(), tilt.ravel()
        a = center[:, None] + tilt[:, None] * (t-.5)
        b = np.broadcast_to(b0 + t*run, a.shape)
        x, y = (a, b) if vertical else (b, a)
        slope = tilt / max(run, 1.)
        # One pixel of slack accommodates antialiasing and the finite Hough grid.
        responses = []
        for shift in (-1., 0., 1.):
            sx, sy = (x+shift, y) if vertical else (x, y+shift)
            dx, dy = sample_pair(gx,gy,sx,sy)
            response = abs(dx - slope[:, None]*dy) if vertical else abs(dy-slope[:, None]*dx)
            responses.append(response / np.sqrt(1.+slope[:, None]**2))
        strength = np.maximum.reduce(responses)
        primary = abs(gx if vertical else gy)
        inside = primary[mask]
        threshold = max(.018, float(np.quantile(inside, .90)), .22*float(np.quantile(inside, .995)))
        supported = (strength >= threshold) & (_sample(mask.astype(float), x, y) > .25)
        support = np.mean(supported, axis=1)
        # Saturation rewards continuity, not one very bright piece of carving.
        score = np.mean(np.minimum(strength / threshold, 2.), axis=1) + 1.5*support
        inward = (center-a0)/span if lower else (a1-center)/span
        score -= .12*inward
        winner = int(np.argmax(score))
        if candidates==1 and support[winner]<.38:return None
        # A trapezoid's far edge can be much shorter than the search rectangle.
        # This vote only proposes an infinite line; verify its actual segment
        # after intersecting all four lines below, not against the whole crop.
        choices=[]
        for index in np.argsort(-score):
            if support[index]<.38:continue
            if any(abs(center[index]-center[j])<max(2.,span*.055) and abs(tilt[index]-tilt[j])<span*.10 for j in choices):continue
            choices.append(int(index))
            if len(choices)>=candidates:break
        cached=(center,slope,tilt,support,choices,threshold)
        if cache is not None:cache[cache_key]=cached
    else:
        center,slope,tilt,support,choices,threshold=cached
    result=[]
    for index in choices:
        c,s,coverage=center[index],slope[index],support[index]
        if refine:
            # Refine only the five retained Hough peaks within one coarse
            # cell. The original pass keeps its full search budget/results.
            # This removes grid-phase errors; every final segment still has
            # to pass the unchanged continuity and independent depth gates.
            cs,ts=np.meshgrid(c+np.linspace(-band*span/36,band*span/36,5),
                             tilt[index]+np.linspace(-.76*span/34,.76*span/34,5))
            cs,ts=cs.ravel(),ts.ravel();ss=ts/max(run,1.)
            aa=cs[:,None]+ts[:,None]*(t-.5)
            bb=np.broadcast_to(b0+t*run,aa.shape)
            xx,yy=(aa,bb) if vertical else (bb,aa)
            responses=[]
            for shift in (-1.,0.,1.):
                sx,sy=(xx+shift,yy) if vertical else (xx,yy+shift)
                dx,dy=sample_pair(gx,gy,sx,sy)
                normal=abs(dx-ss[:,None]*dy) if vertical else abs(dy-ss[:,None]*dx)
                responses.append(normal/np.sqrt(1.+ss[:,None]**2))
            local_strength=np.maximum.reduce(responses)
            local_support=np.mean((local_strength>=threshold)
                &(_sample(mask.astype(float),xx,yy)>.25),axis=1)
            local_score=np.mean(np.minimum(local_strength/threshold,2.),axis=1)+1.5*local_support
            local_score-=.12*((cs-a0)/span if lower else (a1-cs)/span)
            best=int(np.argmax(local_score))
            c,s,coverage=cs[best],ss[best],local_support[best]
        line=(1.,-s,-c+s*(b0+b1)*.5) if vertical else (-s,1.,-c+s*(b0+b1)*.5)
        result.append((np.asarray(line),float(coverage)))
    if candidates>1:return result
    return result[0] if result else None


def _segment_support(gx, gy, mask, line, start, end, threshold=None):
    """Check the visible edge between the proposed corners, including continuity."""
    normal = line[:2]/np.linalg.norm(line[:2])
    t = np.linspace(.06,.94,97)
    points = np.asarray(start)[None,:]*(1.-t[:,None]) + np.asarray(end)[None,:]*t[:,None]
    responses = []
    for shift in (-1.,0.,1.):
        shifted = points + shift*normal
        responses.append(abs(_sample(gx,shifted[:,0],shifted[:,1])*normal[0]
                             + _sample(gy,shifted[:,0],shifted[:,1])*normal[1]))
    strength = np.maximum.reduce(responses)
    if threshold is None:
        primary = abs(gx*normal[0]+gy*normal[1])[mask]
        threshold = max(.018,float(np.quantile(primary,.90)),.22*float(np.quantile(primary,.995)))
    supported = (strength >= threshold) & (_sample(mask.astype(float),points[:,0],points[:,1]) > .25)
    coverage = float(np.mean(supported))
    # Scattered bits of carving cannot stand in for one mostly continuous edge.
    missing = np.r_[False,~supported,False]
    changes = np.flatnonzero(missing[1:] != missing[:-1])
    longest_gap = max(changes[1::2]-changes[::2],default=0)
    return coverage if coverage >= .68 and longest_gap <= .24*len(t) else 0.


def _contains_quad(path, quad):
    """Require the whole convex face to lie inside the selected polygon.

    Sampling misses arbitrarily narrow notches. Instead clip every lasso edge
    against the *open* interior of the convex candidate. Any nonempty segment
    there is a selection boundary cutting through our output and must reject
    it. Collinear shared boundaries and corner touches are permitted. With no
    boundary through its connected interior, one inside point settles which
    side of the selection the complete face occupies. Work is O(4*path_size).
    """
    path, quad = np.asarray(path,float), np.asarray(quad,float)
    starts, steps = path, np.roll(path,-1,axis=0)-path
    low, high = np.zeros(len(path)), np.ones(len(path))
    possible = np.ones(len(path),bool)
    tolerance = 1e-10
    for a,b in zip(quad,np.roll(quad,-1,axis=0)):
        edge = b-a
        length = np.linalg.norm(edge)
        distance = _cross(edge,starts-a)/length
        delta = _cross(edge,steps)/length
        rising, falling = delta > 1e-14, delta < -1e-14
        parallel = ~(rising|falling)
        possible[parallel] &= distance[parallel] > tolerance
        low[rising] = np.maximum(low[rising],(tolerance-distance[rising])/delta[rising])
        high[falling] = np.minimum(high[falling],(tolerance-distance[falling])/delta[falling])
    if np.any(possible & (high-low > 1e-12)):
        return False
    return bool(points_in_domain(quad.mean(axis=0)[None,:],[path])[0])


def _detect(array, path, *, alpha=False):
    preview, local_path, rect = _preview(array, path)
    if preview.ndim == 3:
        preview = preview @ np.asarray((.2126, .7152, .0722))
    if not np.isfinite(preview).all():
        raise ValueError('透视识别图像包含无效像素')
    if alpha:
        preview = (preview >= .1).astype(float)
    gy, gx = np.gradient(preview)
    h, w = preview.shape
    mask = rasterize_path(local_path, w, h)
    if not np.any(mask) or max(float(np.max(abs(gx))), float(np.max(abs(gy)))) < .025:
        return None
    low, high = np.min(local_path, axis=0)*(w, h)-.5, np.max(local_path, axis=0)*(w, h)-.5
    bounds = (*low, *high)
    lines = [_line(gx, gy, mask, bounds, side) for side in ('left', 'bottom', 'right', 'top')]
    if any(line is None for line in lines):
        return None
    return _candidate_quad(gx,gy,mask,lines,local_path,rect,path)


def _candidate_quad(gx,gy,mask,lines,local_path,rect,path,thresholds=None):
    h,w=mask.shape
    corners = []
    for first, second in ((0, 1), (1, 2), (2, 3), (3, 0)):
        a, b = lines[first][0], lines[second][0]
        cross = np.cross(a, b)
        if abs(cross[2]) < 1e-8:
            return None
        corners.append(cross[:2] / cross[2])
    corners = np.asarray(corners)
    pixel_corners=corners.copy()
    corners = (corners+.5)/(w, h)
    # A line may be visible through most of the band but meet outside the
    # user's selected face. Do not reach into neighbouring faces in that case.
    selection_low, selection_high = np.min(local_path, axis=0), np.max(local_path, axis=0)
    tolerance = 2. / np.asarray((w, h))
    if np.any(corners < selection_low-tolerance) or np.any(corners > selection_high+tolerance):
        return None
    global_corners = corners*rect[2:] + rect[:2]
    if np.any((global_corners < 0.) | (global_corners > 1.)):
        return None
    try:
        quad = _quad(global_corners)
    except ValueError:
        return None
    quad_area = abs(float(np.sum(_cross(quad, np.roll(quad, -1, axis=0))))) / 2.
    path_area = abs(float(np.sum(_cross(path, np.roll(path, -1, axis=0))))) / 2.
    if not .20 <= quad_area / max(path_area, 1e-12) <= 1.03:
        return None
    if not _contains_quad(path,quad):
        return None
    confidence=[_segment_support(gx,gy,mask,lines[index][0],pixel_corners[first],pixel_corners[second],
                                 None if thresholds is None else thresholds[tuple(lines[index][0])])
                for index,first,second in ((0,3,0),(1,0,1),(2,1,2),(3,2,3))]
    if not all(confidence):return None
    return quad, min(confidence)


def _mean_along(values,radius,axis):
    padding=[(0,0),(0,0)];padding[axis]=(radius,radius)
    padded=np.pad(values,padding,mode='edge')
    padding[axis]=(1,0)
    integral=np.pad(padded,padding).cumsum(axis)
    width=2*radius+1
    return (np.take(integral,np.arange(width,integral.shape[axis]),axis)
            -np.take(integral,np.arange(integral.shape[axis]-width),axis))/width


def _detect_structure(array,path,*,clipped_bottom=False,all_candidates=False,filter_radii=None,refine=False,cache=None):
    """Suppress relief across each line direction, retaining the original gates.

    Used only with independent calibrated depth. Directional averaging removes
    alternating carved detail; it does not relax gradient, segment continuity,
    containment or camera agreement. Several Hough peaks avoid a short bright
    carving winning over a complete, weaker structural edge.
    """
    import itertools
    cache={} if cache is None else cache
    if 'base' not in cache:
        preview,local_path,rect=_preview(array,path)
        if preview.ndim==3:preview=preview[...,:3]@np.array((.2126,.7152,.0722))
        if array.dtype.kind in 'ui':preview=preview/255.
        gy,gx=np.gradient(preview)
        h,w=preview.shape
        mask=rasterize_path(local_path,w,h)
        low,high=np.min(local_path,axis=0)*(w,h)-.5,np.max(local_path,axis=0)*(w,h)-.5
        cache['base']=(gx,gy,mask,(*low,*high),local_path,rect)
    raw_x,raw_y,mask,bounds,local_path,rect=cache['base']
    h,w=mask.shape
    ry,rx=filter_radii or (max(2,round(h*.10)),max(2,round(w*.20)))
    filter_key=('filter',ry,rx)
    if filter_key not in cache:
        cache[filter_key]=(_mean_along(raw_x,ry,0),_mean_along(raw_y,rx,1),{}, {})
    gx,gy,line_cache,thresholds=cache[filter_key]
    groups=[_line(gx,gy,mask,bounds,side,candidates=5,
                  band=.62 if clipped_bottom and side=='bottom' else .32,refine=refine,cache=line_cache)
            for side in ('left','bottom','right','top')]
    if not all(groups):return [] if all_candidates else None
    for group in groups:
        for line,_ in group:
            if tuple(line) not in thresholds:
                normal=line[:2]/np.linalg.norm(line[:2])
                primary=abs(gx*normal[0]+gy*normal[1])[mask]
                thresholds[tuple(line)]=max(.018,float(np.quantile(primary,.90)),.22*float(np.quantile(primary,.995)))
    # Bounded best-first combinations; never run an unbounded Hough search.
    combinations=sorted(itertools.product(*(range(len(group)) for group in groups)),key=lambda q:sum(q))
    from .perspective_batch import candidate_quads
    lines=np.asarray([[group[index][0] for group,index in zip(groups,indices)] for indices in combinations[:512]])
    limits=np.asarray([[thresholds[tuple(line)] for line in candidate] for candidate in lines])
    found=[]
    for candidate in candidate_quads(gx,gy,mask,lines,local_path,rect,path,limits):
        if not any(np.max(abs(candidate[0]-old[0]))<.003 for old in found):found.append(candidate)
    found.sort(key=lambda item:abs(float(np.sum(_cross(item[0],np.roll(item[0],-1,axis=0))))),reverse=True)
    return found if all_candidates else (found[0] if found else None)


def _extend_selected_bottom(quad,path):
    """Extend a verified face to a user crop, never label that crop an edge."""
    _,backward=_homography(quad)
    path=np.asarray(path,float)
    edges=np.roll(path,-1,axis=0)-path
    turns=_cross(edges,np.roll(edges,-1,axis=0))
    if np.all(turns>1e-10) or np.all(turns<-1e-10):
        # Convex selections admit an exact projective half-plane interval.
        # This avoids thirty repeated polygon clips for every Hough proposal.
        if turns[0]<0:path=path[::-1];edges=np.roll(path,-1,axis=0)-path
        limit=4.
        for corner in (backward[:,2],backward[:,0]+backward[:,2]):
            step=backward[:,1]
            initial=_cross(edges,corner[:2]-path*corner[2])
            change=_cross(edges,step[:2]-path*step[2])
            crossing=change>1e-12
            if crossing.any():limit=min(limit,float(np.min(initial[crossing]/change[crossing])))
            if step[2]>1e-12:limit=min(limit,float(corner[2]/step[2]))
        if limit<=.05:return None
        limit*=1.-1e-8
        try:result=_quad(transform_uv(((0.,-limit),(1.,-limit),(1.,1.),(0.,1.)),backward))
        except ValueError:return None
        return result if _contains_quad(path,result) else None
    low,high=0.,4.
    selected=quad
    for _ in range(22):
        amount=(low+high)*.5
        try:
            trial=_quad(transform_uv(((0.,-amount),(1.,-amount),(1.,1.),(0.,1.)),backward))
        except ValueError:
            high=amount;continue
        if _contains_quad(path,trial):low=amount;selected=trial
        else:high=amount
    return selected if low>.05 else None


def _structure_steps(rgb,path,rgb_rect,payload,alpha=None):
    from .plane_evidence import fit_depth_plane,cross_validate_quad
    local_path=(path-rgb_rect[:2])/rgb_rect[2:]
    if np.any(local_path<0.) or np.any(local_path>1.):return None
    preview,_,_=_preview(rgb,local_path)
    h,w=preview.shape[:2]
    radii=[(max(2,round(h*y)),max(2,round(w*x))) for y,x in ((.075,.10),(.10,.10),(.10,.20))]
    accepted=[]
    search_cache={}
    # Preserve successful coarse results and their latency. A bounded second
    # pass adds local peak refinement only for a refusal or incomplete face.
    # .98 chooses whether more fitting work is useful; it is not a confidence
    # gate, and cannot make an invalid candidate pass.
    completed=0
    total=4*len(dict.fromkeys(radii))
    for refine in (False,True):
        for clipped in (False,True):
            examined=[]
            proposals=[]
            for radius in dict.fromkeys(radii):
                candidates=_detect_structure(rgb,local_path,clipped_bottom=clipped,
                                              all_candidates=True,filter_radii=radius,refine=refine,cache=search_cache)
                completed+=1
                yield dict(stage="细化直边" if refine else "查找直边",done=completed,total=total)
                for corners,score in candidates:
                    observed=_quad(corners*rgb_rect[2:]+rgb_rect[:2])
                    extended=_extend_selected_bottom(observed,path) if clipped else observed
                    clipped_sides=['bottom'] if clipped else []
                    if (extended is not None and clipped and
                            path[:,1].max()-extended[:,1].max()>.10*np.ptp(path[:,1])):
                        top=_extend_selected_bottom(np.roll(extended,-2,axis=0),path)
                        if top is not None:
                            extended=top;clipped_sides.append('top')
                    if extended is None or any(np.max(abs(extended-old))<.003 for old in examined):continue
                    examined.append(extended)
                    area=abs(float(np.sum(_cross(extended,np.roll(extended,-1,axis=0)))))
                    proposals.append((area,extended,score,dict(filter='directional relief suppression',
                        observed_quad=observed.tolist(),selection_clip=clipped_sides or None,
                        filter_radius_samples=radius,line_refinement=refine)))
            # All image candidates keep the original order/budget and dedup.
            # Only depth verification is best-first: once the largest valid
            # area passes, smaller proposals cannot change this stage's winner.
            yield dict(stage="验证深度平面",done=completed,total=total)
            for proposal in sorted(proposals,key=lambda value:value[0],reverse=True):
                evidence=fit_depth_plane(proposal[1],payload,observed_alpha=alpha)
                agreement=cross_validate_quad(proposal[1],evidence)
                if (evidence.get('trusted') and agreement.get('trusted')
                        and (not clipped or evidence.get('selection_coverage',0.)>=.90)):
                    accepted.append(proposal)
                    break

            if accepted:
                _,quad,score,note=max(accepted,key=lambda value:value[0])
                if np.ptp(quad[:,1])/max(np.ptp(path[:,1]),1e-12)>=.98:
                    return quad,score,note
    if accepted:
        _,quad,score,note=max(accepted,key=lambda value:value[0])
        return quad,score,note
    return None


def _drain(steps):
    while True:
        try:next(steps)
        except StopIteration as done:return done.value


def _structure_candidate(rgb,path,rgb_rect,payload):
    return _drain(_structure_steps(rgb,path,rgb_rect,payload))


def fit_face_steps(path_uv, *, alpha=None, rgb_preview=None, image_size=None,
                   explicit_corners=False, rgb_rect=(0.,0.,1.,1.),
                   depth_payload=None, require_depth=False):
    """Yield real completed search stages; stop with an immutable-input plan."""
    from . import perspective_cache
    options=dict(alpha=alpha,rgb_preview=rgb_preview,image_size=image_size,
        explicit_corners=explicit_corners,rgb_rect=rgb_rect,
        depth_payload=depth_payload,require_depth=require_depth)
    key=perspective_cache.content_key(path_uv,**options)
    plan=perspective_cache.lookup(key)
    if plan is not None:
        plan['cache_hit']=True
        yield dict(stage='复用已验证平面',done=1,total=1)
        return plan
    plan=yield from _fit_face_steps(path_uv,**options)
    plan['cache_hit']=False
    perspective_cache.store(key,plan)
    return plan


def fit_face(path_uv, *, alpha=None, rgb_preview=None, image_size=None,
             explicit_corners=False, rgb_rect=(0.,0.,1.,1.),
             depth_payload=None, require_depth=False):
    """Synchronous compatibility entry; GUI callers may consume real stages."""
    return _drain(fit_face_steps(path_uv,alpha=alpha,rgb_preview=rgb_preview,image_size=image_size,
        explicit_corners=explicit_corners,rgb_rect=rgb_rect,
        depth_payload=depth_payload,require_depth=require_depth))


def _fit_face_steps(path_uv, *, alpha=None, rgb_preview=None, image_size=None,
             explicit_corners=False, rgb_rect=(0.,0.,1.,1.),
             depth_payload=None, require_depth=False):
    """Find one planar face, or return an honest refusal with a usable reason.

    ``explicit_corners`` must only be set for a deliberate four-corner polygon,
    not a rectangle tool's four generated points. Otherwise RGB/alpha boundary
    evidence is required. Inputs are read-only; pixel values may be 0..1 floats
    or 0..255 integers. ``rgb_rect`` gives a cropped RGB preview's original UV
    (left, bottom, width, height); alpha always covers the complete image.
    ``image_size`` is original (width, height), not the preview's size. It
    controls texture-error refinement in the mesh builder.
    """
    path = np.asarray(normalize_path(path_uv), dtype=float)
    rgb_rect = np.asarray(rgb_rect,dtype=float)
    if (rgb_rect.shape != (4,) or not np.isfinite(rgb_rect).all()
            or np.any(rgb_rect[:2] < 0.) or np.any(rgb_rect[2:] <= 0.)
            or np.any(rgb_rect[:2]+rgb_rect[2:] > 1.+1e-10)):
        raise ValueError('透视预览范围必须为图片内的有效 UV 矩形')
    if np.any((path < 0.) | (path > 1.)):
        return dict(applied=False, version=VERSION, confidence=0.,
                    reason='请在图片内圈选单个面；识别不足时用折线依次点击四角')
    inferred_size = None
    source, detected, confidence = 'corners', None, 1.
    if explicit_corners:
        if len(path) != 4:
            return dict(applied=False, version=VERSION, confidence=0., reason='四角校正需用折线依次点击该面的四个角')
        try:
            detected = _quad(path)
        except ValueError as exc:
            return dict(applied=False, version=VERSION, confidence=0., reason=str(exc))
    else:
        for name, value in (('alpha_edges', alpha), ('image_edges', rgb_preview)):
            if value is None:
                continue
            value = np.asarray(value)
            if (value.ndim not in (2, 3) or (value.ndim == 3 and value.shape[2] < 3)
                    or (name == 'alpha_edges' and value.ndim != 2)):
                raise ValueError('透视识别需要二维 Alpha 或 RGB 图像')
            if min(value.shape[:2]) < 8 or value.shape[0]*value.shape[1] > 32*1024*1024:
                raise ValueError('透视识别图像尺寸无效')
            domain = rgb_rect if name == 'image_edges' else np.asarray((0.,0.,1.,1.))
            local_path = (path-domain[:2])/domain[2:]
            # A cropped preview must contain the requested region. Sampling
            # beyond it would replicate its border pixels as invented edges.
            if np.any(local_path < -1e-8) or np.any(local_path > 1.+1e-8):
                continue
            local_path = np.clip(local_path,0.,1.)
            inferred_size = tuple(np.asarray(value.shape[1::-1])/domain[2:])
            # Copy only the selected crop in _preview; avoid a second full RGBA
            # allocation for a small face in a large photograph.
            scale = 255. if value.dtype.kind in 'ui' else 1.
            crop, local, rect = _preview(value, local_path)
            crop = crop.astype(float) / scale
            if np.any((crop < 0.) | (crop > 1.)):
                raise ValueError('透视识别像素范围必须为 0–1 或 0–255')
            candidate = _detect(crop, local, alpha=name == 'alpha_edges')
            yield dict(stage="检查轮廓边" if name == "alpha_edges" else "检查图像边",done=1,total=1)
            if candidate is not None:
                q, confidence = candidate
                detected = _quad((q*rect[2:] + rect[:2])*domain[2:] + domain[:2])
                source = name
                break
        depth_evidence=None
        structure_note=None
        if require_depth or depth_payload is not None:
            from .plane_evidence import fit_depth_plane,cross_validate_quad
            if detected is None and depth_payload is not None and rgb_preview is not None:
                candidate=yield from _structure_steps(np.asarray(rgb_preview),path,rgb_rect,depth_payload,alpha)
                if candidate is not None:
                    detected,confidence,structure_note=candidate
                    source='image_structure_depth'
            # The lasso is a search domain and can include the neighbouring
            # face. Depth must corroborate the actual RGB candidate itself.
            depth_evidence=fit_depth_plane(path if detected is None else detected,depth_payload,observed_alpha=alpha)
            if detected is None and depth_evidence.get('trusted') and rgb_preview is not None:
                candidate=_detect_rectified(rgb_preview,path,rgb_rect,depth_evidence)
                if candidate is not None:
                    detected,confidence=candidate
                    source='image_edges_depth_rectified'
            if detected is not None:
                agreement=cross_validate_quad(detected,depth_evidence)
            else:
                agreement=dict(trusted=False,reason='图像直线证据不足')
            if not depth_evidence.get('trusted') or not agreement.get('trusted'):
                reasons=list(dict.fromkeys((depth_evidence['reason'],agreement['reason'])))
                return dict(applied=False,version=VERSION,confidence=0.,
                            image_evidence=detected is not None,depth_evidence=depth_evidence,
                            agreement=agreement,reason='；'.join(reasons)+' → 按 3 用四角折线')
        if detected is None:
            return dict(applied=False, version=VERSION, confidence=0.,
                        reason='未找到可信的单面四边界；请用折线沿该面的四个角重新圈选')
    size = np.asarray(image_size if image_size is not None else (inferred_size or (1024, 1024)), dtype=float)
    if size.shape != (2,) or not np.isfinite(size).all() or np.any(size < 1.):
        raise ValueError('原图尺寸无效')
    forward, backward = _homography(detected)
    result=dict(applied=True, version=VERSION, source=source, source_quad=detected.tolist(),
                homography=forward.tolist(), inverse_homography=backward.tolist(),
                image_size=size.tolist(), confidence=confidence,
                reason='按所选四角校正单面；宽高为图像估计' if source == 'corners'
                       else '已拟合所选单面的可见直边；宽高为图像估计')
    if not explicit_corners and depth_evidence is not None:
        result.update(depth_evidence=depth_evidence,agreement=agreement,
                      confidence=min(confidence,depth_evidence['confidence']),
                      rectified_aspect=agreement['rectified_aspect'],
                      reason='图像直线与深度平面交叉验证通过；仅校正所选面')
        if structure_note is not None:
            result['structure_evidence']=structure_note
            if structure_note['selection_clip']:
                result['reason']+='；裁切边沿已确认平面到选区（非检测到的物体边）'
    coverage=np.ptp(detected,axis=0)/np.maximum(np.ptp(path,axis=0),1e-10)
    result['selected_extent_coverage']=coverage.tolist()
    result['partial_selection']=bool(coverage[1]<.85)
    if result['partial_selection']:
        result['reason']+='；仅覆盖框内可靠子面，按 3 四角指定完整面'
    return result


def _detect_rectified(rgb,path,rgb_rect,plane):
    """Use depth only to straighten the search domain, then require RGB edges."""
    from .image_features import sample_image
    matrix=np.asarray(plane['homography'],float)
    mapped=transform_uv(path,matrix)
    low,extent=mapped.min(axis=0),np.ptp(mapped,axis=0)
    if min(extent)<1e-9:return None
    normalizer=np.array(((1/extent[0],0.,-low[0]/extent[0]),(0.,1/extent[1],-low[1]/extent[1]),(0.,0.,1.)))
    forward=normalizer@matrix
    backward=np.linalg.inv(forward)
    local_path=transform_uv(path,forward)
    width,height=np.maximum(16,np.round(320*extent/max(extent)).astype(int))
    v,u=np.meshgrid((np.arange(height)+.5)/height,(np.arange(width)+.5)/width,indexing='ij')
    original=transform_uv(np.stack((u,v),axis=-1),backward)
    rgb=np.asarray(rgb)
    sampled=sample_image(rgb[...,:3],(original-np.asarray(rgb_rect[:2]))/np.asarray(rgb_rect[2:]))
    if rgb.dtype.kind in 'ui':sampled=sampled/255.
    candidate=_detect(sampled,local_path)
    if candidate is None:return None
    corners,confidence=candidate
    try:corners=_quad(transform_uv(corners,backward))
    except ValueError:return None
    return (corners,confidence) if _contains_quad(path,corners) else None


def _front_grid(nx, ny, backward, image_size):
    u, v = np.meshgrid(np.linspace(0., 1., nx+1), np.linspace(0., 1., ny+1))
    square = np.column_stack((u.ravel(), v.ravel()))
    row, col = np.indices((ny, nx))
    a = (row*(nx+1)+col).ravel()
    b, c, d = a+1, a+nx+2, a+nx+1
    triangles = np.concatenate((np.column_stack((a,b,c)), np.column_stack((a,c,d))))
    uv = transform_uv(square, backward)
    centers = square[triangles].mean(axis=1)
    error = np.max(np.linalg.norm((transform_uv(centers, backward)-uv[triangles].mean(axis=1))*image_size, axis=1))
    return square, uv, triangles, float(error)


def analyze_face_cutout(plan, alpha, *, edge_length=.03, max_vertices=16384):
    """Keep the observed alpha domain before rectifying its vertices.

    The same constrained triangulation used by ordinary cutouts preserves
    holes and disconnected islands; an opaque image still yields the quad.
    """
    from .cutout import analyze_cutout
    alpha = np.asarray(alpha)
    if alpha.dtype.kind in 'ui':
        alpha = alpha.astype(np.float32) / 255.
    return analyze_cutout(alpha, plan['source_quad'], max_side=1024,
        alpha_threshold=.1, fine_outline=True, preserve_holes=True,
        edge_length=edge_length, max_vertices=max_vertices)


def rectified_normal_transform(plan, payload=None, *, observed_alpha=None):
    """Rotate source-object normals into the independently verified face frame.

    Source coordinates are x right, y up and z towards the observer, matching
    runtime.normal_rgb. A user quad alone cannot establish a 3D normal frame.
    """
    from .plane_evidence import fit_depth_plane, cross_validate_quad
    plane = plan.get('depth_evidence')
    if plane is None:
        plane = fit_depth_plane(plan['source_quad'], payload,observed_alpha=observed_alpha)
    if not plane.get('trusted'):
        return None
    if not cross_validate_quad(plan['source_quad'], plane).get('trusted'):
        return None
    normal = np.asarray(plane['normal'], float)
    normal /= np.linalg.norm(normal)
    xaxis = np.array((1., 0., 0.)) - normal[0]*normal
    xaxis /= np.linalg.norm(xaxis)
    yaxis = np.cross(normal, xaxis)
    corners = transform_uv(plan['source_quad'], plane['homography'])
    right = corners[1]-corners[0]+corners[2]-corners[3]
    right /= np.linalg.norm(right)
    xaxis = right[0]*xaxis + right[1]*yaxis
    yaxis = np.cross(normal, xaxis)
    return np.stack((xaxis, yaxis, normal)).tolist()


def _projective_cutout(topology, forward, backward, image_size, budget):
    """Refine shared triangle edges without closing any alpha boundary."""
    uv = np.asarray(topology[0], float)
    triangles = np.asarray(topology[1], dtype=np.int32)
    if (uv.ndim != 2 or uv.shape[1] != 2 or not np.isfinite(uv).all()
            or np.any((uv < 0.) | (uv > 1.)) or triangles.ndim != 2
            or triangles.shape[1] != 3 or not len(triangles)
            or triangles.min() < 0 or triangles.max() >= len(uv)):
        raise ValueError('单面轮廓网格无效')
    if len(uv) > budget:
        raise ValueError('透视网格超过预算，请增加边长')
    square = transform_uv(uv, forward)
    for _ in range(8):
        error = float(np.max(np.linalg.norm((transform_uv(square[triangles].mean(axis=1), backward)
            - uv[triangles].mean(axis=1))*image_size, axis=1)))
        if error <= .75:
            break
        edges = np.sort(np.concatenate((triangles[:,[0,1]], triangles[:,[1,2]], triangles[:,[2,0]])), axis=1)
        unique, inverse = np.unique(edges, axis=0, return_inverse=True)
        if len(square)+len(unique) > budget:
            break
        mids = inverse.reshape(3, -1).T + len(square)
        square = np.concatenate((square, square[unique].mean(axis=1)))
        uv = transform_uv(square, backward)
        a,b,c = triangles.T
        ab,bc,ca = mids.T
        triangles = np.concatenate((np.column_stack((a,ab,ca)), np.column_stack((ab,b,bc)),
            np.column_stack((ca,bc,c)), np.column_stack((ab,bc,ca))))
    return square, uv, triangles, error


def build_face_geometry(plan, *, width, height, thickness=0., edge_length=.03, max_vertices=16384,
                        front_topology=None):
    """Build a frontal plane with inverse-projective source UVs and optional back.

    Width/height are the complete reference image's physical dimensions. The
    selected plane stays centred over its source selection. Thickness is a
    fraction of the selected face's longest side. Subdivision bounds
    triangle-interpolated UV error, so a four-vertex quad is not misrepresented
    as a correctly rectified texture. The back repeats the existing source;
    no invisible texture is synthesized.
    """
    if not plan.get('applied'):
        raise ValueError(plan.get('reason', '透视识别未通过'))
    if not all(math.isfinite(v) for v in (width, height, thickness, edge_length)):
        raise ValueError('透视平面参数必须有限')
    if min(width, height) <= 0. or thickness < 0. or not .0001 <= edge_length <= 1.:
        raise ValueError('透视平面尺寸、厚度或边长无效')
    if not 16 <= max_vertices <= 65536 or int(max_vertices) != max_vertices:
        raise ValueError('透视网格预算无效')
    quad = _quad(plan['source_quad'])
    forward, backward = _homography(quad)
    pixels = np.asarray(plan.get('image_size', (1024, 1024)), float)
    metric = quad*np.asarray((width, height))
    edge = np.linalg.norm(np.roll(metric, -1, axis=0)-metric, axis=1)
    sx, sy = (edge[0]+edge[2])*.5, (edge[1]+edge[3])*.5
    aspect=plan.get('rectified_aspect')
    if aspect is not None:
        if not math.isfinite(aspect) or aspect<=0:raise ValueError('深度平面宽高比无效')
        area=sx*sy
        sx,sy=math.sqrt(area*aspect),math.sqrt(area/aspect)
    center = (quad.mean(axis=0)-.5)*np.asarray((width, height))
    nx, ny = (max(1, int(math.ceil(side/(edge_length*max(width,height))))) for side in (sx, sy))
    budget = max_vertices//(2 if thickness > 0 else 1)
    if front_topology is None:
        if (nx+1)*(ny+1) > budget:
            raise ValueError('透视网格超过预算，请增加边长')
        for _ in range(8):
            square, uv, triangles, error = _front_grid(nx, ny, backward, pixels)
            if error <= .75 or (2*nx+1)*(2*ny+1) > budget:
                break
            nx *= 2
            ny *= 2
    else:
        square, uv, triangles, error = _projective_cutout(front_topology, forward, backward, pixels, budget)
    points = np.column_stack(((square-.5)*np.asarray((sx,sy))+center, np.zeros(len(square))))
    faces = [tuple(face) for face in triangles]
    surface = [0]*len(faces)
    if thickness > 0.:
        count = len(points)
        points = np.concatenate((points, points-(0.,0.,thickness*max(sx,sy))))
        uv = np.concatenate((uv, uv))
        faces.extend(tuple(int(index+count) for index in reversed(face)) for face in triangles)
        surface.extend([1]*len(triangles))
        from collections import Counter
        counts = Counter(tuple(sorted((a,b))) for face in triangles for a,b in zip(face, np.roll(face,-1)))
        boundary = [(a,b) for face in triangles for a,b in zip(face,np.roll(face,-1))
                    if counts[tuple(sorted((a,b)))] == 1]
        for a,b in boundary:
            faces.append((b,a,a+count,b+count))
            surface.append(2)
    return dict(vertices=points, faces=faces, uv=np.clip(uv,0.,1.), surface=np.asarray(surface,np.int32),
                warnings=['透视网格已达预算，贴图精度受限'] if error > .75 else [],
                stats=dict(kind='PERSPECTIVE', vertices=len(points), faces=len(faces),
                           width=sx, height=sy, aspect_estimated=True,
                           aspect_source='depth_camera' if aspect is not None else 'projected_edges',uv_error_px=error,
                           subdivisions=(nx,ny), source=plan.get('source','corners'),
                           confidence=plan.get('confidence',1.), closed=thickness>0.))
