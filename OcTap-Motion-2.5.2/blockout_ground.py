"""Fit a single, static pavement surface from separated actors and visible ground."""
import numpy as np

try:
    from .previs_presence import observed_boxes
except ImportError:
    from previs_presence import observed_boxes


def _surface(box, direction, knots, heights):
    """Split the original slab in place at each change of slope."""
    center = np.asarray(box['location'])
    half = np.asarray(box['size']) / 2
    corners = center[:2] + np.array([[-1,-1],[1,-1],[1,1],[-1,1]]) * half[:2]
    low, high = (corners @ direction).min(), (corners @ direction).max()
    cuts = [low] + [k for k in knots if low < k < high] + [high]
    vertices, faces, indices, outside = [], [], {}, {}

    def clip(points, t, sign):
        result = []
        for a, b in zip(points, points[1:] + points[:1]):
            da, db = sign * (a @ direction - t), sign * (b @ direction - t)
            if da >= 0:
                result.append(a)
            if da * db < 0:
                result.append(a + (b - a) * (da / (da - db)))
        return result

    for a, b in zip(cuts, cuts[1:]):
        poly = clip(clip(list(corners), a, 1), b, -1)
        top = []
        for xy in poly:
            key = tuple(np.round(xy, 7))
            if key not in indices:
                idx = len(vertices)
                indices[key] = idx
                z = np.interp(xy @ direction, knots, heights)
                vertices.extend([(np.r_[xy,z] - center).tolist(),
                                 [float(xy[0]-center[0]),float(xy[1]-center[1]),float(-half[2])]])
            top.append(indices[key])
        if len(top) < 3:
            continue
        faces.extend([top, [i+1 for i in reversed(top)]])
        for u, v in zip(top, top[1:] + top[:1]):
            key = tuple(sorted((u,v)))
            if key in outside:
                del outside[key]
            else:
                outside[key] = (u,v)
    faces.extend([[v,u,u+1,v+1] for u,v in outside.values()])
    return dict(box, kind='HULL', vertices=vertices, faces=faces, size=[1,1,1])


def _walking_profile(along, soles, boxes, height, near_t, floor, fps):
    """A long approach can span much more range than a single depth image."""
    extent = boxes[:,3]-boxes[:,1]
    visible = (np.isfinite(extent) & (extent > .12*height) & (extent < .8*height)
               & (boxes[:,3] < .94*height) & (along > near_t))
    if visible.sum() < max(12, 2*fps):
        return None
    t, z = along[visible], soles[visible]
    lo, hi = np.percentile(t, [5,95])
    if hi-lo < 5 or lo <= near_t+.5 or np.std(z) < .08 or np.corrcoef(t,z)[0,1] < .78:
        return None
    slope, intercept = np.polyfit(t,z,1)
    if not .015 < slope < .25 or np.median(abs(slope*t+intercept-z)) > .10:
        return None
    levels = np.array([floor,slope*lo+intercept,slope*hi+intercept])
    if not 0 < (levels[1]-floor)/(lo-near_t) < .35 or levels[-1]-floor > 2:
        return None
    return np.array([near_t,lo,hi]), levels


def supported_ground(box, bodies, tracks, depth, cameras, matrices, scale, fps, masks, cancel):
    if len(bodies) < 2 or box['kind'] != 'BOX':
        return None
    floor = box['location'][2] + box['size'][2]/2
    ordered = sorted(bodies, key=lambda b: np.median(b[2][:,:,2].min(1)))
    _, _, near = ordered[0]
    actor, frames, far = ordered[-1]
    soles = far[:, :, 2].min(1) - .045
    matching = [t for t in tracks.get('tracks',[]) if str(t['id']) in
                {str(i) for i in actor.get('source_person_ids',[])}]
    if len(matching) != 1:
        return None
    boxes = observed_boxes(matching[0], frames, tracks['fps'], fps)
    h,w = map(int,depth['original_hw'])
    if np.median(near[:,:,2].min(1)) - floor > .22:
        # A distant actor's inferred feet may dip below both real surfaces
        # during an occlusion. Only reconsider the slab when those low samples
        # all lack a view of the feet; depth below the visible walker must
        # still independently confirm the entire proposed ramp.
        near_floor=float(np.percentile(near[:,:,2],8))-.04
        low=soles < near_floor-.22
        visible=np.isfinite(boxes[:,3]) & (boxes[:,3]<.96*h)
        if (low.sum()<max(3,.2*fps) or visible.sum()<max(8,fps)
                or np.any(low & visible) or near_floor<=floor):
            return None
        floor=near_floor
        box=dict(box,location=[*box['location'][:2],floor-box['size'][2]/2])
    if (len(frames) < 8 or np.median(near[:,:,2].min(1)) - floor > .22
            or not .5 < np.median(soles)-floor < 1.8
            or np.median(np.abs(far[:,0,2]-far[:,1,2])) > .19):
        return None
    near_xy, far_xy = near[:,:,:2].mean(1), far[:,:,:2].mean(1)
    offset = np.median(far_xy,axis=0) - np.median(near_xy,axis=0)
    separation = np.linalg.norm(offset)
    if separation < 3:
        return None
    direction = offset/separation
    # A lateral jump beside another actor cannot establish a ground profile.
    if np.median(-cameras[frames,:2,2] @ direction) < .65:
        return None
    along = far_xy @ direction
    near_t = float(np.max(near_xy @ direction) + .22)
    far_t = float(np.median(along))
    if far_t - near_t < 2.5:
        return None
    di_frames = depth['indices']
    profile = _walking_profile(along,soles,boxes,h,near_t,floor,fps)
    observed_walk = []
    slopes, errors = [], []
    for di,frame in enumerate(di_frames):
        where = np.flatnonzero(frames==frame)
        if not len(where):
            continue
        j = where[0]
        x1,y1,x2,y2 = boxes[j]
        if not np.isfinite(x1) or not (.1*h < y2-y1 < .8*h and y2 < .89*h):
            continue
        cancel()
        raw = depth['depth'][di][::3,::3]
        bh,bw = depth['depth'].shape[1:]
        yy,xx = np.indices(raw.shape)
        u,v = xx*(3*w/bw), yy*(3*h/bh)
        K = matrices[frame]
        z = raw * scale
        good = (np.isfinite(z) & (z>.2) & (v>y2+.008*h) & (v<h*.985)
                & (abs(u-(x1+x2)/2)<w*.22))
        good &= masks(tracks,frame,fps,w,h)[np.minimum(v.astype(int),h-1),np.minimum(u.astype(int),w-1)] > 0
        if good.sum()<60:
            continue
        rays = np.c_[(u[good]-K[0,2])/K[0,0], -(v[good]-K[1,2])/K[1,1], -np.ones(good.sum())]
        world = (rays*z[good,None]) @ cameras[frame,:3,:3].T + cameras[frame,:3,3]
        t = world[:,:2] @ direction
        if profile is not None:
            # Compare only where background depth exists. Extrapolating a
            # partial patch all the way to a distant actor magnifies slope noise.
            cuts = np.percentile(t,[5,20,35,50,65,80,95])
            if np.min(np.diff(cuts)) > .08 and cuts[-1]-cuts[0] > 2.5:
                bins = [(t>=a)&(t<=b) for a,b in zip(cuts,cuts[1:])]
                if all(mask.sum() >= 5 for mask in bins):
                    xt = np.array([np.median(t[mask]) for mask in bins])
                    zt = np.array([np.median(world[mask,2]) for mask in bins])
                    grade, intercept = np.polyfit(xt,zt,1)
                    error = np.median(abs(zt-np.interp(xt,*profile)))
                    if (.035 < grade < .35 and np.median(abs(grade*xt+intercept-zt)) < .10
                            and error < .22):
                        observed_walk.append((grade,error))
        levels = []
        for target in np.linspace(near_t,along[j],6):
            sel = abs(t-target)<.35
            if sel.sum()>=5:
                levels.append([np.median(t[sel]),np.median(world[sel,2])])
        if len(levels)<4:
            continue
        samples = np.asarray(levels)
        if np.ptp(samples[:,0]) < .48*(along[j]-near_t):
            continue
        slope, intercept = np.polyfit(samples[:,0],samples[:,1],1)
        if np.median(abs(samples[:,1]-slope*samples[:,0]-intercept)) > .12:
            continue
        errors.append(abs(slope*along[j]+intercept-soles[j]))
        slopes.append(slope)
    if len(slopes)<4 or len(slopes)<.55*len(di_frames) or not .075<np.median(slopes)<.35 or np.median(errors)>.34:
        if len(observed_walk) >= max(4, .45*len(di_frames)):
            knots, levels = profile
            slope,error = np.median(observed_walk,axis=0)
            return _surface(box,direction,knots,levels), dict(actor=actor['id'],depth_samples=len(observed_walk),
                       raw_slope=float(slope),surface_error_m=float(error),direction=direction.tolist(),
                       knots=knots.tolist(),heights=levels.tolist(),evidence='walking contact and visible ground strips')
        return None
    height = np.median(soles)
    required = (height-floor)/(far_t-near_t)
    if abs(required-np.median(slopes))>.13:
        return None
    # Native planted soles can drift slightly in reconstructed range. Use
    # their spatial trend only where the background independently slopes.
    lo,hi = np.percentile(along,[7,93])
    local_slope = float(np.median(slopes))
    if hi-lo>.55 and np.corrcoef(along,soles)[0,1]>.65:
        local_slope = np.clip(np.polyfit(along,soles,1)[0],0, min(.45,2*np.median(slopes)))
    knots = [near_t,lo,hi]
    if lo<=near_t or hi-lo<.01:
        knots = [near_t,far_t]
        levels = [floor,height]
    else:
        levels = [floor,height+(lo-far_t)*local_slope,height+(hi-far_t)*local_slope]
    if np.min(np.diff(levels))<0:
        return None
    return _surface(box,direction,knots,levels), dict(actor=actor['id'],depth_samples=len(slopes),
                 raw_slope=float(np.median(slopes)),surface_error_m=float(np.median(errors)),
                 direction=direction.tolist(),knots=np.asarray(knots).tolist(),heights=np.asarray(levels).tolist())
