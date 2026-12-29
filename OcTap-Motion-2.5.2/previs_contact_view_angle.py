"""Recover screen side and front order before fitting the contact camera."""
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d, median_filter

try:
    from .previs_contact_performance import _source_clock
except ImportError:
    from previs_contact_performance import _source_clock


_UP = np.array([0.,0.,1.])


def witnesses(manifest, ids, count, fps, width):
    """Transfer independently measured crown radii/order to the source clock."""
    result = np.full((count,len(ids)),np.nan)
    order = np.zeros(count)
    confidence = np.zeros(count)
    tracks = {str(row['id']): row for row in manifest.get('tracks',())}
    native = _source_clock(manifest,count,fps)
    entries = [tracks[who].get('contact_pair_view') for who in ids]
    for i,entry in enumerate(entries):
        if not entry:
            continue
        try:
            with np.load(Path(entry[0]),allow_pickle=False) as data:
                time = np.asarray(data['pair_frames'],int)
                column = int(entry[1])
                if 'pair_radii_raw' in data and 'pair_radii_unclamped' in data:
                    radius = data['pair_radii_raw'][:,column]
                    valid = data['pair_radii_unclamped'][:,column]
                else:
                    # In old jobs, only the tracked first crown was measured
                    # before its companion's extent policy was applied.
                    radius = data['pair_heads'][:,column,2]
                    valid = np.full(len(time),column==0)
                values = np.full(len(native),np.nan)
                loc = np.searchsorted(time,native)
                mapped = (loc < len(time)) & (native>=0)
                mapped[mapped] &= time[loc[mapped]] == native[mapped]
                values[mapped] = np.where(valid[loc[mapped]],radius[loc[mapped]],np.nan)
                result[:,i] = values*width/manifest['width']
                if i == 0 and len(entries) >= 2 and entries[1] and entries[1][0]==entry[0]:
                    if 'pair_order' in data:
                        order[mapped] = data['pair_order'][loc[mapped]]*(1. if column==0 else -1.)
                        strength = (data['pair_order_confidence'] if 'pair_order_confidence' in data
                                    else np.abs(data['pair_order']))
                        confidence[mapped] = strength[loc[mapped]]
        except (OSError,ValueError,IndexError,KeyError,TypeError):
            continue
    return result, order, confidence


def _unit_xy(v):
    v = v.copy()
    v[...,2] = 0.
    return v/np.maximum(1.e-8,np.linalg.norm(v,axis=-1,keepdims=True))


def _fill(values, valid):
    time = np.arange(len(values))
    if np.any(valid):
        return np.interp(time,time[valid],values[valid])
    return np.zeros(len(values))


def _smooth(values, fps, seconds=.20):
    radius = max(3, round(.14*fps)|1)
    return gaussian_filter1d(median_filter(values,size=radius,mode='nearest'),
                             max(.5,seconds*fps),mode='nearest')


def target(heads, radii, order, confidence, cameras, intrinsics, boxes, fps, contact_start):
    """Infer a slowly changing direction from size-independent observations."""
    valid_pair = np.isfinite(heads[:,:2]).all((1,2))
    valid_radius = np.isfinite(radii[:,:2]) & (radii[:,:2] > 2.)
    count = valid_radius.sum(1)
    radii_mean = np.where(valid_radius,radii[:,:2],0.).sum(1)/np.maximum(1,count)
    radii_mean = _fill(radii_mean,count>0)
    ratio = (heads[:,1,0]-heads[:,0,0])/np.maximum(2.,radii_mean)
    witnessed = valid_pair & (count>0)
    signed = _smooth(_fill(ratio,witnessed),fps,.16)
    # If neither raw diameter is known, side remains the safest present
    # relationship until another exposure establishes depth order.
    if not witnessed.any():
        signed = 2.*np.sign(_smooth(_fill(heads[:,1,0]-heads[:,0,0],valid_pair),fps))
    bearing = np.radians(90.*np.clip((np.abs(signed)-.30)/1.70,0.,1.))
    bias = np.sign(signed)
    bias[bias==0.] = 1.
    # A modest side preference in the ambiguity region keeps two separately
    # visible crowns from unnecessarily becoming a front/back stack.
    separately_visible = valid_radius.all(1)
    side_bias = 9. + 8.*_smooth(separately_visible.astype(float),fps,.20)
    fit_angle = bearing + np.radians(side_bias)*np.sin(2.*bearing)

    lo = max(0,contact_start-round(.45*fps))
    early = boxes[lo:contact_start+1,:2]
    candidate = early[:,0,3]-early[:,1,3]
    candidate = candidate[np.isfinite(candidate)]
    initial = -1. if len(candidate) and np.median(candidate)<-3. else 1.
    # Positive means the first crown owns the overlap and lies closer.
    weight = np.clip(confidence,0.,1.) * np.minimum(1.,np.abs(order))
    usable = valid_pair & (weight>=.18)
    if usable.any():
        numerator = gaussian_filter1d(np.where(usable,order*weight,0.),max(1.,.27*fps))
        denominator = gaussian_filter1d(np.where(usable,weight,0.),max(1.,.27*fps))
        signed_vote = numerator/np.maximum(.10,denominator)
    else:
        signed_vote = np.zeros(len(cameras))
    front = np.full(len(cameras),initial)
    sustain = max(2,round(.32*fps))
    for i in range(sustain,len(front)):
        front[i] = front[i-1]
        # Only sustained strong evidence can reverse an established ordering.
        evidence = signed_vote[i-sustain+1:i+1]
        if abs(signed[i]) < .9 and np.min(evidence*np.sign(signed_vote[i])) >= .41:
            front[i] = np.sign(signed_vote[i])

    center = np.column_stack([_fill(h,valid_pair) for h in heads[:,:2,:2].mean(1).T])
    if not valid_pair.any():
        center = intrinsics[:,:2,2].copy()
    rays = np.column_stack(((center[:,0]-intrinsics[:,0,2])/intrinsics[:,0,0],
                            (intrinsics[:,1,2]-center[:,1])/intrinsics[:,1,1],
                            -np.ones(len(cameras))))
    forward = _unit_xy(np.einsum('tij,tj->ti',cameras[:,:3,:3],rays))
    right = np.cross(forward,_UP)
    vector = (bias*np.sin(fit_angle))[:,None]*right+(front*np.cos(fit_angle))[:,None]*forward
    azimuth = np.unwrap(np.arctan2(vector[:,1],vector[:,0]))
    azimuth = gaussian_filter1d(azimuth,max(1.,.14*fps),mode='nearest')
    max_step = np.deg2rad(35.)/fps
    forward_angle = azimuth.copy()
    backward_angle = azimuth.copy()
    for j in range(1,len(azimuth)):
        p = forward_angle[j-1]
        forward_angle[j] = np.clip(azimuth[j],p-max_step,p+max_step)
    for j in range(len(azimuth)-2,-1,-1):
        p = backward_angle[j+1]
        backward_angle[j] = np.clip(azimuth[j],p-max_step,p+max_step)
    azimuth = .5*(forward_angle+backward_angle)
    return azimuth, bearing, front, witnessed, radii_mean


def fit_camera(views, lenses, heads, tracked_radii, world_heads, mesh_radii, human_radii, fps):
    """Fit camera translation to heads with world yaw held by its own witnesses."""
    count = len(views)
    if not count:
        return views[:,:3,3].copy()
    time = np.arange(count)
    known = np.isfinite(heads).all(2)
    present = known.any(1)
    if not present.any():
        return views[:,:3,3].copy()
    values = np.asarray(tracked_radii)
    valid_radius = np.isfinite(values)&(values>2.)
    # If one crown is occluded, the other apparent size supplies the nearby
    # common depth gauge. A clamped extent never sets the new camera depth.
    total = np.where(valid_radius,values,0.).sum(1)
    paired = valid_radius.sum(1)
    shared = _fill(total/np.maximum(1,paired),paired>0)
    radius = np.where(valid_radius,values,shared[:,None])
    for i in range(values.shape[1]):
        radius[:,i] = _smooth(radius[:,i],fps,.29)
    perspective = np.maximum(3.,radius)

    estimates = []
    for t in time[present]:
        lens = lenses[t]
        view = views[t,:3,:3]
        local = world_heads[t] @ view
        height = len(local)
        projected = heads[t,:,:2]
        sx = (projected[:,0]-lens[0,2])/lens[0,0]
        sy = (lens[1,2]-projected[:,1])/lens[1,1]
        used = known[t]
        sample = np.arange(height)[used]
        width_depth = lens[0,0]*np.asarray(mesh_radii)/perspective[t]
        real_depth = lens[0,0]*np.asarray(human_radii)/perspective[t]
        preferred = .88*width_depth+.12*real_depth
        target_z = float(np.median(local[:,2]+preferred))
        min_z = float(np.max((local[:,2]+.88*width_depth)[used]))
        # A least-squares intersection in camera coordinates. Residuals are
        # linear in the eye's xyz centre at a fixed lens and fixed world heads.
        constraints = np.vstack((np.c_[np.ones(len(sample)),np.zeros(len(sample)),sx[used]],
                                  np.c_[np.zeros(len(sample)),np.ones(len(sample)),sy[used]],
                                  [[0.,0.,.28]]))
        values = np.r_[local[sample,0]+sx[used]*local[sample,2],
                       local[sample,1]+sy[used]*local[sample,2],.28*target_z]
        c = np.linalg.lstsq(constraints,values,rcond=None)[0]
        if c[2] < min_z:
            c[2] = min_z
            c[:2] = np.median(np.column_stack((local[sample,0]+sx[used]*(local[sample,2]-c[2]),
                                               local[sample,1]+sy[used]*(local[sample,2]-c[2]))),axis=0)
        estimates.append(c @ view.T)
    positions = np.column_stack([np.interp(time,time[present],column) for column in np.asarray(estimates).T])
    positions = median_filter(positions,size=(max(3,round(.18*fps)|1),1),mode='nearest')
    return gaussian_filter1d(positions,max(1.,.27*fps),axis=0,mode='nearest')


def keep_visible_heads(views, lenses, source_heads, source_radii, world_heads, mesh_radii, size, fps):
    """Fit the complete visible head shells inside the recorded image aperture."""
    width,height = size
    margin = max(4., .006*min(size))
    bounds = np.array([margin, width-margin, margin, height-margin])
    ground = views[:,:3,:3]
    eyes = np.einsum('ti,tij->tj',views[:,:3,3],ground)
    local = np.einsum('tai,tij->taj',world_heads,ground)
    source_margin = np.where(np.isfinite(source_radii), .76*source_radii, margin)
    eligible = (np.isfinite(source_heads[:,:,:2]).all(axis=2)
                & (source_heads[:,:,0]-source_margin>0) & (source_heads[:,:,0]+source_margin<width)
                & (source_heads[:,:,1]-source_margin>0) & (source_heads[:,:,1]+source_margin<height))
    radii = np.asarray(mesh_radii)

    def within(t, eye):
        used = eligible[t]
        if not used.any():
            return eye
        lens, visible = lenses[t], local[t,used]
        # The two image-edge planes for each axis are indexed lower and upper
        # in camera coordinates (camera-space Y points upward).
        edges = (np.array([[bounds[0],bounds[1]],[height-bounds[3],height-bounds[2]]])
                 - np.array([lens[0,2],height-lens[1,2]])[:,None])
        slopes = edges/np.array([lens[0,0],lens[1,1]])[:,None]
        radius = radii[used,None,None]*np.sqrt(1.+slopes*slopes)
        plane = visible[:,:2,None]+visible[:,2,None,None]*slopes
        upper = np.min(plane[:,:,0]-radius[:,:,0],axis=0)
        lower = np.max(plane[:,:,1]+radius[:,:,1],axis=0)
        gap = (lower-upper)/(slopes[:,1]-slopes[:,0])
        z = max(eye[2],float(gap.max()))
        low = lower-slopes[:,1]*z
        high = upper-slopes[:,0]*z
        return np.r_[np.clip(eye[:2], low, np.maximum(low,high)),z]

    constrained = np.asarray([within(t,e) for t,e in enumerate(eyes)])
    offsets = np.einsum('tj,tij->ti', constrained-eyes, ground)
    offsets = gaussian_filter1d(offsets, max(1.,.23*fps), axis=0, mode='nearest')
    smoothed = eyes+np.einsum('ti,tij->tj',offsets,ground)
    final = np.asarray([within(t,e) for t,e in enumerate(smoothed)])
    return np.einsum('tj,tij->ti',final,ground)
