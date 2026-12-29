"""Recover rigid chair support from camera parallax and an observed facial reveal."""
import numpy as np

from .previs_deck_contact import _positions


def stationary_elevation(profile, rotations, roots, rest, vertices, groups, hinge, forward, width, reach, cameras, anchor_xy=None):
    """Infer a fixed seat height only when the changing face width measures reveal, not travel."""
    samples = np.asarray(profile.get('samples', ()))
    ticks = np.asarray(profile.get('indices', ()))
    if (samples.ndim != 2 or samples.shape[1] < 5 or len(ticks) != len(samples)
            or len(samples) < 12 or np.ptp(ticks) < .65 * (len(roots)-1) or cameras is None):
        return None
    face = samples[:,2]
    shoulder_gap = samples[:,4]-samples[:,1]
    if (not np.isfinite(samples).all() or np.min(face) <= 0
            or np.percentile(shoulder_gap,10) <= 0):
        return None
    small = face <= np.quantile(face,.25)
    large = face >= np.quantile(face,.75)
    face_ratio = np.median(face[large])/np.median(face[small])
    shoulder_ratio = np.median(shoulder_gap[large])/max(np.median(shoulder_gap[small]),1.)
    if face_ratio < 1.35 or not .80 < shoulder_ratio < 1.25 or face_ratio/shoulder_ratio < 1.25:
        return None

    cameras = np.asarray(cameras)
    head = _positions(rotations,roots,rest)[:,15]
    origin = cameras[:,:3,3]
    if np.ptp(origin @ cameras[0,:3,0]) < width:
        return None
    ray = head-origin
    optical = -np.sum(ray*cameras[:,:3,2],axis=1)
    if np.min(optical) <= .1 or np.ptp(np.percentile(optical,[10,90])) < 2.*width:
        return None
    target = hinge[:2]+.5*reach*forward[:2] if anchor_xy is None else np.asarray(anchor_xy)
    offset = target-roots[:,:2]
    axes = np.swapaxes(cameras[:,:3,:2],1,2)
    planes = axes + ((axes @ ray[:,:,None])/optical[:,None,None])*cameras[:,None,:3,2]
    if np.min(abs(planes[:,1,2])) < .65:
        return None
    dz = -np.sum(planes[:,1,:2]*offset,axis=1)/planes[:,1,2]
    new_depth = optical - np.sum(offset*cameras[:,:2,2],axis=1) - dz*cameras[:,2,2]
    if (np.min(new_depth) <= .1 or np.min(abs(optical-new_depth)) > width
            or np.percentile(abs(np.sum(planes[:,0,:2]*offset,axis=1)+planes[:,0,2]*dz)/new_depth,85) > .07):
        return None
    torso = vertices[groups == 0]-rest[0]
    if not len(torso):
        return None
    shell_z = (rotations[:,0,2,:] @ torso.T).min(axis=1)
    shifts = roots[:,2]+shell_z+dz-hinge[2]
    rise = float(np.median(shifts))
    if np.ptp(np.percentile(shifts,[10,90])) > .25*reach or not -.04 <= rise <= .78*reach:
        return None
    return max(0.,rise)


def behind_shell(profile, track, image_width, time_indices, rotations, roots, rest, cameras, hinge, width):
    """Triangulate a separate occupied row only as a real foreground shell uncovers a face."""
    v = np.asarray(profile.get('samples',()))
    ticks = np.asarray(profile.get('indices',()),int) + int(profile.get('start',0))
    if v.ndim != 2 or len(v) != len(ticks) or v.shape[1] < 5 or len(v) < 12 or not image_width:
        return None
    where = np.searchsorted(time_indices,ticks).clip(0,len(roots)-1)
    seen = time_indices[where] == ticks
    if seen.sum() < 12 or np.any(np.diff(ticks) <= 0):
        return None
    ticks, v, where = ticks[seen], v[seen], where[seen]
    outline = np.asarray(track.get('outline',()))
    if outline.ndim != 2 or outline.shape[1] != 2 or len(outline) < 3:
        return None
    center = np.interp(ticks,track['indices'],track['centers'])
    face = v[:,2]/image_width
    u = v[:,0]/image_width
    if np.min(face) <= 0:
        return None
    # Near the top of the reclined shell thick upholstery occupies only
    # this horizontal interval. Compare its overlap as more of the face appears.
    left = center+outline[:4,0].min()
    right = center+outline[:4,1].max()
    overlap = np.maximum(0.,np.minimum(u+.5*face,right)-np.maximum(u-.5*face,left))/face
    small = face <= np.quantile(face,.25)
    large = face >= np.quantile(face,.75)
    if np.median(overlap[small]) < .27 or np.median(overlap[large]) > .14:
        return None

    head = _positions(rotations,roots,rest)[where,15]
    cams = cameras[where]
    ray = head-cams[:,:3,3]
    depth = -np.sum(ray*cams[:,:3,2],axis=1)
    if np.min(depth) <= .1:
        return None
    horizontal = np.sum(ray*cams[:,:3,0],axis=1)/depth
    planes = cams[:,:2,0]+horizontal[:,None]*cams[:,:2,2]
    rhs = np.sum(planes*roots[where,:2],axis=1)
    travel = cams[:,:3,3] @ cams[0,:3,0]
    motion = abs(np.gradient(travel,ticks))
    reliable = (face >= .80*np.quantile(face,.85)) & (overlap < .22) & (motion > .05*motion.max())
    if reliable.sum() < 10 or np.ptp(travel[reliable]) < 1.2*width:
        return None
    w = motion[reliable]
    a = planes[reliable]
    xy = np.linalg.lstsq(a*w[:,None],rhs[reliable]*w,rcond=None)[0]
    if np.quantile(abs(a@xy-rhs[reliable]),.85) > .14*width:
        return None
    # A separate row has a resolvable, finite positive separation along
    # the optical axis. Genuine standing/walking size change is rejected by
    # the independent shoulder-height and elevation checks before we bake.
    behind = (xy-hinge[:2]) @ -cams[0,:2,2]
    lateral = abs((xy-hinge[:2]) @ cams[0,:2,0])
    return xy if width < behind < 5.*width and lateral < 1.5*width else None

def _band_edges(vertices, edges, axes, hinge, cameras, bounds):
    world = vertices @ axes.T + hinge
    eye = (world[None]-cameras[:,None,:3,3]) @ cameras[:,:3,:3]
    if np.min(-eye[:,:,2]) <= .05:
        return None
    uv = (eye[:,:,:2]/-eye[:,:,2,None]-bounds[:,0,None,:])/np.ptp(bounds,axis=1)[:,None,:]
    uv[:,:,1] = 1.-uv[:,:,1]
    a,b = uv[:,edges[:,0]],uv[:,edges[:,1]]
    heights = np.linspace(.025,.975,9)[None,:3,None]
    across = (a[:,None,:,1] < heights) != (b[:,None,:,1] < heights)
    if not across.any(axis=2).all():
        return None
    dy = b[:,:,1]-a[:,:,1]
    slope = (b[:,:,0]-a[:,:,0])/np.where(abs(dy) > 1.e-8, dy, 1.)
    x = a[:,None,:,0]+(heights-a[:,None,:,1])*slope[:,None,:]
    return np.stack((np.min(np.where(across,x,np.inf),axis=2),
                     np.max(np.where(across,x,-np.inf),axis=2)),axis=2)


def reveal_edge(seat, axes, hinge, cameras, bounds, observed, through, visible, side):
    """Register the far shell edge before a reveal while preserving its revealing edge."""
    from . import blockout_seat
    vertices,edges = [],[]
    for _,part,faces in blockout_seat.seat_parts(**seat)[:3]:
        edges.extend(np.column_stack((face,np.roll(face,-1)))+len(vertices) for face in faces)
        vertices.extend(part)
    vertices,edges = np.asarray(vertices),np.vstack(edges)
    original = _band_edges(vertices,edges,axes,hinge,cameras,bounds)
    if original is None:
        return None
    far = 1-side
    span = float(np.median(observed[:,:,1]-observed[:,:,0]))
    lateral = cameras[0,:3,0].copy()
    lateral[2] = 0.
    lateral /= max(np.linalg.norm(lateral),1.e-8)
    def error(pred):
        return np.quantile(abs(pred[through,:,far]-observed[through,:,far]),.60)
    initial = error(original)
    if initial < .06*span:
        return None
    best = (initial,None)
    for degrees in range(-18,19,3):
        angle = np.radians(degrees)
        c,s = np.cos(angle),np.sin(angle)
        rotated = np.array([[c,-s,0.],[s,c,0.],[0.,0.,1.]]) @ axes
        for fraction in np.linspace(-.12,.12,17):
            offset = fraction*seat['width']*lateral
            pred = _band_edges(vertices,edges,rotated,hinge+offset,cameras,bounds)
            if pred is None:
                continue
            change = np.median(abs(pred[visible,:,side]-original[visible,:,side]))
            penalty = span*(.001*abs(degrees)+.12*abs(fraction))
            score = error(pred)+1.2*change+penalty
            if change < .06*span and score < best[0]:
                best = (score,(angle,offset))
    return best[1] if best[0] < .7*initial else None
