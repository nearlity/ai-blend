"""Side-specific, measured arm constraints passed through construction to the bound rig."""
from collections import Counter
import numpy as np

if __package__:
    from . import people_contact_groups
else:
    import people_contact_groups


def _exclusive(bits, pixels, who, size):
    if not np.isfinite(pixels).all():
        return False
    xy = np.rint(pixels).astype(int)
    if (xy < 0).any() or (xy >= size).any():
        return False
    index = xy[:,1]*size[0]+xy[:,0]
    flags = 1 << (7-index%8)
    return bool((bits[who,index//8] & flags).all() and not (bits[1-who,index//8] & flags).any())


def _check(points, projected, bits, who, size, height):
    if not np.isfinite(points).all() or points[:,2].min() < .65:
        return 'weak_or_invisible_joint'
    if not _exclusive(bits,points[:,:2],who,size):
        return 'ambiguous_pixel_owner'
    if not np.isfinite(projected).all() or np.max(np.linalg.norm(projected-points[:,:2],axis=1)) > .09*height:
        return 'candidate_disagrees'
    bones = np.linalg.norm(np.diff(points[:,:2],axis=0),axis=1)
    if bones.min() < max(2., .02*height) or bones.max() > .39*height:
        return 'foreshortened_or_disconnected'
    return None


def constraints(manifest, ids, frames, approved, projected, packed, count, fps):
    """Gate each whole arm separately. Both identities have already passed the pair checks."""
    tracks = {str(t['id']):t for t in manifest['tracks']}
    ticks = people_contact_groups.source_clock(manifest,count,fps)
    size = np.array([manifest['width'],manifest['height']])
    result, rejected, requested = [], Counter(), 0
    for who, ident in enumerate(ids):
        track = tracks[ident]
        if not track.get('pose_observations'):
            continue
        boxes, seen = people_contact_groups._track_arrays(track,manifest['frames'])
        with np.load(track['pose_observations'],allow_pickle=False) as raw:
            poses = raw['keypoints']
        if poses.shape != (len(boxes),17,3):
            raise ValueError('双人手臂观测与跟踪时间轴不一致')
        for side in (0,1):
            cols = np.array([5,7,9])+side
            seq = []
            for j in np.flatnonzero(approved):
                f = int(frames[j])
                t = ticks[f]
                requested += 1
                if t < 0 or not seen[t]:
                    rejected['no_direct_box'] += 1
                    continue
                chain = poses[t,cols]
                prior = projected[j,who,cols]
                h = float(boxes[t,3]-boxes[t,1])
                reason = _check(chain,prior,packed[j],who,size,h)
                if reason:
                    rejected[reason] += 1
                    continue
                seq.append(dict(frame=f, track=ident, side=side, shoulder_elbow_wrist=chain[:,:2].tolist(),
                                closeint_uv=prior.tolist(), confidence=chain[:,2].tolist(), height=h))
            for j,row in enumerate(seq):
                # Reject isolated one-frame detections and sudden assignment changes.
                def neighbour(other):
                    return (abs(other['frame']-row['frame'])==1 and
                            np.linalg.norm(np.subtract(row['shoulder_elbow_wrist'],other['shoulder_elbow_wrist']),
                                           axis=1).max() < .085*row['height'])
                if any(neighbour(item) for item in seq[max(0,j-1):j+2]):
                    result.append(row)
                else:
                    rejected['unconfirmed_singleton'] += 1
    return result, dict(arm_checks=requested, arm_constraints=len(result), arm_rejections=dict(rejected))


def project(points, camera, k):
    local = (points-camera[:3,3]) @ camera[:3,:3] * [1.,-1.,-1.]
    homogeneous = local @ k.T
    if np.any(homogeneous[:,2] < .01):
        return None
    return homogeneous[:,:2]/homogeneous[:,2:]


def _turn(axis):
    angle = np.linalg.norm(axis)
    if angle < 1.e-9:
        return np.eye(3)
    x,y,z = axis / angle
    skew = np.array([[0.,-z,y],[z,0.,-x],[-y,x,0.]])
    return np.eye(3) + np.sin(angle)*skew + (1.-np.cos(angle))*(skew @ skew)


def _cross(d):
    x,y,z = d
    return np.array([[0.,z,-y],[-z,0.,x],[y,-x,0.]])


def solve(points, camera, k, constraint, gain):
    """Damped local two-link screen IK. The shoulder attachment and both lengths are fixed."""
    actual = project(points,camera,k)
    if actual is None:
        return None
    source = np.asarray(constraint['shoulder_elbow_wrist'])
    pair = np.asarray(constraint['closeint_uv'])
    if source.shape != (3,2) or pair.shape != source.shape or not np.isfinite([source,pair]).all():
        return None
    # A pair projection is a prior on limb directions, never on the torso or root.
    target = source[1:] + .2*((pair[1:]-pair[0])-(source[1:]-source[0]))
    transform = k @ np.diag([1.,-1.,-1.]) @ camera[:3,:3].T
    depths = (points[1:]-camera[:3,3]) @ transform[2]
    derivative = (transform[None,:2]-actual[1:,:,None]*transform[2])/depths[:,None,None]
    upper, lower = np.diff(points,axis=0)
    J = np.zeros((4,6))
    J[:2,:3] = derivative[0] @ _cross(upper)
    J[2:,:3] = derivative[1] @ _cross(upper)
    J[2:,3:] = derivative[1] @ _cross(lower)
    damping = max(2., .10*np.linalg.norm(J))
    residual = (target-actual[1:]).ravel()
    delta = np.linalg.solve(J.T@J+np.eye(6)*damping**2,J.T@residual).reshape(2,3)
    delta *= gain*min(1., np.deg2rad(6.)/max(1.e-9,np.linalg.norm(delta,axis=1).max()))
    top,bottom = map(_turn,delta)
    b = points[0]+top@upper
    c = b+bottom@lower
    revised = project(np.stack([points[0],b,c]),camera,k)
    if revised is None:
        return None
    old = np.linalg.norm(actual[1:]-source[1:],axis=1)
    new = np.linalg.norm(revised[1:]-source[1:],axis=1)
    if old.mean()-new.mean() < .03 or new[1] > old[1]+.1:
        return None
    if np.dot(b-points[0],c-b) < np.cos(np.deg2rad(150))*np.linalg.norm(upper)*np.linalg.norm(lower):
        return None
    return top,bottom,dict(before_px=actual.tolist(),after_px=revised.tolist(),
        mean_error_px=[float(old.mean()),float(new.mean())],wrist_delta_m=float(np.linalg.norm(c-points[2])),
        rotation_delta_deg=np.rad2deg(np.linalg.norm(delta,axis=1)).tolist())

