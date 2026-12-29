"""Conservative static floor basis and slow support bias; no pose edits."""
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation
from interaction_feet import spans
from motion_ground import safe_height_envelope


def estimate(vertices, weights, tracking, origin):
    vertices=np.asarray(vertices); n=len(vertices); fps=float(tracking['fps'])
    if (vertices.ndim!=4 or vertices.shape[1]!=2 or vertices.shape[-1]!=3 or n<4
            or not np.isfinite(vertices).all() or not np.isfinite(fps) or fps<=0
            or not np.isfinite(origin).all()):raise ValueError('Invalid floor evidence')
    basis=np.eye(3); origin=np.asarray(origin,dtype=float).copy(); offsets=np.zeros((n,2))
    report=dict(estimated=True,applied=False,roll_degrees=0.,actors=[])
    first=max(4,min(n,round(fps*.5)))
    # Cropped feet cannot establish camera roll. Bounded height refinement
    # still uses explicitly estimated model support, with the original retained.
    visible=not any(not r['observed'] or r['box'][3]>=tracking['height']*.98
                    for person in tracking['tracks'] for r in person[:first])
    if not visible:report['roll_skipped_reason']='initial feet outside image'
    foot_ids=[np.flatnonzero(np.asarray(weights)[:,ids].sum(-1)>.7) for ids in ([7,10],[8,11])]
    if min(map(len,foot_ids))<4:
        report['reason']='missing sole geometry';return basis,origin,offsets,report
    ids=np.concatenate(foot_ids); v=vertices[:first,:,ids]
    points=np.take_along_axis(v,v[...,1].argmax(-1)[...,None,None],axis=2)[:,:,0]
    delta=points[:,1]-points[:,0]
    angles=np.degrees(np.arctan2(delta[:,1],delta[:,0])); roll=float(np.median(angles))
    if visible and np.median(delta[:,0])>.6 and 3<abs(roll)<15 and np.std(angles)<2:
        basis=Rotation.from_euler('z',-roll,degrees=True).as_matrix()
        # Rotate the whole pair rigidly, preserving their relative pose.
        center=np.median(points,axis=0).mean(0)
        origin[1]=center[1]+np.tan(np.radians(roll))*(origin[0]-center[0])
        report['roll_degrees']=-roll
    world=(vertices-origin)@basis.T
    soles=np.stack([-world[:,:,ix,1].max(-1) for ix in foot_ids],axis=-1)
    times=np.arange(n)/fps
    for p in range(2):
        z=soles[:,p]; low=z<z.min(-1,keepdims=True)+.035
        # Only near-floor, vertically quiet support contributes observations.
        # Flight has no observations: its height is retained over a bias line.
        mask=low&(np.abs(np.gradient(z,axis=0)*fps)<.12)&(np.abs(z)<.12)
        for side in range(2):
            for a,b in spans(mask[:,side]):
                if b-a<max(6,round(fps*.3)):mask[a:b,side]=False
        valid=mask.any(-1)
        if valid.sum()<max(8,round(fps*.4)):
            report['actors'].append(dict(person=p+1,applied=False,reason='insufficient support'));continue
        observed=np.where(mask,z,np.inf).min(-1)
        bias=np.interp(times,times[valid],-observed[valid])
        bias=gaussian_filter1d(bias,max(1.,fps*.18),mode='nearest')
        # Do not smooth through an unsupported flight interval.
        for a,b in spans(~valid):
            lo,hi=max(0,a-1),min(n-1,b)
            bias[a:b]=np.interp(times[a:b],times[[lo,hi]],bias[[lo,hi]])
        bias=np.clip(bias,-.12,.12)
        for order in (range(1,n),range(n-2,-1,-1)):
            for i in order:
                j=i-1 if order.step==1 else i+1
                bias[i]=np.clip(bias[i],bias[j]-.15/fps,bias[j]+.15/fps)
        # Reuse the existing speed-bounded envelope to protect actual mesh
        # minima between support observations, without pinning a flight arc.
        minimum=-world[:,p,:,1].max(-1)
        bias,safety=safe_height_envelope(np.repeat(minimum[:,None],2,axis=1),times,bias,max_speed=.15,clearance=0.)
        bias=np.clip(bias,-.12,.12)
        offsets[:,p]=bias
        report['actors'].append(dict(person=p+1,applied=True,support_frames=int(valid.sum()),
            max_offset_m=float(abs(bias).max()),max_speed_m_s=float(abs(np.diff(bias)).max()*fps),
            minimum_mesh_height_m=float(np.min(minimum+bias)),safety_envelope=safety,
            support_height_p95_before_m=float(np.percentile(abs(observed[valid]),95)),
            support_height_p95_after_m=float(np.percentile(abs(observed[valid]+bias[valid]),95))))
    report['applied']=bool(report['roll_degrees'] or np.any(offsets))
    return basis,origin,offsets,report
