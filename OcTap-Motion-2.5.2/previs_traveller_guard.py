"""Keep the original garment edge if sparse measurements do not support moving it."""
import numpy as np


def reference(frame, frames, bands, fps):
    marks=np.asarray(frames)
    right=int(np.searchsorted(marks,frame))
    if right<len(marks) and marks[right]==frame:return np.asarray(bands[right])
    if len(marks)<2:return
    right=min(len(marks)-1,max(1,right))
    a,b=right-1,right
    if min(abs(frame-marks[a]),abs(frame-marks[b]))>.24*fps:return
    rows_a,rows_b=np.asarray(bands[a]),np.asarray(bands[b])
    lo=max(rows_a[0,0],rows_b[0,0]);hi=min(rows_a[-1,0],rows_b[-1,0])
    if hi-lo<2.:return
    y=np.linspace(lo,hi,4)
    fraction=(frame-marks[a])/(marks[b]-marks[a])
    out=[y]
    for j in (1,2):
        x0=np.interp(y,rows_a[:,0],rows_a[:,j]);x1=np.interp(y,rows_b[:,0],rows_b[:,j])
        out.append(x0+(x1-x0)*fraction)
    return np.column_stack(out)


def supported_weight(shape, target, shift, angle, height, project, boundaries):
    if target is None:return 0.
    verts,faces,cam,K,root,_=shape
    def error(weight):
        c,s=np.cos(angle*weight),np.sin(angle*weight)
        rotation=np.array([[c,-s,0.],[s,c,0.],[0.,0.,1.]])
        xy=project((verts-root)@rotation.T+root+shift*weight,cam,K)
        if xy is None:return
        edges=boundaries(xy,faces,target[:,0])
        if edges is not None:return np.abs(edges-target[:,1:])
    base=error(0.)
    if base is None:return 0.
    typical=np.mean(base)
    if typical<=.015*height:return 0.
    old_good=base<=.021*height
    # Both original and proposed are projected through this exposure's real camera.
    # Require improvement above the source edge uncertainty, without sacrificing an
    # already accurate side. An intermittent arm or coat overlap can invert the gain.
    tested=[(typical,0.)]
    for amount in (.25,.5,.75,1.):
        measured=error(amount)
        if measured is None:continue
        if np.any(old_good & (measured>np.maximum(base+.009*height,.027*height))):continue
        cost=float(measured.mean())
        if cost<typical-.009*height:tested.append((cost,amount))
    return min(tested)[1]


def continuous_weights(weights,fps):
    """Limit the change in the corrective transform while retaining all zero guards."""
    keys=sorted(weights)
    if not keys:return {}
    result=dict(weights);ramp=max(2,round(.12*fps))
    for seq in (keys,list(reversed(keys))):
        previous=None
        for f in seq:
            limit=1/ramp if previous is None or abs(f-previous)!=1 else result[previous]+1/ramp
            result[f]=min(result[f],limit)
            previous=f
    return result

