"""Conservative axial trunk/branch partition, with no semantic object labels.

One mesh keeps independent closed surfaces: the junctions may overlap inside
the trunk. This deliberately avoids a Boolean that could erase thin legs.
"""
import numpy as np


def vessel_partition(mask):
    mask=np.asarray(mask,bool)
    rim=rim_partition(mask)
    if rim is not None:return rim
    rows=np.flatnonzero(mask.any(axis=1))
    if len(rows)<24:return None
    low,high=int(rows[0]),int(rows[-1]);height=high-low+1
    changes=np.diff(np.pad(mask.astype(np.int8),((0,0),(1,1))),axis=1)
    starts=changes==1
    runs=starts.sum(axis=1)
    counts=mask.sum(axis=1)
    broad=(runs==1)&(counts>=counts.max()*.65)
    transitions=np.diff(np.r_[False,broad,False].astype(np.int8))
    candidates=list(zip(np.flatnonzero(transitions==1),np.flatnonzero(transitions==-1)))
    if not candidates:return None
    a,b=max(candidates,key=lambda q:q[1]-q[0])
    if b-a<height*.32 or b-a>height*.80 or a-low<height*.15:return None
    if (b-a)/max(float(counts[a:b].max()),1.)<.45:return None
    lower=slice(low,max(low+1,a-int(height*.03)))
    branches=(runs[lower]>=2)&(runs[lower]<=5)
    if branches.mean()<.65:return None
    # A broad upper trunk with narrow, persistent lower branches is required.
    # Bird wings/antlers and general animals must not become rotational bowls.
    if np.median(counts[lower])/max(np.median(counts[a:b]),1)>.60:return None
    x=np.arange(mask.shape[1])
    centers=np.sum(mask[a:b]*x,axis=1)/np.maximum(counts[a:b],1)
    if np.ptp(np.quantile(centers,(.05,.95)))/max(counts[a:b].max(),1)>.12:return None
    trunk=np.zeros_like(mask);trunk[a:b]=mask[a:b]
    attachment=mask.copy();attachment[a:b]=False
    overlap=max(2,int(round(height*.025)))
    attachment[a:min(a+overlap,b)]=mask[a:min(a+overlap,b)]
    attachment[max(a,b-overlap):b]=mask[max(a,b-overlap):b]
    # Empty upper attachment rows do not create a redundant full rim disk.
    if not mask[b:].any():attachment[max(a,b-overlap):b]=False
    confidence=min(.98,float(branches.mean())*.6+float((b-a)/height)*.6)
    return dict(trunk_mask=trunk,attachment_mask=attachment,
                confidence=confidence,body_rows=(int(a),int(b)),
                lower_branch_fraction=float(branches.mean()),
                reason='宽主体与持续分叉附件分离；接缝内部允许重叠')


def rim_partition(mask):
    """A long continuous lower body with a short split upper rim/handle.

    Require depth confirmation at construction time. This never accepts an
    enclosed transparent hole, separated island or persistent lower branches.
    """
    from .body import _largest_island
    rows=np.flatnonzero(mask.any(axis=1))
    if len(rows)<32:return None
    low,high=int(rows[0]),int(rows[-1]);height=high-low+1
    _,islands=_largest_island(mask)
    _,backgrounds=_largest_island(np.pad(~mask,1,constant_values=True))
    if islands!=1 or backgrounds!=1:return None
    runs=(np.diff(np.pad(mask.astype(np.int8),((0,0),(1,1))),axis=1)==1).sum(axis=1)
    top=np.arange(low+int(height*.75),high+1)
    split=top[runs[top]>1]
    if len(split)<max(3,height*.015):return None
    end=int(split[0]);core=mask[low:end]
    if len(core)<height*.7:return None
    starts=np.argmax(core,axis=1);ends=core.shape[1]-np.argmax(core[:,::-1],axis=1)
    widths=ends-starts
    if np.quantile(widths,.05)<widths.max()*.3 or len(core)/widths.max()<.8:return None
    centers=(starts+ends)*.5
    if np.ptp(np.quantile(centers,(.05,.95)))/widths.max()>.08:return None
    hull=(np.arange(core.shape[1])[None,:]>=starts[:,None])&(np.arange(core.shape[1])[None,:]<ends[:,None])
    # Only a handful of exterior raster notches can be bridged in the trunk.
    if (hull&~core).sum()>max(3,core.sum()*.0005):return None
    trunk=np.zeros_like(mask);trunk[low:end]=hull
    attachment=mask.copy();attachment[:end]=False
    overlap=max(2,int(round(height*.02)))
    attachment[max(low,end-overlap):end]=mask[max(low,end-overlap):end]
    return dict(trunk_mask=trunk,attachment_mask=attachment,confidence=.9,
        body_rows=(low,end),lower_branch_fraction=0.,upper_rim=True,
        reason='连续罐身与顶部轮廓分开成体；保留顶部缺口与附件')


def combine_surfaces(body,attachment):
    """Keep face/UV identities while combining two closed surface sets."""
    count=len(body['vertices'])
    result=dict(body)
    result['vertices']=np.concatenate((body['vertices'],attachment['vertices']))
    result['uv']=np.concatenate((body['uv'],attachment['uv']))
    result['faces']=list(body['faces'])+[tuple(int(v)+count for v in face) for face in attachment['faces']]
    result['surface']=np.concatenate((body['surface'],attachment['surface']))
    result['stats']=dict(body['stats'],vertices=len(result['vertices']),faces=len(result['faces']),
                         component_strategy='closed_surfaces_one_mesh',body_vertex_count=count,
                         attachment_vertex_count=len(attachment['vertices']))
    result['warnings']=list(body.get('warnings',[]))+['主体与附件为同一网格的独立闭壳；内部接缝可重叠']
    return result
