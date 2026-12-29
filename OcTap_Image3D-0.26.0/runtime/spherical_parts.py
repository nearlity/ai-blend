"""Independent axial sphere profiles with an unchanged photographed silhouette."""
import numpy as np


def front_core_mapping(points, core):
    """Fit the visible core independently of the shell behind it.

    A positive, depth-only warp keeps each camera ray ordered. The core's
    photographed XY contour and all points behind its equator are unchanged.
    """
    cx,cy,r=map(float,core)
    distance=np.linalg.norm(points[:,:2]-(cx,cy),axis=1)/r
    chosen=points[distance<.975]
    if len(chosen)<128:return None,dict(applied=False,reason='insufficient core surface')
    xy=np.floor((chosen[:,:2]-(cx-r,cy-r))/r*32).astype(int)
    cells=xy[:,0]+xy[:,1]*128
    order=np.lexsort((chosen[:,2],cells))
    surface=chosen[order[np.r_[cells[order][1:]!=cells[order][:-1],True]]]
    basis=np.sqrt(np.maximum(0,1-np.sum((surface[:,:2]-(cx,cy))**2,axis=1)/r**2))
    fit=np.linalg.lstsq(np.column_stack((basis,np.ones(len(basis)))),surface[:,2],rcond=None)[0]
    amplitude,offset=map(float,fit)
    error=float(np.median(abs(surface[:,2]-(amplitude*basis+offset))))
    report=dict(method='front-envelope independent core',radius=r,center=[cx,cy,offset],
                front_amplitude_before=amplitude,fit_error=error,front_xy_preserved=True,
                rear_wall_preserved=True,topology_preserved=True)
    if not r*.3<amplitude<r*3.5 or error>r*.25:
        return None,dict(report,applied=False,reason='ambiguous core envelope')
    gain=float(np.clip(r/amplitude,.25,2.))
    def transform(value):
        rho=np.linalg.norm(value[:,:2]-(cx,cy),axis=1)/r
        weight=np.clip((1.08-rho)/.15,0,1);weight=weight**2*(3-2*weight)
        output=value.copy()
        depth=np.maximum(value[:,2]-offset,0)
        envelope=amplitude*np.sqrt(np.maximum(1-rho**2,.008))
        # Compress the broad bulge below the visible surface. The upper band
        # has derivative one, so an existing small pore keeps its depth instead
        # of shrinking by the global sphere gain. The mapping stays monotone.
        band=min(.30,gain*.5)
        lower_gain=(gain-band)/(1-band)
        corrected=lower_gain*depth+(1-lower_gain)*np.maximum(depth-(1-band)*envelope,0)
        output[:,2]+=weight*(corrected-depth)
        return output
    report.update(front_gain=gain,target_amplitude=r,detail_preservation='unit depth derivative in front envelope band')
    return transform,report


def interior_mask(prepared,original):
    """A coloured photographed cavity is different from a white through-hole."""
    if prepared.shape!=original.shape:return None
    mask=prepared[...,3]>.5;y,x=np.nonzero(mask)
    if len(x)<64:return None
    cx,cy=(x.min()+x.max())/2,(y.min()+y.max())/2;r=(np.ptp(x)+np.ptp(y))/4
    yy,xx=np.indices(mask.shape)
    region=((xx-cx)**2+(yy-cy)**2 < (r*.72)**2)&~mask
    if region.sum()<256:return None
    corners=np.concatenate([original[:8,:8,:3].reshape(-1,3),original[-8:,-8:,:3].reshape(-1,3)])
    background=np.median(corners,axis=0)
    colored=np.linalg.norm(original[...,:3]-background,axis=2)>.18
    if np.mean(colored[region])<.65:return None
    return region&colored&(original[...,3]>.5)


def _profile(points, center, radius, start, stop):
    rho=np.linalg.norm(points[:,:2]-center,axis=1)/radius
    rows=[]
    for t in np.linspace(start,stop,28):
        z=points[(rho>t-.025)&(rho<t+.025),2]
        if len(z)<30:continue
        lo,hi=np.quantile(z,(.025,.975))
        rows.append((t,(hi+lo)/2,(hi-lo)/2))
    if len(rows)<12:return None
    rows=np.asarray(rows)
    # Fitting squared thickness is well-conditioned at the silhouette.
    x=rows[:,0]**2
    mid=np.polynomial.polynomial.polyfit(x,rows[:,1],2)
    height=np.polynomial.polynomial.polyfit(x,rows[:,2]**2,3)
    return mid,height


def mapping(points, core):
    low,high=np.quantile(points,(.001,.999),axis=0)
    center=(low[:2]+high[:2])/2
    # Retain relief just outside the circular main contour.
    radius=float((high[0]-low[0]+high[1]-low[1])/4)*1.025
    outer=_profile(points,center,radius,.57,.97)
    if outer is None:return None,None
    inner=None
    if core is not None:
        cx,cy,r=map(float,core)
        inner=_profile(points,np.array((cx,cy)),r,.05,.85)
        if inner is not None:
            inner_mid=float(inner[0][0])
            inner_gain=float(np.clip(r*1.06/np.sqrt(inner[1][0]),.5,2.))

    def field(value,c,r,profile):
        squared=np.sum((value[:,:2]-c)**2,axis=1)/r**2
        x=np.minimum(squared,1.2)
        mid=np.polynomial.polynomial.polyval(x,profile[0])
        height=np.sqrt(np.maximum(np.polynomial.polynomial.polyval(x,profile[1]),r*r*.008))
        target=r*np.sqrt(np.maximum(1-squared,.008))
        gain=np.clip(target/height,.18,3.)
        return mid,gain

    def transform(value):
        mid,gain=field(value,center,radius,outer)
        output=value.copy();output[:,2]=(value[:,2]-mid)*gain
        if inner is not None:
            cx,cy,r=core
            # This blend depends only on XY, so every depth ray stays ordered.
            distance=np.linalg.norm(value[:,:2]-(cx,cy),axis=1)/r
            weight=np.clip((1.35-distance)/.45,0,1);weight=weight**2*(3-2*weight)
            target=(value[:,2]-inner_mid)*inner_gain
            output[:,2]+=(target-output[:,2])*weight
        return output
    report=dict(method='independent-sphere-depth-profiles',center=center.tolist(),radius=radius,
                inner_ball=dict(center=list(core[:2]),radius=core[2]*1.06) if inner is not None else None,
                front_xy_preserved=True)
    return transform,report
