"""Measured color/relief patch continuation, limited to an inferred rear shell."""
import sys
from pathlib import Path
import numpy as np
from mathutils.kdtree import KDTree
try:
    from . import view_projection as projection
    from ..geometry import texture_tile
except ImportError:
    import view_projection as projection
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
    from geometry import texture_tile


def shell_space(points,report):
    local=(points-np.array((*report['center'],0.)))/report['radius']
    length=np.linalg.norm(local,axis=1)
    return local,length,local/np.maximum(length[:,None],1e-9)


def make_tile(vertices,report,rgba):
    local,length,direction=shell_space(vertices,report)
    mask=(local[:,2]>.08)&(np.linalg.norm(local[:,:2],axis=1)>.75)&(length>.89)&(length<1.04)
    ids=np.flatnonzero(mask)[::max(1,int(mask.sum())//80000)]
    if len(ids)<256 or np.std(length[ids])<.002:return None
    tree=KDTree(len(ids))
    for i,p in enumerate(direction[ids]):tree.insert(p,i)
    tree.balance()
    angle,z=np.meshgrid(np.linspace(np.pi/6,2*np.pi/3,256),np.linspace(.12,.55,64))
    r=np.sqrt(1-z*z)
    queries=np.stack((r*np.cos(angle),r*np.sin(angle),z),axis=-1).reshape(-1,3)
    nearest=np.array([tree.find(q)[1] for q in queries])
    relief=np.clip(length[ids[nearest]]-np.quantile(length[ids],.85),-.045,.006)
    # Match the photo's foreground bounds, not its surrounding blank canvas.
    yy,xx=np.nonzero(rgba[:,:,3]>.8)
    if len(xx)<256:return None
    lo,hi=np.quantile(vertices[:,:2],(.001,.999),axis=0)
    points=queries*(1+relief[:,None])*report['radius']+np.array((*report['center'],0.))
    pixel=(points[:,:2]-lo)/np.maximum(hi-lo,1e-8)*(np.ptp(xx),np.ptp(yy))+(xx.min(),yy.min())
    sampled=projection.sample(rgba,(pixel+.5)/(rgba.shape[1],rgba.shape[0]))
    values=np.column_stack((projection.linear_rgb(sampled[:,:3]),(relief+.045)/.051)).reshape(64,256,4)
    try:
        return texture_tile.synthesize(values,sampled[:,3].reshape(64,256),size=128,patch=24,overlap=6,channels=4)
    except ValueError:return None


def sample_tile(tile,local):
    # Preserve the donor band's physical texel scale. Quilt seams and repeated
    # tile boundaries are blended by the existing bounded patch synthesizer.
    period=np.pi/2*len(tile)/256
    uv=np.mod(local[:,:2]/period+(.53,.41),1.)
    return projection.sample(tile,uv)


def rear_relief(cap,report,tile):
    if tile is None:return cap,dict(applied=False,reason='insufficient textured shell')
    local,_,direction=shell_space(cap,report)
    rho=np.linalg.norm(local[:,:2],axis=1)
    weight=np.clip((.78-rho)/.12,0,1);weight=weight**2*(3-2*weight)
    relief=(sample_tile(tile,local)[:,3]*.051-.045)*weight
    output=cap+direction*(relief*report['radius'])[:,None]
    return output,dict(applied=True,method='joint color and radial-relief patch continuation',inferred=True,
        maximum_relief=float(np.max(abs(relief))*report['radius']),front_unchanged=True)


def rear_color(rgb,seen,occupied,points,report,tile):
    if tile is None or not report.get('rear_shell',{}).get('applied'):return rgb,dict(applied=False)
    local,length,_=shell_space(points,report)
    rho=np.linalg.norm(local[:,:2],axis=1)
    missing=occupied&~seen&(local[:,2]<-.52)&(rho<.78)&(length>.91)
    indexes=np.flatnonzero(missing)
    if not len(indexes):return rgb,dict(applied=False,reason='no unseen outer cap')
    colors=sample_tile(tile,local[indexes])[:,:3]
    weight=np.clip((.78-rho[indexes])/.12,0,1);weight=weight**2*(3-2*weight)
    flat=rgb.reshape(-1,3);flat[indexes]+=weight[:,None]*(colors-flat[indexes])
    return rgb,dict(applied=True,method='joint color and radial-relief patch continuation',inferred=True,
        texels=len(indexes),observed_texels_unchanged=True,inner_ball_unchanged=True)
