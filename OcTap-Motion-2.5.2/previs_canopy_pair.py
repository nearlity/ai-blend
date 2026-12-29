"""Pairwise clearance of open rims. Move each full carrier, never detach a hand."""

import numpy as np

from .previs_prop_fit import smooth, unit


def _support(axis, normal, tip):
    """Support of the swept cross section relative to its apex, including rib caps."""
    cosine = np.einsum('nki,ni->nk', normal,axis)
    radius = .55*np.sqrt(np.maximum(0.,1.-cosine*cosine))
    # Enclose both the short folding canopy and the deep walking canopy.
    values = [r*radius - np.where(cosine>0.,a,b)*tip/.74*cosine for r,a,b in
              ((0.,-.024,.012),(.5,.037,.092),(.75,.101,.157),(1.,.212,.256))]
    return np.maximum.reduce(values)


def _distance(a,b,normal,ray):
    far = b['world']+b['tip']*b['normals']
    near = a['world']+a['tip']*a['normals']
    gap = np.einsum('ni,nki->nk',far-near,normal)
    extent = _support(a['normals'],normal,a['tip'])+_support(b['normals'],-normal,b['tip'])
    gain = np.einsum('ni,nki->nk',ray,normal)
    return np.min((extent+.022-gap)/np.maximum(.018,gain),axis=1)


def separation(a,b,rate):
    """Test candidate separating planes for both tilted caps and preserve one depth order."""
    cam = a['camera']
    x,y,z = [cam[:,:3,i] for i in range(3)]
    vector = b['world']-a['world']
    depth = np.sum(-z*vector,axis=1)
    # Prefer the persistent depth order. A small transient scale reversal
    # near a profile turn is poor evidence for passing in front of a partner.
    sign = 1. if np.percentile(depth,90)+np.percentile(depth,10)>=0. else -1.
    dx = np.sum(vector*x,axis=1)
    lateral = np.where(dx[:,None]<0.,-x,x)
    forward = -z*sign
    ray = unit(forward+.18*lateral)
    directions = [unit(forward*k+lateral*l+y*m) for k,l in
                  ((1.,0.),(1.,.4),(1.,.9),(.7,1.),(.35,1.),(.08,1.),(.0,1.))
                  for m in (-.56,-.26,0.,.26,.56)]
    directions.extend([a['normals']*sign,b['normals']*sign,-a['normals']*sign,-b['normals']*sign])
    normal = np.stack(directions,axis=1)
    dot = np.einsum('ni,nki->nk',ray,normal)
    normal = np.where(dot[:,:,None]>.04,normal,ray[:,None,:])
    need = np.clip(_distance(a,b,normal,ray),0.,.85)
    if not np.any(need):
        return np.zeros_like(vector)
    # Slope envelope anticipates the crossing and eases back to the measured trajectory.
    for d in (need,need[::-1]):
        for i in range(1,len(d)):
            d[i] = max(d[i],d[i-1]-1.25/rate)
    amount = np.maximum(need,smooth(need,.16*rate))
    return smooth(ray*amount[:,None],max(1.,rate*.06))


def balance(parts,rate):
    for i,a in enumerate(parts):
        for b in parts[i+1:]:
            if a['rig']==b['rig'] or a['movement'] is None or b['movement'] is None:
                continue
            if (a['row']['first'],a['row']['last'])!=(b['row']['first'],b['row']['last']):
                continue
            offset = separation(a,b,rate)
            if not np.any(offset):
                continue
            for p,d in ((a,-.5*offset),(b,.5*offset)):
                p['world'] += d
                p['movement'] += d
                p['poles'] += d[:,None]
                p['shoulders'] += d[:,None]
