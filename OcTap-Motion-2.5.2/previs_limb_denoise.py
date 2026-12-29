"""Attenuate unsupported local limb reversals within a single continuous take."""
import numpy as np
from .previs_geometry import PARENTS


def rotation_mean(m):
    u,_,vt=np.linalg.svd(m)
    u[:,:,-1]*=np.linalg.det(u@vt)[:,None]
    return u@vt


def smooth(rotations, indices, observations, extent, fps, *, shoulders=False):
    if len(indices)<7 or np.any(np.diff(indices)!=1):
        return rotations,0
    # Work in parent space so the camera, a body turn and hand travel together stay intact.
    local=rotations.copy()
    for j in range(1,24):
        local[:,j]=rotations[:,PARENTS[j]].transpose(0,2,1)@rotations[:,j]
    changed=0
    joints = ((1,13),(2,14),(4,15),(5,16),(7,15),(8,16),
              (16,7),(17,8),(18,9),(19,10),(20,9),(21,10))
    if shoulders:
        joints += ((13,5),(14,6))
    for j,k in joints:
        q=local[:,j];o=observations[:,k]
        for lag in (1,2):
            mid=q[lag:-lag]
            proposed=rotation_mean(q[:-2*lag]+q[2*lag:])
            cos=(np.einsum('nij,nij->n',mid,proposed)-1)/2
            deviation=np.arccos(np.clip(cos,-1,1))
            neighbours=np.minimum(o[:-2*lag,2],o[2*lag:,2])
            confident=(np.minimum(neighbours,o[lag:-lag,2])>.48)
            source_bend=np.linalg.norm(o[lag:-lag,:2]-(o[:-2*lag,:2]+o[2*lag:,:2])/2,axis=1)
            # A real change of direction supported by the source should survive.
            witness=np.where(confident,np.clip(1-source_bend/max(2.,extent*.014*lag),0,1),.82)
            weight=(witness*np.clip((deviation-np.deg2rad(.8*lag))/np.deg2rad(8*lag),0,1)
                    * (.78 if lag==1 else .52))
            active=weight>.015
            if np.any(active):
                blend=weight[active,None,None]
                mid[active]=rotation_mean((1-blend)*mid[active]+blend*proposed[active])
                changed+=int(active.sum())
    if not changed:return rotations,0
    result=local.copy()
    for j in range(1,24):
        result[:,j]=result[:,PARENTS[j]]@local[:,j]
    return result,changed
