"""Blend a newly visible low-light fragment into the adjacent, already-baked figure."""
import numpy as np


def fit(rig, actor, indices, rotations, cameras, intrinsics, framing, edges, fps):
    from mathutils import Matrix
    from . import previs_portrait_framing

    original = rotations
    blended = rotations.copy()
    for index, step in ((0,-1), (-1,1)):
        neighbor = edges.get(int(indices[index])+step)
        if neighbor is None:
            continue
        sample, identity = neighbor
        if identity != (actor['id'],actor.get('color_id')):
            continue
        distance = np.abs(indices-indices[index])+1
        weight = np.clip(1.-distance/max(2.,.24*fps),0.,1.)
        weight = weight**2*(3.-2.*weight)
        for t in np.flatnonzero(weight > 0):
            for j, rotation in enumerate(original[t]):
                q = Matrix(rotation).to_quaternion()
                prior = Matrix(sample[j]).to_quaternion()
                blended[t,j] = np.asarray(q.slerp(prior,float(weight[t])).to_matrix())
    # Only the new fragment is adjusted. Reproject the measured face after
    # changing the neck and torso, preserving the cropped head bearing and scale.
    anchored = previs_portrait_framing.rig_roots(rig,actor['kind'],blended,framing,cameras,intrinsics)
    return blended, anchored

