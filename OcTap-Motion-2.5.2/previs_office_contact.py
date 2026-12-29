"""Seat a cropped office speaker on the confirmed chair while retaining their upper-body take."""
import math
import numpy as np

from . import previs_seated_contact


def fit(rig, actor, shot, blockout, rotations, roots, cameras, fps):
    if not blockout or rig.get('octap_block_preset')!='REFERENCE' or rig.get('octap_custom_character'):
        return rotations,roots
    rows=[r for r in blockout.get('objects',()) if str(r.get('shot_id'))==str(shot['id'])]
    pieces={r['set_part']['id']:r for r in rows if r.get('office_occupant')==str(actor['id']) and r.get('set_part')}
    chair=pieces.get('furniture.chair')
    desk=pieces.get('furniture.desk')
    if not chair or not desk or not len(roots):return rotations,roots
    rest,vertices,groups=previs_seated_contact._body(rig)
    source_pose=rotations,roots
    forward=np.median(rotations[:,0,:,2],axis=0)
    forward[2]=0.
    if np.linalg.norm(forward)<.45:return rotations,roots
    forward/=np.linalg.norm(forward)
    # The hidden pelvis is a rigid block. Give it a level bearing while
    # keeping the original spine attachment (and its upper-body take) in place.
    upright=np.column_stack((np.cross([0.,0.,1.],forward),[0.,0.,1.],forward))
    spine=rest[3]-rest[0]
    roots=roots+np.einsum('tij,j->ti',rotations[:,0]-upright,spine)
    rotations=rotations.copy()
    rotations[:,0]=upright
    bearing=np.median(roots,axis=0)
    shell=vertices[groups==0]-rest[0]
    support=float(np.median(roots[:,2]+np.einsum('tij,vj->tvi',rotations[:,0],shell)[:,:,2].min(1)))
    # Library chair legs land at z=0 and the upper cushion surface is at z=.48.
    calf_length=float(np.mean(np.linalg.norm(rest[[7,8]]-rest[[4,5]],axis=1)))
    seat_height=float(np.clip(calf_length+.03,.39,.48))
    floor=support-seat_height
    hinge=bearing-.20*forward
    hinge[2]=support
    solved=previs_seated_contact.fit(rotations,roots,rest,vertices,groups,hinge,forward,.42,.40,
                                     floor,fps,cameras,fixed_support=True)
    if solved is None:return source_pose
    from .set_parts import catalog
    chair['size'][2]=catalog()['furniture.chair']['dimensions'][2]*(seat_height/.48)
    # Place the near edge beyond the existing performance at desk height.
    # A hand swinging over the desk is fine; a forearm crossing the slab is not.
    from .previs_deck_contact import _positions
    seated_rotations,seated_roots=solved
    joints=_positions(seated_rotations,seated_roots,rest)
    reach_axis=np.cross(forward,[0.,0.,1.])
    # A rigid thigh can cross the front lip between two mesh vertices. Fit
    # that lip behind the first below-cushion point, leaving the pelvis on top.
    chair_offset=0.
    for joint in (1,2):
        shell=vertices[groups==joint]-rest[joint]
        world=np.einsum('tij,vj->tvi',seated_rotations[:,joint],shell)+joints[:,joint,None]
        local=world-bearing
        along=local@forward
        low=(world[:,:,2]<support-.0003)&(abs(local@reach_axis)<chair['size'][0]/2)
        boundary=float(along[low].min()) if low.any() else np.inf
        first,last=np.triu_indices(len(shell),k=1)
        start=world[:,first];end=world[:,last]
        dz=end[:,:,2]-start[:,:,2]
        frac=np.divide(support-.0003-start[:,:,2],dz,out=np.zeros_like(dz),where=abs(dz)>1.e-8)
        crossed=(abs(dz)>1.e-8)&(frac>=0)&(frac<=1)
        cut=start+(end-start)*frac[:,:,None]-bearing
        crossed&=abs(cut@reach_axis)<chair['size'][0]/2
        if crossed.any():
            boundary=min(boundary,float((cut@forward)[crossed].min()))
        chair_offset=min(chair_offset,boundary-chair['size'][1]/2-.003)
    # Keep the measured pelvis inside the cushion.
    chair_offset=max(chair_offset,-.42*chair['size'][1])
    desk_offset=.66
    for joint in np.unique(groups):
        shell=vertices[groups==joint]-rest[joint]
        world=np.einsum('tij,vj->tvi',seated_rotations[:,joint],shell)+joints[:,joint,None]
        z=world[:,:,2]
        lateral=(world-bearing)@reach_axis
        at_slab=((z.min(1)<=floor+.76)&(z.max(1)>=floor+.69)
                 &(lateral.min(1)<desk['size'][0]/2)&(lateral.max(1)>-desk['size'][0]/2))
        if at_slab.any():
            reach=float(np.max((world[at_slab]-bearing)@forward))
            desk_offset=max(desk_offset,reach+desk['size'][1]/2+.025)
    for row,offset in ((chair,chair_offset),(desk,desk_offset)):
        row['rotation'][2]=math.atan2(-forward[0],forward[1])+(math.pi if row is desk else 0.)
        row['location']=[*(bearing[:2]+offset*forward[:2]),floor+row['size'][2]/2]
    for row in rows:
        if row['name']=='地面' and row['kind']=='BOX':
            row['location'][2]=floor-row['size'][2]/2
    rig['octap_office_seated_support']=chair['id']
    return solved
