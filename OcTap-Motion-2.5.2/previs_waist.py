"""Coordinate a waist edit with the pelvis while keeping each ankle at its starting pose."""
from mathutils import Quaternion
from . import previs_pose_session as pose


def legs(rig, names):
    return [[rig.pose.bones[names[side + '_' + part]] for part in ('thigh', 'shin', 'foot')]
            for side in ('left', 'right')]


def supported(rig, names):
    from .previs_widgets import standard_character
    return ((rig.get('octap_previs_character_family')=='BLOCK' or standard_character(rig))
            and {'hips', 'spine', *(side+'_'+part for side in ('left', 'right')
                                  for part in ('thigh', 'shin', 'foot'))} <= names.keys())


def edit(context, rig, names, *, rotation=None, displacement=None, native_ik=False):
    chains = legs(rig, names)
    feet = [chain[-1].matrix.copy() for chain in chains]
    hips = rig.pose.bones[names['hips']]
    waist = rig.pose.bones[names['spine']]
    # Capture facing before rotating the pelvis. Both knees bend towards the toes.
    feet_center = (chains[0][-1].bone.head_local + chains[1][-1].bone.head_local)*.5
    up = (hips.bone.head_local-feet_center).normalized()
    across = chains[0][0].bone.head_local-chains[1][0].bone.head_local
    facing = hips.matrix.to_quaternion() @ hips.bone.matrix_local.to_quaternion().inverted() @ across.cross(up).normalized()
    directions=[]
    for thigh,shin,foot in chains:
        axis=(foot.head-thigh.head).normalized()
        bend=shin.head-thigh.head
        bend-=axis*bend.dot(axis)
        directions.append(bend.normalized() if bend.length>.10*(foot.head-thigh.head).length
                          and bend.normalized().dot(facing)>.25 else facing)
    hip_matrix = hips.matrix.copy()
    if rotation is not None:
        desired = rotation @ waist.matrix.to_quaternion()
        torso = (waist.tail - waist.head).normalized()
        tilted = rotation @ torso
        leg_length = sum((b.tail-b.head).length for b in chains[0][:2])
        difference = tilted - torso
        horizontal = difference - up*difference.dot(up)
        displacement = leg_length * (.25 * up*difference.dot(up) - .12 * horizontal)
        hip_matrix = Quaternion().slerp(rotation, .35).to_matrix().to_4x4() @ hip_matrix
        hip_matrix.translation = hips.head
    if displacement is not None:
        hip_matrix.translation += displacement
        basis = rig.convert_space(pose_bone=hips, matrix=hip_matrix, from_space='POSE', to_space='LOCAL')
        if native_ik:
            from .previs_action_ik import BODY
            control=rig.pose.bones[BODY]
            absolute=hips.constraints[BODY].mix_mode=='REPLACE'
            pose.set_basis(control,basis if absolute else basis @ hips.matrix_basis.inverted_safe())
        else:
            pose.set_basis(hips, basis)
        context.view_layer.update()
    if rotation is not None:
        pose.rotate(context, rig, waist, desired @ waist.matrix.to_quaternion().inverted())
    for chain,ankle,direction in zip(chains,feet,directions):
        offset=ankle.translation-chain[-1].head
        if native_ik:
            from .previs_action_ik import bend_plane
            bend_plane(context,rig,chain,offset,preferred=direction)
        else:
            pose.solve_ik(context, rig, chain, offset, preferred=direction)
            pose.rotate(context, rig, chain[-1], ankle.to_quaternion() @ chain[-1].matrix.to_quaternion().inverted())
