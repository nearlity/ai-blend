"""Use existing weighted fingers and palm for an elongated prop on a generated FK copy."""
import math
from mathutils import Matrix, Vector, Quaternion


def _basis(forward,up):
    forward=forward.normalized()
    normal=forward.cross(up).normalized()
    return Matrix((forward,normal.cross(forward),normal)).transposed()


def _during(con,target):
    driver=con.driver_add('influence').driver
    driver.type='AVERAGE'
    var=driver.variables.new()
    var.type='SINGLE_PROP'
    var.targets[0].id=target
    var.targets[0].data_path='["contact"]'


def prepare(scene,rig,side,target,first,last):
    from . import characters
    if not rig.get('octap_generated_custom_cast'):
        return
    mapping=characters.auto_mapping(rig)
    hand=rig.data.bones[side+'_hand']
    def part(finger,index):
        return rig.data.bones.get(mapping.get(f'{side}_{finger}_{index}',''))
    tips=[part(key,1) for key in ('index','middle','ring','pinky')]
    if not all(tips) or not all(hand in tip.parent_recursive for tip in tips):
        return
    knuckles=[tip.head_local for tip in tips]
    forward=sum(knuckles,Vector())/4-hand.head_local
    up=knuckles[0]-knuckles[-1]
    length=forward.length
    if not .025<length<.2 or forward.cross(up).length<.0003:
        return
    # Palm thumb-side points up the shaft, fingers point away from the elbow.
    # The IK target is offset from the centreline by the physical palm depth.
    scene.frame_set((first+last)//2)
    local=target.parent.matrix_world.inverted()@rig.matrix_world
    toward=target.location-local@rig.pose.bones[side+'_forearm'].head
    toward.z=0
    if toward.length<.012:
        toward=target.location-local@rig.pose.bones[side+'_upper_arm'].head
        toward.z=0
    if toward.length<.01:return
    bind=_basis(forward,up)
    goal=_basis(toward,Vector((0,0,1)))
    inward=1 if side=='left' else -1
    depth=min(.034,max(.016,length*.29))
    target.location-=goal@Vector((length*.88,0,inward*depth))
    target.rotation_mode='QUATERNION'
    target.rotation_quaternion=(goal@bind.transposed()@hand.matrix_local.to_3x3()).to_quaternion()
    constraint=rig.pose.bones[hand.name].constraints.new('COPY_ROTATION')
    constraint.name='握持 · 掌心'
    constraint.target=target
    _during(constraint,target)
    # Pose the existing digits only. A local rotation constraint blends out
    # with contact, even on a middle-of-shot release. No extra mesh or joints.
    def constrain(bone,rotation):
        con=rig.pose.bones[bone.name].constraints.new('LIMIT_ROTATION')
        con.name='握持 · 指节'
        con.owner_space='LOCAL'
        for letter,value in zip('xyz',rotation.to_euler('XYZ')):
            setattr(con,'use_limit_'+letter,True)
            setattr(con,'min_'+letter,value)
            setattr(con,'max_'+letter,value)
        _during(con,target)
    thumb=[part('thumb',i) for i in range(1,4)]
    if all(thumb) and thumb[0].parent==hand and thumb[1].parent==thumb[0] and thumb[2].parent==thumb[1]:
        pivot=thumb[0].head_local.copy()
        accumulated=Quaternion()
        for bone,child,(x,y,z) in zip(thumb,thumb[1:],((.56,.32,.45),(.88,.27,.55))):
            segment=child.head_local-bone.head_local
            desired=hand.head_local+bind@Vector((x*length,y*length,z*length*inward))-pivot
            if min(segment.length,desired.length)<.001:break
            delta=segment.rotation_difference(accumulated.inverted()@desired)
            rest=bone.matrix_local.to_quaternion()
            constrain(bone,rest.inverted()@delta@rest)
            accumulated=accumulated@delta
            pivot+=accumulated@segment
    for finger in ('index','middle','ring','pinky'):
        for i,angle in enumerate((48.,68.,57.),1):
            bone=part(finger,i)
            if bone is None or hand not in bone.parent_recursive:continue
            axis=bone.matrix_local.to_3x3().transposed()@bind.col[1]
            constrain(bone,Quaternion(axis,math.radians(-inward*angle)))
    target['octap_palm_offset']=length*.88
