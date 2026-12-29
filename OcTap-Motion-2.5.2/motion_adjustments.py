"""Bounded FK offsets on fresh preview samples, never on the original Action."""
import math
from mathutils import Quaternion, Vector

DEFAULTS = dict(arm_space=0., head_turn=0., body_lean=0., trim_start=0., trim_end=100.,
                speed=1., mirror=False, in_place=False, heading=0., smooth=0.,
                foot_lock=True, grounding=False, ground=0.)


def apply(armature, mapping, frames, settings):
    from .motion import _rig_axes
    values={key:float(settings.get(key,0.)) for key in ('arm_space','head_turn','body_lean')}
    if not all(math.isfinite(v) for v in values.values()):raise ValueError('动作调整参数无效')
    if not any(values.values()):return
    axes=armature.matrix_world.to_quaternion().inverted() @ _rig_axes(armature,mapping)
    controls=[('spine',(1,0,0),values['body_lean']),
              ('neck' if 'neck' in mapping else 'head',(0,0,1),values['head_turn']),
              ('left_upper_arm',(0,1,0),-values['arm_space']),
              ('right_upper_arm',(0,1,0),values['arm_space'])]
    from .characters import reference_matrices
    references=reference_matrices(armature,mapping)
    by_name={name:references[key].to_quaternion() for key,name in mapping.items()}
    for canonical,axis,angle in controls:
        if not angle:continue
        if canonical not in mapping:raise ValueError('缺少调整所需骨骼：'+canonical)
        bone=armature.data.bones[mapping[canonical]]
        names=[bone.name]+[child.name for child in bone.children_recursive]
        for row in frames:
            parent=bone.parent
            follow=(row['rotations'][parent.name] @ by_name[parent.name].inverted()
                    if parent and parent.name in row['rotations'] and parent.name in by_name else Quaternion())
            delta=Quaternion(follow @ axes @ Vector(axis),angle)
            for name in names:
                if name in row['rotations']:row['rotations'][name]=delta @ row['rotations'][name]


def trim_indices(count,settings):
    start,end=float(settings.get('trim_start',0)),float(settings.get('trim_end',100))
    if not (math.isfinite(start+end) and 0<=start<end<=100):
        raise ValueError('截取起点必须小于终点（0–100%）')
    return int((count-1)*start/100),min(count,math.ceil((count-1)*end/100)+1)
