"""Keep the original weighted Mixamo finger chains on the editable FK copy."""
import re
import numpy as np

PATTERN=re.compile(r'^(Left|Right)Hand(Thumb|Index|Middle|Ring|Pinky)([1-4])$',re.I)


def capture(rig,meshes,height,coarse,weights):
    names={}
    for b in rig.data.bones:
        match=PATTERN.match(b.name.split(':')[-1])
        if match:
            side,finger,number=match.groups()
            names[b.name]=f'{side.lower()}_{finger.lower()}_{number}'
    output={}
    for source,name in names.items():
        bone=rig.data.bones[source]
        side=name.split('_')[0]
        parent=names.get(bone.parent.name,side+'_hand') if bone.parent else side+'_hand'
        output[source]=dict(name=name,parent=parent,head=tuple(rig.matrix_world@bone.head_local/height),
                            tail=tuple(rig.matrix_world@bone.tail_local/height),indices=[],weights=[])
    offset=0
    for obj in meshes:
        groups={g.index:g.name for g in obj.vertex_groups}
        for v in obj.data.vertices:
            total=sum(g.weight for g in v.groups)
            if not total:continue
            for g in v.groups:
                name=groups[g.group];entry=output.get(name)
                if not entry or not g.weight:continue
                index=offset+v.index;w=g.weight/total
                weights[index,coarse(name)]-=w
                entry['indices'].append(index);entry['weights'].append(w)
        offset+=len(obj.data.vertices)
    return list(output.values())
