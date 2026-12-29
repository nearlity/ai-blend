"""Read human ARP anatomy and convert its skin to the common FK cast.

Only the generated armature is edited. No third-party operator or driver is
needed to read the authored joint positions or the deform groups.
"""
import json


def _human_bones(rig):
    if not rig or rig.type != 'ARMATURE' or rig.get('octap_adapted_arp'):
        return {}
    names = {}
    for bone in rig.data.bones:
        key = bone.name.rsplit(':', 1)[-1].casefold()
        names[key] = bone.name if key not in names else None
    required = ('root.x', 'spine_01.x', 'head.x', 'hand.l', 'hand.r', 'foot.l', 'foot.r')
    if not all(names.get(k) for k in required):
        return {}
    # Do not mistake a quadruped, an incomplete metarig, or a manually named
    # pelvis for a production control rig. Some FBXs omit custom properties.
    if not ('arp_rig_type' in rig or 'arp_updated' in rig.data or
            (names.get('arm_stretch.l') and names.get('arm_stretch.r')) or
            (names.get('c_root_master.x') and names.get('c_traj'))):
        return {}
    return names


def is_arp(rig):
    """True for a supported source control rig, false for its FK copies."""
    return bool(_human_bones(rig))


def mapping(rig):
    names = _human_bones(rig)
    if not names:
        return {}
    profile = {'hips': 'root.x', 'spine': 'spine_01.x', 'chest': 'spine_02.x',
               'upper_chest': 'spine_03.x', 'neck': 'neck.x', 'head': 'head.x'}
    for side in ('left', 'right'):
        suffix = '.' + side[0]
        for part, stem in (('shoulder', 'shoulder'), ('upper_arm', 'arm'), ('forearm', 'forearm'),
                           ('hand', 'hand'), ('thigh', 'thigh'), ('shin', 'leg'),
                           ('foot', 'foot'), ('toe', 'toes_01')):
            profile[side + '_' + part] = stem + suffix
    return {key: names[name] for key, name in profile.items() if names.get(name)}


def attach_segments(edit_bones, weighted):
    """Parent weighted secondary segments to the matching *anatomical* link.

    Many ARP deform bones descend from a global trajectory control. Their
    names alone don't say which joint should move them. Require both endpoints
    to lie on one main link, measured relative to that link's length.
    """
    links = [edit_bones[side + '_' + part] for side in ('left', 'right')
             for part in ('upper_arm', 'forearm', 'thigh', 'shin')]

    def distance(link, bone):
        v = link.tail - link.head
        if v.length < 1.e-7:
            return float('inf')
        def residual(point):
            offset = point - link.head
            t = min(1., max(0., offset.dot(v) / v.length_squared))
            return (offset - t * v).length
        return max(residual(bone.head), residual(bone.tail)) / v.length

    count = 0
    for name in weighted:
        if not any(word in name.casefold() for word in ('stretch', 'twist')):
            continue
        bone = edit_bones[name]
        match = min(links, key=lambda link: distance(link, bone))
        if distance(match, bone) < .035:
            bone.parent = match
            count += 1
    return count


def reference_for_copy(rig, names, transform):
    """Validate user calibration before creating anything in the target scene."""
    if not rig.get('octap_reference_pose'):
        return {}
    from . import characters
    try:
        record = json.loads(rig['octap_reference_pose'])
        keys = record['mapping']
        if not isinstance(keys, dict) or not keys:
            raise ValueError('骨架缺少校准对应，请重新校准')
        used = {key: names.get(key) for key in keys}
        matrices = characters.reference_matrices(rig, used)
    except (TypeError, KeyError, AttributeError, json.JSONDecodeError) as exc:
        raise ValueError('校准姿态记录不完整，请重新校准') from exc
    return {key: transform @ matrix for key, matrix in matrices.items()}


def preserve_reference(target, references):
    """The FK rebuild may introduce new, optional joints and rename old ones."""
    if not references:
        return
    from . import characters
    names = characters.auto_mapping(target)
    matrices = {key: references.get(key, target.data.bones[name].matrix_local)
                for key, name in names.items()}
    target['octap_reference_pose'] = json.dumps({
        'base_fingerprint': characters._rest_geometry_fingerprint(target),
        'mapping': names,
        'matrices': {key: [list(row) for row in matrix] for key, matrix in matrices.items()},
    })
