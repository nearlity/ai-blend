"""Provide pose guards with a rollback pose in the target character's frame."""

import numpy as np

from . import base_bodies
from .previs_block_motion import match_rest_directions


_RIGID_TORSO = tuple(base_bodies.NAMES.index(name) for name in (
    'spine', 'chest', 'upper_chest', 'neck', 'left_shoulder', 'right_shoulder',
))


def reference_guard_baseline(rig, base_kind, source_rotations):
    """Retarget the bind axes and rigid sockets before optional arm clearance."""
    if (rig.get('octap_previs_character_family') != 'BLOCK'
            or rig.get('octap_block_preset') != 'REFERENCE'
            or rig.get('octap_custom_character')):
        return source_rotations

    source_rest = base_bodies.data()['joints'][0 if base_kind == 'BASE_1' else 1]
    target_rest = np.asarray([rig.data.bones[name].head_local[:] for name in base_bodies.NAMES])
    baseline = match_rest_directions(source_rotations, target_rest, source_rest)
    # These six sockets follow the same rigid torso as the full block retarget.
    baseline[:, _RIGID_TORSO] = baseline[:, :1]
    return baseline
