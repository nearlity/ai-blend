"""Convert upstream 24-point body recovery directly to a Motion v1 asset.

Runs in the independent AI Python environment. No Blender, FBX animation or GLB
round trip is involved. The installed Apache-2.0 Motion2MixamoRig solver is used
on a versioned procedural T reference; it does not depend on a user's character.
Positions constrain swing, but axial twist, palms and head gaze are inferred.
"""
from __future__ import annotations

from fractions import Fraction
import hashlib
import inspect
import json
from pathlib import Path
import time
import zipfile

import numpy as np

try:
    from . import motion_asset
except ImportError:
    import motion_asset


ADAPTER_VERSION = '2.0.0'
POSITION_ADAPTER_VERSION = '1.0.3'
TEMPLATE_ID = 'octap-position-body-t-v1'
UPSTREAM_COMMIT = '08777f328fc6e70939d4f4fa86013fa3bdd6d4ab'
SMPL_NAMES = (
    'pelvis', 'left_hip', 'right_hip', 'spine1', 'left_knee', 'right_knee',
    'spine2', 'left_ankle', 'right_ankle', 'spine3', 'left_foot', 'right_foot',
    'neck', 'left_collar', 'right_collar', 'head', 'left_shoulder',
    'right_shoulder', 'left_elbow', 'right_elbow', 'left_wrist', 'right_wrist',
    'left_hand', 'right_hand')
BODY_SUFFIXES = (
    'Hips', 'Spine', 'Spine1', 'Spine2', 'Neck', 'Head',
    'LeftShoulder', 'LeftArm', 'LeftForeArm', 'LeftHand',
    'RightShoulder', 'RightArm', 'RightForeArm', 'RightHand',
    'LeftUpLeg', 'LeftLeg', 'LeftFoot', 'LeftToeBase',
    'RightUpLeg', 'RightLeg', 'RightFoot', 'RightToeBase')
BODY_SMPL = (
    'pelvis', 'spine1', 'spine2', 'spine3', 'neck', 'head',
    'left_collar', 'left_shoulder', 'left_elbow', 'left_wrist',
    'right_collar', 'right_shoulder', 'right_elbow', 'right_wrist',
    'left_hip', 'left_knee', 'left_ankle', 'left_foot',
    'right_hip', 'right_knee', 'right_ankle', 'right_foot')
# Source GVHMR human: +X right, +Y up, -Z chest-forward. Upstream solver
# explicitly uses rotY(pi) to get Mixamo: +X left, +Y up, +Z forward.
HUMAN_TO_SOLVER = np.diag([-1.0, 1.0, -1.0])
SOLVER_TO_CANONICAL = np.array([[1., 0., 0.], [0., 0., -1.], [0., 1., 0.]])
SOURCE_TO_CANONICAL = SOLVER_TO_CANONICAL @ HUMAN_TO_SOLVER
_EDGES = (
    ('pelvis', 'left_hip'), ('pelvis', 'right_hip'),
    ('pelvis', 'spine1'), ('spine1', 'spine2'), ('spine2', 'spine3'),
    ('spine3', 'neck'), ('neck', 'head')) + tuple(
        (a, b) for side in ('left', 'right') for a, b in (
            ('spine3', f'{side}_collar'), (f'{side}_collar', f'{side}_shoulder'),
            (f'{side}_shoulder', f'{side}_elbow'), (f'{side}_elbow', f'{side}_wrist'),
            (f'{side}_wrist', f'{side}_hand'), (f'{side}_hip', f'{side}_knee'),
            (f'{side}_knee', f'{side}_ankle'), (f'{side}_ankle', f'{side}_foot')))


def _hash(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def _check_input(joints, names, times, fps, contacts=None):
    joints, times = np.asarray(joints), np.asarray(times, dtype=np.float64)
    if (joints.dtype.kind not in 'fiu' or joints.ndim != 3 or
            joints.shape[1:] != (24, 3) or not 1 <= len(joints) <= motion_asset.MAX_FRAMES):
        raise ValueError('Expected 1..36000 frames of 24 three-dimensional body points')
    if len(names) != 24 or len(set(names)) != 24 or set(names) != set(SMPL_NAMES):
        raise ValueError('Expected exactly the named SMPL 24 joints, without duplicates')
    if not np.isfinite(joints).all() or np.max(np.abs(joints)) > 1e6:
        raise ValueError('Body points must be finite meters in the supported range')
    if (times.shape != (len(joints),) or not np.isfinite(times).all() or times[0] < 0 or
            (len(times) > 1 and not np.all(np.diff(times) > 0))):
        raise ValueError('Expected finite, nonnegative and strictly increasing timestamps')
    if not np.isfinite(fps) or fps <= 0:
        raise ValueError('Reported FPS must be positive and finite')
    lookup = {name: i for i, name in enumerate(names)}
    ordered = np.asarray(joints[:, [lookup[n] for n in SMPL_NAMES]], dtype=np.float64)
    lookup = {name: i for i, name in enumerate(SMPL_NAMES)}
    for a, b in _EDGES:
        lengths = np.linalg.norm(ordered[:, lookup[b]] - ordered[:, lookup[a]], axis=1)
        if np.any(lengths < 1e-5):
            raise ValueError(f'Degenerate {a}/{b} at frame {int(np.argmin(lengths))}')
    for left, right, low, high in (('left_hip', 'right_hip', 'pelvis', 'neck'),
                                   ('left_collar', 'right_collar', 'spine3', 'neck')):
        lateral = ordered[:, lookup[left]] - ordered[:, lookup[right]]
        up = ordered[:, lookup[high]] - ordered[:, lookup[low]]
        if np.any(np.linalg.norm(np.cross(lateral, up), axis=1) < 1e-8):
            raise ValueError('Degenerate body reference frame: lateral and up axes are not independent')
    if contacts is not None:
        contacts = np.asarray(contacts)
        if (contacts.shape != (len(joints), 4) or contacts.dtype.kind not in 'fiu' or
                not np.isfinite(contacts).all() or np.any((contacts < 0) | (contacts > 1))):
            raise ValueError('Foot static probabilities must be finite [frames,4] values in [0,1]')
    return ordered, times, contacts


def read_skeleton(path):
    """Read an upstream NPZ without pickle or unbounded decompression."""
    path = Path(path)
    if not path.is_file() or path.is_symlink() or path.stat().st_size > motion_asset.MAX_ARCHIVE_BYTES:
        raise ValueError('Expected a bounded regular skeleton NPZ file')
    with zipfile.ZipFile(path) as archive:
        entries = archive.infolist()
        if len(entries) > 32 or len({e.filename for e in entries}) != len(entries):
            raise ValueError('Duplicate or excessive NPZ members')
        if sum(e.file_size for e in entries) > motion_asset.MAX_UNCOMPRESSED_BYTES:
            raise ValueError('Skeleton decompression exceeds the size limit')
        for entry in entries:
            if not entry.filename.endswith('.npy') or '/' in entry.filename or '\\' in entry.filename:
                raise ValueError('Unexpected skeleton archive member')
            with archive.open(entry) as stream:
                version = np.lib.format.read_magic(stream)
                if version == (1, 0):
                    shape, _, dtype = np.lib.format.read_array_header_1_0(stream, max_header_size=10000)
                elif version == (2, 0):
                    shape, _, dtype = np.lib.format.read_array_header_2_0(stream, max_header_size=10000)
                else:
                    raise ValueError('Unsupported NPY version')
                allocation = int(np.prod(shape, dtype=object)) * dtype.itemsize
                if dtype.hasobject or allocation > motion_asset.MAX_UNCOMPRESSED_BYTES or stream.tell() + allocation != entry.file_size:
                    raise ValueError('Unsafe skeleton array declaration')
    with np.load(path, allow_pickle=False) as data:
        required = {'joints_3d', 'joint_names', 'timestamps', 'fps', 'extractor'}
        if not required <= set(data.files) or str(data['extractor']) != 'gvhmr':
            raise ValueError('This adapter requires a GVHMR SMPL24 position source')
        names = data['joint_names']
        if names.shape != (24,) or names.dtype.kind not in 'US':
            raise ValueError('Invalid SMPL joint name array')
        joints, times, contacts = _check_input(data['joints_3d'], names.tolist(),
            data['timestamps'], float(data['fps']), data['foot_contact'] if 'foot_contact' in data else None)
        return {'joints': joints, 'timestamps': times, 'fps': float(data['fps']),
                'contacts': contacts, 'source_path': str(path.resolve()), 'source_sha256': _hash(path)}


def _template(joints):
    """Fixed T directions; source proportions are median 3D edge lengths.

    The hips' T reference height is inferred from leg length + a fixed foot
    proportion. It is a virtual rest pose, not an observed standing video frame.
    """
    from motion2mixamorig.mixamo.kinematics import MixamoBone, MixamoRig, mat4
    indices = {name: i for i, name in enumerate(SMPL_NAMES)}
    lengths = {f'{a}/{b}': float(np.median(np.linalg.norm(
        joints[:, indices[b]] - joints[:, indices[a]], axis=1))) for a, b in _EDGES}
    def length(a, b):
        return lengths[f'{a}/{b}']
    height = np.mean([length(f'{s}_hip', f'{s}_knee') + length(f'{s}_knee', f'{s}_ankle')
                      + .25 * length(f'{s}_ankle', f'{s}_foot') for s in ('left', 'right')])
    positions = {'pelvis': np.array([0., height, 0.])}
    for a, b in (('pelvis', 'spine1'), ('spine1', 'spine2'), ('spine2', 'spine3'),
                 ('spine3', 'neck'), ('neck', 'head')):
        positions[b] = positions[a] + [0, length(a, b), 0]
    for side, sign in (('left', 1), ('right', -1)):
        positions[f'{side}_hip'] = positions['pelvis'] + [sign * length('pelvis', f'{side}_hip'), 0, 0]
        for a, b in ((f'{side}_hip', f'{side}_knee'), (f'{side}_knee', f'{side}_ankle')):
            positions[b] = positions[a] + [0, -length(a, b), 0]
        foot_len = length(f'{side}_ankle', f'{side}_foot')
        positions[f'{side}_foot'] = positions[f'{side}_ankle'] + [0, -.25 * foot_len, np.sqrt(1 - .25**2) * foot_len]
        for a, b in (('spine3', f'{side}_collar'), (f'{side}_collar', f'{side}_shoulder'),
                     (f'{side}_shoulder', f'{side}_elbow'), (f'{side}_elbow', f'{side}_wrist'),
                     (f'{side}_wrist', f'{side}_hand')):
            positions[b] = positions[a] + [sign * length(a, b), 0, 0]
    bones, order = {}, []
    for i, suffix in enumerate(BODY_SUFFIXES):
        name = 'mixamorig:' + suffix
        parent = None if i == 0 else 'mixamorig:' + BODY_SUFFIXES[motion_asset.PARENTS[i]]
        rotation = np.eye(3)
        if suffix.endswith('Hand'):
            sign = 1 if suffix.startswith('Left') else -1
            rotation = np.array([[0., sign, 0.], [-sign, 0., 0.], [0., 0., 1.]])
        world = mat4(rotation, positions[BODY_SMPL[i]])
        local = world if parent is None else np.linalg.inv(bones[parent].rest_world) @ world
        bones[name] = MixamoBone(name, parent, [], local[:3, :3], local[:3, 3], world, local, np.zeros(3))
        order.append(name)
        if parent:
            bones[parent].children.append(name)
    # Non-semantic end sites give head and toe aim vectors; never exported as observations.
    for suffix, parent_suffix, offset in (
        ('HeadTop_End', 'Head', [0., .12, 0.]),
        ('LeftToe_End', 'LeftToeBase', [0., 0., .08]),
        ('RightToe_End', 'RightToeBase', [0., 0., .08])):
        name, parent = 'mixamorig:' + suffix, 'mixamorig:' + parent_suffix
        local = mat4(np.eye(3), np.array(offset))
        world = bones[parent].rest_world @ local
        bones[name] = MixamoBone(name, parent, [], np.eye(3), np.array(offset), world, local, np.zeros(3))
        bones[parent].children.append(name)
        order.append(name)
    rig = MixamoRig(bones, order, 1., Path(TEMPLATE_ID), {'length_unit': 'meter'})
    return rig, {'id': TEMPLATE_ID, 'edge_lengths_m': lengths,
                 'proportions': 'median source SMPL24 edge lengths',
                 'directions': 'fixed T; vertical torso/legs, horizontal arms, foot drop/length=0.25',
                 'height': 'virtual stand height from mean hip-knee-ankle lengths plus foot drop'}


class _PositionMotion:
    def __init__(self, joints):
        self.joints = joints
        self.indices = {name: i for i, name in enumerate(SMPL_NAMES)}

    def joint(self, frame, name):
        return self.joints[frame, self.indices[name]]


def _stable_foot_world(rig, world, motion, frame, side, previous):
    """Aim exactly at ankle->forefoot; regularize only the unobserved axial twist.

    Use a fixed bind frame (not the currently rotated shin) for the rest basis.
    The anatomical knee-ankle-forefoot plane gives a useful second direction
    even when an airborne foot points vertically. If the shin and foot are
    nearly collinear, parallel-transport the previous foot frame. Between
    projection lengths .15 and .4, blend the two *twist references*. This
    never blends positions or the observed aim, and has no timing/speed filter.
    The up reference's sign is selected continuously, avoiding a 180-degree
    roll at a collinearity pole. This is inferred sole roll, not observed roll.
    """
    from motion2mixamorig.mixamo import kinematics as k
    name, toe = f'mixamorig:{side}Foot', f'mixamorig:{side}ToeBase'
    label = side.lower()
    rest = rig.bones[name].rest_world[:3, :3]
    along_local = rig.child_offset_cm(name, toe)
    rest_frame = k.frame_from_primary_secondary(rest @ along_local, np.array([0., 1., 0.]))
    aim = k.normalize(k.human_to_mixamo(motion.joint(frame, f'{label}_foot') -
                                       motion.joint(frame, f'{label}_ankle')))
    up_prior = k.normalize(k.human_to_mixamo(motion.joint(frame, f'{label}_knee') -
                                           motion.joint(frame, f'{label}_ankle')))
    projected = up_prior - aim * float(aim @ up_prior)
    conditioning = float(np.linalg.norm(projected))
    if previous is None:
        secondary = projected
        if conditioning < 1e-4:
            world_up = np.array([0., 1., 0.])
            secondary = world_up - aim * float(aim @ world_up)
            if np.linalg.norm(secondary) < 1e-6:
                lateral = world['mixamorig:Hips'][:3, 0]
                secondary = lateral - aim * float(aim @ lateral)
    else:
        transported = k.rotation_aligning(previous @ along_local, aim) @ previous
        transported_up = transported @ (rest.T @ rest_frame[:, 1])
        if conditioning < 1e-4:
            secondary = transported_up
        else:
            projected /= conditioning
            if projected @ transported_up < 0:
                projected = -projected
            weight = np.clip((conditioning - .15) / .25, 0., 1.)
            weight = weight * weight * (3 - 2 * weight)
            secondary = (1 - weight) * transported_up + weight * projected
    target_frame = k.frame_from_primary_secondary(aim, secondary)
    return target_frame @ rest_frame.T @ rest


def from_positions(joints, timestamps, *, names=SMPL_NAMES, fps=30., contacts=None,
                   source=None, provenance=None):
    """Return validated (metadata, arrays) without importing Blender or writing files."""
    from motion2mixamorig.mixamo import kinematics, retarget
    joints, times, contacts = _check_input(joints, names, timestamps, fps, contacts)
    source_start = float(times[0])
    times = times - times[0]
    rig, template = _template(joints)
    frames = len(times)
    rotations = np.zeros((frames, 52, 4), dtype=np.float32)
    rotations[:, :, 0] = 1
    references = np.zeros((52, 4), dtype=np.float32)
    references[:, 0] = 1
    ref_positions = np.zeros((52, 3), dtype=np.float32)
    reference_valid = np.zeros(52, dtype=bool)
    reference_valid[:22] = True
    for i, suffix in enumerate(BODY_SUFFIXES):
        reference = rig.bones['mixamorig:' + suffix].rest_world
        references[i] = kinematics.quat_wxyz(SOLVER_TO_CANONICAL @ reference[:3, :3])
        ref_positions[i] = SOLVER_TO_CANONICAL @ reference[:3, 3]
    motion = _PositionMotion(joints)
    prev_rotation = prev_quat = None
    previous_feet = {}
    twist_events = 0
    for frame in range(frames):
        solved = retarget.retarget_one_frame(rig, motion, frame,
            prev_r_anim=prev_rotation, prev_q_anim=prev_quat)
        world = kinematics.forward_kinematics(rig, solved.r_anim)
        for side in ('Left', 'Right'):
            name = f'mixamorig:{side}Foot'
            foot_world = _stable_foot_world(rig, world, motion, frame, side, previous_feet.get(side))
            bone = rig.bones[name]
            local = kinematics.anim_from_world_rotation(bone, world[bone.parent][:3, :3], foot_world)
            solved.r_anim[name] = solved.r_anim_raw[name] = local
            solved.q_anim[name], _ = kinematics.continue_quaternion(
                kinematics.quat_wxyz(local), None if prev_quat is None else prev_quat[name])
            previous_feet[side] = foot_world
        world = kinematics.forward_kinematics(rig, solved.r_anim)
        for i, suffix in enumerate(BODY_SUFFIXES):
            name = 'mixamorig:' + suffix
            delta = world[name][:3, :3] @ rig.bones[name].rest_world[:3, :3].T
            delta = SOLVER_TO_CANONICAL @ delta @ SOLVER_TO_CANONICAL.T
            q = kinematics.quat_wxyz(delta)
            q, _ = kinematics.continue_quaternion(q, rotations[frame - 1, i] if frame else None)
            rotations[frame, i] = q
        prev_rotation, prev_quat = solved.r_anim_raw, solved.q_anim
        twist_events += len(solved.twist_flips)
    valid = np.repeat(reference_valid[None], frames, axis=0)
    positions = np.zeros((frames, 52, 3), dtype=np.float32)
    lookup = {name: i for i, name in enumerate(SMPL_NAMES)}
    positions[:, :22] = joints[:, [lookup[n] for n in BODY_SMPL]] @ SOURCE_TO_CANONICAL.T
    arrays = {
        'timestamps_s': times.astype(np.float64), 'delta_world_quat': rotations,
        'rotation_valid': valid, 'root_position_m': positions[:, 0].copy(),
        'root_valid': np.ones(frames, dtype=bool),
        'reference_positions_m': ref_positions, 'reference_world_quat': references,
        'reference_valid': reference_valid,
        'confidence': np.zeros((frames, 52), dtype=np.float32),
        'confidence_valid': np.zeros((frames, 52), dtype=bool),
        'foot_contacts': np.full((frames, 4), -1, dtype=np.int8),
        'foot_anchors_m': np.zeros((frames, 4, 3), dtype=np.float32),
        'foot_anchor_valid': np.zeros((frames, 4), dtype=bool), 'joints_world_m': positions,
    }
    rational = Fraction(float(fps)).limit_denominator(1000000)
    uniform = frames > 1 and np.allclose(np.diff(times), float(1 / rational), rtol=1e-7, atol=1e-10)
    timing = {'sampling': 'single' if frames == 1 else ('uniform' if uniform else 'variable'),
              'fps_num': rational.numerator if uniform else None,
              'fps_den': rational.denominator if uniform else None,
              'source_start_s': source_start, 'reported_source_fps': float(fps)}
    contact_evidence = {'available': contacts is not None,
        'source_semantics': ['left_ankle_static', 'left_foot_static', 'right_ankle_static', 'right_foot_static'],
        'method': 'GVHMR sigmoid static_conf_logits; model estimate, not verified ground contact',
        'canonical_policy': 'heel/forefoot contact and anchors remain unknown; ankle is not heel'}
    if contacts is not None:
        contact_evidence['probability_min_max'] = [float(contacts.min()), float(contacts.max())]
        contact_evidence['probability_gt_0_8_fraction'] = np.mean(contacts > .8, axis=0).tolist()
    metadata = motion_asset.make_metadata(arrays,
        source={'type': 'gvhmr_smpl24_npz', 'take': 'body', 'importer': 'direct_position_solver', **(source or {})},
        producer={'adapter': 'motion_asset_video_positions', 'version': POSITION_ADAPTER_VERSION,
            'upstream_commit': UPSTREAM_COMMIT, 'upstream_license': 'Apache-2.0',
            'solver_sha256': _hash(inspect.getfile(retarget)),
            'kinematics_sha256': _hash(inspect.getfile(kinematics)), 'template': template,
            'inference_provenance': provenance or {}},
        source_to_canonical={'rotation_wxyz': kinematics.quat_wxyz(SOURCE_TO_CANONICAL).tolist()},
        timing=timing,
        processing={'foot_lock': False, 'smoothing': False,
            'twist_continuity': 'upstream nearest 180-degree aim-equivalent branch',
            'foot_orientation': 'fixed bind basis; knee-ankle-forefoot plane with conditioning-weighted parallel transport v1; exact observed aim',
            'twist_branch_corrections': twist_events, 'foot_contact_evidence': contact_evidence},
        coverage={'solved_body_joints': list(motion_asset.JOINTS[:22]),
            'observed_rotations': [], 'unavailable_fingers': list(motion_asset.JOINTS[22:]),
            'confidence': 'unknown', 'reference': 'virtual T, inferred proportions; not observed',
            'position_channels': 'GVHMR model estimates, not motion capture ground truth',
            'rotation_limits': ['Axial twist is inferred from aim continuity, not measured',
                'Head gaze and palm twist cannot be recovered uniquely from these 24 points',
                'Toes inherit foot rotation; no independent toe articulation',
                'Foot sole roll is inferred from knee-ankle-forefoot plane; this is not a foot-contact solve',
                'No finger poses were observed or generated']})
    motion_asset.validate_asset(metadata, arrays)
    return metadata, arrays


def convert_skeleton(path, destination, *, provenance=None, body_cache=None,
                     model_path=None, foot_lock=True, static_camera=True,
                     static_pose=False, finger_data=None, review_directory=None,
                     video_path=None, depth_stabilize=False, depth_cutoff_hz=3.0,
                     arms_stabilize=False, leg_source='smplx', leg_smoothing='off',
                     classic_pelvis='off', classic_pelvis_mode='full', classic_pelvis_smoothing=True,
                     timings=None):
    """Publish a cached rotation asset, with an explicit position-only fallback.

    A corrupt available rotation cache raises an error rather than silently
    changing algorithms. Older callers without a rotation cache retain the
    position adapter for comparison and historical cache compatibility.
    """
    started=time.monotonic()
    review_seconds=0.0
    try:
        from . import motion_legs
    except ImportError:
        import motion_legs
    leg_options=motion_legs.parameters(leg_source,leg_smoothing,classic_pelvis=classic_pelvis,
        classic_pelvis_mode=classic_pelvis_mode,classic_pelvis_smoothing=classic_pelvis_smoothing,static_pose=static_pose)
    data = read_skeleton(path)
    candidate=Path(body_cache) if body_cache else Path(path).parent/'cache/input/hmr4d_results.pt'
    if model_path is not None and candidate.is_file():
        try:
            from . import motion_smplx,motion_review,motion_depth,motion_arms
        except ImportError:
            import motion_smplx,motion_review,motion_depth,motion_arms
        metadata,arrays,evidence=motion_smplx.from_cache(candidate,data,model_path,
            provenance=provenance,foot_lock=foot_lock,static_camera=static_camera,static_pose=static_pose)
        position_arrays=None
        if leg_options['leg_source']=='classic':
            _,position_arrays=from_positions(data['joints'],data['timestamps'],fps=data['fps'],
                contacts=data['contacts'],provenance=provenance)
        metadata,arrays,evidence=motion_legs.compose(metadata,arrays,evidence,positions=position_arrays,
            leg_source=leg_source,static_camera=static_camera,static_pose=static_pose)
        metadata,arrays,evidence=motion_arms.apply(metadata,arrays,evidence,
            enabled=arms_stabilize,static_pose=static_pose)
        metadata,arrays,evidence=motion_legs.compose_pelvis(metadata,arrays,evidence,positions=position_arrays,
            classic_pelvis=classic_pelvis,classic_pelvis_mode=classic_pelvis_mode,
            classic_pelvis_smoothing=classic_pelvis_smoothing,static_camera=static_camera,static_pose=static_pose)
        if finger_data is not None:motion_smplx.attach_fingers(metadata,arrays,finger_data)
        metadata,arrays,evidence=motion_legs.smooth(metadata,arrays,evidence,
            leg_smoothing=leg_smoothing,classic_pelvis_smoothing=classic_pelvis_smoothing,
            static_camera=static_camera,static_pose=static_pose)
        metadata,arrays,evidence=motion_depth.apply(metadata,arrays,evidence,
            enabled=depth_stabilize,cutoff_hz=depth_cutoff_hz,
            static_camera=static_camera,static_pose=static_pose)
        metadata['processing']['quality']=motion_review.metrics(arrays,evidence)
        metadata['processing']['resampling_quality']=motion_review.resampling_metrics(arrays)
        metadata=motion_legs.target_contact_evidence(metadata,arrays,evidence)
        if review_directory and video_path:
            review_started=time.monotonic()
            motion_review.write_review_streams(video_path,arrays,evidence,review_directory)
            review_seconds=time.monotonic()-review_started
    else:
        if leg_options['leg_source']!='smplx' or leg_options['leg_smoothing']!='off':
            raise ValueError('Leg composition and filtering require the rotation adapter')
        metadata, arrays = from_positions(data['joints'], data['timestamps'], fps=data['fps'],
            contacts=data['contacts'], source={'sha256': data['source_sha256'], 'path': data['source_path']},
            provenance=provenance)
        metadata['processing']['rotation_fallback']='rotation cache or local SMPL-X model unavailable'
        if arms_stabilize:
            metadata['processing']['arms_stabilization']={
                'enabled':True,'status':'bypassed','reason':'rotation_cache_unavailable'}
        if finger_data is not None:raise ValueError('Finger attachment requires the rotation adapter')
        if depth_stabilize:raise ValueError('Root depth stabilization requires the rotation adapter')
    if __package__:
        from .motion_events import asset_events
    else:
        from motion_events import asset_events
    if 'joints_world_m' in arrays:
        metadata['processing']['motion_events']=asset_events(metadata,arrays)
    result=motion_asset.write_asset(destination, metadata, arrays)
    if timings is not None:
        timings['review']=timings.get('review',0.0)+review_seconds
        timings['motion']=timings.get('motion',0.0)+time.monotonic()-started-review_seconds
    return result


def main():
    """External worker entry; errors are nonzero and no existing asset is replaced."""
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--skeleton', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--provenance', type=Path, help='Optional bounded JSON object')
    parser.add_argument('--body-cache',type=Path)
    parser.add_argument('--model',type=Path)
    args = parser.parse_args()
    provenance = None
    if args.provenance:
        if args.provenance.stat().st_size > motion_asset.MAX_JSON_BYTES:
            raise ValueError('Provenance JSON exceeds the size limit')
        provenance = json.loads(args.provenance.read_text(encoding='utf-8'))
        if not isinstance(provenance, dict):
            raise ValueError('Provenance must be a JSON object')
    destination = convert_skeleton(args.skeleton, args.output, provenance=provenance,body_cache=args.body_cache,model_path=args.model)
    print(json.dumps({'state': 'completed', 'motion_asset': str(destination)}, ensure_ascii=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
