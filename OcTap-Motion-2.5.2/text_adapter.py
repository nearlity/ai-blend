"""SOMA30 native Kimodo streams -> existing Motion v1 assets.

This module never imports/registers the Blender add-on. No inference, smoothing,
contact estimation or finger synthesis occurs here. The rest reference is the
explicit upstream skeleton export, including its 0.988 m pelvis height, rather
than the first generated pose. Generated root height is retained.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np


SOMA_BODY = (
    'Hips', 'Spine1', 'Spine2', 'Chest', 'Neck1', 'Head',
    'LeftShoulder', 'LeftArm', 'LeftForeArm', 'LeftHand',
    'RightShoulder', 'RightArm', 'RightForeArm', 'RightHand',
    'LeftLeg', 'LeftShin', 'LeftFoot', 'LeftToeBase',
    'RightLeg', 'RightShin', 'RightFoot', 'RightToeBase',
)
# Active +90 degree X rotation: source +Y up/+Z forward/+X left -> +Z/-Y/+X.
SOURCE_TO_CANONICAL = np.array([[1., 0., 0.], [0., 0., -1.], [0., 1., 0.]])
CANONICAL_Q = np.array([2.**-.5, 2.**-.5, 0., 0.])  # wxyz
MAX_FRAMES = 10000


def _core(core_path=None):
    path = (Path(core_path) if core_path else
            Path(__file__).resolve().parent)
    if path.is_dir():
        path = path / 'motion_asset.py'
    spec = importlib.util.spec_from_file_location('_kimodo_motion_asset_contract', path)
    if spec is None or spec.loader is None:
        raise ValueError('Motion v1 contract module is unavailable')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if module.SKELETON_ID != 'octap-human52-v1' or len(module.JOINTS) != 52:
        raise ValueError('Unsupported OcTap Motion contract')
    return module


def _multiply(a, b):
    """Hamilton product of active wxyz rotations; arguments broadcast."""
    aw, ax, ay, az = np.moveaxis(a, -1, 0)
    bw, bx, by, bz = np.moveaxis(b, -1, 0)
    return np.stack((aw*bw-ax*bx-ay*by-az*bz,
                     aw*bx+ax*bw+ay*bz-az*by,
                     aw*by-ax*bz+ay*bw+az*bx,
                     aw*bz+ax*by-ay*bx+az*bw), axis=-1)


def _inverse(q):
    return q * np.array([1., -1., -1., -1.])


def _rotate(q, p):
    xyz = q[..., 1:]
    twice = 2. * np.cross(xyz, p)
    return p + q[..., :1] * twice + np.cross(xyz, twice)


def _unit_quaternions(value):
    value = np.asarray(value, dtype=np.float64)
    if not np.isfinite(value).all():
        raise ValueError('Nonfinite source rotations')
    norms = np.linalg.norm(value, axis=-1, keepdims=True)
    if np.any(np.abs(norms - 1.) > .005):
        raise ValueError('Source rotations must be unit quaternions')
    return value / norms


def _fk(local, roots, parents, offsets):
    """Compute all source joints before omitting unmapped Neck2/face/end tips."""
    world = np.empty_like(local)
    points = np.empty(local.shape[:-1] + (3,), dtype=np.float64)
    for joint, parent in enumerate(parents):
        if parent < 0:
            world[:, joint] = local[:, joint]
            points[:, joint] = roots
        else:
            world[:, joint] = _multiply(world[:, parent], local[:, joint])
            points[:, joint] = points[:, parent] + _rotate(world[:, parent], offsets[joint])
    return world, points


def _load_skeleton(skeleton_path=None):
    path = Path(skeleton_path) if skeleton_path else Path(__file__).with_name('soma30_reference.json')
    raw = path.read_bytes()
    if len(raw) > 100000:
        raise ValueError('Skeleton metadata exceeds size limit')
    data = json.loads(raw)
    expected = {'key': 'soma30', 'fps': 30, 'units': 'meter', 'up': '+Y',
                'forward': '+Z', 'left': '+X'}
    if any(data.get(k) != v for k, v in expected.items()):
        raise ValueError('Unsupported source skeleton or coordinate convention')
    names, parents = data.get('names', []), data.get('parents', [])
    if (len(names) != 30 or len(set(names)) != 30 or len(parents) != 30
            or parents[0] != -1 or any(type(p) is not int or not 0 <= p < i
                                      for i, p in enumerate(parents[1:], 1))):
        raise ValueError('Invalid source skeleton hierarchy')
    if any(name not in names for name in SOMA_BODY) or names[0] != 'Hips':
        raise ValueError('Missing source body joint semantics')
    offsets = np.asarray(data.get('offsets'), dtype=np.float64)
    rest = np.asarray(data.get('local_rest_rotations_xyzw'), dtype=np.float64)
    if offsets.shape != (30, 3) or rest.shape != (30, 4) or not np.isfinite(offsets).all():
        raise ValueError('Invalid source rest geometry')
    rest = _unit_quaternions(rest[:, [3, 0, 1, 2]])
    if not isinstance(data.get('provenance'), dict) or not data['provenance'].get('commit'):
        raise ValueError('Explicit source skeleton provenance is required')
    return data, offsets, rest, hashlib.sha256(raw).hexdigest()


def _read_stream(path, width, frames=None):
    size = path.stat().st_size
    if size == 0 or size % (width*4) or size > MAX_FRAMES*width*4:
        raise ValueError('Invalid or excessive native stream length: ' + path.name)
    if frames is not None and size != frames*width*4:
        raise ValueError('Native stream frame counts disagree')
    raw = path.read_bytes()
    value = np.frombuffer(raw, dtype='<f4').astype(np.float64).reshape(-1, width)
    if not np.isfinite(value).all():
        raise ValueError('Nonfinite native stream: ' + path.name)
    return value, hashlib.sha256(raw).hexdigest()


def convert_kimodo(output_dir, target_dir, *, core_path=None, skeleton_path=None,
                   prompt='', seed=None, model='soma-rp-v1.1'):
    """Write a NEW Motion directory; return its motion.json path.

    Input is kmd-generate's little-endian ``root_positions.f32`` (T,3) and
    ``local_rotations_xyzw.f32`` (T,30,4). Both supported SOMA models use 30fps.
    ``core_path`` is the installed add-on directory (or motion_asset.py path).
    An existing destination is always refused by Motion v1's atomic writer.
    """
    if model not in {'soma-rp-v1.1', 'soma-seed-v1.1'}:
        raise ValueError('This experimental adapter accepts only SOMA30 models')
    core = _core(core_path)
    skeleton, offsets, rest, skeleton_hash = _load_skeleton(skeleton_path)
    folder = Path(output_dir)
    roots, root_hash = _read_stream(folder / 'root_positions.f32', 3)
    frames = len(roots)
    stream, rotation_hash = _read_stream(folder / 'local_rotations_xyzw.f32', 120, frames)
    local = _unit_quaternions(stream.reshape(frames, 30, 4)[..., [3, 0, 1, 2]])
    indices = np.array([skeleton['names'].index(name) for name in SOMA_BODY])
    world, points = _fk(local, roots, skeleton['parents'], offsets)
    reference_world, reference_points = _fk(rest[None], offsets[0][None], skeleton['parents'], offsets)
    # Delta = Q * (R_pose * R_reference^-1) * Q^-1, NOT parent-local rotation.
    delta = _multiply(world[:, indices], _inverse(reference_world[:, indices]))
    delta = _multiply(_multiply(CANONICAL_Q, delta), _inverse(CANONICAL_Q))
    delta /= np.linalg.norm(delta, axis=-1, keepdims=True)
    for frame in range(1, frames):
        flip = np.sum(delta[frame] * delta[frame-1], axis=-1) < 0.
        delta[frame, flip] *= -1.
    rotations = np.zeros((frames, 52, 4), dtype=np.float32)
    rotations[..., 0] = 1.
    rotations[:, :22] = delta
    ref_quats = np.zeros((52, 4), dtype=np.float32)
    ref_quats[:, 0] = 1.
    ref_quats[:22] = _multiply(CANONICAL_Q, reference_world[0, indices])
    ref_points = np.zeros((52, 3), dtype=np.float32)
    ref_points[:22] = reference_points[0, indices] @ SOURCE_TO_CANONICAL.T
    valid = np.zeros((frames, 52), dtype=bool)
    valid[:, :22] = True
    world_points = np.zeros((frames, 52, 3), dtype=np.float32)
    world_points[:, :22] = points[:, indices] @ SOURCE_TO_CANONICAL.T
    arrays = {
        'timestamps_s': np.arange(frames, dtype=np.float64) / 30.,
        'delta_world_quat': rotations, 'rotation_valid': valid,
        'root_position_m': (roots @ SOURCE_TO_CANONICAL.T).astype(np.float32),
        'root_valid': np.ones(frames, dtype=bool),
        'reference_positions_m': ref_points, 'reference_world_quat': ref_quats,
        'reference_valid': valid[0].copy(),
        'confidence': np.zeros((frames, 52), dtype=np.float32),
        'confidence_valid': np.zeros((frames, 52), dtype=bool),
        'foot_contacts': np.full((frames, 4), -1, dtype=np.int8),
        'foot_anchors_m': np.zeros((frames, 4, 3), dtype=np.float32),
        'foot_anchor_valid': np.zeros((frames, 4), dtype=bool),
        'joints_world_m': world_points,
    }
    metadata = core.make_metadata(
        arrays,
        source={'type': 'kimodo_soma30', 'take': str(prompt or 'generated'),
                'importer': 'kimodo.cpp native f32', 'sha256': rotation_hash,
                'root_stream_sha256': root_hash},
        producer={'adapter': 'experimental_kimodo_soma30', 'version': '0.1.0',
                  'model': model, 'seed': seed, 'skeleton_sha256': skeleton_hash,
                  'skeleton_provenance': skeleton['provenance']},
        source_to_canonical={'rotation_wxyz': CANONICAL_Q.tolist()},
        timing={'sampling': 'uniform' if frames > 1 else 'single',
                'fps_num': 30 if frames > 1 else None, 'fps_den': 1 if frames > 1 else None},
        processing={'rest_reference': 'upstream export_glb.py skeleton; identity local rotations',
                    'reference_hips_height_m': float(offsets[0, 1]),
                    'root_trajectory': 'source height and horizontal displacement retained',
                    'smoothing': False, 'foot_lock': False, 'grounding': 'none',
                    'source_mapping': dict(zip(core.JOINTS[:22], SOMA_BODY))},
        coverage={'rotation_source': 'generated SOMA30 local rotations composed through full hierarchy',
                  'available_body': list(core.JOINTS[:22]),
                  'unavailable_fingers': list(core.JOINTS[22:]),
                  'omitted_source_joints': [n for n in skeleton['names'] if n not in SOMA_BODY],
                  'confidence': 'not supplied', 'foot_contacts': 'unknown'})
    return core.write_asset(target_dir, metadata, arrays) / 'motion.json'


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output_dir')
    parser.add_argument('target_dir')
    parser.add_argument('--core-path')
    parser.add_argument('--skeleton-path')
    parser.add_argument('--prompt', default='')
    parser.add_argument('--seed', type=int)
    parser.add_argument('--model', default='soma-rp-v1.1')
    args = parser.parse_args()
    print(convert_kimodo(**vars(args)))
