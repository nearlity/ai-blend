# SOMA tensor packing and endpoint correction adapted from NVIDIA MotionBricks v0.2.0.
# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. SPDX-License-Identifier: Apache-2.0
"""Offline SOMA transition inference. Input rotations are parent-local XYZW, in metres and Y-up."""
from pathlib import Path
import json

import numpy as np
from scipy.spatial.transform import Rotation

try:
    from . import text_adapter
except ImportError:
    import text_adapter


def _slerp(a, b, weight):
    dot = np.sum(a * b, axis=-1, keepdims=True)
    b = np.where(dot < 0, -b, b)
    angle = np.arccos(np.clip(abs(dot), 0, 1))
    # sinc supplies the continuous limit for nearly identical poses.
    left = (1 - weight) * np.sinc((1 - weight) * angle / np.pi)
    right = weight * np.sinc(weight * angle / np.pi)
    result = left * a + right * b
    return result / np.linalg.norm(result, axis=-1, keepdims=True)


def _sample(roots, local, positions):
    positions = np.clip(positions, 0, len(roots) - 1)
    left = np.floor(positions).astype(int)
    right = np.minimum(left + 1, len(roots) - 1)
    weights = (positions - left)[:, None]
    return ((1 - weights) * roots[left] + weights * roots[right],
            _slerp(local[left], local[right], weights[:, None, :]))


def _rest_basis(skeleton):
    reference = json.loads((Path(__file__).parent / 'assets' / 'motionbricks-rest.json').read_text('utf8'))
    if reference['names'] != skeleton['names']:
        raise ValueError('MotionBricks 骨架与运动资产关节映射不符')
    axes = Rotation.from_quat(reference['world_quaternions_xyzw']).as_matrix()
    points = np.array(reference['world_positions_m'])
    offsets = points.copy()
    offsets[1:] -= points[skeleton['parents'][1:]]
    return axes, offsets


def _inputs(roots, local, tokens, skeleton, offsets, rest_axes):
    world, points = text_adapter._fk(local[..., [3, 0, 1, 2]], roots, skeleton['parents'], offsets)
    names = skeleton['names']
    across = points[:, names.index('RightLeg')] - points[:, names.index('LeftLeg')]
    if np.any(np.hypot(across[:, 0], across[:, 2]) < 1.e-6):
        raise ValueError('骨盆侧轴接近竖直，无法可靠确定人物朝向')
    heading = np.arctan2(across[:, 2], -across[:, 0])
    angle = heading[3] - np.pi / 2
    alignment = Rotation.from_rotvec([0., angle, 0.]).as_matrix()
    origin = roots[3] * [1., 0., 1.]
    aligned = (points - origin) @ alignment
    hips = aligned[:, 0]
    heading -= angle
    following = [1, 2, 3, 3, 5, 6, 7, 7]
    delta = heading[following] - heading
    velocity = (hips[following] - hips) * 30
    rotation = Rotation.from_quat(world[..., [1, 2, 3, 0]].reshape(-1, 4)).as_matrix()
    # The public SOMA stream and the model use the same joint names but
    # different bind frames. The model's spine, for example, runs along local X.
    rotation = alignment.T @ rotation.reshape(8, 30, 3, 3) @ rest_axes
    relative = aligned[:, 1:] - hips[:, None] * [1., 0., 1.]
    pose = np.concatenate((relative.reshape(8, 87),
                           rotation[..., :2].swapaxes(-1, -2).reshape(8, 180)), axis=1)
    counts = np.zeros((1, 11), dtype=np.int32)
    counts[0, tokens - 6] = 1
    values = {
        'global_root_values': np.column_stack((hips, np.cos(heading), np.sin(heading))),
        'local_root_values': np.column_stack((30 * np.arctan2(np.sin(delta), np.cos(delta)),
                                              velocity[:, 0], velocity[:, 2], hips[:, 1])),
        'local_poses': pose,
    }
    inputs = {key: arr[None].astype(np.float32) for key, arr in values.items()}
    enabled = np.ones((1, 8), dtype=np.int32)
    inputs.update(has_global_root_values=enabled, has_local_poses=enabled,
                  has_local_root_values=np.asarray([[1, 1, 1, 0, 1, 1, 1, 0]], dtype=np.int32),
                  allowed_pred_num_tokens=counts)
    return inputs, origin, alignment


def _decode(features, origin, alignment, parents, rest_axes):
    axes = features[:, 92:272].reshape(-1, 30, 2, 3)
    x = axes[:, :, 0]
    z = np.cross(x, axes[:, :, 1])
    xn, zn = (np.linalg.norm(axis, axis=-1, keepdims=True) for axis in (x, z))
    if np.min(xn) < 1.e-6 or np.min(zn) < 1.e-6:
        raise ValueError('MotionBricks 输出包含退化关节旋转')
    x, z = x / xn, z / zn
    world = np.stack((x, np.cross(z, x), z), axis=-1) @ rest_axes.swapaxes(-1, -2)
    local = np.empty_like(world)
    local[:, 0] = alignment @ world[:, 0]
    local[:, 1:] = world[:, parents[1:]].swapaxes(-1, -2) @ world[:, 1:]
    quats = Rotation.from_matrix(local.reshape(-1, 3, 3)).as_quat().reshape(-1, 30, 4)
    return features[:, :3] @ alignment.T + origin, quats


def _multiply(a, b):
    return text_adapter._multiply(a[..., [3, 0, 1, 2]], b[..., [3, 0, 1, 2]])[..., [1, 2, 3, 0]]


def _match_ends(roots, local, guide_roots, guide_local):
    weights = np.linspace(0, 1, len(roots))[:, None]
    endpoints = [0, -1]
    deltas = guide_roots - roots[endpoints]
    roots += (1 - weights) * deltas[0] + weights * deltas[1]
    rotations = _multiply(local[endpoints] * [-1, -1, -1, 1], guide_local)
    identity = np.array([0., 0., 0., 1.])
    start = _slerp(identity, rotations[0], 1 - weights[:, None])
    end = _slerp(identity, rotations[1], weights[:, None])
    return roots, _multiply(_multiply(local, start), end)


def validate_span(count, fps, start, end):
    if (not np.isfinite(fps) or not 1 <= fps <= 240 or type(start) is not int
            or type(end) is not int or not 0 <= start < end < count):
        raise ValueError('MotionBricks 帧区间或帧率无效')
    span = (end - start) * 30 / fps
    if not 16.5 <= span <= 57.5:
        raise ValueError('请在同一镜头选约 0.57 至 1.90 秒的两个动作锚点')
    if start < 3 * fps / 30 - 1.e-7 or end + 3 * fps / 30 > count - 1 + 1.e-7:
        raise ValueError('两个锚点外侧各需保留 0.1 秒同一人物动作')
    return int(np.clip(round((span + 7) / 4), 6, 16))


def predict(session, roots, local, fps, start, end):
    roots, local = np.asarray(roots, dtype=np.float64), np.asarray(local, dtype=np.float64)
    count = len(roots)
    if (not 1 <= count <= 10000 or roots.shape != (count, 3) or local.shape != (count, 30, 4)
            or not np.isfinite(roots).all() or not np.isfinite(local).all()
            or np.max(abs(np.linalg.norm(local, axis=-1) - 1)) > .005):
        raise ValueError('需要有效的 SOMA30 根位置和单位旋转')
    tokens = validate_span(count, fps, start, end)
    positions = np.r_[start + np.arange(-3, 1) * fps / 30, end + np.arange(4) * fps / 30]
    guide_roots, guide_local = _sample(roots, local, positions)
    skeleton, source_offsets, _, _ = text_adapter._load_skeleton()
    rest_axes, offsets = _rest_basis(skeleton)
    height_shift = np.array([0., offsets[0, 1] - source_offsets[0, 1], 0.])
    inputs, origin, alignment = _inputs(guide_roots + height_shift, guide_local, tokens, skeleton, offsets, rest_axes)
    out, selected = session.run(['pred_global_motions', 'pred_num_tokens'], inputs)
    if out.shape != (1, 64, 366) or selected.shape != (1,) or selected[0] != tokens:
        raise ValueError('MotionBricks 返回的帧数或数据格式与约定不符')
    raw = out[0, 3:4 * tokens - 3].astype(np.float64)
    if not np.isfinite(raw).all():
        raise ValueError('MotionBricks 输出含无效数值')
    generated = _decode(raw, origin - height_shift, alignment, skeleton['parents'], rest_axes)
    a, b = _match_ends(*generated, guide_roots[[3, 4]], guide_local[[3, 4]])
    times = np.linspace(0, len(raw) - 1, end - start + 1)
    fitted_roots, fitted_local = _sample(a, b, times)
    output_roots, output_local = roots.copy(), local.copy()
    output_roots[start + 1:end] = fitted_roots[1:-1]
    output_local[start + 1:end] = fitted_local[1:-1]
    contacts = np.clip(raw[:, -4:], 0, 1)
    return output_roots, output_local, dict(provider=session.get_providers()[0], tokens=tokens,
        model_frames=len(raw), source_fps=fps, guide_indices=positions.tolist(),
        foot_contacts=np.stack([np.interp(times, np.arange(len(raw)), c) for c in contacts.T], axis=1).tolist())


def run_job(directory):
    import json
    import os
    import tempfile
    import time
    from motionbricks_client import verify_model
    from runtime import exclusive_runtime, RuntimeBusyError
    path = Path(directory)
    args = json.loads((path / 'request.json').read_text(encoding='utf8'))
    verify_model(args['model'])
    shared = Path(os.environ.get('LOCALAPPDATA') or tempfile.gettempdir()) / 'OcTap/Motion2ImgVid/locks/motionbricks'
    deadline = time.monotonic() + 55
    while True:
        lease = exclusive_runtime('motionbricks-cpu', root=shared)
        try:
            lease.__enter__()
            break
        except RuntimeBusyError:
            if time.monotonic() >= deadline:
                raise RuntimeError('MotionBricks 正在处理另一个角色，请稍后重试')
            time.sleep(.25)
    try:
        _run_inference(path, args)
    finally:
        lease.__exit__(None, None, None)


def _run_inference(path, args):
    from ort_compat import configure
    configure()
    import onnxruntime as ort
    options = ort.SessionOptions()
    options.intra_op_num_threads = 3
    options.inter_op_num_threads = 1
    options.enable_cpu_mem_arena = False
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
    session = ort.InferenceSession(args['model'], sess_options=options, providers=['CPUExecutionProvider'])
    with np.load(path / 'source.npz', allow_pickle=False) as data:
        roots, quats, info = predict(session, data['roots'], data['quats'], args['fps'], args['start'], args['end'])
    np.savez(path / 'result.npz', roots=roots, quats=quats)
    (path / 'result.json').write_text(json.dumps(info, allow_nan=False), encoding='utf8')


if __name__ == '__main__':
    import sys
    try:
        run_job(sys.argv[1])
    except Exception as error:
        print(str(error), file=sys.stderr)
        raise SystemExit(1)
