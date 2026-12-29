"""Bounded Kimodo authoring requests and SOMA conditions, independent of Blender."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import numpy as np

try:
    from . import text_adapter as adapter
except ImportError:
    import text_adapter as adapter

CONTRACT = 'octap-kimodo-author-v1'
FPS, DIM, MAX_FRAMES = 30, 369, 1800
KINDS = ('FULL', 'LEFT_HAND', 'RIGHT_HAND', 'LEFT_FOOT', 'RIGHT_FOOT')


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
        separators=(',', ':'), allow_nan=False).encode('utf-8')).hexdigest()


def finite(value, label, low, high):
    if isinstance(value, bool) or not isinstance(value, (float, int)) or not math.isfinite(value) or not low <= value <= high:
        raise ValueError(label)
    return float(value)


def plan(request):
    """Validate before touching a model or replacing any successful result."""
    value = request.get('authoring')
    if not isinstance(value, dict) or value.get('contract') != CONTRACT:
        raise ValueError('文字创作请求格式无效')
    rows = value.get('segments', [])
    if not isinstance(rows, list) or not 1 <= len(rows) <= 16:
        raise ValueError('请设置 1–16 段动作描述')
    segments = []
    for row in rows:
        prompt = row.get('prompt', '') if isinstance(row, dict) else ''
        if not isinstance(prompt, str) or not prompt.strip() or len(prompt) > 2000:
            raise ValueError('每段都需要描述（最多 2000 字符）')
        duration = finite(row.get('duration'), '每段时长须为 1–10 秒', 1, 10)
        segments.append({'prompt': prompt.strip(), 'frames': round(duration*FPS), 'duration': duration})
    frames = sum(row['frames'] for row in segments)
    if frames > MAX_FRAMES:
        raise ValueError('总时长不能超过 60 秒')
    transition = round(finite(value.get('transition', .4), '过渡须为 0.1–0.8 秒', .1, .8)*FPS)
    constraints = value.get('constraints', [])
    if not isinstance(constraints, list) or len(constraints) > MAX_FRAMES+95:
        raise ValueError('条件数量过多')
    heading = finite(value.get('heading', 0), '起始朝向无效', -math.pi, math.pi)
    if type(request.get('seed', 42)) is not int or not 0 <= request.get('seed', 42) <= 2147483647:
        raise ValueError('种子须为 0–2147483647 的整数')
    return dict(segments=segments, frames=frames, transition=transition, heading=heading,
                constraints=constraints, prefix=value.get('prefix', ''), seed=request.get('seed', 42),
                root_policy='PRESERVE' if value.get('preserve_root') else 'RECENTER')


def frame_at(seconds, frames):
    seconds = finite(seconds, '条件时间超出本次生成范围', 0, frames/FPS)
    return min(frames-1, round(seconds*FPS))


def quaternion_matrices(q):
    q = adapter._unit_quaternions(q)
    w, x, y, z = np.moveaxis(q, -1, 0)
    return np.stack((1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w),
                     2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w),
                     2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)), axis=-1).reshape(q.shape[:-1]+(3,3))


def raw_representation(roots, local):
    """FK into the explicit root/body layout used by the pinned native model.

    The unobserved velocity/contact features are zero. This representation is
    used for pose conditions/history, not for claiming inferred foot contacts.
    """
    skeleton, offsets, _rest, _hash = adapter._load_skeleton()
    roots, local = np.asarray(roots, dtype=float), np.asarray(local, dtype=float)
    if roots.ndim != 2 or roots.shape[1:] != (3,) or local.shape != (len(roots),30,4):
        raise ValueError('姿态维度无效')
    if not np.isfinite(roots).all() or np.abs(roots).max() > 1000:
        raise ValueError('姿态坐标无效')
    local = adapter._unit_quaternions(local)
    world, positions = adapter._fk(local, roots, skeleton['parents'], offsets)
    names = skeleton['names']
    across = positions[:, names.index('RightLeg')] - positions[:, names.index('LeftLeg')]
    heading = np.arctan2(across[:,2], -across[:,0])
    raw = np.zeros((len(roots),DIM), dtype=np.float32)
    raw[:,:3] = roots
    raw[:,3], raw[:,4] = np.cos(heading), np.sin(heading)
    relative = positions.copy(); relative[:,:,0] -= roots[:,None,0]; relative[:,:,2] -= roots[:,None,2]
    raw[:,5:95] = relative.reshape(len(roots),90)
    # Continuous 6D rotations store the first two columns, column-major.
    raw[:,95:275] = quaternion_matrices(world)[...,:,:2].swapaxes(-1,-2).reshape(len(roots),180)
    return raw


def pose_from_canonical(delta, root):
    """Rebuild SOMA proportions from a bound character's 22 world deltas."""
    skeleton, offsets, rest, _hash = adapter._load_skeleton()
    delta = adapter._unit_quaternions(np.asarray(delta, dtype=float))
    if delta.shape != (22,4):
        raise ValueError('角色关键姿态缺少身体骨骼')
    reference, _ = adapter._fk(rest[None], offsets[0][None], skeleton['parents'], offsets)
    source_delta = adapter._multiply(adapter._multiply(adapter._inverse(adapter.CANONICAL_Q),delta), adapter.CANONICAL_Q)
    world, local = np.empty((30,4)), rest.copy()
    mapped = {skeleton['names'].index(name):i for i,name in enumerate(adapter.SOMA_BODY)}
    for joint, parent in enumerate(skeleton['parents']):
        if joint in mapped:
            world[joint] = adapter._multiply(source_delta[mapped[joint]], reference[0,joint])
            local[joint] = world[joint] if parent < 0 else adapter._multiply(adapter._inverse(world[parent]),world[joint])
        else:
            world[joint] = local[joint] if parent < 0 else adapter._multiply(world[parent],local[joint])
    return raw_representation(np.asarray(root)[None],local[None])[0]


def constraint_arrays(value):
    frames = value['frames']
    observed = np.zeros((frames,DIM), dtype=np.float32)
    mask = np.zeros_like(observed)
    sparse_counts = {}
    skeleton, _offsets, _rest, _hash = adapter._load_skeleton()
    names = skeleton['names']
    for item in value['constraints']:
        if not isinstance(item, dict):
            raise ValueError('条件格式无效')
        frame = frame_at(item.get('time'), frames)
        kind = item.get('kind')
        raw = np.zeros(DIM, dtype=np.float32)
        if kind in ('PATH','WAYPOINT'):
            position = np.asarray(item.get('position'), dtype=float)
            if position.shape != (2,) or not np.isfinite(position).all() or np.max(np.abs(position)) > 1000:
                raise ValueError('路径坐标无效')
            indices = [0,2]; raw[indices] = position
        elif kind in KINDS:
            raw = np.asarray(item.get('pose'), dtype=np.float32)
            if raw.shape != (DIM,) or not np.isfinite(raw).all() or np.max(np.abs(raw)) > 1000:
                raise ValueError('关键姿态无效，请重新捕获')
            if kind == 'FULL':
                indices = list(range(95))
            else:
                side, limb = kind.split('_')
                joint = names.index(('Left' if side == 'LEFT' else 'Right')+('Hand' if limb=='HAND' else 'Foot'))
                tip = names.index(('Left' if side == 'LEFT' else 'Right')+('HandMiddleEnd' if limb=='HAND' else 'ToeBase'))
                indices = list(range(5)) + list(range(5+joint*3,8+joint*3)) + list(range(5+tip*3,8+tip*3)) + list(range(95+joint*6,101+joint*6))
        else:
            raise ValueError('不支持的动作条件')
        if kind != 'PATH':
            sparse_counts[kind] = sparse_counts.get(kind,0)+1
            if sparse_counts[kind] > 19:
                raise ValueError('每类稀疏条件最多 19 个')
        ids = np.asarray(indices)
        conflict = (mask[frame,ids] > 0) & (np.abs(observed[frame,ids]-raw[ids]) > 1.e-4)
        if np.any(conflict):
            raise ValueError(f'{frame/FPS:g} 秒的路径或姿态条件冲突，请修改或删除重复条件')
        observed[frame,ids], mask[frame,ids] = raw[ids], 1
    return observed, mask


def load_prefix(path):
    """Read only a verified original Kimodo result, never an arbitrary Action."""
    try:
        from . import motion_asset, text_motion
    except ImportError:
        import motion_asset, text_motion
    folder = Path(path).resolve()
    metadata, arrays = motion_asset.read_asset(folder)
    if metadata.get('producer',{}).get('adapter') != 'experimental_kimodo_soma30' or not text_motion.origin(metadata):
        raise ValueError('请使用上一次 Kimodo 原始生成结果续接')
    native = folder.parent/'native'
    roots, root_hash = adapter._read_stream(native/'root_positions.f32',3)
    local, local_hash = adapter._read_stream(native/'local_rotations_xyzw.f32',120,len(roots))
    if root_hash != metadata['source'].get('root_stream_sha256') or local_hash != metadata['source'].get('sha256') or len(roots)!=len(arrays['timestamps_s']):
        raise ValueError('续接来源已变化或缺失，请重新生成')
    return roots, local.reshape(-1,30,4), metadata


def prepare(request, output):
    value = plan(request)
    observed, mask = constraint_arrays(value)
    output = Path(output)
    prefix_frames = 0
    if value['prefix']:
        roots, local, metadata = load_prefix(value['prefix'])
        prefix_frames = len(roots)
        if prefix_frames+value['frames'] > MAX_FRAMES:
            raise ValueError('续接后的总时长不能超过 60 秒')
        # Preserve placement as well as samples. A recentered source must not
        # suddenly acquire its original small initial horizontal offset.
        try:
            from .text_motion import root_policy
        except ImportError:
            from text_motion import root_policy
        value['root_policy'] = root_policy(metadata)
        if value['root_policy'] == 'RECENTER':
            observed[:,0] += roots[0,0]*mask[:,0]
            observed[:,2] += roots[0,2]*mask[:,2]
        raw_representation(roots,local[...,[3,0,1,2]]).astype('<f4').tofile(output/'prefix.f32')
        roots.astype('<f4').tofile(output/'prefix-roots.f32')
        local.astype('<f4').tofile(output/'prefix-local.f32')
    observed.astype('<f4').tofile(output/'observed.f32')
    mask.astype('<f4').tofile(output/'mask.f32')
    header = f"1 100 {value['seed']} {value['transition']} {prefix_frames} {len(value['segments'])} {value['heading']:.9g}\n"
    (output/'author-request.txt').write_text(header+' '.join(str(row['frames']) for row in value['segments'])+'\n',encoding='ascii')
    for index,row in enumerate(value['segments']):
        (output/f'prompt-{index}.txt').write_text(row['prompt'],encoding='utf-8')
    value['prefix_frames'] = prefix_frames
    value['total_frames'] = prefix_frames+value['frames']
    return value


def preserve_prefix(output, frames):
    """Keep prior native samples bit-for-bit, including original quaternion signs."""
    if not frames:
        return
    output = Path(output)
    for source,name,width in [('prefix-roots.f32','root_positions.f32',3),('prefix-local.f32','local_rotations_xyzw.f32',120)]:
        prefix = (output/source).read_bytes()
        if len(prefix) != frames*width*4:
            raise ValueError('续接前段快照不完整')
        path = output/'native'/name
        with path.open('r+b') as stream:
            stream.write(prefix)


def native_progress(output):
    try:
        phase,done,total = (Path(output)/'author-progress.txt').read_text('ascii').strip().split()
        done,total = int(done),int(total)
        known = phase=='sampling' and total>0 and 0<=done<=total
        names = {'loading':'正在加载模型','encoding':f'正在理解第 {done+1} 段描述',
                 'sampling':'正在生成动作','decoding':'正在整理动作','done':'正在转换动作'}
        return {'message':names.get(phase,'正在生成动作'),'progress_known':known,'progress':done/total if known else 0}
    except (OSError,ValueError):
        return None
