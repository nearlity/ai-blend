"""Read-only reuse of completed local recognition, independent of any edited scene."""
import heapq
import re
from pathlib import Path
from zipfile import BadZipFile, is_zipfile
from zlib import error as CompressionError

import numpy as np

from . import blockout_spec, previs_project, previs_scene, shot_detection, version_guard
from .storage import atomic_json, data_root, file_hash, read_json


_INDEX = 'previs-result-cache.json'
_JOB = re.compile(r'[0-9]{8}_[0-9]{6}_[a-f0-9]{8}')
_SHA = re.compile(r'[0-9a-f]{64}')
# A bad cache must never prevent normal generation, or fail an otherwise completed job.
_MISS = (OSError, ValueError, TypeError, KeyError, IndexError, AttributeError,
         BadZipFile, CompressionError, EOFError, RuntimeError, OverflowError)


def _file(folder, path):
    """Check containment before following an artifact path from JSON."""
    path = Path(path)
    if (not path.is_relative_to(folder) or '..' in path.parts or path.resolve(strict=True) != path
            or not path.is_file() or not path.stat().st_size):
        raise ValueError('Invalid local artifact')
    return path


def _archive(folder, path):
    # Avoid handing a partial ZIP to NumPy (some builds leave a failed open handle).
    if not is_zipfile(_file(folder, path)):
        raise ValueError('Incomplete pose or camera archive')


def _timeline(data):
    cuts = tuple((s['id'], s['first'], s['end']) for s in data['shots'])
    return data['frames'], data['width'], data['height'], data['fps'], cuts


def _manifest(path, digest):
    data = shot_detection.validate(read_json(path))
    if data.get('manually_edited') or data.get('derived_from') or data['source_sha256'] != digest:
        raise ValueError('Different source or edited shot boundaries')
    return data


def _settings(scene):
    value = scene.octap_motion_shots
    if value.cast_source != 'BUILTIN' or any(r.target for r in value.cast_overrides):
        return None
    return dict(motion_profile=value.motion_mode, block_model=value.block_model,
                character_model=value.standard_model, people_focus=value.people_focus,
                enhanced_blockout=value.enhanced_blockout, include_blockout=value.include_blockout,
                fast_mode=value.fast_mode, height_scaling=value.height_scaling,
                pose_sampling=scene.octap_motion.pose_sampling, held_prop_mode=value.held_prop_mode)


def _options(record):
    # Same effective settings as shot_timeline.primary_action. The unused model
    # selector and a standard character's hidden height toggle do not affect a take.
    simple = record['motion_profile'] == 'SIMPLIFIED'
    model = record['block_model' if simple else 'character_model']
    return (record['motion_profile'], model, record['people_focus'], record['include_blockout'],
            record['enhanced_blockout'], record['fast_mode'], simple and record['height_scaling'],
            record['pose_sampling'], record['held_prop_mode'])


def _observations(folder, path):
    _archive(folder, path)
    # np.load opens lazily. Decode the small observation arrays now to check
    # member CRCs too, before the operator commits to using this job.
    with np.load(path, allow_pickle=False) as data:
        if not data.files:
            raise ValueError('Empty observations')
        return {key: data[key] for key in data.files}


def _detail(folder, shot, key):
    hand = key == 'hand_detail'
    row = shot[key]
    data = _observations(folder, row['observations'] if hand else row)
    indices = data['indices']
    n = len(indices)
    if (indices.ndim != 1 or indices.dtype.kind not in 'iu' or n < (2 if hand else 1)
            or indices[0] < 0 or indices[-1] >= shot['end']-shot['first']
            or np.any(np.diff(indices.astype(int)) != 1)):
        raise ValueError('Invalid insert samples')
    schema = str(data['schema'])
    confidence = data['confidence']
    if not np.isfinite(confidence).all():
        raise ValueError('Invalid insert confidence')
    if not hand:
        from .previs_detail import LANDMARKS
        if tuple(data['names']) != LANDMARKS:
            raise ValueError('Unknown contact landmarks')
        shape = (n, len(LANDMARKS))
        if (schema != 'octap.contact_anatomy.v1' or confidence.shape != shape
                or data['world'].shape != (*shape, 3) or data['uv'].shape != (*shape, 2)
                or not np.isfinite(data['world'][confidence > 0]).all()):
            raise ValueError('Invalid contact observations')
        return
    if confidence.shape != (n,):
        raise ValueError('Invalid hand confidence')
    if schema == 'octap.visible_hand.v1':
        if (not all(row.get(k) for k in ('id', 'kind', 'color_id'))
                or data['uv'].shape != (n, 5, 2) or not np.isfinite(data['uv']).all()):
            raise ValueError('Invalid hand landmarks')
        return
    outline, axis, wrist, size = (data[k] for k in ('outline_uv', 'axis_uv', 'wrist_uv', 'size'))
    if (schema != 'octap.visible_limb_contour.v1' or size.shape != (2,) or (size <= 0).any()
            or outline.ndim != 3 or outline.shape[0] != n or outline.shape[1] < 6 or outline.shape[2] != 2
            or axis.shape != (n, 2, 2) or wrist.shape != (n, 2) or (confidence <= 0).any()
            or not all(np.isfinite(a).all() for a in (outline, axis, wrist, size))
            or (np.linalg.norm(axis[:, 1]-axis[:, 0], axis=1) < 2).any()):
        raise ValueError('Invalid forearm contour')


def _footwear(folder, shot):
    plan = read_json(_file(folder, shot['footwear_detail']))
    mode = shot.get('foot_contact_mode')
    if mode in ('paired_jump', 'stair_descent'):
        if plan['kind'] != mode:
            raise ValueError('Invalid contact type')
        if mode == 'paired_jump':
            jumps, contacts = np.asarray(plan['flights']), np.asarray(plan['contacts'])
            if (not len(jumps) or jumps.shape != (len(jumps), 2) or (jumps[:, 0] >= jumps[:, 1]).any()
                    or contacts.shape[:2] != (len(jumps)+1, 2) or contacts.ndim != 3
                    or contacts.shape[2] < 3 or not np.isfinite(contacts).all()):
                raise ValueError('Invalid flight observations')
        elif not plan['stations'] or not plan['edges'] or not {'turn', 'exit', 'direction'} <= plan.keys():
            raise ValueError('Missing stair observations')
    elif not isinstance(plan, list) or not plan or not all(
            r['contours'] and r['color'] and r['start'] >= 0 for r in plan):
        raise ValueError('Invalid footwear track')


def _validate_artifacts(folder, path, data):
    if data['include_blockout']:
        proxy = _file(folder, data['blockout'])
        blockout_spec.validate(read_json(proxy))
    for shot in data['shots']:
        _archive(folder, shot['camera'])
        for key in ('quality', 'pose_observations', 'role_manifest'):
            if shot.get(key) and not isinstance(read_json(_file(folder, shot[key])), dict):
                raise ValueError('Invalid shot metadata')
        for key in ('hand_detail', 'detail_proxy'):
            if shot.get(key):
                _detail(folder, shot, key)
        if shot.get('footwear_detail'):
            _footwear(folder, shot)
        if shot.get('paired_head_framing'):
            _observations(folder, shot['paired_head_framing']['path'])
        if 'body generation failures' in shot.get('limitations', ()):
            raise ValueError('Incomplete body generation')
        for actor in shot['actors']:
            _archive(folder, actor['data'])
            if actor.get('joint_visibility'):
                visibility = _observations(folder, actor['joint_visibility'])['joint_visibility']
                if visibility.ndim != 2 or visibility.shape[1] != 17:
                    raise ValueError('Invalid joint visibility')
            if actor.get('low_light_pose'):
                _observations(folder, actor['low_light_pose'])
            if actor.get('continuity_subject'):
                subject = actor['continuity_subject']
                proof = _observations(folder, subject['path'])
                if not {'targets', 'weights'} <= proof.keys():
                    raise ValueError('Incomplete subject track')
                if subject.get('overlap'):
                    _observations(folder, subject['overlap']['path'])
    # Use the actual opener's NPZ, dimensions, timeline and finite-value checks.
    previs_scene.validate(path)


def _completed(root, folder, stamp, *, digest=None, options=None, timeline=None):
    if (folder.parent != root/'jobs' or not _JOB.fullmatch(folder.name)
            or folder.resolve(strict=True) != folder or (folder/'cancel.request').exists()):
        return None
    result = read_json(_file(folder, folder/'result.json'))
    if result.get('ok') is not True or result.get('state') != 'completed' or result.get('retake_shot'):
        return None
    path, sheet = folder/'previs.json', folder/'shots.json'
    if Path(result['previs_result']) != path or Path(result['shot_manifest']) != sheet:
        return None
    job = read_json(_file(folder, folder/'job.json'))
    if (job.get('job_id') != folder.name or job.get('kind') != 'video'
            or any(job.get(k) for k in ('retake_shot', 'preserve_existing_cast', 'person_hints', 'object_regions'))
            or job.get('cast_signature') != ['', []]
            or any(job.get(k) != stamp[k] for k in ('addon_version', 'worker_hashes'))
            or (options is not None and _options(job) != options)):
        return None
    data = read_json(_file(folder, path))
    if (data.get('cast_signature') != ['', []] or _options(data) != _options(job)
            or previs_project.cached_prop_mode(data) != data['held_prop_mode']
            or Path(data['raw_shots']) != sheet or Path(data['source']) != Path(job['input'])):
        return None
    # The worker re-hashed the source before committing result.json. At lookup
    # time require its digest again from the caller's actual file, even if renamed.
    saved = data['source_sha256']
    if not _SHA.fullmatch(saved) or (digest is not None and saved != digest):
        return None
    raw = _manifest(_file(folder, sheet), saved)
    if (Path(raw['source']) != Path(data['source']) or _timeline(raw) != _timeline(data)
            or (timeline is not None and _timeline(raw) != timeline)):
        return None
    _validate_artifacts(folder, path, data)
    return saved


def _entries(root):
    index = root/_INDEX
    if not index.exists():
        return []
    record = read_json(_file(root, index), {})
    if not isinstance(record, dict) or record.get('schema') != 1 or not isinstance(record.get('jobs'), list):
        return []
    return [dict(id=r['id'], sha256=r['sha256']) for r in record['jobs'][:128] if isinstance(r, dict)
            and _JOB.fullmatch(str(r.get('id'))) and _SHA.fullmatch(str(r.get('sha256')))]


def remember(folder):
    """Index only a completed automatic take. No paths or scene data in the index."""
    try:
        root, folder = data_root().resolve(), Path(folder).absolute()
        digest = _completed(root, folder, version_guard.stamp())
        if not digest:
            return False
        jobs = [dict(id=folder.name, sha256=digest)]
        jobs.extend(r for r in _entries(root) if r['id'] != folder.name)
        atomic_json(root/_INDEX, dict(schema=1, jobs=jobs[:128]))
        return True
    except _MISS:
        return False


def find(scene, source, *, digest=None):
    """Explicit generation only. digest, when supplied, is the caller's verified SHA-256."""
    try:
        settings = _settings(scene)
        if settings is None:
            return None
        root, source = data_root().resolve(), Path(source)
        jobs = root/'jobs'
        if not source.is_file() or not source.stat().st_size or not jobs.is_dir() or jobs.resolve() != jobs:
            return None
        if digest is None:
            digest = file_hash(source)
        if not _SHA.fullmatch(digest):
            return None
        timeline = None
        active = scene.octap_motion_shots.manifest
        if active:
            timeline = _timeline(_manifest(_file(jobs, active), digest))
        entries = _entries(root)
        candidates = [r['id'] for r in entries if r['sha256'] == digest]
        if not entries:
            # Before the index existed, look at at most 24 recent job records.
            candidates = heapq.nlargest(24, (p.name for p in jobs.iterdir() if _JOB.fullmatch(p.name)))
        if candidates:
            stamp, options = version_guard.stamp(), _options(settings)
            for name in candidates:
                folder = jobs/name
                try:
                    if _completed(root, folder, stamp, digest=digest, options=options, timeline=timeline):
                        return dict(folder=str(folder), previs_result=str(folder/'previs.json'),
                                    shot_manifest=str(folder/'shots.json'))
                except _MISS:
                    continue
    except _MISS:
        return None
    return None
