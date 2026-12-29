"""Resumable preview-only library repairs, run in one isolated Blender worker.

create_job and set_control are pure filesystem operations. The worker preserves
the original Motion payload and Action curves, backs up every destination before
the first write, and journals each atomic replacement so interruption is safe.
"""
from copy import deepcopy
from contextlib import contextmanager
from datetime import datetime, timezone
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import uuid

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    __package__ = Path(__file__).resolve().parent.name

from .storage import atomic_json, file_hash, read_json

PREVIEW_FIELDS = {'blend_sha256', 'thumbnail', 'thumbnail_info'}


def _now():
    return datetime.now(timezone.utc).isoformat()


def _inside(root, relative):
    root = Path(root).resolve()
    path = (root/relative).resolve()
    if root not in path.parents:
        raise ValueError('缩略图路径越界')
    return path


def unchanged_record(before, after):
    """Only fields required by replaced preview pixels are allowed to vary."""
    return ({k:v for k,v in before.items() if k not in PREVIEW_FIELDS} ==
            {k:v for k,v in after.items() if k not in PREVIEW_FIELDS})


def create_job(root, backup_root, state_path, *, character='X_BOT', registry_path=None, asset_ids=None):
    from .character_thumbnail import character_choice
    base, backup, state_path = Path(root).resolve(), Path(backup_root).resolve(), Path(state_path).resolve()
    character = character_choice(character)
    if character == 'CURRENT':
        raise ValueError('批量重建请选择 X Bot、Y Bot 或简易人偶')
    if backup == base or base in backup.parents:
        raise ValueError('重建备份须放在正式库以外')
    if state_path.exists() or backup.exists():
        raise FileExistsError('请使用新的缩略图任务与备份目录')
    index_path = base/'.octap/index.json'
    index = read_json(index_path, None)
    if not isinstance(index, dict) or not isinstance(index.get('assets'), dict):
        raise ValueError('动作库索引不可用')
    ids = list(index['assets']) if asset_ids is None else list(dict.fromkeys(asset_ids))
    if any(key not in index['assets'] for key in ids):
        raise ValueError('重建动作不在当前库中')
    paths = {'.octap/index.json', 'blender_assets.cats.txt'}
    items = {}
    for key in ids:
        record = deepcopy(index['assets'][key])
        asset = _inside(base, record['asset_path'])
        if not asset.is_file() or file_hash(asset) != record['blend_sha256']:
            raise ValueError('资产校验失败：'+record.get('title', key))
        motion = _inside(base, record['motion_path'])
        motion_hashes = {name:file_hash(motion/name) for name in ('motion.json', 'motion.npz')}
        if (motion_hashes['motion.json'] != record['motion_json_sha256'] or
                motion_hashes['motion.npz'] != record['motion_npz_sha256']):
            raise ValueError('Motion 校验失败：'+record.get('title', key))
        paths.update({record['asset_path'], '.octap/records/'+key+'.json'})
        if record.get('thumbnail'):
            paths.add(record['thumbnail'])
        items[key] = {'status':'pending', 'title':record['title'], 'before_record':record,
                      'motion_hashes':motion_hashes, 'error':''}
    backup.mkdir(parents=True, exist_ok=False)
    manifest = {}
    for relative in sorted(paths):
        source = _inside(base, relative)
        if source.is_file():
            target = backup/relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
            digest = file_hash(source)
            if file_hash(target) != digest:
                raise ValueError('缩略图备份校验失败')
            manifest[relative] = digest
        else:
            manifest[relative] = None
    atomic_json(backup/'manifest.json', {'created_at':_now(), 'library_root':str(base),
        'files':manifest, 'asset_count':len(index['assets']), 'asset_ids':ids})
    job = {'schema':1, 'id':uuid.uuid4().hex, 'created_at':_now(), 'updated_at':_now(),
           'library_root':str(base), 'backup_root':str(backup), 'character':character,
           'registry_path':str(registry_path) if registry_path else None,
           'status':'prepared', 'asset_count_before':len(index['assets']),
           'index_titles_before':{key:value['title'] for key,value in index['assets'].items()},
           'items':items, 'completed':0, 'failed':0}
    atomic_json(state_path, job)
    set_control(state_path, 'resume')
    return job


def set_control(state_path, operation):
    if operation not in {'pause', 'resume', 'cancel'}:
        raise ValueError('未知缩略图任务操作')
    path = Path(state_path)
    if not path.is_file():
        raise FileNotFoundError('缩略图任务不存在')
    atomic_json(path.with_suffix('.control.json'), {'operation':operation, 'at':_now()})
    return operation


def _control(state_path):
    return read_json(Path(state_path).with_suffix('.control.json'), {}).get('operation', 'resume')


@contextmanager
def _worker_lock(state_path):
    from .asset_library import _alive
    lock = Path(state_path).with_suffix('.worker.lock')
    token = uuid.uuid4().hex
    while True:
        try:
            fd = os.open(lock, os.O_CREAT|os.O_EXCL|os.O_WRONLY)
            with os.fdopen(fd, 'w', encoding='utf-8') as stream:
                json.dump({'pid':os.getpid(), 'token':token}, stream)
            break
        except FileExistsError:
            owner = read_json(lock, {})
            if owner.get('pid') and not _alive(owner['pid']):
                lock.unlink(missing_ok=True)
                continue
            raise RuntimeError('缩略图任务正在运行')
    try:
        yield
    finally:
        if read_json(lock, {}).get('token') == token:
            lock.unlink(missing_ok=True)


def restore_backup(backup_root):
    """Explicit recovery utility; verify every backup before replacing anything."""
    backup = Path(backup_root).resolve()
    manifest = read_json(backup/'manifest.json', {})
    if not manifest.get('library_root') or not isinstance(manifest.get('files'), dict):
        raise ValueError('缩略图恢复清单无效')
    base = Path(manifest['library_root']).resolve()
    for relative,digest in manifest['files'].items():
        if digest and file_hash(_inside(backup, relative)) != digest:
            raise ValueError('缩略图备份已损坏，未恢复')
    from .asset_library import _lock
    restored = []
    with _lock(base):
        original_index = read_json(backup/'.octap/index.json', {})
        current_index = read_json(base/'.octap/index.json', {})
        original_assets, current_assets = original_index.get('assets', {}), current_index.get('assets', {})
        if (set(original_assets) != set(current_assets) or
                any(not unchanged_record(record, current_assets[key]) for key,record in original_assets.items())):
            raise ValueError('库已有其他新增或修改，请按项恢复，未覆盖索引')
        for relative,digest in manifest['files'].items():
            if digest is None:
                continue
            destination = _inside(base, relative)
            destination.parent.mkdir(parents=True, exist_ok=True)
            fd, temporary = tempfile.mkstemp(prefix=destination.name+'.restore.', suffix='.tmp', dir=destination.parent)
            os.close(fd)
            try:
                shutil.copy2(_inside(backup, relative), temporary)
                os.replace(temporary, destination)
            finally:
                if os.path.exists(temporary):
                    os.unlink(temporary)
            restored.append(relative)
    return {'restored':restored, 'library_root':str(base)}


def action_curve_hash(action):
    """Hash numeric curve data and interpolation, independent of preview pixels."""
    from .motion_asset_blender import action_curves
    rows = []
    slots = list(action.slots) or [None]
    for slot in slots:
        for curve in action_curves(action, slot):
            points = []
            for p in curve.keyframe_points:
                points.append({'co':list(p.co), 'left':list(p.handle_left), 'right':list(p.handle_right),
                    'interpolation':p.interpolation, 'easing':p.easing,
                    'left_type':p.handle_left_type, 'right_type':p.handle_right_type,
                    'type':p.type, 'amplitude':p.amplitude, 'back':p.back, 'period':p.period})
            rows.append({'slot':slot.identifier if slot else '', 'path':curve.data_path,
                'index':curve.array_index, 'extrapolation':curve.extrapolation,
                'points':points, 'sampled':[list(p.co) for p in curve.sampled_points],
                'modifiers':[(m.type, m.mute) for m in curve.modifiers]})
    rows.sort(key=lambda row:(row['slot'], row['path'], row['index']))
    return hashlib.sha256(json.dumps(rows, sort_keys=True, allow_nan=False,
        separators=(',', ':')).encode()).hexdigest()


def _load_native(entry):
    import bpy
    with bpy.data.libraries.load(str(entry), link=False) as (source, target):
        target.objects = source.objects
        target.actions = source.actions
    objects = [obj for obj in target.objects if obj is not None]
    actions = [action for action in target.actions if action is not None]
    for obj in objects:
        if obj.name not in bpy.context.scene.objects:
            bpy.context.scene.collection.objects.link(obj)
    return objects, actions


def _unload(objects, actions):
    import bpy
    for obj in objects:
        bpy.data.objects.remove(obj, do_unlink=True)
    for action in actions:
        bpy.data.actions.remove(action)


def _commit(base, asset_id, item, state_path, job):
    """Idempotent replay of an already verified preview-only transaction."""
    from . import asset_library
    pending = item['pending_commit']
    after = pending['record']
    with asset_library._lock(base):
        index = read_json(base/'.octap/index.json', {})
        current = index.get('assets', {}).get(asset_id)
        if current is None or not unchanged_record(item['before_record'], current):
            raise ValueError('资产信息已变化，未覆盖：'+item['title'])
        for kind, relative in [('blend', after['asset_path']), ('thumbnail', after['thumbnail'])]:
            target = _inside(base, relative)
            wanted = pending[kind+'_sha256']
            if target.is_file() and file_hash(target) == wanted:
                continue
            if kind == 'blend' and (not target.is_file() or file_hash(target) != item['before_record']['blend_sha256']):
                raise ValueError('资产文件已变化，未覆盖：'+item['title'])
            staged = Path(pending[kind+'_staged'])
            if not staged.is_file() or file_hash(staged) != wanted:
                raise ValueError('缩略图提交暂存文件缺失或损坏')
            target.parent.mkdir(parents=True, exist_ok=True)
            os.replace(staged, target)
        atomic_json(base/'.octap/records'/ (asset_id+'.json'), after)
        index['assets'][asset_id] = after
        atomic_json(base/'.octap/index.json', index)
    item['status'] = 'complete'
    item['after_record'] = after
    item['error'] = ''
    item.pop('pending_commit', None)
    atomic_json(state_path, job)


def _one(job, asset_id, item, state_path):
    import bpy
    from . import asset_worker, characters, motion_asset
    base = Path(job['library_root'])
    if item.get('pending_commit'):
        _commit(base, asset_id, item, state_path, job)
        return
    before = item['before_record']
    current = read_json(base/'.octap/index.json', {}).get('assets', {}).get(asset_id)
    if current != before:
        raise ValueError('资产在备份后已变化，未重建：'+item['title'])
    motion_dir = _inside(base, before['motion_path'])
    if any(file_hash(motion_dir/name) != digest for name,digest in item['motion_hashes'].items()):
        raise ValueError('Motion 在备份后已变化')
    original_file = _inside(base, before['asset_path'])
    if file_hash(original_file) != before['blend_sha256']:
        raise ValueError('资产在备份后已变化')
    # Full content IDs plus nested worker output paths can exceed Windows' 260
    # character limit. IDs remain unchanged in records; only owned temp paths
    # use a short job token and an unambiguous ordinal within that job.
    ordinal = list(job['items']).index(asset_id)
    stage = base/'.octap/staging'/('t'+job['id'][:12])/f'{ordinal:05d}'
    stage.mkdir(parents=True, exist_ok=True)
    thumbnail, pending_blend = stage/'thumbnail.png', stage/'preview.pending.blend'
    objects, actions = _load_native(original_file)
    try:
        found = [a for a in actions if a.get('octap_asset_id') == asset_id and a.asset_data]
        if len(found) != 1:
            raise ValueError('原生资产动作标识不唯一')
        action = found[0]
        rig = next((obj for obj in objects if obj.type == 'ARMATURE' and obj.animation_data
                    and obj.animation_data.action is action), None)
        if rig is None:
            raise ValueError('资产缺少原始参考骨架')
        curves_before = {a.name:action_curve_hash(a) for a in actions}
        metadata, arrays = motion_asset.read_asset(motion_dir)
        info = asset_worker._thumbnail(rig, action, rig.animation_data.action_slot,
            characters.auto_mapping(rig), arrays, metadata, thumbnail,
            thumbnail_character=job['character'], registry_path=job.get('registry_path'))
        if any(action_curve_hash(a) != curves_before[a.name] for a in actions):
            raise ValueError('缩略图过程改变了 Action 曲线，未写入')
        bpy.data.libraries.write(str(pending_blend), set(objects+actions), fake_user=True, compress=False)
        check_objects, check_actions = _load_native(pending_blend)
        try:
            checks = [a for a in check_actions if a.get('octap_asset_id') == asset_id and a.asset_data]
            curves_after = action_curve_hash(checks[0]) if len(checks) == 1 else ''
            if (len(checks) != 1 or curves_after != action_curve_hash(action) or
                    sorted(action_curve_hash(a) for a in check_actions) != sorted(curves_before.values())):
                raise ValueError('缩略图写回后的 Action 曲线不一致')
            if tuple(checks[0].preview_ensure().image_size) != (256,256):
                raise ValueError('缩略图未嵌入原生资产')
            import numpy as np
            image = bpy.data.images.load(str(thumbnail), check_existing=False)
            try:
                png_pixels = np.empty(len(image.pixels), dtype=np.float32)
                image.pixels.foreach_get(png_pixels)
            finally:
                bpy.data.images.remove(image)
            native_pixels = np.asarray(checks[0].preview_ensure().image_pixels_float, dtype=np.float32)
            pixel_error = float(np.max(np.abs(native_pixels-png_pixels))) if native_pixels.shape == png_pixels.shape else float('inf')
            if pixel_error > 2/255+.0001 or float(np.ptp(png_pixels.reshape(-1,4)[:,:3])) < .1:
                raise ValueError('原生预览与角色 PNG 像素不一致或图像为空')
        finally:
            _unload(check_objects, check_actions)
        after = deepcopy(before)
        after.update(blend_sha256=file_hash(pending_blend),
            thumbnail=before.get('thumbnail') or '.octap/records/'+asset_id+'.png', thumbnail_info=info)
        if not unchanged_record(before, after):
            raise ValueError('重建试图改变非缩略图字段')
        item.update(curve_hash_before=action_curve_hash(action), curve_hash_after=curves_after,
            preview_pixel_max_error=pixel_error,
            pending_commit={'record':after, 'blend_staged':str(pending_blend),
                'blend_sha256':after['blend_sha256'], 'thumbnail_staged':str(thumbnail),
                'thumbnail_sha256':file_hash(thumbnail)})
        atomic_json(state_path, job)
    finally:
        _unload(objects, actions)
    _commit(base, asset_id, item, state_path, job)


def verify_job(job):
    base = Path(job['library_root'])
    index = read_json(base/'.octap/index.json', {})
    assets = index.get('assets', {})
    if len(assets) < job['asset_count_before']:
        raise ValueError('缩略图重建后资产数量减少')
    for key,title in job['index_titles_before'].items():
        if key not in assets or assets[key]['title'] != title:
            raise ValueError('缩略图重建改变了资产标题或身份')
    for key,item in job['items'].items():
        if not unchanged_record(item['before_record'], assets[key]):
            raise ValueError('缩略图重建改变了非预览字段')
        directory = _inside(base, assets[key]['motion_path'])
        if any(file_hash(directory/name) != digest for name,digest in item['motion_hashes'].items()):
            raise ValueError('缩略图重建改变了 Motion 文件')
    return {'asset_count':len(assets), 'motion_unchanged':True, 'titles_unchanged':True,
            'record_fields_unchanged_except_preview':True}


def _run_unlocked(state_path, *, max_items=None):
    path = Path(state_path).resolve()
    job = read_json(path, None)
    if not job or job.get('schema') != 1:
        raise ValueError('缩略图任务无效')
    job.update(status='running', owner_pid=os.getpid(), updated_at=_now())
    atomic_json(path, job)
    processed = 0
    for key,item in job['items'].items():
        if item['status'] == 'complete':
            continue
        operation = _control(path)
        if operation in {'pause', 'cancel'} or (max_items is not None and processed >= max_items):
            job['status'] = 'cancelled' if operation == 'cancel' else 'paused'
            break
        try:
            _one(job, key, item, path)
        except Exception as exc:
            import traceback
            traceback.print_exc()
            item.update(status='failed', error=str(exc))
        processed += 1
        job.update(completed=sum(x['status']=='complete' for x in job['items'].values()),
            failed=sum(x['status']=='failed' for x in job['items'].values()), updated_at=_now())
        atomic_json(path, job)
    else:
        job['status'] = 'complete' if not job['failed'] else 'complete_with_failures'
    job.update(owner_pid=0, updated_at=_now(), verification=verify_job(job))
    atomic_json(path, job)
    return job


def run(state_path, *, max_items=None):
    """Run or resume a batch in the current, independently owned Blender."""
    if max_items is not None and max_items < 0:
        raise ValueError('重建数量不能为负')
    with _worker_lock(state_path):
        try:
            return _run_unlocked(state_path, max_items=max_items)
        except Exception as exc:
            job = read_json(state_path, {})
            if job:
                job.update(status='failed', owner_pid=0, error=str(exc), updated_at=_now())
                atomic_json(state_path, job)
            raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--state', required=True)
    parser.add_argument('--max-items', type=int)
    parser.add_argument('--result', help='jobs-compatible result.json destination')
    args = parser.parse_args(argv)
    result_path = Path(args.result) if args.result else Path(args.state).parent/'result.json'
    try:
        from .runtime import wait_runtime
        with wait_runtime('thumbnail_rebuild', result_path.parent):
            result = run(args.state, max_items=args.max_items)
        report = {'ok':not result['failed'] and result['status'] != 'cancelled',
            'state':'completed' if result['status'] == 'complete' else result['status'],
            'message':f"缩略图 {result['completed']}/{len(result['items'])}"+(
                f"，失败 {result['failed']}" if result['failed'] else ''),
            'status':result['status'], 'completed':result['completed'],
            'failed':result['failed'], 'backup_root':result['backup_root'], 'thumbnail_state':str(args.state)}
        atomic_json(result_path, report)
        print(json.dumps(report, ensure_ascii=False))
        if result['failed']:
            raise RuntimeError('部分缩略图重建失败，详见任务状态')
    except Exception as exc:
        atomic_json(result_path, {'ok':False, 'state':'failed', 'message':str(exc),
            'thumbnail_state':str(args.state)})
        raise


if __name__ == '__main__':
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    __package__ = Path(__file__).resolve().parent.name
    main(sys.argv[sys.argv.index('--')+1:] if '--' in sys.argv else None)
