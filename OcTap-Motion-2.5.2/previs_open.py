"""Prepare a new built-in white-model scene outside Blender's interactive process."""
import hashlib
import json
from pathlib import Path
import re
import sys
import uuid

if __name__ == '__main__':
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from octap_motion2imgvid.storage import atomic_json, read_json
else:
    from .storage import atomic_json, read_json


def _path(value):
    import bpy
    return Path(bpy.path.abspath(str(value))).resolve()


def _files(value):
    if isinstance(value, str) and Path(value).is_absolute():
        yield Path(value)
    elif isinstance(value, dict):
        for item in value.values():
            yield from _files(item)
    elif isinstance(value, list):
        for item in value:
            yield from _files(item)


def _stamp(paths):
    rows = []
    for path in sorted(set(paths)):
        try:
            info = path.stat()
        except OSError:
            rows.append((str(path), None, None))
        else:
            rows.append((str(path), info.st_size, info.st_mtime_ns))
    return hashlib.sha256(json.dumps(rows, ensure_ascii=False).encode()).hexdigest()


def _observation_files(manifest):
    from .previs_source_joints import CACHE_NAME
    for shot in manifest.get('shots', []):
        if not shot.get('camera'):
            continue
        folder = Path(shot['camera']).parent.parent
        yield folder/'people.json'
        for filename in ('people-result.json', 'people-original.json'):
            summary = folder/filename
            yield summary
            for row in (read_json(summary, {}) or {}).get('results', []):
                if not row.get('ok') or not row.get('skeleton'):
                    continue
                body = Path(row['skeleton']).parent
                yield body/'input.mp4'
                cache = body/'cache/input/preprocess'
                for name in (CACHE_NAME, 'vitpose_raw.pt', 'bbx.pt'):
                    yield cache/name


def _eligible(owner, manifest):
    import bpy
    settings = owner.octap_motion_shots
    profile = manifest.get('motion_profile', settings.motion_mode)
    return (settings.cast_source == 'BUILTIN' and not any(row.target for row in settings.cast_overrides)
            and (profile == 'SIMPLIFIED' or profile == 'STANDARD' and bpy.app.version[:2] == (5,2)))


def request(context, result_path, *, automatic=False):
    """Start preparation, re-use a valid prepared job, or open a legacy/custom scene directly."""
    import bpy
    from . import default_characters, jobs, motion_curve_publish, operators, previs_characters, previs_scene, shot_timeline, version_guard
    from .agent_api import revision
    from .compat import scene_undo
    owner, window = context.scene, context.window
    path = _path(result_path)
    manifest = read_json(path, {})
    if not _eligible(owner, manifest):
        if automatic and bpy.app.version[:2] == (5,2):
            # This branch edits armatures using the source window's actual cast.
            # Enter edit mode from the user's Open Preview operator, outside the job timer.
            owner.octap_motion.status = '预演已生成，点击打开预演'
            return None, None
        stage = previs_scene.begin(context, str(path))
        scene_undo(context, '打开镜头预演')
        return stage, None
    if owner.get('octap_previs_transaction'):
        raise ValueError('请先应用或取消当前镜头预演')
    profile = manifest.get('motion_profile',owner.octap_motion_shots.motion_mode)
    standard_model = manifest.get('character_model',owner.octap_motion_shots.standard_model)
    bot = None
    if profile == 'STANDARD':
        record = default_characters.resolve(standard_model)
        assets = [Path(record['path'])]
        if standard_model in {'X_BOT','Y_BOT'}:
            bot = record
        else:
            assets.extend(Path(__file__).parent.glob('base-pose-*.npz'))
            assets.append(Path(__file__).with_name('base-bodies.json'))
    else:
        asset = previs_characters.block_path(manifest.get('block_model', 'CLASSIC'))
        assets = [asset,asset.with_suffix('.json')]
        if manifest.get('block_model')=='RIGIFY':
            from .previs_rigify_stock import asset_path
            assets.append(asset_path())
    paths = [path, *assets, *_files(manifest), *_observation_files(manifest)]
    stamp = _stamp(paths)
    engine = owner.render.engine
    generation = version_guard.stamp()
    key = dict(path=str(path), stamp=stamp, engine=engine, blender=bpy.app.version_string, version=generation['addon_version'],
               editable_motion=motion_curve_publish.enabled(owner),
               profile=profile, model=standard_model if profile=='STANDARD' else manifest.get('block_model','CLASSIC'),
               implementation=hashlib.sha256(json.dumps(generation['worker_hashes'], sort_keys=True).encode()).hexdigest())
    old_id = owner.get('octap_previs_prepared_job', '')
    if isinstance(old_id, str) and re.fullmatch(r'\d{8}_\d{6}_[\da-f]{8}', old_id):
        from .storage import data_root
        folder = data_root()/'jobs'/old_id
        old = read_json(folder/'result.json', {}) or {}
        if old.get('ok') and old.get('prepared_key') == key and (folder/'prepared.blend').is_file():
            try:
                return _install(context, owner, folder, old, path), None
            except (OSError, RuntimeError, ValueError):
                del owner['octap_previs_prepared_job']
    operators._require_task_slot(context)
    before = revision(owner)
    settings = owner.octap_motion_shots
    options = (shot_timeline.input_key(owner), settings.previs_result, settings.previs_key,
               settings.motion_mode, settings.standard_model, settings.block_model, settings.include_blockout, settings.enhanced_blockout, getattr(settings,'held_prop_mode','AUTO'))
    folder = jobs.new_job('previs_open', dict(prepared_key=key,motion_profile=profile,
                                              standard_model=standard_model,verified_bot=bot))

    def ready(response, completed):
        if not response.get('ok'):
            return
        try:
            if owner not in bpy.data.scenes[:] or owner.octap_motion.job_id != completed.name:
                return
            current = owner.octap_motion_shots
            settings_now = (shot_timeline.input_key(owner), current.previs_result, current.previs_key,
                            current.motion_mode, current.standard_model, current.block_model, current.include_blockout, current.enhanced_blockout, getattr(current,'held_prop_mode','AUTO'))
            if (settings_now != options or motion_curve_publish.enabled(owner) != key['editable_motion']
                    or not _eligible(owner, manifest) or _stamp(paths) != stamp):
                owner.octap_motion.status = '素材或设置已变化，请重新打开预演'
                return
            owner['octap_previs_prepared_job'] = completed.name
            if (window not in bpy.context.window_manager.windows[:] or window.scene != owner
                    or revision(owner) != before or previs_scene.applied_for(owner, str(path)) is not None):
                owner.octap_motion.status = '预演已准备，点击打开预演'
                return
        except ReferenceError:
            return
        with bpy.context.temp_override(window=window):
            if bpy.context.mode != 'OBJECT':
                owner.octap_motion.status = '预演已准备，点击打开预演'
                return
            _install(bpy.context, owner, completed, response, path)

    command = [bpy.app.binary_path, '-b', '--factory-startup', '--disable-autoexec', '--offline-mode',
               '-t', '3', '--python-exit-code', '2', '-P', str(Path(__file__).with_name('previs_open.py')),
               '--', str(folder/'job.json')]
    operators._launch(context, folder, command, ready)
    owner.octap_motion.job_elapsed = 0
    owner.octap_motion.job_progress_known = False
    owner.octap_motion.status = '正在后台准备预演 · 原片约束'
    return None, folder.name


def _install(context, owner, folder, result, path):
    import bpy
    from . import blockout_scene, previs_project, previs_scene
    from .compat import scene_undo
    from .shot_timeline import input_key
    library = folder/'prepared.blend'
    if result.get('prepared_scene') is None:
        raise ValueError('预演数据不完整，请重新打开预演')
    pools = ('objects', 'meshes', 'armatures', 'materials', 'actions', 'cameras',
             'lights', 'shape_keys', 'worlds', 'collections')
    existing = {name: set(getattr(bpy.data, name)) for name in pools}
    with bpy.data.libraries.load(str(library), link=False) as (source, target):
        if result['prepared_scene'] not in source.scenes:
            raise ValueError('预演缓存缺少场景')
        target.scenes = [result['prepared_scene']]
    scene = target.scenes[0]
    if scene is None:
        raise ValueError('未能加载预演缓存')
    scene.octap_motion_shots.original_scene = owner
    if owner.octap_motion_shots.is_property_set('show_reference'):
        scene.octap_motion_shots.show_reference=owner.octap_motion_shots.show_reference
    transaction = json.loads(scene['octap_previs_transaction'])
    # A cached scene can be appended more than once into the same file. Its
    # serialized ownership belongs to the template, not to either append.
    previous_owner = transaction['owner']
    preview_owner = uuid.uuid4().hex
    appended = [block for name in pools for block in set(getattr(bpy.data, name)) - existing[name]]
    blockout_owners = {block[blockout_scene.OWNER] for block in appended if block.get(blockout_scene.OWNER)}
    new_blockout_owners = {key: uuid.uuid4().hex for key in blockout_owners}
    for block in appended:
        if block.get(previs_scene.OWNER) == previous_owner:
            block[previs_scene.OWNER] = preview_owner
        blockout_owner = block.get(blockout_scene.OWNER)
        if blockout_owner in new_blockout_owners:
            block[blockout_scene.OWNER] = new_blockout_owners[blockout_owner]
    scene[previs_scene.OWNER] = preview_owner
    transaction.update(owner=preview_owner, original=owner.name, views=previs_scene._viewport_modes(context.window.screen))
    scene['octap_previs_transaction'] = json.dumps(transaction)
    try:
        review = json.loads(scene.get('octap_previs_joint_review', '{}'))
        rigs = {o.get('octap_prepared_rig_name'):o.name for o in scene.objects
                if o.type=='ARMATURE' and o.get('octap_prepared_rig_name')}
        for rows in review.get('shots', {}).values():
            for row in rows:
                row['actor'] = rigs.get(row['actor'], row['actor'])
                for overlap in row.get('overlapping_identity_segments', ()):
                    overlap['other_rig'] = rigs.get(overlap['other_rig'], overlap['other_rig'])
        if review:
            scene['octap_previs_joint_review'] = json.dumps(review, ensure_ascii=False, separators=(',', ':'))
        # An appended camera may have a Blender name suffix in a multi-scene file.
        previs_project.capture(scene, read_json(path, {}))
        scene.octap_motion_shots.previs_key = input_key(scene)
        previs_scene.switch_scene(context, scene)
        previs_scene._set_views(context.window, [], default='CAMERA')
        if review and path.parent.parent.resolve() == (folder.parent).resolve():
            try:
                atomic_json(path.parent/'joint-review.json', review)
                quality = read_json(folder/'generation-quality.json', {})
                if quality:
                    atomic_json(path.parent/'generation-quality.json', quality)
            except OSError:
                pass
        scene_undo(context, '打开镜头预演')
        return scene
    except Exception:
        previs_scene.switch_scene(context, scene)
        previs_scene.finish(context, False)
        raise


def _build(job_file):
    """Runs the production scene constructor and its full native fit in a private Blender."""
    import os
    import time
    import bpy
    import octap_motion2imgvid as addon
    from octap_motion2imgvid import motionbricks_client, previs_scene, version_guard
    from octap_motion2imgvid.storage import atomic_json, read_json
    folder = job_file.parent
    job = read_json(job_file, {})
    version_guard.validate(job)
    motionbricks_config = motionbricks_client.status()
    os.environ['OCTAP_MOTION_HOME'] = str(folder/'native-home')
    if job.get('verified_bot'):
        bot = job['verified_bot']
        os.environ.pop('OCTAP_MOTION_LIBRARY',None)
        atomic_json(folder/'native-home/default-characters.json',
                    {'schema_version':1,'characters':{bot['id']:bot}})
    addon.register()
    bpy.context.preferences.use_preferences_save = False
    owner = bpy.context.scene
    owner.render.engine = job['prepared_key']['engine']
    # The worker starts from factory defaults and has no access to the source scene.
    owner.octap_motion.editable_motion = job['prepared_key'].get('editable_motion', True)
    owner.octap_motion_shots.motion_mode = job.get('motion_profile','SIMPLIFIED')
    if job.get('standard_model'):
        owner.octap_motion_shots.standard_model = job['standard_model']
    owner.octap_motion_shots.cast_source = 'BUILTIN'
    def progress(message):
        atomic_json(folder/'progress.json', dict(state='running', message=message, progress_known=False))

    progress('正在后台组装场景与角色')
    start = time.monotonic()
    scene = previs_scene.begin(bpy.context, job['prepared_key']['path'], diagnostics=folder, progress=progress,
                               motionbricks_config=motionbricks_config)
    if (folder/'cancel.request').exists():
        return
    scene.octap_motion_shots.original_scene = None
    scene.octap_motion_shots.cast_target = None
    for rig in scene.objects:
        if rig.type == 'ARMATURE' and 'octap_previs_actor' in rig:
            rig['octap_prepared_rig_name'] = rig.name
    review = json.loads(scene.get('octap_previs_joint_review', '{}'))
    if review:
        atomic_json(folder/'joint-review.json', review)
    quality = json.loads(scene.get('octap_previs_generation_quality', '{}'))
    if quality:
        atomic_json(folder/'generation-quality.json', quality)
    from octap_motion2imgvid.diagnostic_performance import measured
    progress('正在保存预演工程')
    with measured(folder, '保存后台预演'):
        bpy.data.libraries.write(str(folder/'prepared.blend'), {scene}, path_remap='ABSOLUTE')
    atomic_json(folder/'result.json', dict(ok=True, state='completed', message='完整预演已准备',
        prepared_key=job['prepared_key'], prepared_scene=scene.name,
        diagnostic_stages=read_json(folder/'diagnostic-stages.json', []),
        native_prepare_seconds=round(time.monotonic()-start, 3)))


if __name__ == '__main__':
    _build(Path(sys.argv[sys.argv.index('--')+1]))
