"""Video/photo to character-independent Motion v1; compatibility GLB is optional."""
from pathlib import Path
from contextlib import contextmanager, ExitStack
import argparse
import hashlib
import json
import math
import os
import pickle
import shutil
import stat
import struct
import subprocess
import sys
import time
import traceback
import weakref
import zipfile
import zlib

from runtime import runtime_root, discover_models, UPSTREAM_COMMIT, exclusive_runtime
from storage import atomic_json, read_json, file_hash
from compute_devices import record_device_issue, require_cuda, runtime_issue
from diagnostic_performance import measured

PIPELINE_VERSION = 'octap-video-1'
VIDEO_TIMING_POLICY = 'cfr30-v1'
GLB_CACHE_VERSION = 'reference-fingerprint-v1'
IMAGE_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.webp', '.bmp'}
VIDEO_EXTENSIONS = {'.mp4', '.mov', '.avi', '.mkv', '.webm'}


@contextmanager
def network_policy(allowed):
    """Enforce the caller's offline preference inside this independent worker."""
    if allowed:
        yield
        return
    import socket
    originals = socket.create_connection, socket.socket.connect, socket.socket.connect_ex
    def denied(*args, **kwargs):
        raise PermissionError('联网已关闭；推理仅可使用已安装的本地模型。')
    try:
        socket.create_connection = socket.socket.connect = socket.socket.connect_ex = denied
        yield
    finally:
        socket.create_connection, socket.socket.connect, socket.socket.connect_ex = originals


def cache_key(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     separators=(',', ':')).encode('utf-8')).hexdigest()


def _role_observations(person, *, for_solver=False):
    """Return the accepted track's own rectangle-crop observations on its 30 Hz run."""
    if not person or (person.get('role_type') not in {'anthropomorphic', 'low_light_human'}
            and person.get('pose_source') != 'vitpose_h_full_frame'):
        return None
    import numpy as np
    path = person.get('pose_observations')
    first = person.get('pose_first')
    count = len(person['boxes'])
    if not path or not isinstance(first, int) or first < 0:
        raise ValueError('角色姿态记录缺失，请重新解析视频')
    with np.load(path, allow_pickle=False) as archive:
        name = 'body_input' if for_solver and person.get('pose_sampling') and 'body_input' in archive else 'keypoints'
        points = np.ascontiguousarray(archive[name][first:first+count], dtype=np.float32)
    if points.shape != (count, 17, 3) or not np.isfinite(points).all():
        raise ValueError('角色姿态记录与当前片段不一致，请重新解析视频')
    return points


def _content_check_error(issue, *, is_image):
    reason = str(issue)
    if not is_image and 'people in frame' in reason and 'one body to one Mixamo rig' in reason:
        hint = '视频中有多个人物，请切到「多人」，解析后勾选需要生成动作的角色。'
        error = ValueError(hint)
        error.diagnostic = {'code':'video_multiple_people','upstream_reason':reason,'hint':hint}
        return error
    if is_image and str(issue).startswith('no person was detected'):
        error = ValueError('未识别到人体；卡通图可能不适用')
        error.diagnostic = {
            'code': 'photo_person_not_detected', 'upstream_reason': str(issue),
            'hint': '当前人体模型面向真人素材；卡通、插画或遮挡较多的图片可能无法可靠识别。'
                    '请使用单人、全身清晰的真人照片。未生成或应用姿势。',
        }
        return error
    return ValueError(issue)


def validate_job(job):
    source = Path(job.get('input', '')).expanduser()
    rig = Path(job['rig_path']).expanduser() if job.get('rig_path') else None
    if not source.is_file():
        raise ValueError('请选择存在的视频或照片。')
    if source.suffix.lower() not in IMAGE_EXTENSIONS | VIDEO_EXTENSIONS:
        raise ValueError('支持 MP4/MOV/AVI/MKV/WEBM 视频和 JPG/PNG/WEBP/BMP 照片。')
    if job.get('compatibility_glb', False) and (rig is None or not rig.is_file() or rig.suffix.lower() != '.fbx'):
        raise ValueError('兼容 GLB 需要已绑定的 Mixamo FBX。')
    start = float(job.get('start_seconds', 0) or 0)
    end = float(job.get('end_seconds', 0) or 0)
    if not math.isfinite(start) or not math.isfinite(end) or start < 0 or end < 0:
        raise ValueError('截取时间必须是非负数。')
    if end and end <= start:
        raise ValueError('结束时间必须大于开始时间。')
    if job.get('device', 'cuda') not in {'cuda', 'cpu'}:
        raise ValueError('计算设备应为 cuda 或 cpu。')
    return source.resolve(), rig.resolve() if rig else None, start, end


def rig_cache_identity(job, rig):
    """New callers supply stable reference/mesh fingerprints, never FBX timestamps.

    Explicit legacy GLB callers without a reference fingerprint remain supported
    by a file hash, recorded as a legacy fallback rather than a stable export key.
    """
    fingerprint = job.get('rig_fingerprint') or job.get('preview_fingerprint')
    mapping = job.get('rig_mapping') or job.get('preview_guard', {}).get('settings', {}).get('target_mapping') or {}
    if not isinstance(mapping, dict) or any(not isinstance(k, str) or not isinstance(v, str) for k, v in mapping.items()):
        raise ValueError('兼容 GLB 骨骼映射无效。')
    if fingerprint:
        if not isinstance(fingerprint, str):raise ValueError('兼容 GLB 参考指纹无效。')
        return {'kind': 'reference', 'fingerprint': fingerprint, 'mapping': mapping,
                'geometry': job.get('rig_geometry_fingerprint')}
    return {'kind': 'legacy_file_sha256', 'sha256': file_hash(rig), 'mapping': mapping}


@contextmanager
def _timed(timings, name):
    started = time.monotonic()
    try:
        yield
    finally:
        timings[name] += time.monotonic() - started


def valid_artifact(path, kind):
    path = Path(path)
    if not path.is_file():
        return False
    try:
        if kind == 'glb':
            with path.open('rb') as handle:
                header = handle.read(12)
            return len(header) == 12 and header[:4] == b'glTF' and struct.unpack('<I', header[8:12])[0] == path.stat().st_size
        import numpy as np
        with np.load(path, allow_pickle=False) as data:
            joints = data['joints_3d']
            return len(joints) > 0 and joints.ndim == 3 and joints.shape[2] == 3 and bool(np.isfinite(joints).all())
    except (OSError, ValueError, KeyError):
        return False


def cache_valid(directory, kind, filename):
    if kind == 'skeleton':
        return filename == 'skeleton_motion.npz' and _cached_body(Path(directory), None) is not None
    meta = read_json(Path(directory) / 'complete.json', {}) or {}
    artifact = Path(directory) / filename
    return bool(meta.get('sha256') and valid_artifact(artifact, kind)
                and file_hash(artifact) == meta['sha256'])


def _inspect_body(directory):
    """Validate both sides with the same bounded CPU readers used by conversion."""
    from motion_asset_video import read_skeleton
    from motion_smplx import read_cache
    skeleton = read_skeleton(directory / 'skeleton_motion.npz')
    rotations = read_cache(directory / 'cache/input/hmr4d_results.pt')
    if len(skeleton['timestamps']) != len(rotations['smpl_params_global']['body_pose']):
        raise ValueError('身体旋转缓存与骨架帧数不一致')
    return dict(sha256=skeleton['source_sha256'], body_rotation_sha256=rotations['source_sha256'])


def _cached_body(directory, parameters):
    marker = read_json(directory / 'complete.json', {})
    if not isinstance(marker, dict) or not marker.get('sha256'):
        return None
    if parameters is not None and marker.get('parameters', parameters) != parameters:
        return None
    skeleton = directory / 'skeleton_motion.npz'
    rotations = directory / 'cache/input/hmr4d_results.pt'
    if any(p.is_symlink() or not p.is_file() or not p.stat().st_size for p in (skeleton, rotations)):
        return None
    if file_hash(skeleton) != marker['sha256']:
        return None
    if 'body_rotation_sha256' in marker:
        return marker if file_hash(rotations) == marker['body_rotation_sha256'] else None
    # A pre-upgrade marker vouched for the NPZ only. Do not rewrite it or
    # trust an interrupted torch.save merely because its file exists.
    try:
        return _inspect_body(directory)
    except (ValueError, KeyError, TypeError, IndexError, RuntimeError, EOFError,
            AttributeError, OverflowError, pickle.UnpicklingError, zipfile.BadZipFile,
            struct.error, zlib.error):
        return None


def _body_destination(root, parameters):
    """Keep every prior attempt intact, including uncommitted upstream .pt files."""
    attempt = 0
    while True:
        candidate = dict(parameters, cache_recovery=attempt) if attempt else parameters
        directory = root / cache_key(candidate)
        if not os.path.lexists(directory):
            return directory, candidate, None
        if directory.is_dir() and not directory.is_symlink():
            record = _cached_body(directory, candidate)
            if record:
                return directory, candidate, record
        attempt += 1


def _motion_destination(cache, key):
    """Reuse a verified asset or select a fresh pair without overwriting failed attempts."""
    import motion_asset

    def mode(path):
        try:
            return path.lstat().st_mode
        except FileNotFoundError:
            return None

    attempt = 0
    while True:
        candidate = cache_key(dict(motion=key, cache_recovery=attempt)) if attempt else key
        directory = cache / 'motion-v1' / candidate
        review = cache / 'motion-review' / candidate
        current = mode(directory)
        if current is None:
            # The review is written before the asset is atomically published.
            if mode(review) is None:
                return directory, review, None
        elif stat.S_ISDIR(current):
            try:
                return directory, review, motion_asset.read_asset(directory)
            except (ValueError, struct.error, zlib.error) as exc:
                # read_asset wraps I/O failures and invalid data in the same exception.
                if isinstance(exc.__cause__, OSError):
                    raise exc.__cause__ from None
        attempt += 1


def _commit_body(directory, parameters, started):
    record = _inspect_body(directory)
    record.update(parameters=parameters, elapsed_seconds=time.monotonic()-started)
    atomic_json(directory / 'complete.json', record)
    return record


def hold_photo_pose(skeleton):
    """A still photo has one pose; remove temporal-estimator edge jitter."""
    import numpy as np
    skeleton = Path(skeleton)
    with np.load(skeleton, allow_pickle=False) as data:
        arrays = {name: data[name].copy() for name in data.files}
    frames = len(arrays['joints_3d'])
    center = frames // 2
    for name, values in arrays.items():
        if (name != 'timestamps' and values.ndim and values.shape[0] == frames
                and np.issubdtype(values.dtype, np.number)):
            values[:] = values[center].copy()
    temporary = skeleton.with_suffix('.hold.npz')
    np.savez_compressed(temporary, **arrays)
    os.replace(temporary, skeleton)


def configure_environment():
    from ort_compat import configure
    configure()
    root = runtime_root()
    os.environ['GVHMR_CHECKPOINTS'] = str(root / 'models/checkpoints')
    os.environ['GVHMR_BODY_MODELS'] = str(root / 'models')
    os.environ['HF_HOME'] = str(root / 'download-cache/huggingface')
    os.environ['TORCH_HOME'] = str(root / 'models/torch')
    os.environ['YOLO_CONFIG_DIR'] = str(root / 'models/ultralytics')
    (root / 'models/ultralytics').mkdir(parents=True, exist_ok=True)
    os.environ['GVHMR_NO_MODEL_CACHE'] = '1'
    # Keep Python/temp/model downloads outside synchronized workspaces.
    os.environ['TMP'] = os.environ['TEMP'] = str(root / 'tmp')
    (root / 'tmp').mkdir(parents=True, exist_ok=True)
    return root


def configure_upstream():
    root = configure_environment()
    from motion2mixamorig import paths
    paths.PROJECT_ROOT = root
    paths.ASSETS = root / 'assets'
    paths.BODY_MODELS = root / 'models'
    paths.SMPLX_NEUTRAL = root / 'models/smplx/SMPLX_NEUTRAL.npz'
    paths.MANO_DIR = root / 'models/mano'
    paths.MANO_RIGHT_PKL = paths.MANO_DIR / 'MANO_RIGHT.pkl'
    paths.MANO_RIGHT_NPZ = paths.MANO_DIR / 'MANO_RIGHT.npz'
    paths.WEIGHTS = root / 'models/checkpoints'
    paths.HAMER_WEIGHTS = paths.WEIGHTS / 'hamer'
    paths.HAMER_CKPT = paths.HAMER_WEIGHTS / 'hamer.ckpt'
    paths.HAMER_MEAN_PARAMS = paths.HAMER_WEIGHTS / 'mano_mean_params.npz'
    paths.OUTPUTS = root / 'cache/video-results'
    models = discover_models()
    if models['smplx']['present']:
        paths.SMPLX_NEUTRAL = Path(models['smplx']['path'])
    return paths


def _configure_gvhmr_body_model(model_path):
    """Route GVHMR 1.6.1's body loaders to the configured, possibly external NPZ.

    GVHMR captures a directory default at import time, separately from
    motion2mixamorig.paths. Adapt constructor paths in this worker only; the
    original loaders and all model/pose calculations remain unchanged.
    """
    from functools import wraps
    from motion2mixamorig import checks
    from gvhmr.utils import assets
    from gvhmr.utils.body_model.smplx_lite import SmplxLite
    from gvhmr.utils.body_model.body_model_smplx import BodyModelSMPLX

    selected = Path(model_path).expanduser().resolve()

    def validate_selected():
        if not selected.is_file():
            raise FileNotFoundError(f'未找到已配置的 SMPL-X 模型：{selected}')
        issue = checks.check_smplx(selected)
        if issue:
            raise ValueError(f'{selected.name}: {issue}')

    validate_selected()

    def ensure_configured_models(smpl=False, auto=True):
        # Never let the upstream gate fetch another model or silently substitute
        # its default directory for the user's explicit file.
        validate_selected()
        if smpl and not (assets.BODY_MODEL_ROOT / 'smpl/SMPL_NEUTRAL.pkl').is_file():
            from gvhmr.utils.pylogger import Log
            Log.warning('未找到 SMPL 叠加预览模型；人体动作恢复仍可使用已配置的 SMPL-X。')

    original_lite = getattr(SmplxLite.__init__, '_octap_original_init', SmplxLite.__init__)

    @wraps(original_lite)
    def lite_init(self, *args, **kwargs):
        if not args and 'model_path' not in kwargs:
            kwargs['model_path'] = selected
        return original_lite(self, *args, **kwargs)

    original_full = getattr(BodyModelSMPLX.__init__, '_octap_original_init', BodyModelSMPLX.__init__)

    @wraps(original_full)
    def full_init(self, model_path, **kwargs):
        if kwargs.get('gender', 'neutral') == 'neutral':
            model_path = str(selected)
        return original_full(self, model_path, **kwargs)

    lite_init._octap_original_init = original_lite
    full_init._octap_original_init = original_full
    SmplxLite.__init__ = lite_init
    BodyModelSMPLX.__init__ = full_init
    assets.ensure_body_models = ensure_configured_models
    return selected


def _quote_gvhmr_path_overrides(overrides):
    """Quote only GVHMR's literal path/name options, leaving Hydra recipes typed."""
    if overrides is None:
        return None
    result = []
    for override in overrides:
        key, separator, value = override.partition('=')
        name = key.lstrip('+')
        quoted = len(value) >= 2 and value[0] in ('"', "'") and value[-1] == value[0]
        if separator and name in {'output_root', 'output_dir', 'video_name'} and not quoted:
            if name != 'video_name':
                value = value.replace('\\', '/')
            override = key + '=' + json.dumps(value, ensure_ascii=False)
        result.append(override)
    return result


def _configure_gvhmr_compose(demo):
    """GVHMR 1.6.1 concatenates unquoted Windows paths into Hydra overrides."""
    from functools import wraps
    original = getattr(demo.compose, '_octap_original_compose', demo.compose)

    @wraps(original)
    def compose_with_paths(*args, **kwargs):
        if 'overrides' in kwargs:
            kwargs['overrides'] = _quote_gvhmr_path_overrides(kwargs['overrides'])
        elif len(args) > 1:
            args = (args[0], _quote_gvhmr_path_overrides(args[1]), *args[2:])
        return original(*args, **kwargs)

    compose_with_paths._octap_original_compose = original
    demo.compose = compose_with_paths


def prepare_video(source, target, start, end, *, target_fps=30, lossless=False, record_source_frames=False):
    """Default body/hands timeline is 30 Hz; pair inference may retain native fps."""
    if not math.isfinite(target_fps) or target_fps<=0:
        raise ValueError('视频帧率无效')
    source, target = Path(source), Path(target)
    if not source.is_file():
        raise ValueError('视频文件不存在或已移动，请重新选择视频。')
    import cv2
    import imageio_ffmpeg
    cap = cv2.VideoCapture(str(source))
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        frames = cap.get(cv2.CAP_PROP_FRAME_COUNT)
        if not cap.isOpened() or not math.isfinite(fps) or fps <= 0 or frames <= 0:
            raise ValueError('视频无法读取帧率或帧数，请先导出为普通 MP4。')
        duration = frames / fps
        if start >= duration:
            raise ValueError('截取起点已超出视频长度。')
        if end and end > duration + 1 / fps:
            raise ValueError('截取终点已超出视频长度。')
    finally:
        cap.release()
    target.parent.mkdir(parents=True, exist_ok=True)
    header = [imageio_ffmpeg.get_ffmpeg_exe(), '-hide_banner', '-loglevel', 'error', '-y',
              '-filter_threads', '1']
    command = ['-i', str(source), '-ss', str(start)]
    if end:
        command += ['-t', str(end - start)]
    command += ['-an', '-vf', 'scale=trunc(iw/2)*2:trunc(ih/2)*2',
                '-r', str(target_fps), '-fps_mode', 'cfr', '-c:v', 'libx264',
                '-crf', '0' if lossless else '18', '-preset', 'fast', '-pix_fmt', 'yuv420p']
    if record_source_frames:
        # Record which decoded input exposure really reached each CFR output.
        # The timestamp rounding of -r can both drop and repeat source frames.
        command += ['-stats_enc_pre:v:0', 'pipe:1', '-stats_enc_pre_fmt:v:0', '{ni}']
    options = dict(check=True, cwd=target.parent, stdout=subprocess.PIPE if record_source_frames else subprocess.DEVNULL, stderr=subprocess.PIPE,
                   creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
    try:
        try:
            encoded = subprocess.run([*header, '-threads', '2', *command, '-threads', '2', str(target)], **options)
        except subprocess.CalledProcessError as first_error:
            cause = (first_error.stderr or b'').lower()
            if record_source_frames and b'stats_enc_pre' in cause and b'option' in cause:
                return prepare_video(source, target, start, end, target_fps=target_fps, lossless=lossless)
            if not any(x in cause for x in (b'malloc', b'cannot allocate memory', b'thread_get_buffer() failed')):
                raise
            # Do not allocate x264's threaded lookahead queues on a host under
            # memory pressure. Keep the requested frame clock, size and CRF.
            (target.parent / 'video-prepare-retry.log').write_bytes(first_error.stderr)
            encoded = subprocess.run([*header, '-threads', '1', *command, '-threads', '1',
                            '-tune', 'zerolatency', str(target)], **options)
    except subprocess.CalledProcessError as exc:
        detail = (exc.stderr or b'').decode('utf-8', errors='replace')
        log = target.parent / 'video-prepare-error.log'
        log.write_text(detail, encoding='utf-8')
        print(detail, file=sys.stderr, flush=True)
        if not source.is_file():
            code, message = 'video_input_missing', '视频文件已移动或删除，请重新选择视频。'
        elif 'Permission denied' in detail:
            code, message = 'video_access_denied', '无法访问视频或输出目录，请检查文件权限。'
        else:
            code, message = 'video_prepare_failed', '视频预处理失败，请查看任务日志。'
        error = ValueError(message)
        error.diagnostic = dict(code=code, source=str(source), log=str(log), returncode=exc.returncode)
        raise error from exc
    timing = {'source_fps': fps, 'source_frames': int(frames), 'source_duration': duration,
            'start_seconds': start, 'end_seconds': end or duration,
            'prepared_fps': target_fps, 'timing_policy': VIDEO_TIMING_POLICY if target_fps==30 else 'native_pair_cfr'}
    if record_source_frames:
        try:
            timing['decoded_source_frames'] = [int(x) for x in encoded.stdout.splitlines()]
        except ValueError:
            pass
    return timing


def check_generation_runtime(job_path, *, hands=False):
    """Check installed files locally within the generation task; never install."""
    from setup_runtime import Installer
    from runtime import status
    current = status()
    installer = Installer(job_path)
    if not current.get('runtime_ready'):
        installer.probe()
    if hands and not current.get('hands', {}).get('ready'):
        installer.probe_hands()


class Progress:
    def __init__(self, directory):
        self.directory = Path(directory)
    def emit(self, stage, progress, message):
        labels = {'extract': '生成中', 'retarget': '适配角色', 'export': '写入动画',
                  'preview': '生成预览', 'done': '完成'}
        event = {'state': 'running', 'stage': stage, 'progress': progress,
                 'message': labels.get(stage, message), 'updated': time.time()}
        atomic_json(self.directory / 'progress.json', event)
        return event


def prepare_fingers(body_dir, body_cache, skeleton, source, is_image, progress, job):
    """Run the optional CPU hand worker without touching the body environment."""
    import numpy as np
    import hand_runtime
    import motion_smplx
    import motion_asset_video
    status=hand_runtime.status()
    if not status['ready']:
        raise RuntimeError('手指环境未就绪，请在设置中准备环境。')
    key=cache_key({'body_rotation_sha256':file_hash(body_cache),
                   'algorithm':hand_runtime.HAND_ALGORITHM,
                   'worker':file_hash(Path(__file__).with_name('finger_worker.py')),
                   'runtime':file_hash(Path(hand_runtime.__file__)),
                   'model':hand_runtime.HAND_MODEL_SHA256,'photo':is_image})
    directory=runtime_root()/'cache/fingers'/key
    directory.mkdir(parents=True,exist_ok=True)
    output=directory/'fingers.npz'
    result=read_json(directory/'result.json',{}) or {}
    cached=result.get('ok') and output.is_file() and result.get('sha256')==file_hash(output)
    if not cached:
        evidence=motion_smplx.read_cache(body_cache)
        times=motion_asset_video.read_skeleton(skeleton)['timestamps']
        times=times-times[0]
        keypoints=evidence['kp2d']
        if is_image:
            center=len(times)//2
            keypoints=keypoints[center:center+1];times=np.array([0.])
        input_path=directory/'keypoints.npz'
        np.savez_compressed(input_path,keypoints=keypoints,timestamps_s=times)
        job_path=directory/'job.json'
        atomic_json(job_path,{'video':str(source if is_image else body_dir/'input.mp4'),
                             'keypoints':str(input_path),'runtime_root':str(runtime_root()),
                             'model':str(hand_runtime.model_path()),
                             'addon_version':job.get('addon_version'),
                             'worker_hashes':job.get('worker_hashes')})
        progress.emit('fingers',.86,'生成中')
        with (directory/'worker.log').open('a',encoding='utf-8') as log:
            process=subprocess.run([str(hand_runtime.python_path()),'-E','-s','-B',str(Path(__file__).with_name('finger_worker.py')),
                            '--job',str(job_path)],cwd=directory,stdout=log,stderr=subprocess.STDOUT,
                           creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        result=read_json(directory/'result.json',{}) or {}
        if process.returncode:
            raise RuntimeError(result.get('message') or '手指恢复失败，请查看 '+str(directory/'worker.log'))
        if not result.get('ok') or not output.is_file():
            raise RuntimeError(result.get('message') or '手指处理未完成。')
    with np.load(output,allow_pickle=False) as archive:
        data={name:archive[name].copy() for name in ('finger_relative_quat','rotation_valid','observed',
              'confidence_valid','confidence','timestamps_s')}
    data['metadata']=dict(read_json(directory/'fingers.json',{}) or {},
                          observations_path=str(output),observations_sha256=file_hash(output))
    data['metadata']['cache_hit']=bool(cached)
    return data,{'key':key,'sha256':file_hash(output)}


def _capture_first_pose(hooks, instance, capture):
    # An instance method stored in a closure on the same instance otherwise
    # pins its ONNX session until cyclic GC. Only the first observation is used.
    try:
        owner = weakref.ref(instance)
    except TypeError:  # Some wrapped native sessions do not support weak references.
        owner = lambda: instance
    original = instance.extract
    previous = getattr(instance, '__dict__', {}).get('extract')

    def restore():
        obj = owner()
        if obj is not None and getattr(getattr(obj, 'extract', None), '_octap_capture', False):
            if previous is None:
                del obj.extract
            else:
                obj.extract = previous

    def observed(*args, **kwargs):
        restore()
        tensor = original(*args, **kwargs)
        capture(tensor.detach().cpu().clone())
        return tensor

    observed._octap_capture = True
    instance.extract = observed
    hooks.callback(restore)


def _configure_body_inference(job, *, hooks, capture_pose=None, diagnostic_folder=None):
    paths = configure_upstream()
    import torch
    import gvhmr
    import importlib
    gvhmr_demo = importlib.import_module('gvhmr.cli.demo')
    _configure_gvhmr_compose(gvhmr_demo)
    from gvhmr.utils import assets as gvhmr_assets
    from gvhmr.utils.preproc import base as preproc_base
    import onnxruntime as ort
    if hasattr(ort, 'preload_dlls'):
        ort.preload_dlls(directory=str(Path(torch.__file__).parent / 'lib'))
    selected_body_model = _configure_gvhmr_body_model(paths.SMPLX_NEUTRAL)

    def ensure_selected_assets(camera, want_render=True, repo=None):
        # GVHMR 1.6.1 downloads ViTPose unconditionally even when RTMPose is
        # selected. Only fetch the models this pinned worker actually uses.
        names = ['gvhmr', 'hmr2', 'yolo'] + (['dpvo'] if camera == 'dpvo' else [])
        todo = {n: gvhmr_assets.ASSETS[n] for n in names
                if not gvhmr_assets.is_present(gvhmr_assets.ASSETS[n])}
        if todo:
            raise FileNotFoundError('缺少本地AI模型：'+', '.join(sorted(todo))+'。请先在插件中准备环境和模型。')
        gvhmr_assets.ensure_body_models(smpl=want_render, auto=False)

    def override(module, name, replacement):
        if hasattr(module, name):
            hooks.callback(setattr, module, name, getattr(module, name))
        else:
            hooks.callback(delattr, module, name)
        setattr(module, name, replacement)

    # A dependency may copy a patched factory by value. Even that reference
    # must not keep a previous actor's measurements or full job payload alive.
    def drop_capture():
        nonlocal capture_pose
        capture_pose = None

    hooks.callback(drop_capture)
    device = job.get('device', 'cuda')
    override(gvhmr_demo, 'ensure_assets', ensure_selected_assets)
    original_pose_factory = getattr(preproc_base.make_pose2d,'_octap_original',preproc_base.make_pose2d)
    execution = {'smplx_model': str(selected_body_model)}

    def checked_pose_factory(*args, **kwargs):
        if (args[0] if args else kwargs.get('name')) == 'rtmpose':
            local_model = runtime_root() / 'models/checkpoints/rtmpose/rtmpose-m.onnx'
            if not local_model.is_file():
                raise FileNotFoundError('缺少姿态模型，请先在设置中下载公开 AI 模型。')
            kwargs['onnx_model'] = str(local_model)
        instance = original_pose_factory(*args, **kwargs)
        session = getattr(getattr(instance, 'pose', None), 'session', None)
        if session is not None:
            execution['pose_providers'] = session.get_providers()
            execution['pose_model'] = kwargs.get('onnx_model')
        if device == 'cuda':
            if session is None or 'CUDAExecutionProvider' not in session.get_providers():
                raise RuntimeError('RTMPose 未启用 CUDA；没有静默切换为 CPU。请检查独立环境。')
        if capture_pose is not None:
            _capture_first_pose(hooks, instance, capture_pose)
        return instance

    checked_pose_factory._octap_original=original_pose_factory
    override(preproc_base, 'make_pose2d', checked_pose_factory)
    # demo imports this symbol by value before our adapter is installed.
    override(gvhmr_demo, 'make_pose2d', checked_pose_factory)
    original_recover = getattr(gvhmr.recover,'_octap_original',gvhmr.recover)
    static_camera = bool(job.get('static_camera', True))
    batch_size = max(1, min(32, int(job.get('feature_batch_size', 8))))

    pass_number = 0
    for name, label in (('make_backbone', 'HMR2 骨干初始化'), ('recover_motion', 'GVHMR 前向')):
        current = getattr(gvhmr_demo, name, None)
        if diagnostic_folder is None or current is None:
            continue
        original = getattr(current, '_octap_diagnostic_original', current)

        def timed(*args, _original=original, _label=label, **kwargs):
            with measured(diagnostic_folder, _label) as stats:
                stats['pass'] = pass_number
                return _original(*args, **kwargs)

        timed._octap_diagnostic_original = original
        override(gvhmr_demo, name, timed)

    def recover_with_settings(*args, **kwargs):
        nonlocal pass_number
        pass_number += 1
        kwargs['static_camera'] = static_camera
        kwargs['set_overrides'] = [f'backbone.batch_size={batch_size}']
        if diagnostic_folder is None:
            return original_recover(*args, **kwargs)
        stage = 'GVHMR 首遍恢复' if pass_number == 1 else 'GVHMR 左右稳定后重跑'
        with measured(diagnostic_folder, stage):
            return original_recover(*args, **kwargs)

    recover_with_settings._octap_original=original_recover

    override(gvhmr, 'recover', recover_with_settings)
    from motion2mixamorig import checks
    execution.update(device=device, torch_version=str(torch.__version__), cuda_version=torch.version.cuda,
                     onnxruntime_version=ort.__version__, python_version=sys.version.split()[0])
    if device == 'cuda':
        require_cuda(torch.cuda)
        index = torch.cuda.current_device()
        execution.update(cuda_index=index, cuda_name=torch.cuda.get_device_name(index),
                         compute_capability=list(torch.cuda.get_device_capability(index)))
    issue = checks.check_smplx(paths.SMPLX_NEUTRAL)
    if issue:
        raise ValueError(f'{paths.SMPLX_NEUTRAL.name}: {issue}')
    return checks, execution


def run(job_path):
    total_started = time.monotonic()
    timings = {name: 0.0 for name in ('prepare', 'check', 'body', 'fingers', 'motion', 'review', 'glb', 'total')}
    directory = Path(job_path).parent
    job = read_json(job_path, {}) or {}
    progress = Progress(directory)
    with _timed(timings, 'check'):
        progress.emit('check', 0.01, '检查素材和模型')
        source, rig, start, end = validate_job(job)
        hands = bool(job.get('detect_hands', False))
        if job.get('check_runtime'):
            progress.emit('check', .01, '检查本机环境')
            try:
                check_generation_runtime(job_path, hands=hands)
            except InterruptedError: raise
            except (OSError, ValueError, RuntimeError) as exc:
                raise RuntimeError('本机环境检查失败：' + str(exc) + '；可点击“检查环境”重试。') from exc
        compatibility_glb = bool(job.get('compatibility_glb', False))
        if hands:
            import hand_runtime
            if not hand_runtime.status()['ready']:
                raise RuntimeError('手指环境未就绪，请在设置中准备环境。')
        models = discover_models()
        if not models['smplx']['present']:
            raise FileNotFoundError('缺少 SMPLX_NEUTRAL.npz。请从 SMPL-X 官网取得模型后，在设置中导入。')
        configure_environment()
        static_camera = bool(job.get('static_camera', True))
        is_image = source.suffix.lower() in IMAGE_EXTENSIONS
        import motion_depth
        depth_options = motion_depth.parameters(job.get('depth_stabilize', False),
            job.get('depth_cutoff_hz', 3.0), static_camera=static_camera, static_pose=is_image)
        import motion_arms
        arms_options = motion_arms.parameters(job.get('arms_stabilize', False), static_pose=is_image)
        import motion_legs
        leg_options = motion_legs.parameters(job.get('leg_source', 'smplx'),
            job.get('leg_smoothing', 'off'), classic_pelvis=job.get('classic_pelvis', 'off'),
            classic_pelvis_mode=job.get('classic_pelvis_mode', 'full'),
            classic_pelvis_smoothing=job.get('classic_pelvis_smoothing', True), static_pose=is_image)
        device = job.get('device', 'cuda')
        batch_size = max(1, min(32, int(job.get('feature_batch_size', 8))))
        source_hash = file_hash(source)
        from runtime import model_index as configured_model_index
        model_index = configured_model_index()
        model_identity = {'smplx': model_index.get('smplx', {}).get('sha256') or file_hash(models['smplx']['path'])}
        # Keep the body key unchanged: neither an optional GLB nor root filtering
        # changes the already-validated neural-body inference.
        body_params = {'pipeline': PIPELINE_VERSION, 'upstream': UPSTREAM_COMMIT,
                       'input_sha256': source_hash, 'start': start, 'end': end,
                       'detect_hands': False, 'device': device, 'models': model_identity,
                       'static_camera': static_camera, 'feature_batch_size': batch_size}
        if is_image:
            body_params['still_policy'] = 'center_hold_v1'
        else:
            # Earlier caches retained the source FPS while GVHMR emitted 30 Hz.
            body_params['timing_policy'] = VIDEO_TIMING_POLICY
        selected_person = job.get('selected_person')
        role_points = _role_observations(selected_person)
        body_points = (_role_observations(selected_person, for_solver=True)
                       if selected_person and selected_person.get('pose_sampling') else role_points)
        if selected_person:
            if is_image or hands:
                raise ValueError('指定人物仅支持视频身体动作')
            # Every derived cache is isolated by the entire trajectory, not ID alone.
            selected_key = selected_person
            if role_points is not None:
                selected_key = dict(selected_person)
                selected_key['pose_observations'] = hashlib.sha256(role_points.tobytes()).hexdigest()
                if selected_person.get('pose_sampling'):
                    selected_key['body_input_sha256'] = hashlib.sha256(body_points.tobytes()).hexdigest()
            body_params['selected_person'] = cache_key(selected_key)
            pan = selected_person.get('crowd_pan') and not selected_person.get('contact_input')
            body_params['box_timing_policy'] = 'crowd_pan_centres_v1' if pan else 'two_centered_windows_of_five'
        if job.get('retake_shot'):
            # A user-requested fresh take must never overwrite the old pose
            # or silently reopen it from the global body cache.
            body_params['retake_job'] = job['job_id']
        body_dir, body_params, body_record = _body_destination(runtime_root() / 'cache/video', body_params)
        body_key = body_dir.name
        skeleton = body_dir / 'skeleton_motion.npz'
        body_cache = body_dir / 'cache/input/hmr4d_results.pt'
        body_hit = body_record is not None
        if job.get('require_body_cache') and not body_hit:
            raise RuntimeError('验证要求使用已有身体缓存，未启动推理。')
        prepared = source if is_image else body_dir / 'input.mp4'
        media_info = read_json(body_dir / 'media.json', {}) or {}
    measured_tensors = []
    need_evidence = bool(selected_person and role_points is None and job.get('shot_input_key'))
    if not body_hit:
        body_dir.mkdir(parents=True, exist_ok=False)
        with _timed(timings, 'prepare'):
            if is_image:
                prepared = body_dir / ('input' + source.suffix.lower())
                shutil.copy2(source, prepared)
            else:
                progress.emit('prepare', .03, '截取视频并统一时间轴')
                media_info = prepare_video(source, prepared, start, end)
                if selected_person and selected_person.get('contact_input'):
                    from people_group_observations import mask_prepared
                    from people_worker import cancelled
                    progress.emit('prepare', .04, '分离接触人物')
                    media_info['masked_exposures'] = mask_prepared(
                        prepared, selected_person['contact_input'], lambda: cancelled(directory))
                atomic_json(body_dir / 'media.json', media_info)
        with ExitStack() as hooks:
            with _timed(timings, 'check'):
                checks, execution = _configure_body_inference(
                    job, hooks=hooks, capture_pose=measured_tensors.append if need_evidence else None,
                    diagnostic_folder=directory)
                if selected_person:
                    import cv2
                    import torch
                    from person_tracking import validate_boxes
                    from gvhmr.utils.geo.hmr_cam import get_bbx_xys_from_xyxy
                    cap = cv2.VideoCapture(str(prepared))
                    count, width, height = [int(cap.get(k)) for k in (cv2.CAP_PROP_FRAME_COUNT, cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT)]
                    cap.release()
                    if (width,height) != (selected_person['width'],selected_person['height']):
                        raise ValueError('人物轨迹与视频画面尺寸不一致')
                    from people_group_observations import smooth_boxes
                    boxes = validate_boxes(selected_person['boxes'],count,width,height)
                    filtered = smooth_boxes(boxes)
                    if pan:
                        from people_crowd import pan_crops
                        filtered = pan_crops(boxes, filtered, width, height)
                    xyxy = torch.as_tensor(filtered,dtype=torch.float32,device='cpu')
                    cache = body_dir/'cache'/prepared.stem/'preprocess'
                    cache.mkdir(parents=True,exist_ok=True)
                    temporary = cache/'bbx.partial.pt'
                    torch.save({'bbx_xyxy':xyxy,'bbx_xys':get_bbx_xys_from_xyxy(xyxy,base_enlarge=1.2).float()},temporary)
                    temporary.replace(cache/'bbx.pt')
                    if role_points is not None:
                        # The upstream filename is shared by all COCO-17 backends. Preserve the
                        # accepted rectangular crop instead of observing again in its wider HMR crop.
                        temporary = cache/'vitpose.partial.pt'
                        torch.save(torch.from_numpy(body_points), temporary)
                        temporary.replace(cache/'vitpose.pt')
                        execution['pose_source'] = selected_person.get('pose_source','accepted_role_rect_rtmpose')
                    progress.emit('check',.06,'已锁定所选人物')
                else:
                    progress.emit('check', .06, '检查单人全身素材')
                    issue = checks.check_image(prepared) if is_image else checks.check_video(prepared)
                    if issue:
                        raise _content_check_error(issue, is_image=is_image)
            with _timed(timings, 'body'):
                from motion2mixamorig.extractors import get_extractor
                progress.emit('extract', .15, '生成中')
                get_extractor('gvhmr').extract(prepared, skeleton, work_dir=body_dir / 'cache',
                                             device=device, detect_hands=False, verbose=True)
        with _timed(timings, 'body'):
            if not valid_artifact(skeleton, 'skeleton'):
                raise RuntimeError('人体恢复未生成有效骨骼，结果没有进入缓存。')
            if is_image:
                hold_photo_pose(skeleton)
            atomic_json(body_dir / 'execution.json', execution)
            body_record = _commit_body(body_dir, body_params, total_started)
    skeleton_hash = body_record['sha256']
    glb = None
    rig_hit = None
    rig_key = None
    metadata = {}
    if compatibility_glb:
        with _timed(timings, 'glb'):
            rig_params = {'body_key': body_key, 'skeleton_sha256': skeleton_hash,
                          'reference': rig_cache_identity(job, rig),
                          'foot_lock': bool(job.get('foot_lock', True)),
                          'hand_smooth_s': float(job.get('hand_smooth_s', .08)),
                          'pipeline': PIPELINE_VERSION, 'cache_version': GLB_CACHE_VERSION}
            rig_key = cache_key(rig_params)
            output_dir = runtime_root() / 'cache/video-results' / rig_key
            glb = output_dir / 'mixamo_character.glb'
            rig_hit = cache_valid(output_dir, 'glb', glb.name)
            if not rig_hit:
                configure_upstream()
                from motion2mixamorig import checks
                issue = checks.check_rig(rig)
                if issue:
                    raise ValueError(issue)
                from motion2mixamorig.pipeline import run_pipeline
                output_dir.mkdir(parents=True, exist_ok=True)
                progress.emit('retarget', .70, '生成兼容 GLB')
                run_pipeline(None if is_image else prepared, rig,
                             image=source if is_image else None, device=device,
                             skeleton_npz=skeleton, detect_hands=False,
                             hand_smooth_s=rig_params['hand_smooth_s'], output_dir=output_dir,
                             progress=progress, no_preview=True, foot_lock=rig_params['foot_lock'])
                if not valid_artifact(glb, 'glb'):
                    raise RuntimeError('没有生成完整 GLB，结果没有进入缓存。')
                atomic_json(output_dir / 'complete.json', {'sha256': file_hash(glb), 'parameters': rig_params})
            metadata = read_json(output_dir / 'run.json', {}) or {}
            metadata['glb_reference_identity'] = rig_params['reference']
    finger_data = None
    finger_identity = None
    if hands:
        with _timed(timings, 'fingers'):
            finger_data, finger_identity = prepare_fingers(body_dir, body_cache, skeleton, source,
                                                         is_image, progress, job)
    with _timed(timings, 'check'):
        import motion_asset_video
        import motion_asset
        import motion_smplx
        import motion_review
        import motion_filters
        import motion_fingers
        canonical_key = cache_key({'body': body_key, 'skeleton_sha256': skeleton_hash,
                                  'body_rotation_sha256': body_record['body_rotation_sha256'],
                                  'foot_lock': bool(job.get('foot_lock', True)),
                                  'fingers': finger_identity, 'depth_stabilization': depth_options,
                                  'arms_stabilization': arms_options,
                                  'legs': leg_options,
                                  'schema': motion_asset.SCHEMA_VERSION,
                                  'adapter': file_hash(Path(motion_asset_video.__file__)),
                                  'events': file_hash(Path(motion_asset_video.__file__).with_name('motion_events.py')),
                                  'rotation_adapter': file_hash(Path(motion_smplx.__file__)),
                                  'finger_adapter': file_hash(Path(motion_fingers.__file__)) if hands else None,
                                  'review_adapter': file_hash(Path(motion_review.__file__)),
                                  'filter_adapter': file_hash(Path(motion_filters.__file__)),
                                  'depth_adapter': file_hash(Path(motion_depth.__file__)),
                                  'arms_adapter': file_hash(Path(motion_arms.__file__)),
                                  'legs_adapter': file_hash(Path(motion_legs.__file__)),
                                  'storage': file_hash(Path(motion_asset.__file__))})
        review_source = source if is_image else body_dir / 'input.mp4'
        provenance = {'input_sha256': source_hash, 'source_path': str(source),
                      'media': media_info, 'models': model_identity, 'body_key': body_key,
                      'static_camera': static_camera, 'upstream_commit': UPSTREAM_COMMIT}
    with _timed(timings, 'motion'):
        canonical_dir, review_dir, cached_motion = _motion_destination(runtime_root() / 'cache', canonical_key)
    canonical_hit = cached_motion is not None
    if canonical_hit:
        canonical_metadata, canonical_arrays = cached_motion
        if not (review_dir/'review.json').is_file():
            with _timed(timings, 'motion'):
                original_metadata, original_arrays, evidence = motion_smplx.from_cache(body_cache,
                    motion_asset_video.read_skeleton(skeleton), models['smplx']['path'],
                    provenance=provenance, foot_lock=bool(job.get('foot_lock', True)),
                    static_camera=static_camera, static_pose=is_image)
                # Review recovery uses contacts from the cached final pose;
                # re-running only depth on original SMPL-X would use wrong legs.
                evidence = dict(evidence,
                    contact_mask=(canonical_arrays['foot_contacts']==1).reshape(-1,2,2),
                    floor_m=canonical_metadata.get('processing',{}).get('depth_stabilization',{}).get(
                        'floor_m',canonical_metadata.get('processing',{}).get('contacts',{}).get('floor_m')))
            with _timed(timings, 'review'):
                motion_review.write_review_streams(review_source, canonical_arrays, evidence, review_dir)
    else:
        progress.emit('motion', .92, '生成标准动作')
        motion_asset_video.convert_skeleton(skeleton, canonical_dir,
            provenance=provenance, body_cache=body_cache, model_path=models['smplx']['path'],
            foot_lock=bool(job.get('foot_lock', True)), static_camera=static_camera, static_pose=is_image,
            finger_data=finger_data, review_directory=review_dir, video_path=review_source,
            arms_stabilize=arms_options['enabled'],
            leg_source=leg_options['leg_source'], leg_smoothing=leg_options['leg_smoothing'],
            classic_pelvis=leg_options['classic_pelvis'],classic_pelvis_mode=leg_options['classic_pelvis_mode'],
            classic_pelvis_smoothing=leg_options['classic_pelvis_smoothing'],
            depth_stabilize=depth_options['enabled'], depth_cutoff_hz=depth_options['cutoff_hz'], timings=timings)
        with _timed(timings, 'motion'):
            canonical_metadata, canonical_arrays = motion_asset.read_asset(canonical_dir)
    with _timed(timings, 'check'):
        if role_points is not None and selected_person.get('pose_source') == 'vitpose_h_full_frame':
            from previs_source_joints import export_raw
            import torch
            measured=export_raw(body_dir,capture=torch.from_numpy(role_points),capture_source='vitpose_h_full_frame',
                                prefer_capture=bool(selected_person.get('pose_sampling')))
            if measured is not None:metadata['source_joints']=str(measured)
        if need_evidence:
            # Preserve actual detector measurements for Blender without requiring torch there.
            # Remeasure just the tracked crop for older caches missing the detector backup.
            from previs_source_joints import export_raw
            def replay_source(video_path, boxes):
                from gvhmr.utils.preproc.rtmpose import RTMPoseExtractor
                import torch
                import onnxruntime as ort
                if device == 'cuda' and hasattr(ort, 'preload_dlls'):
                    ort.preload_dlls(directory=str(Path(torch.__file__).parent / 'lib'))
                model = runtime_root() / 'models/checkpoints/rtmpose/rtmpose-m.onnx'
                if not model.is_file():
                    raise FileNotFoundError(model)
                detector = RTMPoseExtractor(onnx_model=str(model), device=device, tqdm_leave=False)
                if device == 'cuda' and 'CUDAExecutionProvider' not in detector.pose.session.get_providers():
                    raise RuntimeError('姿态复测未启用 CUDA')
                return detector.extract(video_path, boxes)
            measured = export_raw(body_dir, capture=measured_tensors[0] if measured_tensors else None, replay=replay_source)
            if measured is not None:
                metadata['source_joints'] = str(measured)
        motion_identity = cache_key({'source_sha256': source_hash, 'start_seconds': start,
            'end_seconds': end, 'motion_npz_sha256': canonical_metadata['npz_sha256'],
            'reference_hash': canonical_metadata['reference_hash']})
        count = len(canonical_arrays['timestamps_s'])
        if body_points is not None and selected_person and selected_person.get('pose_sampling'):
            metadata['pose_sampling'] = dict(selected_person['pose_sampling'], backend='gvhmr',
                full_segment=True, continuous_input=len(body_points), inferred_person_frames=0 if body_hit else len(body_points),
                propagated=int(((role_points[:,:,2] == 0).all(1) & (body_points[:,:,2] > 0).any(1)).sum()))
        fps = (canonical_metadata['timing']['fps_num']/canonical_metadata['timing']['fps_den']
               if canonical_metadata['timing'].get('fps_num') else media_info.get('source_fps'))
        metadata.update({'body_cache_hit': body_hit, 'rig_cache_hit': rig_hit,
            'compatibility_glb': compatibility_glb, 'body_key': body_key, 'rig_key': rig_key,
            'skeleton_sha256': skeleton_hash, 'media': media_info,
            'static_pose': is_image, 'source_sha256': source_hash,
            'execution': read_json(body_dir / 'execution.json', {}) or {}, 'upstream_commit': UPSTREAM_COMMIT,
            'motion_asset_cache_hit': canonical_hit, 'motion_processing': canonical_metadata.get('processing', {}),
            'review_source': str(review_source), 'hands': 'mediapipe' if hands else None,
            'fps': fps, 'n_frames': count, 'motion_identity': motion_identity,
            'motion_npz_sha256': canonical_metadata['npz_sha256']})
    timings['total'] = time.monotonic()-total_started
    metadata.update(timings=timings, elapsed_seconds=timings['total'], body_seconds=timings['body'],
                    retarget_seconds=timings['glb'])
    result = {'ok': True, 'state': 'completed', 'stage': 'done', 'message': '动作已生成',
              'glb': str(glb) if glb else None, 'skeleton': str(skeleton), 'source': str(source),
              'motion_asset': str(canonical_dir), 'motion_identity': motion_identity,
              'review_data_path': str(review_dir), 'is_photo': is_image, 'metadata': metadata}
    atomic_json(directory / 'result.json', result)
    cached = body_hit and canonical_hit and (not compatibility_glb or rig_hit)
    atomic_json(directory / 'progress.json', {'state': 'completed', 'stage': 'done',
                'message': '动作已生成（缓存）' if cached else '动作已生成', 'progress': 1})
    return result


def _write_failure(directory, exc, state='failed'):
    result = {'ok': False, 'state': state, 'stage': 'video', 'message': str(exc)}
    issue = runtime_issue(exc) if state == 'failed' else None
    if issue:
        record_device_issue(directory, issue)
        result.update(message=issue['message'], device_issue=issue, detail=str(exc))
    if getattr(exc, 'diagnostic', None):
        result['diagnostic'] = exc.diagnostic
    atomic_json(directory / 'result.json', result)
    atomic_json(directory / 'progress.json', result)


def supervise(job_path):
    """Keep cancellation responsive while torch runs inside a child process."""
    with exclusive_runtime('video'):
        return _supervise_locked(job_path)


def _supervise_locked(job_path):
    directory = Path(job_path).parent
    directory.mkdir(parents=True, exist_ok=True)
    lock = runtime_root() / 'compute.lock'
    lock.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(2):
        try:
            fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            break
        except FileExistsError:
            try:
                pid = int(lock.read_text())
            except (ValueError, OSError):
                pid = 0
            if pid and not process_alive(pid) and attempt == 0:
                lock.unlink(missing_ok=True)
                continue
            raise RuntimeError('另一个 AI 任务正在运行；请等待完成。')
    try:
        os.write(fd, str(os.getpid()).encode())
        os.close(fd)
        with (directory / 'video.log').open('a', encoding='utf-8') as log:
            env = dict(os.environ, PYTHONUTF8='1', PYTHONUNBUFFERED='1', PYTHONDONTWRITEBYTECODE='1')
            child = subprocess.Popen([sys.executable, '-B', str(Path(__file__).resolve()), '--job', str(job_path), '--execute'],
                stdout=log, stderr=subprocess.STDOUT, env=env, cwd=directory,
                creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
            while child.poll() is None:
                if any((directory / n).exists() for n in ('cancel', 'cancel.request')):
                    if os.name == 'nt':
                        subprocess.run(['taskkill', '/PID', str(child.pid), '/T', '/F'],
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                            cwd=directory,
                            creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
                    else:
                        child.terminate()
                    child.wait()
                    _write_failure(directory, '已取消；有效的人体缓存会保留。', 'cancelled')
                    return 2
                time.sleep(.25)
            if child.returncode and not (directory / 'result.json').exists():
                _write_failure(directory, f'动作进程异常结束（{child.returncode}），请查看 video.log。')
            return child.returncode
    finally:
        lock.unlink(missing_ok=True)


def process_alive(pid):
    if os.name == 'nt':
        import ctypes
        kernel = ctypes.windll.kernel32
        kernel.OpenProcess.restype = ctypes.c_void_p
        handle = kernel.OpenProcess(0x1000, False, pid)
        if not handle:
            return ctypes.GetLastError() == 5
        try:
            code = ctypes.c_ulong()
            kernel.GetExitCodeProcess(ctypes.c_void_p(handle), ctypes.byref(code))
            return code.value == 259
        finally:
            kernel.CloseHandle(ctypes.c_void_p(handle))
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--job', required=True)
    parser.add_argument('--execute', action='store_true', help=argparse.SUPPRESS)
    args = parser.parse_args()
    directory = Path(args.job).resolve().parent
    try:
        from version_guard import validate
        validate(read_json(args.job,{}) or {})
        if args.execute:
            with network_policy((read_json(args.job,{}) or {}).get('network_allowed', True)):
                if (read_json(args.job,{}) or {}).get('people_operation'):
                    import people_worker
                    people_worker.run(args.job, sys.modules[__name__])
                else:
                    run(args.job)
            return 0
        return supervise(args.job)
    except Exception as exc:
        _write_failure(directory, exc)
        traceback.print_exc()
        return 1


if __name__ == '__main__':
    raise SystemExit(main())

