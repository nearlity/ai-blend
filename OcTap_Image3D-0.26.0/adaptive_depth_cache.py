"""Reuse immutable depth/normal assets only after a fresh request capture."""
import hashlib
from pathlib import Path


def _same_input(current, previous):
    identity, old_identity = current.get('identity') or {}, previous.get('identity') or {}
    # A new request still owns its target, epoch and geometry. Historical jobs
    # from another project session are never resumed or applied.
    for key in ('project_session_id', 'source_hash', 'input_hash', 'inference_params_hash'):
        if not identity.get(key) or identity[key] != old_identity.get(key):
            return False
    for key in ('backend', 'runtime_root', 'expected_model', 'params', 'image_fingerprint'):
        if current.get(key) != previous.get(key):
            return False
    request, old_request = current.get('auto_request') or {}, previous.get('auto_request') or {}
    return all(request.get(key) == old_request.get(key)
               for key in ('image_size', 'crop_pixels', 'input_size', 'input_format'))


def valid_depth_normal_asset(job):
    """Check the complete numeric asset and normal bytes without loading images."""
    from .adapters.depth import read_depth_asset
    result = job.get('result') or {}
    manifest = Path(result['manifest_absolute_path'])
    if manifest.is_symlink() or not manifest.resolve().is_relative_to(Path(job['directory']).resolve()):
        return False
    if not manifest.is_file() or not 0 < manifest.stat().st_size <= 1024 * 1024:
        return False
    data = manifest.read_bytes()
    if len(data) != result.get('manifest_bytes') or hashlib.sha256(data).hexdigest() != result.get('manifest_sha256'):
        return False
    field, metadata = read_depth_asset(manifest)
    if (field.width, field.height) != tuple(job['auto_request']['input_size']):
        return False
    model = job['expected_model']
    if (metadata.get('model_id'), metadata.get('model_revision')) != (model['id'], model['revision']):
        return False
    normal = metadata.get('normal_map')
    if not isinstance(normal, dict) or normal.get('file') != 'normal.png':
        return False
    path = manifest.parent / 'normal.png'
    return (path.is_file() and not path.is_symlink()
            and hashlib.sha256(path.read_bytes()).hexdigest() == normal.get('sha256'))


def reuse_depth_result(current, candidates):
    """Return a matching cache record; corrupt/missing caches quietly miss."""
    if current.get('operation') != 'depth' or current.get('status') != 'QUEUED':
        return None
    for previous in reversed(list(candidates)):
        if (previous is current or previous.get('operation') != 'depth'
                or previous.get('status') != 'SUCCEEDED' or not _same_input(current, previous)):
            continue
        try:
            if valid_depth_normal_asset(previous):
                return previous
        except (OSError, ValueError, TypeError, KeyError):
            continue
    return None


def materialize_depth_result(current, previous):
    """Give a fresh task its own verified asset, preserving the result hashes."""
    if (current.get('status') != 'QUEUED' or not _same_input(current, previous)
            or not valid_depth_normal_asset(previous)):
        raise ValueError('缓存深度已失效')
    directory = Path(current['directory']).resolve()
    target = directory / 'cached-depth'
    source = Path(previous['result']['manifest_absolute_path'])
    # Never overwrite a task directory or any existing asset. Only this freshly
    # created child belongs to the copy attempt and is eligible for cleanup.
    target.mkdir()
    created = []
    try:
        files = [('manifest.json', source)]
        files.extend((name, source.parent / name) for name in ('depth.f32', 'valid.u8', 'normal.png'))
        if (source.parent / 'raw_z.f32').is_file():
            files.append(('raw_z.f32', source.parent / 'raw_z.f32'))
        for name, path in files:
            if path.is_symlink():
                raise ValueError('缓存资产不能使用符号链接')
            destination = target / name
            with destination.open('xb') as stream:
                created.append(destination)
                stream.write(path.read_bytes())
        manifest = target / 'manifest.json'
        result = dict(previous['result'], manifest_absolute_path=str(manifest),
                      manifest_relative_path=manifest.relative_to(directory.parent).as_posix())
        # Re-read the copy: corruption or changes during copying must fall back
        # to ordinary inference, before the result becomes READY_TO_IMPORT.
        if not valid_depth_normal_asset(dict(current, result=result)):
            raise ValueError('缓存深度复制校验失败')
        return result
    except Exception:
        for path in reversed(created):
            path.unlink(missing_ok=True)
        target.rmdir()
        raise
