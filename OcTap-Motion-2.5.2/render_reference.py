"""Scene-owned video reference, independent of reversible character previews."""
import json
import math
from functools import lru_cache
from pathlib import Path


def _document(value):
    try:
        result = json.loads(value or '{}')
        return result if isinstance(result, dict) else {}
    except (TypeError, ValueError):
        return {}


def _reference(metadata, speed=1., start_frame=1.):
    path = metadata.get('reference_video_path')
    if not isinstance(path, str) or not path.strip():
        return {}
    try:
        start = float(metadata.get('reference_start_seconds', 0.))
        speed, start_frame = float(speed), float(start_frame)
    except (TypeError, ValueError):
        return {}
    if not all(math.isfinite(v) for v in (start, speed, start_frame)) or start < 0 or speed <= 0:
        return {}
    return {'path': path, 'start_seconds': start, 'speed': speed,
            'start_frame': start_frame, 'review_directory': str(metadata.get('review_data_path') or '')}


def _path(value):
    if isinstance(value,str) and value.startswith('//'):
        import bpy
        value=bpy.path.abspath(value)
    return Path(value)


@lru_cache(maxsize=8)
def _file_document(path,stamp,size):
    try:return _document(path.read_text(encoding='utf-8'))
    except (OSError,UnicodeError):return {}


def _read_document(path):
    try:
        stat=path.stat()
        return _file_document(path,stat.st_mtime_ns,stat.st_size)
    except OSError:return {}


@lru_cache(maxsize=8)
def _embedded_reference(raw):
    data=_document(raw)
    return data.get('source'),data.get('fps')


def _previs_reference(scene):
    raw=scene.get('octap_previs_project','')
    source,fps=_embedded_reference(raw) if isinstance(raw,str) else (None,None)
    if not source:
        path=scene.get('octap_previs_result','')
        if path:
            data=_read_document(_path(path))
            source,fps=data.get('source'),data.get('fps')
    if not source:return {}
    # Shot frame zero is placed at Blender frame one. Trimming the export
    # range must not shift that anchor to the first frame being rendered.
    speed=1.
    if isinstance(fps,(float,int)) and fps>0:
        speed=(scene.render.fps/scene.render.fps_base)/fps
    reference=_reference({'reference_video_path':source},speed=speed)
    if reference:reference['previs']=True
    return reference


def review_available(reference):
    directory=reference.get('review_directory')
    if not directory:return False
    root=_path(directory)
    data=_read_document(root/'review.json')
    for key in ('projection','keypoints','source_video'):
        name=data.get(key)
        if not isinstance(name,str) or not name or not (root/name).is_file():return False
    return True


def remember_generated(settings, metadata):
    """Call only after accepting a successful video result, never on selection."""
    if metadata.get('source') != 'video':
        if getattr(settings, 'last_video_reference_json', ''):
            return
        # Preserve the pre-upgrade video before a successful photo replaces
        # generated_metadata_json. A photo itself cannot become a reference.
        metadata = _document(getattr(settings, 'generated_metadata_json', ''))
    if metadata.get('source') != 'video' or not _reference(metadata):
        return
    settings.last_video_reference_json = json.dumps(metadata, ensure_ascii=False)


def bind_replacement(settings, context):
    reference=_recorded_reference(settings)
    settings.render_reference_original=reference.get('path','') if settings.render_reference_override else ''


def resolve(settings):
    """Explicit preview reference wins; otherwise use the last successful video.

    File existence is checked at render submission. A missing explicit source
    must fail visibly, never silently compare against a different video.
    """
    reference=_recorded_reference(settings)
    override=getattr(settings,'render_reference_override','')
    if reference and override and reference['path']==getattr(settings,'render_reference_original',''):
        reference=dict(reference,path=override)
    return reference


def _recorded_reference(settings):
    scene=getattr(settings,'id_data',None)
    if scene is not None and (scene.get('octap_previs_project') or scene.get('octap_previs_result')):
        return _previs_reference(scene)
    if getattr(settings, 'reference_video_path', ''):
        return _reference({'reference_video_path': settings.reference_video_path,
                           'reference_start_seconds': settings.reference_start_seconds,
                           'review_data_path': settings.review_data_path},
                          settings.reference_speed, settings.reference_start_frame)
    metadata = _document(getattr(settings, 'last_video_reference_json', ''))
    if metadata.get('source') != 'video' or not _reference(metadata):
        # Existing 0.2.18 scenes already retain this successful result; read it
        # without changing source attribution on unrelated Actions.
        metadata = _document(getattr(settings, 'generated_metadata_json', ''))
    if metadata.get('source') != 'video':
        return {}
    reference = _reference(metadata)
    if reference:
        reference['fallback'] = True
    return reference
