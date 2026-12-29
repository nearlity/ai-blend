"""Resolve an applied previs independently of its disposable worker directory."""
from functools import lru_cache
import json
import os
from pathlib import Path
import re
import shutil
import tempfile

if __package__:
    from .storage import data_root, file_hash, read_json
else:
    from storage import data_root, file_hash, read_json


VIDEO = frozenset(('.mp4','.mov','.mkv','.avi','.webm','.m4v'))
PROJECT = 'octap_previs_project'


@lru_cache(maxsize=64)
def _digest(path, size, modified, created, inode):
    return file_hash(path)


def matches(path, digest):
    if not isinstance(digest,str) or not re.fullmatch('[a-f0-9]{64}',digest):
        return False
    try:
        path=Path(path)
        if not path.is_file() or path.suffix.lower() not in VIDEO:
            return False
        info=path.stat()
        return _digest(path,info.st_size,info.st_mtime_ns,info.st_ctime_ns,info.st_ino)==digest
    except (ValueError,OSError):
        return False


def _backup(digest, suffix):
    if (isinstance(digest,str) and re.fullmatch('[a-f0-9]{64}',digest)
            and suffix.lower() in VIDEO):
        return data_root()/'previs-media'/digest[:2]/(digest+suffix.lower())


def retain(source, digest):
    """Called only by a newly finished worker. Never copy paths from an opened .blend."""
    source=Path(source)
    dest=_backup(digest,source.suffix)
    if dest is None:
        return
    if dest.is_file() and matches(dest,digest):
        return dest
    dest.parent.mkdir(parents=True,exist_ok=True)
    # A low disk or read-only cache must never invalidate an already generated take.
    if shutil.disk_usage(dest.parent).free < source.stat().st_size + 2*1024**3:
        return
    with tempfile.NamedTemporaryFile(dir=dest.parent,suffix='.part',delete=False) as stream:
        tmp=Path(stream.name)
    try:
        shutil.copyfile(source,tmp)
        if file_hash(tmp)==digest:
            os.replace(tmp,dest)
            return dest
    finally:
        tmp.unlink(missing_ok=True)


def absolute(name):
    import bpy
    return Path(bpy.path.abspath(str(name))).resolve()


def document(scene):
    try:
        value=json.loads(scene.get(PROJECT,'{}'))
    except (ValueError,TypeError):
        return {}
    return value if isinstance(value,dict) else {}


def locate(record, current, directory):
    """A moved or renamed video must match the saved content, never just its basename."""
    saved=record.get('source')
    token=record.get('source_sha256')
    if not isinstance(saved,str) or not saved or not token:
        return
    old=absolute(saved)
    if current:
        selected=absolute(current)
        if matches(selected,token):
            return current
        # A deliberate new input takes priority. Blender may also have remapped
        # a missing relative path on Save As; try the original in that case.
        if selected!=old and selected.is_file():
            return
    if matches(old,token):
        return saved
    if directory:
        nearby=Path(directory)/old.name
        if matches(nearby,token):
            return str(nearby)
    backup=_backup(token,old.suffix)
    if backup is not None and matches(backup,token):
        return str(backup)


def link(scene, record, name):
    """Persist a verified new path in the scene and the embedded shot sheet."""
    old=record['source']
    settings=scene.octap_motion
    if name!=old:
        record=dict(record,source=name)
        scene[PROJECT]=json.dumps(record,ensure_ascii=False,separators=(',',':'))
        if getattr(settings,'render_reference_original','')==old:
            settings.render_reference_original=name
    if settings.video_path!=name:
        settings.video_path=name
    owner=scene.octap_motion_shots.original_scene
    if (owner and not owner.library and owner.octap_motion_shots.applied_scene==scene
            and owner.octap_motion.video_path==old and not owner.octap_motion.busy and name!=old):
        owner.octap_motion.video_path=name
    from . import previs_reference_view
    previs_reference_view.invalidate(scene)


def reconnect(scene, path=None):
    import bpy
    record=document(scene)
    if not isinstance(record.get('source'),str) or not record['source'] or not record.get('shots') or scene.library:
        return False
    try:
        if path:
            if not matches(path,record.get('source_sha256')):
                return False
            name=str(path)
        else:
            name=locate(record,scene.octap_motion.video_path,
                        Path(bpy.data.filepath).parent if bpy.data.filepath else None)
        if not name:
            return False
        link(scene,record,name)
        return True
    except (OSError,RuntimeError,ValueError,TypeError):
        return False


def owner_options(scene):
    from . import previs_cast
    value=scene.octap_motion_shots
    signature=previs_cast.signature(value)
    scaled=(value.motion_mode=='SIMPLIFIED' and not signature[0] and value.height_scaling)
    model=value.standard_model if value.motion_mode=='STANDARD' else value.block_model
    return (value.motion_mode,model,value.people_focus,value.include_blockout,signature,
            value.enhanced_blockout,value.fast_mode,scaled,getattr(scene.octap_motion,'pose_sampling','DEDUP'),
            getattr(value,'held_prop_mode','AUTO'))


def result_options(data):
    from . import previs_project
    profile=data.get('motion_profile','STANDARD')
    model=data.get('character_model','Y_BOT') if profile=='STANDARD' else data.get('block_model','CLASSIC')
    signature=data.get('cast_signature',['',[]])
    scaled=(profile=='SIMPLIFIED' and not signature[0] and bool(data.get('height_scaling',False)))
    return (profile,model,data.get('people_focus','KEY'),data.get('include_blockout',bool(data.get('blockout'))),
            signature,data.get('enhanced_blockout',True),bool(data.get('fast_mode')),scaled,
            data.get('pose_sampling','DEDUP'),previs_project.cached_prop_mode(data))


def saved_take(scene, manifest=None):
    """A live authored scene is the result even if its previous worker files are gone."""
    from . import previs_project
    value=scene.octap_motion_shots
    take=getattr(value,'applied_scene',None)
    if (not take or take==scene or take.octap_motion_shots.original_scene!=scene
            or take.get('octap_previs_transaction') or take.get('octap_previs_replacement')
            or not scene.octap_motion.video_path):
        return
    if value.previs_result and take.get('octap_previs_result') and value.previs_result!=take['octap_previs_result']:
        return
    info=previs_project.load(take)
    if not info:
        return
    options=info.get('generation_options')
    if not options:
        # Migration for a saved take whose JSON predates embedded settings.
        # No guessing for old files without enough generation evidence.
        result=take.get('octap_previs_result','')
        data=read_json(absolute(result),{}) if result else {}
        if (not data or not info.get('source_sha256') or data.get('source_sha256')!=info['source_sha256']
                or not data.get('motion_profile')):
            return
        options=result_options(data)
    if tuple(options)!=owner_options(scene):
        return
    if manifest and manifest[1]!=tuple((q['first'],q['end']) for q in info['shots']):
        return
    path=absolute(scene.octap_motion.video_path)
    if path.is_file():
        if not matches(path,info.get('source_sha256')):
            return
    elif not info.get('source') or path!=absolute(info['source']):
        return
    return take


def _bound_files(cached, source):
    """Keep the old job immutable on relink, including its manual cut sheet."""
    import hashlib
    from .storage import atomic_json
    result=Path(cached['previs_result'])
    sheet=Path(cached['shot_manifest'])
    data=read_json(result,{})
    raw=read_json(sheet,{})
    if not data.get('source') or not raw.get('source') or not matches(source,data.get('source_sha256')):
        return
    if absolute(data['source'])==source and absolute(raw['source'])==source:
        return result,sheet
    evidence=result.parent/'cast-evidence.json'
    companion=evidence.is_file() and evidence.resolve()==evidence
    signature=hashlib.sha256(os.fsencode(str(source))+file_hash(sheet).encode()+file_hash(result).encode()
                             +(file_hash(evidence).encode() if companion else b'')).hexdigest()
    folder=data_root()/'previs-links'/signature
    folder.mkdir(parents=True,exist_ok=True)
    sheet=folder/'shots.json'
    result=folder/'previs.json'
    if companion:
        atomic_json(folder/evidence.name,read_json(evidence))
    atomic_json(sheet,dict(raw,source=str(source)))
    atomic_json(result,dict(data,source=str(source),raw_shots=str(sheet)))
    return result,sheet


def adopt(scene, source):
    """Run only for an explicit open/generate request, never a draw callback."""
    from . import my_characters, previs_result_cache, shot_timeline
    settings=scene.octap_motion_shots
    if (scene.octap_motion.busy or scene.get('octap_previs_transaction')
            or settings.preview or not settings.recognize_shots or my_characters.pending(settings)):
        return False
    try:
        cached=previs_result_cache.find(scene,source)
        if not cached:
            return False
        files=_bound_files(cached,source)
        if not files:
            return False
        result,sheet=files
        signature=shot_timeline._metadata(str(result),'previs')
        manifest=shot_timeline._metadata(str(sheet),'manifest')
        if not manifest or not signature or signature[:2]!=manifest[:2] or signature[2]!=owner_options(scene):
            return False
        key=shot_timeline.input_key(scene)
        current=shot_timeline._current_manifest(scene,key)
        if current and current[:2]!=manifest[:2]:
            return False
    except (OSError,ValueError,KeyError,TypeError,RuntimeError):
        return False
    if not current:
        settings.manifest=str(sheet)
        settings.input_key=key
        settings.selected=0
    settings.previs_result=str(result)
    settings.previs_key=key
    settings.previs_job_id=Path(cached['folder']).name
    scene.octap_motion.status='已找回预演，可直接打开'
    return True
