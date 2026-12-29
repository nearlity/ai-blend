"""Resolve local starter characters and reuse their existing scene instances.

FBX assets live outside the extension. Importing does not select a target,
replace an Action, or save preferences; the host operator handles selection.
"""
from pathlib import Path
import os

try:
    from .storage import data_root, file_hash, read_json
except ImportError:
    from storage import data_root, file_hash, read_json


CHARACTERS = {'BASE_1': '基础 1', 'BASE_2': '基础 2', 'X_BOT': 'X Bot', 'Y_BOT': 'Y Bot', 'REFERENCE': '参考小人', 'CLASSIC': '经典小人', 'RIGIFY':'Rigify 白模角色'}
CHARACTER_ID_PROPERTY = 'octap_default_character_id'


def config_path():
    configured = os.environ.get('OCTAP_MOTION_LIBRARY') or (read_json(data_root()/'settings.json',{}) or {}).get('library_path')
    if configured:
        managed = Path(configured).expanduser()/'.octap/characters.json'
        if managed.is_file():
            return managed
    return data_root()/'default-characters.json'


def _character_id(character_id):
    if character_id not in CHARACTERS:
        raise ValueError('未知默认角色')
    return character_id


def resolve(character_id, *, registry_path=None):
    """Return a verified local FBX record; do not search the download folder."""
    character_id = _character_id(character_id)
    if character_id=='RIGIFY':
        from .previs_rigify_stock import asset_path
        path=asset_path()
        return dict(id=character_id,title=CHARACTERS[character_id],format='RIGIFY',path=str(path),sha256=file_hash(path))
    if character_id in {'REFERENCE','CLASSIC'}:
        from .previs_characters import block_path
        path=block_path(character_id)
        return dict(id=character_id,title=CHARACTERS[character_id],format='BLOCK',path=str(path),sha256=file_hash(path))
    if character_id in {'BASE_1', 'BASE_2'}:
        from .base_bodies import resource_record
        return resource_record(character_id)
    registry_file = Path(registry_path or config_path())
    registry = read_json(registry_file, {})
    if not isinstance(registry, dict) or registry.get('schema_version') != 1:
        raise ValueError('默认角色尚未配置')
    entries = registry.get('characters', {})
    record = entries.get(character_id) if isinstance(entries, dict) else None
    if not isinstance(record, dict) or not isinstance(record.get('path'), str):
        raise ValueError(f'{CHARACTERS[character_id]} 尚未配置')
    path = Path(record['path']).expanduser()
    if not path.is_absolute() and registry_file.name == 'characters.json' and registry_file.parent.name == '.octap':
        from .library_portability import inside
        path = inside(registry_file.parent.parent, record['path'])
    if not path.is_absolute() or path.suffix.lower() != '.fbx' or not path.is_file():
        raise ValueError(f'{CHARACTERS[character_id]} 文件不可用')
    expected = record.get('sha256', '')
    if not isinstance(expected, str) or len(expected) != 64 or any(c not in '0123456789abcdefABCDEF' for c in expected):
        raise ValueError(f'{CHARACTERS[character_id]} 缺少校验记录')
    if file_hash(path) != expected.lower():
        raise ValueError(f'{CHARACTERS[character_id]} 文件已改变，请重新登记')
    return {'id': character_id, 'title': CHARACTERS[character_id],
            'path': str(path.resolve()), 'sha256': expected.lower()}


def find_existing(scene, character_id, *, preferred=None):
    """Use only current-scene, explicitly marked rigs; names are not identity."""
    character_id = _character_id(character_id)
    objects = list(scene.objects)

    def matches(obj):
        return obj.type == 'ARMATURE' and obj.get(CHARACTER_ID_PROPERTY) == character_id

    if preferred is not None and any(obj is preferred for obj in objects) and matches(preferred):
        return preferred
    return next((obj for obj in objects if matches(obj)), None)


def import_record(context, record, *, importer=None):
    if record.get('format')=='RIGIFY':
        from .previs_rigify_stock import load
        return load(context)
    if record.get('format')=='BLOCK':
        from .previs_characters import create
        return create(context,'BLOCK','BASE_1','2',preset=record['id'])
    if record.get('format') == 'NATIVE_BODY':
        from .base_bodies import create
        return create(context, record['id'])
    if importer is None:
        from .motion import import_character
        result = import_character(context, record['path'], image_search=False)
        from mathutils import Matrix
        from .base_bodies import starter_height
        import numpy as np
        objects = result['objects']
        context.view_layer.update()
        bounds = [(o.matrix_world @ v.co).z for o in objects if o.type=='MESH' for v in o.data.vertices]
        height = np.ptp(bounds) if bounds else 0.
        if height > 1e-6:
            scale = Matrix.Scale(starter_height()/height, 4)
            for obj in objects:
                if obj.parent not in objects:obj.matrix_world = scale @ obj.matrix_world
            context.view_layer.update()
        return result
    return importer(context, record['path'], image_search=False)


def load_or_reuse(context, character_id, *, importer=None, registry_path=None):
    """Return an existing marked rig or import once using the ordinary importer.

    Existing scene rigs remain usable even if the external FBX has moved. Their
    names, animation, visibility and current preview are left untouched.
    """
    character_id = _character_id(character_id)
    settings = getattr(context.scene, 'octap_motion', None)
    existing = find_existing(context.scene, character_id, preferred=getattr(settings, 'target', None))
    if existing is not None:
        return {'armature': existing, 'objects': [existing], 'reused': True,
                'character': {'id': character_id, 'title': CHARACTERS[character_id]}}
    record = resolve(character_id, registry_path=registry_path)
    imported = import_record(context, record, importer=importer)
    armature = imported.get('armature')
    if armature is None or armature.type != 'ARMATURE':
        raise ValueError(f'{record["title"]} 未包含角色骨架')
    armature[CHARACTER_ID_PROPERTY] = character_id
    armature['octap_default_character_sha256'] = record['sha256']
    if importer is None and character_id in {'BASE_1','BASE_2','X_BOT','Y_BOT'}:
        from .previs_cast import mapping
        from .previs_widgets import attach
        attach(armature, mapping(armature))
    registry_file=Path(registry_path or config_path())
    if record.get('format') not in {'NATIVE_BODY','BLOCK','RIGIFY'} and registry_file.parent.name=='.octap':
        manifest=read_json(registry_file.parent/'library.json',{}) or {}
        if manifest.get('id'):
            armature['octap_library_character_id']=character_id
            armature['octap_library_manifest_id']=manifest['id']
            armature['octap_library_character_sha256']=record['sha256']
    armature.name = record['title']
    return dict(imported, reused=False, character=record)
