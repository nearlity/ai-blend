"""Small location pointer and bounded paths for movable task data."""
import json
import os
from pathlib import Path
import uuid

MIGRATING = False
INSTALLING = False

try:
    from .mesh_asset import no_links, json_file
except ImportError:
    from mesh_asset import no_links, json_file


def legacy_root():
    return Path(os.environ.get('LOCALAPPDATA', Path.home())) / 'ImageSceneBuilder'


def pointer_path():
    return legacy_root() / 'data-location.json'


def data_root():
    override = os.environ.get('ISB_DATA_DIR')
    if override:
        return no_links(Path(override).absolute())
    pointer = pointer_path()
    if pointer.exists():
        state = json_file(pointer, limit=16384)
        if state.get('schema') != 1 or not isinstance(state.get('root'), str):
            raise ValueError('任务目录记录无效')
        if not Path(state['root']).is_absolute():
            raise ValueError('任务目录需要绝对路径')
        root = no_links(Path(state['root']))
        if not root.is_dir():
            raise ValueError('任务目录不可用，请连接磁盘或选择目录')
        marker = json_file(root / '.isb-data.json', limit=16384)
        if (marker.get('schema') != 1 or not isinstance(marker.get('root_id'), str)
                or str(uuid.UUID(marker['root_id'])) != marker['root_id']
                or marker['root_id'] != state.get('root_id')):
            raise ValueError('任务目录身份不匹配')
        return root
    return no_links(legacy_root().absolute())


def subdirectory(name, create=True):
    if name not in {'tasks', 'inputs', 'logs', 'prepare-diagnostics', 'temp', 'cache'}:
        raise ValueError('未知任务数据分类')
    root = no_links(data_root() / name)
    if create:
        root.mkdir(parents=True, exist_ok=True)
    return root


def atomic_json(path, value):
    path = no_links(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.' + uuid.uuid4().hex + '.part')
    try:
        with temporary.open('x', encoding='utf-8') as stream:
            json.dump(value, stream, ensure_ascii=False, allow_nan=False)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def initialize(root):
    root = no_links(Path(root).absolute())
    root.mkdir(parents=True, exist_ok=True)
    marker = root / '.isb-data.json'
    if marker.exists():
        state = json_file(marker, limit=16384)
        if state.get('schema') != 1 or str(uuid.UUID(state.get('root_id', ''))) != state['root_id']:
            raise ValueError('任务目录标记无效')
    else:
        state = dict(schema=1, root_id=str(uuid.uuid4()))
        atomic_json(marker, state)
    return state


def resolve_saved(path):
    """Translate saved absolute references only through verified root aliases."""
    path=no_links(Path(path).absolute())
    root=data_root()
    marker=root/'.isb-data.json'
    if not marker.exists():return path
    state=json_file(marker,limit=16384)
    aliases=state.get('previous_roots',[])
    if not isinstance(aliases,list) or len(aliases)>32:raise ValueError('迁移路径记录无效')
    for previous in aliases:
        if not isinstance(previous,str) or not Path(previous).is_absolute():raise ValueError('迁移来源路径无效')
        old=no_links(Path(previous))
        if path.is_relative_to(old):
            relative=path.relative_to(old)
            if not relative.parts or relative.parts[0] not in {'tasks','inputs','logs','prepare-diagnostics'}:
                return path
            target=no_links(root/relative)
            if not target.is_file():raise ValueError('迁移后的任务文件缺失')
            return target
    return path


def require_available():
    if MIGRATING:raise ValueError('任务数据正在迁移，请稍后再试')
    if INSTALLING:raise ValueError('AI 安装进行中，请稍后再试')
