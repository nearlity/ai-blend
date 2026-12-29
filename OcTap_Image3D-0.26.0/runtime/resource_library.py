"""One local folder entry for prepared runtimes; metadata checks before binding."""
import json
import importlib
from pathlib import Path

FIELDS = dict(base='runtime_root', pro='pro_runtime_root', triposr='gen_runtime_root',
    generate='engine_dir',
    hunyuan='hunyuan_runtime_root', paint='paint_runtime_root', paint21='paint21_runtime_root',
    pixal='pixal_runtime_root', encoder='pixal_encoder_root', hi3d='hi3d_runtime_root',
    trellis2='trellis2_runtime_root', flux='flux_runtime_root')
LABELS = dict(paint21='Hunyuan 贴图', pixal='Pixal3D', encoder='Pixal3D 贴图编码器',
    hi3d='Hi3D 模型细化', trellis2='TRELLIS.2', flux='贴图增强')


def _module(name):
    return importlib.import_module('.'+name,__package__) if __package__ else importlib.import_module(name)


def verify(feature, root):
    if feature=='generate':
        return _module('generate_bundle').verify_root(root)
    paint_runtime=_module('paint_runtime')
    if feature=='base':
        prepare=_module('prepare')
        prepare.verify_runtime(root)
        return
    if feature in ('base','pro','triposr','hunyuan'):
        module=_module(dict(pro='moge3_prepare',triposr='gen_prepare',hunyuan='hunyuan_prepare')[feature])
        status=module.metadata_status(root)
        if not status['depth']['installed']:
            raise ValueError('；'.join(status['depth'].get('issues',[])) or '资源未就绪')
    elif feature=='pixal':
        pixal_prepare=_module('pixal_prepare')
        pixal_prepare.verify_runtime(root,metadata_only=True)
    elif feature=='trellis2':
        trellis2_prepare=_module('trellis2_prepare')
        trellis2_prepare.verify_runtime(root,metadata_only=True)
    elif feature=='flux':
        flux_runtime=_module('flux_runtime')
        flux_runtime.verify(root)
    elif feature=='hi3d':
        hi3d_runtime=_module('hi3d_runtime')
        hi3d_runtime.verify(root)
    else:
        catalog,section=dict(paint=('paint_catalog.json','files'),paint21=('paint21_catalog.json','files'),
            encoder=('pixal_texture_catalog.json','encoder'))[feature]
        paint_runtime.verify(root,catalog_name=catalog,section=section)


def _relocate_cutout(selections):
    """An explicit reconnect may repair only our owned portable Base/Pro venvs."""
    no_links=_module('mesh_asset').no_links
    records=_module('runtime_locations')
    changes=[]
    for feature in ('base','pro'):
        if feature not in selections:continue
        root=Path(selections[feature])
        if records.identify(root)!=feature:raise ValueError('Cutout 运行环境标记不匹配')
        cfg=no_links(root/'venv/pyvenv.cfg')
        if cfg.stat().st_size>65536:raise ValueError('Cutout Python 配置过大')
        python=root/(_module('base_python').specification()['python'] if feature=='base' else 'python/tools/python.exe')
        if not no_links(python).is_file():raise ValueError('Cutout 资源缺少包内 Python')
        value=cfg.read_text(encoding='utf8')
        if not any(line.startswith('home =') for line in value.splitlines()):raise ValueError('Cutout Python 配置无效')
        changes.append((cfg,'\n'.join('home = '+str(python.parent) if line.startswith('home =') else line
                                    for line in value.splitlines())+'\n'))
    for cfg,value in changes:
        if cfg.read_text(encoding='utf8')!=value:
            temporary=cfg.with_suffix('.cfg.tmp');temporary.write_text(value,encoding='utf8');temporary.replace(cfg)


def read(folder, *, relocate=False):
    """None means legacy directory/archive selection, not a malformed library."""
    no_links=_module('mesh_asset').no_links
    root=no_links(Path(folder).absolute())
    path=root/'octap-resources.json'
    if not path.is_file():return None
    if path.stat().st_size>65536:raise ValueError('资源索引过大')
    data=json.loads(path.read_text(encoding='utf8'))
    if data.get('version')!=1 or not isinstance(data.get('roots'),dict) or not data['roots']:
        raise ValueError('AI 资源总目录索引无效')
    if set(data['roots'])-set(FIELDS):raise ValueError('AI 资源索引包含未知功能')
    result={}
    for key,value in data['roots'].items():
        relative=Path(value)
        if relative.is_absolute() or relative.drive or '..' in relative.parts:raise ValueError('资源必须位于所选总文件夹内')
        target=no_links(root/relative)
        if not target.is_relative_to(root):raise ValueError('资源超出所选总文件夹')
        result[key]=str(target)
    if relocate:_relocate_cutout(result)
    for key,target in result.items():verify(key,target)
    return result


def write_index(folder, selections):
    """Publish relative paths only; no dependency on the developer's drives."""
    no_links=_module('mesh_asset').no_links
    root=no_links(Path(folder).absolute())
    path=no_links(root/'octap-resources.json')
    current={}
    if path.exists():
        value=json.loads(path.read_text(encoding='utf8'))
        if value.get('version')!=1:raise ValueError('已有资源索引格式无效')
        current.update(value['roots'])
    for key,value in selections.items():
        target=no_links(Path(value).absolute())
        # Reused external resources stay connected but cannot make a portable index.
        if target.is_relative_to(root):current[key]=target.relative_to(root).as_posix()
    if current:
        _module('data_paths').atomic_json(path,dict(version=1,roots=current))
