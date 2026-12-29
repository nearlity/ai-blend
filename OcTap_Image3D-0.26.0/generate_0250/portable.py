"""Relocate only our marked resource pack when the user chooses its folder."""
import json
import os
from pathlib import Path
import re

def _encoder_refs(root):
    """Early packs wrote a newline that Hub treats as part of the revision."""
    changes=[]
    for name in ('models--facebook--dinov2-large','models--openai--clip-vit-large-patch14'):
        repo=root/'hf-cache'/name
        ref=repo/'refs/main'
        if not ref.is_file():continue
        if not ref.resolve().is_relative_to(root):raise ValueError('编码器索引链接到其他目录')
        value=ref.read_text(encoding='utf8')
        revision=value.strip()
        snapshot=repo/'snapshots'/revision
        if (not re.fullmatch('[0-9a-f]{40}',revision) or
                not snapshot.resolve().is_relative_to(root) or
                not (snapshot/'config.json').is_file()):
            raise ValueError('资源包编码器索引无效：'+name)
        if value!=revision:changes.append((ref,revision))
    return changes

def connect(root):
    root=Path(root).resolve()
    marker=root/'relocation.json'
    environments=('env','env_hy','env_hi3d','env_klein')
    components=(root/'components-installed.json').is_file()
    if components:
        from ..runtime import resource_components
        resource_components.verify_root(root)
        catalog,_=resource_components.load(root/resource_components.CATALOG)
        groups=set(resource_components.installed_groups(root))
        environments=tuple(name for name,owners in catalog['env_groups'].items() if groups.intersection(owners))
    # Accept our extracted archive as well as a previously relocated pack.
    # Arbitrary existing installations are never rewritten.
    if not components and marker.is_file():
        previous=json.loads(marker.read_text(encoding='utf8'))
        if previous.get('status')!='PASS' or len(previous.get('updated',[]))!=4:
            raise ValueError('资源目录的迁移记录无效')
    elif not components:
        manifest=root/'resource-manifest.json'
        if not manifest.is_file():return
        package=json.loads(manifest.read_text(encoding='utf8'))
        names={item['path'] for item in package.get('files',[])}
        required={'relocate_resources.py','INSTALLED','INSTALLED_HY','INSTALLED_HI3D','INSTALLED_KLEIN'}
        required.update(name+'/pyvenv.cfg' for name in ('env','env_hy','env_hi3d','env_klein'))
        if package.get('schema')!=1 or not required.issubset(names):
            raise ValueError('资源包清单不完整')
    changes=[]
    for name in environments:
        cfg=root/name/'pyvenv.cfg'
        assert cfg.resolve().is_relative_to(root),'资源配置链接到其他目录'
        value=cfg.read_text(encoding='utf8')
        home=next(line.split('=',1)[1].strip() for line in value.splitlines() if line.startswith('home ='))
        base=home.replace('\\','/').rstrip('/').rsplit('/',1)[-1]
        target=root/'python'/base
        if not (target/'python.exe').is_file():raise ValueError('资源包缺少 Python：'+str(target))
        new='\n'.join('home = '+str(target) if line.startswith('home =') else line for line in value.splitlines())+'\n'
        changes.append((cfg,new))
    refs=_encoder_refs(root)
    for cfg,value in changes+refs:
        temporary=cfg.with_suffix('.cfg.tmp')
        temporary.write_text(value,encoding='utf8')
        os.replace(temporary,cfg)
    marker.write_text(json.dumps(dict(status='PASS',root=str(root),updated=[str(cfg.relative_to(root)) for cfg,_ in changes],
        normalized_encoder_refs=[str(ref.relative_to(root)) for ref,_ in refs]),indent=2),encoding='utf8')
