"""Resumable copy/verify/switch for task data; old files are never removed."""
import hashlib
import os
from pathlib import Path
import shutil
import time
import uuid

try:
    from . import data_paths
    from .mesh_asset import no_links, json_file
except ImportError:
    import data_paths
    from mesh_asset import no_links, json_file

CATEGORIES=('tasks','inputs','logs','prepare-diagnostics')


def _inventory(root):
    for category in CATEGORIES:
        directory=no_links(root/category)
        if not directory.exists():continue
        pending=[directory]
        while pending:
            current=no_links(pending.pop())
            with os.scandir(current) as entries:
                for entry in entries:
                    path=no_links(entry.path)
                    if entry.is_dir(follow_symlinks=False):pending.append(path)
                    elif entry.is_file(follow_symlinks=False):
                        info=path.stat()
                        yield path,info.st_size,info.st_mtime_ns
                    else:raise ValueError('任务目录包含特殊文件')


def steps(source, destination, *, pointer=None, cancel=lambda:False, boundary=lambda name:None):
    """Yield bounded I/O work so the host can keep a visible cancel button."""
    source=no_links(Path(source).absolute());destination=no_links(Path(destination).absolute())
    if source==destination or source.is_relative_to(destination) or destination.is_relative_to(source):
        raise ValueError('新旧任务目录不能重叠')
    if not source.is_dir():raise ValueError('原任务目录不存在')
    destination.mkdir(parents=True,exist_ok=True)
    state_path=destination/'.isb-migration.json'
    if state_path.exists():
        state=json_file(state_path,limit=16384)
        if state.get('source')!=str(source) or state.get('schema')!=1:
            raise ValueError('目标目录属于另一次迁移')
        if state.get('status')=='COMPLETE':raise ValueError('此迁移已经完成')
    else:
        if any(destination.iterdir()):raise ValueError('请选择空文件夹，或上次未完成的迁移目录')
        state=dict(schema=1,source=str(source),destination=str(destination),migration_id=str(uuid.uuid4()),status='COPYING',created_at=time.time())
    data_paths.atomic_json(state_path,state)
    original=[];total=0
    try:
        for path,size,mtime in _inventory(source):
            if cancel():raise InterruptedError('迁移已取消，原目录保持可用')
            original.append((path,size,mtime));total+=size
            if len(original)%256==0:yield dict(detail='检查任务文件',files=len(original),bytes=total)
        # Resuming still needs space only for not-yet-present bytes.
        present=sum(min(size,no_links(destination/path.relative_to(source)).stat().st_size)
            for path,size,_ in original if no_links(destination/path.relative_to(source)).is_file())
        needed=max(0,total-present)+64*1024**2
        if shutil.disk_usage(destination).free<needed:
            raise ValueError('空间不足，需要 %.1f GiB'%(needed/1024**3))
        completed=0;hashes={}
        for path,size,mtime in original:
            target=no_links(destination/path.relative_to(source));target.parent.mkdir(parents=True,exist_ok=True)
            temporary=no_links(target.with_name(target.name+'.'+state['migration_id']+'.part'))
            digest=hashlib.sha256()
            # Recopying a single interrupted file is safe. Completed files are
            # verified below; no venv, model or external file is moved.
            if target.exists() and target.stat().st_size==size:
                with path.open('rb') as old,target.open('rb') as new:
                    while True:
                        if cancel():raise InterruptedError('迁移已取消，原目录保持可用')
                        data=old.read(4*1024**2);other=new.read(4*1024**2)
                        if data!=other:raise ValueError('迁移目标文件不同，请使用空目录')
                        if not data:break
                        digest.update(data);completed+=len(data)
                        yield dict(detail='验证已复制文件',completed=completed,total=total)
            else:
                with path.open('rb') as old,temporary.open('wb') as new:
                    while True:
                        if cancel():raise InterruptedError('迁移已取消，原目录保持可用')
                        data=old.read(4*1024**2)
                        if not data:break
                        new.write(data);digest.update(data);completed+=len(data)
                        yield dict(detail='复制任务数据',completed=completed,total=total)
                    new.flush();os.fsync(new.fileno())
                temporary.replace(target)
            info=path.stat()
            if info.st_size!=size or info.st_mtime_ns!=mtime:raise ValueError('迁移期间原文件改变，请重试')
            expected=digest.hexdigest();verify=hashlib.sha256()
            with target.open('rb') as new:
                while True:
                    if cancel():raise InterruptedError('迁移已取消，原目录保持可用')
                    data=new.read(4*1024**2)
                    if not data:break
                    verify.update(data)
                    yield dict(detail='核对文件',completed=completed,total=total)
            if verify.hexdigest()!=expected:raise ValueError('迁移文件校验失败')
            hashes[path.relative_to(source).as_posix()]=expected
        boundary('copied')
        if sorted(_inventory(source))!=sorted(original):raise ValueError('迁移期间任务目录改变，请重试')
        marker=data_paths.initialize(destination)
        aliases=[]
        old_marker=source/'.isb-data.json'
        if old_marker.exists():aliases=json_file(old_marker,limit=16384).get('previous_roots',[])
        marker['previous_roots']=list(dict.fromkeys([*aliases,str(source)]))[-32:]
        data_paths.atomic_json(destination/'.isb-data.json',marker)
        data_paths.atomic_json(destination/'.isb-migration-files.json',hashes)
        state.update(status='VERIFIED',files=len(hashes),bytes=total)
        data_paths.atomic_json(state_path,state)
        boundary('verified')
        if cancel():raise InterruptedError('迁移已取消，原目录保持可用')
        target_pointer=pointer or data_paths.pointer_path()
        data_paths.atomic_json(target_pointer,dict(schema=1,root=str(destination),root_id=marker['root_id']))
        state.update(status='COMPLETE',completed_at=time.time())
        data_paths.atomic_json(state_path,state)
        boundary('switched')
        return state
    except BaseException as exc:
        if state.get('status')!='COMPLETE':
            state.update(status='CANCELLED' if isinstance(exc,(InterruptedError,GeneratorExit)) else 'FAILED',reason=str(exc) or '迁移已中断，原目录保持可用')
        data_paths.atomic_json(state_path,state)
        raise
