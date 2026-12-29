"""Recover verified extractions across installer jobs under the offline-install lock."""
import hashlib
import os
import re
import stat
import time
import uuid
import shutil
import sys

if __package__:
    from . import offline_packages as packages
    from .storage import atomic_json, data_root, read_json
else:
    import offline_packages as packages
    from storage import atomic_json, data_root, read_json


# Cumulative wait of 30 s. Check cancellation even during the longer delays.
_DELAYS = (0, .25, .5, 1, 1.25, 2, 3, 4, 4, 4, 5, 5)


def _ticket(root, package):
    key = '\n'.join((os.path.normcase(str(root)), package['feature'], package['manifest_sha256']))
    return data_root()/'offline'/'pending'/(hashlib.sha256(key.encode()).hexdigest()+'.json')


def _path(root, package, token):
    return packages.no_links(root/'install-temp'/token/package['feature'])


def _check_cancel(cancelled):
    if cancelled():
        raise InterruptedError('已取消，已校验的资源可继续安装')


def _intact(stage, package, cancelled, progress):
    """Reject partial files, added executables, reparse points and stale caches."""
    expected = {row['path']:row for row in package['files']}
    todo = [stage]
    last = 0.
    checked = 0
    while todo:
        folder = packages.no_links(todo.pop())
        with os.scandir(folder) as entries:
            for entry in entries:
                _check_cancel(cancelled)
                # Windows DirEntry.stat can report st_nlink=0 even for plain files.
                info = os.lstat(entry.path)
                if getattr(info,'st_file_attributes',0) & 0x400 or stat.S_ISLNK(info.st_mode):
                    return False
                path = folder/entry.name
                if stat.S_ISDIR(info.st_mode):
                    todo.append(path)
                    continue
                row = expected.pop(path.relative_to(stage).as_posix(), None)
                if (not row or not stat.S_ISREG(info.st_mode) or info.st_nlink != 1
                        or info.st_size != row['bytes']):
                    return False
                digest = hashlib.sha256()
                with path.open('rb') as stream:
                    while chunk := stream.read(4*1024**2):
                        _check_cancel(cancelled)
                        digest.update(chunk)
                        checked += len(chunk)
                        now = time.monotonic()
                        if now-last > .3:
                            progress('复核上次已解压的资源', checked)
                            last = now
                if digest.hexdigest() != row['sha256']:
                    return False
    return not expected


def candidate(root, package, legacy=None):
    # A ticket never supplies a filesystem path. An older job can be reused
    # only under this root, for this component, after full verification.
    data = read_json(_ticket(root,package), {})
    tokens = []
    if isinstance(data,dict) and data.get('manifest') == package['manifest_sha256']:
        tokens.append(data.get('token'))
    if isinstance(legacy,dict) and legacy.get('root') == str(root):
        tokens.append(legacy.get('job_id'))
    for token in tokens:
        if isinstance(token,str) and re.fullmatch(r'(?:[0-9a-f]{32}|[0-9]{8}_[0-9]{6}_[0-9a-f]{8})',token):
            stage = _path(root,package,token)
            if stage.is_dir():
                return stage
    return None


def recover(root, package, cancelled, progress, legacy=None):
    stage = candidate(root,package,legacy)
    if stage is None:
        return None
    try:
        if _intact(stage,package,cancelled,progress):
            return stage
    except (FileNotFoundError, NotADirectoryError):
        pass
    except PermissionError as exc:
        raise packages.PackageError('已解压资源暂时无法读取，请解除占用后继续安装。'+str(exc)) from exc
    # Do not delete unrecognized contents. A new extraction uses a new token.
    return None


def _promote(stage, target, cancelled, progress):
    failure = None
    for delay in _DELAYS:
        if delay:
            progress('目录被占用或没有写入权限，正在重试')
            while delay > 0:
                _check_cancel(cancelled)
                pause = min(.25,delay)
                time.sleep(pause)
                delay -= pause
        _check_cancel(cancelled)
        try:
            packages.no_links(stage)
            packages.no_links(target)
            if target.exists():
                raise packages.PackageError('目标目录已改变，请继续安装以重新核对：'+str(target))
            target.parent.mkdir(parents=True,exist_ok=True)
            stage.rename(target)
            return failure is not None
        except OSError as exc:
            if getattr(exc,'winerror',None) not in (5,32,33):
                raise
            failure = exc
    raise packages.PackageError(
        f'已保留解压文件（WinError {failure.winerror}）。解除占用后点“继续安装”，'
        f'或选择可写的资源目录。{stage} -> {target}'
    ) from failure


def install(root, package, target, recovered, validate, cancelled, progress):
    ticket = _ticket(root, package)
    stage = recovered
    if stage is None:
        token = uuid.uuid4().hex
        stage = _path(root,package,token)
        if stage.exists():
            raise packages.PackageError('暂存目录冲突，请重新安装')
        try:
            last = 0.
            for update in packages.extract_steps(package,stage,cancelled=cancelled):
                now = time.monotonic()
                if now-last > .2:
                    progress('解压与校验',update['completed'])
                    last = now
        except Exception:
            # Cleanup only our incomplete extraction. A valid extraction
            # survives a cancelled wait, failed promotion or closed Blender.
            try:
                if stage.exists():
                    shutil.rmtree(packages.no_links(stage))
            except (OSError,packages.PackageError) as exc:
                print('清理未完成解压失败：'+str(exc),file=sys.stderr,flush=True)
            raise
    atomic_json(ticket,dict(token=stage.parent.name,manifest=package['manifest_sha256']))
    validate(package['feature'],stage)
    progress('继续安装已校验资源' if recovered else '移入资源目录',package['bytes'])
    waited = _promote(stage,target,cancelled,lambda msg:progress(msg,package['bytes']))
    if waited and not _intact(target,package,cancelled,progress):
        # Never activate changed contents. Preserve them outside components.
        if not stage.exists():
            packages.no_links(target).rename(packages.no_links(stage))
        raise packages.PackageError('等待期间资源已改变，未连接。请重新选择原离线包。')
    try:
        ticket.unlink(missing_ok=True)
        stage.parent.rmdir()
    except OSError:
        # Failure to remove an empty staging parent is not an install failure.
        pass
