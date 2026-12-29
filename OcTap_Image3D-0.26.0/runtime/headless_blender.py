"""Owned, cancellable native stages using the existing Windows Job Object."""
import json
import os
from pathlib import Path
import shutil
import time

try:
    from . import mesh_asset
    from .transport import ProcessTransport
except ImportError:
    import mesh_asset
    from transport import ProcessTransport


def _budget(directory):
    total = 0
    pending = [directory]
    while pending:
        current = mesh_asset.no_links(pending.pop())
        try:
            with os.scandir(current) as iterator: entries = list(iterator)
        except FileNotFoundError:
            # The child publishes directories with an atomic rename.
            continue
        for entry in entries:
            path = mesh_asset.no_links(entry.path)
            try:
                if entry.is_dir(follow_symlinks=False): pending.append(path)
                else: total += path.stat().st_size
            except FileNotFoundError:
                continue
            if total > mesh_asset.STAGE_TEMP_BYTES:
                raise ValueError('原生阶段临时文件超过 2 GiB 预算')
    return total


def run_stage(blender, operation, manifest, directory, *, settings=None, timeout=300,
              cancel=lambda: False, progress=lambda stage, detail: None):
    if operation not in {'mesh_uv', 'appearance', 'structure'}:
        raise ValueError('未知原生处理阶段')
    if not isinstance(blender, (str, Path)) or not Path(blender).is_absolute() or not Path(blender).is_file():
        raise ValueError('原生阶段需要有效的 Blender 程序路径')
    if not 0 < timeout <= 3600: raise ValueError('原生阶段超时无效')
    manifest, directory = mesh_asset.no_links(manifest), mesh_asset.no_links(directory)
    if not manifest.is_file(): raise ValueError('原生阶段输入不存在')
    if cancel(): raise InterruptedError('原生阶段已取消')
    directory.mkdir(parents=True, exist_ok=True)
    if any(directory.iterdir()): raise ValueError('原生阶段必须使用空的新目录')
    if shutil.disk_usage(directory).free < mesh_asset.STAGE_TEMP_BYTES:
        raise ValueError('原生阶段需要至少 2 GiB 空闲空间')
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1')
    env['ISB_STAGE_PROGRESS'] = str(directory / 'progress.json')
    for name, folder in [('BLENDER_USER_CONFIG', 'config'), ('BLENDER_USER_SCRIPTS', 'scripts'),
            ('BLENDER_USER_DATAFILES', 'datafiles'), ('BLENDER_USER_EXTENSIONS', 'extensions'),
            ('TEMP', 'temp'), ('TMP', 'temp')]:
        path = directory / 'profile' / folder; path.mkdir(parents=True, exist_ok=True); env[name] = str(path)
    request = directory / 'request.json'
    request.write_text(json.dumps(dict(operation=operation, input=str(manifest),
        destination=str(directory / 'asset'), settings=settings or {}), ensure_ascii=False), encoding='utf-8')
    command = [str(blender), '--background', '--factory-startup', '--offline-mode', '--disable-autoexec',
        '--python-exit-code', '1', '--python', str(Path(__file__).with_name('native_mesh.py')), '--', str(request)]
    instance = ProcessTransport(command, cwd=str(directory), env=env)
    started, checked, notified, sizes = time.monotonic(), 0., time.monotonic(), [0, 0]
    detail = {'mesh_uv':'处理工作网格与 UV','appearance':'烘焙颜色与法线','structure':'修正主体形状'}[operation]
    progress(operation, {'detail': detail, 'owned_pid': instance.pid})
    try:
        with (directory / 'stdout.log').open('wb') as stdout, (directory / 'stderr.log').open('wb') as stderr:
            while True:
                if cancel(): raise InterruptedError('原生阶段已取消')
                if time.monotonic() - started >= timeout: raise TimeoutError('原生阶段处理超时')
                out, err, code = instance.poll()
                for index, (stream, data) in enumerate(((stdout, out), (stderr, err))):
                    if sizes[index] < 8 * 1024 ** 2:
                        data = data[:8 * 1024 ** 2 - sizes[index]]
                        stream.write(data); stream.flush(); sizes[index] += len(data)
                if time.monotonic() - checked > .5:
                    _budget(directory); checked = time.monotonic()
                    receipt = directory / 'progress.json'
                    if receipt.exists():
                        value = mesh_asset.json_file(receipt, limit=16384)
                        if isinstance(value.get('detail'), str) and len(value['detail']) <= 160:
                            if value['detail'] != detail:
                                detail = value['detail']; progress(operation, {'detail': detail})
                if time.monotonic() - notified > 5:
                    progress(operation, {'detail': detail, 'elapsed_seconds': time.monotonic()-started})
                    notified = time.monotonic()
                if code is not None and instance.output_closed:
                    if code:
                        tail = ''
                        for name in ('stdout.log', 'stderr.log'):
                            with (directory / name).open('rb') as stream:
                                stream.seek(max(0, stream.seek(0, 2) - 1800))
                                tail += stream.read().decode('utf-8', errors='replace')
                        raise RuntimeError('原生阶段失败：' + tail[-3000:])
                    break
                time.sleep(.02)
        _budget(directory)
        response = mesh_asset.json_file(directory / 'response.json')
        result = mesh_asset.no_links(response['manifest'])
        if not result.is_relative_to(directory) or mesh_asset.sha256(result) != response.get('sha256'):
            raise ValueError('原生阶段输出路径或摘要无效')
        mesh_asset.read_asset(result)
        if cancel(): raise InterruptedError('原生阶段提交已取消')
        return result
    finally:
        instance.close()
