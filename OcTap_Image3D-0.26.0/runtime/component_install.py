"""Transactional function installation from new parts and unchanged legacy files."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import threading
import time
import uuid
import zipfile

try:
    from . import resource_components as c, resource_reuse
except ImportError:
    import resource_components as c
    import resource_reuse

CHUNK = 8 * 1024**2


def _write_json(path, value):
    temporary = path.with_suffix(path.suffix + '.' + uuid.uuid4().hex + '.new')
    try:
        with temporary.open('x', encoding='utf8') as stream: json.dump(value, stream, ensure_ascii=False)
        os.replace(temporary, path)
    finally: temporary.unlink(missing_ok=True)


def _owned_remove(path, parent):
    path = c.no_links(path).resolve(); parent = c.no_links(parent).resolve()
    if path.parent != parent or not path.name.startswith('.component-install-'):
        raise ValueError('暂存目录位置改变，停止清理')
    shutil.rmtree(c._file_path(path))


def _existing(root, catalog):
    if not root.exists(): return {}, []
    manifest = c.no_links(root / 'resource-manifest.json')
    if not manifest.is_file(): raise ValueError('安装目标已存在但不是可更新的Generate资源，请选择资源总目录')
    if manifest.stat().st_size > c.MAX_JSON: raise ValueError('已有资源清单过大')
    value = c._json(manifest.read_bytes())
    if value.get('schema') != 1: raise ValueError('已有资源格式不支持功能更新')
    records = {r['path']: r for r in value['files']}
    groups = c.installed_groups(root)
    if groups:
        marker = c._json((root / c.INSTALLED).read_bytes())
        if marker['release'] != catalog['release']: raise ValueError('已有功能资源版本不同，请使用新的安装目录')
        c.verify_root(root)
    else:
        # The previous complete 0.25 archive is a valid source and target. Its
        # exact pinned member manifest must match before admitting an update.
        if any(records.get(r['path'], {}).get('sha256') != r['sha256'] for r in catalog['files']):
            raise ValueError('已有Generate内容与本次资源索引不一致')
        groups = list(catalog['groups'])
    return records, groups


def _small_content(catalog):
    values = [b'', b'1', b'1\n', b'cu128', b'cu130']
    values += [v.encode('utf8') for v in catalog['configs'].values()]
    for row in catalog['files']:
        if row['path'].startswith('hf-cache/') and '/snapshots/' in row['path']:
            values.append(row['path'].split('/snapshots/', 1)[1].split('/', 1)[0].encode())
    return {hashlib.sha256(v).hexdigest(): v for v in values}


def _config_matches(path, expected):
    try:
        def normalize(text):
            return '\n'.join('home = <portable>' if line.startswith('home =') else line
                             for line in text.splitlines())
        return normalize(path.read_text('utf8')) == normalize(expected)
    except (OSError, UnicodeError): return False


def _relocate_configs(stage, final, catalog):
    display = Path(str(final).removeprefix('\\\\?\\'))
    for name, original in catalog['configs'].items():
        path = stage / name
        if not path.is_file(): continue
        home = next(line.split('=', 1)[1].strip() for line in original.splitlines() if line.startswith('home ='))
        base = home.replace('\\', '/').rsplit('/', 1)[-1]
        replacement = '\n'.join('home = ' + str(display / 'python' / base) if line.startswith('home =') else line
                                for line in original.splitlines()) + '\n'
        path.write_text(replacement, encoding='utf8')


def _convert(stage, root, catalog, target, source, write_source, cancel, progress):
    owned = stage / ('.conversion-' + uuid.uuid4().hex)
    owned.mkdir()
    relative = target['target'].split('models/tencent/Hunyuan3D-2.1/', 1)[1]
    sub = relative.split('/')[1]
    if sub not in {'unet', 'vae', 'text_encoder'}: raise ValueError('不支持的模型转换')
    name = 'pytorch_model.bin' if sub == 'text_encoder' else 'diffusion_pytorch_model.bin'
    input_path = owned / 'hunyuan3d-paintpbr-v2-1' / sub / name
    input_path.parent.mkdir(parents=True)
    write_source(source, input_path, target['size'], target['sha256'])
    python = stage / 'env_hy/Scripts/python.exe'
    if not python.is_file(): python = root / 'env_hy/Scripts/python.exe'
    if not python.is_file(): raise ValueError('本地权重转换需要Hunyuan运行环境')
    if python.is_relative_to(stage):
        # Python's base may already belong to a previous function installation.
        original = catalog['configs']['env_hy/pyvenv.cfg']
        home = next(s.split('=', 1)[1].strip() for s in original.splitlines() if s.startswith('home ='))
        base = home.replace('\\', '/').rsplit('/', 1)[-1]
        if not (stage / 'python' / base / 'python.exe').is_file():
            shutil.copytree(c.no_links(root / 'python' / base), stage / 'python' / base)
        _relocate_configs(stage, stage, catalog)
    script = Path(__file__).resolve().parents[1] / 'generate_0250/model_post.py'
    environment = dict(os.environ, PYTHONNOUSERSITE='1', PYTHONDONTWRITEBYTECODE='1',
                       PYTHONIOENCODING='utf-8', CUDA_VISIBLE_DEVICES='-1', HF_HUB_OFFLINE='1',
                       TRANSFORMERS_OFFLINE='1', TEMP=str(owned), TMP=str(owned))
    environment.pop('PYTHONPATH', None)
    log = owned / 'conversion.log'
    progress(detail='本地转换已有贴图模型', file=sub)
    started = time.monotonic()
    with log.open('wb') as output:
        process = subprocess.Popen([str(python), '-I', str(script), 'convert_bins', str(owned)],
            stdout=output, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, env=environment,
            creationflags=0x08000000 if os.name == 'nt' else 0)
        try:
            while process.poll() is None:
                if cancel(): raise InterruptedError('已取消模型转换')
                if time.monotonic() - started > 600: raise TimeoutError('本地模型转换超时')
                time.sleep(.1)
        finally:
            if process.poll() is None:
                if os.name == 'nt':
                    # A Windows venv launcher owns a child Python process. Stop
                    # that exact tree before deleting its conversion staging.
                    subprocess.run([str(Path(os.environ['SystemRoot']) / 'System32/taskkill.exe'),
                        '/PID', str(process.pid), '/T', '/F'], stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL, creationflags=0x08000000, timeout=10)
                else: process.terminate()
                try: process.wait(timeout=5)
                except subprocess.TimeoutExpired: process.kill(); process.wait()
    if process.returncode:
        raise ValueError('本地模型转换失败：' + log.read_text('utf8', errors='replace')[-2000:])
    return owned / relative, owned


def install(bundle, target, progress=lambda **kw: None, cancel=lambda: False):
    started = time.monotonic()
    index_path = c.unchanged(bundle); catalog, digest = c.load(index_path)
    if digest != bundle['manifest_sha256'] or catalog['release'] != bundle['release']:
        raise ValueError('资源索引已改变，请重新选择')
    root = c.no_links(c._file_path(target)); parent = root.parent
    parent.mkdir(parents=True, exist_ok=True)
    old_records, old_groups = _existing(root, catalog)
    groups = c.closure(catalog, set(old_groups) | set(bundle['groups']))
    files = c.selected_files(catalog, groups)
    pending = []; retained = 0
    for row in files:
        path = c.no_links(root / row['path'])
        prior = old_records.get(row['path'])
        if prior and prior.get('sha256') == row['sha256'] and path.is_file():
            if row['path'] in catalog['configs']:
                if not _config_matches(path, catalog['configs'][row['path']]): raise ValueError('已有Python配置被修改：' + row['path'])
            elif path.stat().st_size != row['size']:
                raise ValueError('已有资源大小异常：' + row['path'])
            retained += row['size']; continue
        if path.exists(): raise ValueError('目标已有不同内容，未覆盖：' + row['path'])
        pending.append(row)
    if not pending and set(bundle['groups']) <= set(old_groups):
        return dict(status='PASS', root=str(Path(target).absolute()), groups=groups, bytes=0,
                    reused_installed_bytes=retained, files=0, already_installed=True,
                    newly_hashed_bytes=0, size_checked_existing_bytes=retained)
    sources = resource_reuse.index(catalog, pending, bundle.get('legacy_archives', []),
        list(bundle.get('source_roots', [])) + ([str(root)] if root.exists() else []), progress=progress, cancel=cancel)
    small = _small_content(catalog); by_hash = {}
    for row in pending: by_hash.setdefault(row['sha256'], []).append(row)
    choices = {}; conversions = {}; missing = set()
    checked_parts = set()
    for sha, rows in by_hash.items():
        blob = catalog['blobs'][sha]
        options = list(sources['candidates'].get(sha, []))
        if sha in small and len(small[sha]) == blob['size']:
            options.insert(0, dict(kind='inline', data=small[sha]))
        package = blob['package']
        if package in bundle['parts'] and sha not in bundle['parts'][package].get('omitted', ()):
            info = bundle['parts'][package]
            if package not in checked_parts:
                c.unchanged(info)
                checked_parts.add(package)
            options.append(dict(kind='new_part', archive=info, member=blob['member']))
        conversion = blob.get('conversion')
        if conversion and sources['candidates'].get(conversion['sha256']):
            conversions[sha] = conversion
        if not options and sha not in conversions:
            missing.add(catalog['packages'][package]['file'] if package else rows[0]['path'])
        choices[sha] = options
    if missing:
        raise ValueError('已有资源不足，请补充以下功能包后重试：' + '；'.join(sorted(missing)))
    total = sum(r['size'] for r in pending)
    required = total + max((v['size'] * 2 for v in conversions.values()), default=0) + 512 * 1024**2
    if shutil.disk_usage(parent).free < required:
        raise ValueError('资源安装空间不足，需要 %.1f GiB' % (required / 1024**3))
    stage = parent / ('.component-install-' + uuid.uuid4().hex); stage.mkdir()
    readers = resource_reuse.Readers(); completed = 0; last = 0.; shown = 0; used = {}; source_files = set()
    failures = []; deferred = []

    def write_source(locator, destination, size, sha):
        nonlocal completed, last, shown
        if cancel(): raise InterruptedError('已取消资源安装')
        destination.parent.mkdir(parents=True, exist_ok=True)
        h = hashlib.sha256(); received = 0
        source = __import__('io').BytesIO(locator['data']) if locator['kind'] == 'inline' else readers.open(locator)
        try:
            with source, destination.open('xb') as output:
                while data := source.read(CHUNK):
                    if cancel(): raise InterruptedError('已取消资源安装')
                    output.write(data); h.update(data); received += len(data)
                    if received > size: raise ValueError('资源成员超过声明大小')
                    if time.monotonic() - last > .25:
                        shown = min(total, max(shown, completed + received))
                        progress(detail='复用已有资源' if locator['kind'] in ('legacy_zip', 'existing_file') else '安装功能资源',
                                 file=destination.name, completed=shown, total=total)
                        last = time.monotonic()
            if received != size or h.hexdigest() != sha: raise ValueError('内容SHA256校验失败')
        except Exception:
            if destination.exists():
                if not destination.resolve().is_relative_to(stage.resolve()): raise ValueError('校验暂存路径异常')
                destination.unlink()
            raise

    try:
        def materialize(sha, conversion=False):
            nonlocal completed
            rows = by_hash[sha]; blob = catalog['blobs'][sha]; output = stage / rows[0]['path']
            chosen = None; conversion_dir = None
            for locator in choices[sha]:
                try:
                    write_source(locator, output, blob['size'], sha); chosen = locator; break
                except InterruptedError: raise
                except (OSError, ValueError, RuntimeError, zipfile.BadZipFile) as exc:
                    failures.append(dict(file=rows[0]['path'], source=locator.get('archive', locator.get('file', {})), reason=str(exc)))
            if chosen is None and sha in conversions:
                if not conversion:
                    deferred.append(sha);return
                spec = conversions[sha]
                for locator in sources['candidates'][spec['sha256']]:
                    try:
                        converted, conversion_dir = _convert(stage, root, catalog, spec, locator, write_source, cancel, progress)
                        local = dict(kind='existing_file', file=c.fingerprint(converted))
                        write_source(local, output, blob['size'], sha)
                        chosen = dict(kind='converted', original=locator); break
                    except InterruptedError: raise
                    except (OSError, ValueError, RuntimeError, zipfile.BadZipFile) as exc:
                        failures.append(dict(file=rows[0]['path'], reason=str(exc)))
            if chosen is None: raise ValueError('资源校验失败，请重新获取：' + catalog['packages'][blob['package']]['file'])
            for row in rows[1:]:
                write_source(dict(kind='existing_file', file=c.fingerprint(output)), stage / row['path'], row['size'], sha)
            amount = sum(r['size'] for r in rows); completed += amount
            used[chosen['kind']] = used.get(chosen['kind'], 0) + amount
            identity = chosen.get('original', chosen)
            location = identity.get('archive', identity.get('file', {})).get('path')
            if location: source_files.add(location)
            if conversion_dir:
                resolved = conversion_dir.resolve()
                if resolved.parent != stage.resolve() or not resolved.name.startswith('.conversion-'): raise ValueError('转换暂存路径异常')
                shutil.rmtree(c._file_path(resolved))
        # All environments are in place before any offline conversion starts.
        for sha in by_hash:
            materialize(sha)
        for sha in deferred: materialize(sha, conversion=True)
        readers.verify_unchanged()
        if cancel(): raise InterruptedError('已取消资源安装')
        _relocate_configs(stage, root, catalog)
        receipt = dict(status='PASS', release=catalog['release'], groups=groups, files=len(files),
                       bytes=sum(r['size'] for r in pending), reused_installed_bytes=retained,
                       sources=used, source_paths=sorted(source_files), fallback_failures=failures,
                       crc_sha256_verified=True, newly_hashed_bytes=total,
                       size_checked_existing_bytes=retained, seconds=time.monotonic() - started)
        metadata = {'resource-manifest.json': dict(schema=1, files=[{k:r[k] for k in ('path', 'size', 'sha256')} for r in files]),
                    c.CATALOG: catalog, c.INSTALLED: receipt, 'installation.json': receipt}
        if not root.exists():
            for name, value in metadata.items(): _write_json(stage / name, value)
            c.verify_root(stage)
            stage.rename(root)
        else:
            previous = {name: (root / name).read_bytes() if (root / name).is_file() else None for name in metadata}
            published = []
            try:
                for row in sorted(pending, key=lambda r: (r['path'].startswith('INSTALLED'), r['path'])):
                    destination = c.no_links(root / row['path'])
                    if destination.exists(): raise ValueError('提交时发现目标文件变化，停止更新')
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    (stage / row['path']).rename(destination); published.append(destination)
                for name, value in metadata.items(): _write_json(root / name, value)
                c.verify_root(root)
            except Exception:
                for path in reversed(published):
                    if path.resolve().is_relative_to(root.resolve()): path.unlink()
                for name, raw in previous.items():
                    path = c.no_links(root / name)
                    if raw is None: path.unlink(missing_ok=True)
                    else:
                        temp = path.with_suffix(path.suffix + '.rollback'); temp.write_bytes(raw); os.replace(temp, path)
                raise
        return dict(receipt, root=str(Path(target).absolute()))
    finally:
        readers.close()
        if stage.exists(): _owned_remove(stage, parent)


class Installer:
    def __init__(self, bundle, target):
        self.progress = {}; self.result = None; self.error = None
        self.cancelled = threading.Event(); self.lock = threading.Lock()
        def update(**values):
            with self.lock: self.progress.update(values)
        def run():
            try: self.result = install(bundle, target, progress=update, cancel=self.cancelled.is_set)
            except Exception as exc: self.error = exc
        self.thread = threading.Thread(target=run, daemon=True); self.thread.start()
    def poll(self):
        if self.thread.is_alive(): return None
        if self.error: raise self.error
        return self.result
    def cancel(self): self.cancelled.set()
    def close(self): self.cancel()
