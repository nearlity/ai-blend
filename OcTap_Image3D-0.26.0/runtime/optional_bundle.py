"""Offline optional resources: strict inventories and new-target-only extraction.

No package manager, downloads, preference writes, or in-place runtime upgrades.
The manifest is an integrity inventory, not a signature: authenticate the whole
archive's SHA256 through the release receipt before trusting executable content.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import stat
import tempfile
import zipfile

FORMAT = 'isb-optional-runtime-v1'
MANIFEST = 'optional-bundle.json'
FEATURES = {
    'paint21': ('runtime-paint21-v1', 'paint21_runtime_root'),
    'pixal': ('runtime-pixal3d-v1', 'pixal_runtime_root'),
    'hi3d': ('runtime-hi3d-v1', 'hi3d_runtime_root'),
    'encoder': ('runtime-pixal-encoder-v1', 'pixal_encoder_root'),
    'trellis2': ('runtime-trellis2-v1', 'trellis2_runtime_root'),
    'flux': ('runtime-flux-v1', 'flux_runtime_root'),
}
BLOCK = 8 << 20


def install_target(feature, configured, parent, incoming, archive_sha256):
    """Keep existing resources; put a changed release in a separate directory."""
    target = no_links(configured or Path(parent)/FEATURES[feature][0])
    if not target.exists():
        return target
    receipt = target/MANIFEST
    changed = False
    if receipt.is_file():
        existing = json.loads(receipt.read_text(encoding='utf8'))
        changed = existing.get('files') != incoming['files']
    elif feature == 'hi3d':
        # Older loose installations did not contain original-photo matting.
        for name in ('models/u2net/u2net.onnx',
                     'venv/Lib/site-packages/onnxruntime/capi/onnxruntime_pybind11_state.pyd'):
            expected = incoming['files'].get(name)
            path = no_links(target/name)
            if expected and (not path.is_file() or path.stat().st_size != expected['size']):
                changed = True
    if changed:
        if not re.fullmatch('[0-9a-f]{64}', archive_sha256):
            raise ValueError('Invalid archive checksum for versioned resource path')
        return no_links(Path(parent)/(FEATURES[feature][0]+'-'+archive_sha256[:12]))
    return target


def relative(name):
    if not isinstance(name, str) or not name or any(c in name for c in '\\:\x00'):
        raise ValueError('Invalid member path: ' + repr(name))
    for part in name.split('/'):
        if (part in ('', '.', '..') or part.endswith((' ', '.'))
                or any(ord(c) < 32 or c in '<>"|?*' for c in part)
                or re.fullmatch(r'(?i)(CON|PRN|AUX|NUL|COM[1-9]|LPT[1-9])', part.split('.')[0])):
            raise ValueError('Unsafe member path: ' + repr(name))
    return name


def no_links(path):
    path = Path(path).absolute()
    for part in (path, *path.parents):
        try:
            value = part.lstat()
        except FileNotFoundError:
            continue
        if stat.S_ISLNK(value.st_mode) or getattr(value, 'st_file_attributes', 0) & 0x400:
            raise ValueError('Links/reparse points are not allowed: ' + str(part))
    return path


def sha256(path, *, cancel=lambda: False, byte_progress=lambda *_: None):
    digest = hashlib.sha256()
    completed, total = 0, Path(path).stat().st_size
    byte_progress('sha256', 0, total)
    with Path(path).open('rb') as stream:
        while True:
            if cancel():
                raise InterruptedError('Optional archive checksum cancelled')
            block = stream.read(BLOCK)
            if not block:
                break
            digest.update(block)
            completed += len(block)
            byte_progress('sha256', completed, total)
    return digest.hexdigest()


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError('Duplicate JSON key: ' + key)
        result[key] = value
    return result


def _inspect(archive):
    entries = archive.infolist()
    if len(entries) > 150000 or len({e.filename.casefold() for e in entries}) != len(entries):
        raise ValueError('Too many members or duplicate names')
    for entry in entries:
        relative(entry.filename)
        if (entry.is_dir() or stat.S_ISLNK(entry.external_attr >> 16)
                or entry.flag_bits & 1 or entry.compress_type not in (0, 8)):
            raise ValueError('Unsupported member: ' + entry.filename)
    try:
        header = archive.getinfo(MANIFEST)
    except KeyError as exc:
        raise ValueError('Not an optional resource archive') from exc
    if header.file_size > 32 << 20:
        raise ValueError('Manifest too large')
    data = json.loads(archive.read(header), object_pairs_hook=_unique_object)
    if not isinstance(data, dict):
        raise ValueError('Manifest must be an object')
    feature = data.get('feature')
    if (data.get('format') != FORMAT or not isinstance(feature, str) or feature not in FEATURES
            or data.get('folder') != FEATURES[feature][0] or data.get('platform') != 'win_amd64'):
        raise ValueError('Unsupported optional resource format/feature/platform')
    files = data.get('files')
    if not isinstance(files, dict) or not files or len(files) > 149999:
        raise ValueError('Invalid resource inventory')
    names = {MANIFEST}
    total = 0
    for name, spec in files.items():
        relative(name)
        if name.split('/')[0].casefold() == MANIFEST.casefold() or not isinstance(spec, dict):
            raise ValueError('Reserved path or invalid resource identity: ' + name)
        size = spec.get('size')
        if (type(size) is not int or not 0 <= size <= 32 * 1024**3
                or not re.fullmatch('[0-9a-f]{64}', str(spec.get('sha256', '')))):
            raise ValueError('Invalid resource identity: ' + name)
        member = data['folder'] + '/' + name
        names.add(member)
        total += size
        try:
            actual_size = archive.getinfo(member).file_size
        except KeyError as exc:
            raise ValueError('Missing member: ' + name) from exc
        if actual_size != size:
            raise ValueError('Wrong member size: ' + name)
    if total > 256 * 1024**3 or names != {e.filename for e in entries}:
        raise ValueError('Unlisted members or excessive payload')
    data['required_bytes'] = total + (256 << 20)
    return data


def inspect_bundle(path):
    """Metadata only. Never execute anything from a supplied archive."""
    with zipfile.ZipFile(no_links(path)) as archive:
        return _inspect(archive)


def verify(path, *, destination=None, code_only=False, cancel=lambda: False, progress=lambda *_: None,
           byte_progress=lambda *_: None):
    """Stream every byte, enforcing CRC + SHA256. Optionally extract as verified.

    code_only is for import validation, not installation: weights are read and
    verified but not duplicated on disk. Its result must not be called installed.
    progress(name, files_done, files_total) retains the shipped file callback.
    byte_progress(phase, bytes_done, bytes_total) includes in-file progress.
    """
    verified = extracted = 0
    with zipfile.ZipFile(no_links(path)) as archive:
        data = _inspect(archive)
        completed = 0
        total = sum(s['size'] for s in data['files'].values())
        phase = 'extract' if destination is not None else 'verify'
        byte_progress(phase, 0, total)
        for name, spec in data['files'].items():
            if cancel():
                raise InterruptedError('Optional resource verification cancelled')
            output = None
            try:
                if destination is not None and not (code_only and name.startswith('models/') and spec['size'] > 16 << 20):
                    target = no_links(Path(destination) / name)
                    target.parent.mkdir(parents=True, exist_ok=True)
                    output = target.open('xb')
                    extracted += 1
                digest = hashlib.sha256()
                size = 0
                with archive.open(data['folder'] + '/' + name) as stream:
                    while True:
                        if cancel():
                            raise InterruptedError('Optional resource verification cancelled')
                        block = stream.read(BLOCK)
                        if not block:
                            break
                        digest.update(block)
                        size += len(block)
                        if output:
                            output.write(block)
                        completed += len(block)
                        byte_progress(phase, completed, total)
                if size != spec['size'] or digest.hexdigest() != spec['sha256']:
                    raise ValueError('Resource hash mismatch: ' + name)
            finally:
                if output:
                    output.close()
            verified += 1
            progress(name, verified, len(data['files']))
    return dict(feature=data['feature'], verified_files=verified, extracted_files=extracted,
                payload_bytes=total, code_only=code_only)


def install(path, target, *, expected_sha256=None, cancel=lambda: False, progress=lambda *_: None,
            byte_progress=lambda *_: None):
    """Publish only a complete, verified new directory. Caller handles dependencies.

    Paint 2.1 requires an existing 05 Hunyuan Python; installing its resources
    does NOT install/verify that Python, connect preferences, or run inference.
    """
    path, target = no_links(path), no_links(target)
    if target.exists():
        raise FileExistsError('Refusing to replace an existing runtime: ' + str(target))
    if not target.parent.is_dir():
        raise ValueError('Target parent must already exist')
    identity = path.stat()
    data = inspect_bundle(path)
    if shutil.disk_usage(target.parent).free < data['required_bytes']:
        raise OSError('Insufficient extraction space')
    if cancel():
        raise InterruptedError('Optional resource installation cancelled')
    if expected_sha256 and sha256(path, cancel=cancel, byte_progress=byte_progress) != expected_sha256.lower():
        raise ValueError('Whole archive SHA256 mismatch')
    stage = Path(tempfile.mkdtemp(prefix='.optional-', dir=target.parent))
    try:
        result = verify(path, destination=stage, cancel=cancel, progress=progress, byte_progress=byte_progress)
        current = path.stat()
        if (identity.st_size, identity.st_mtime_ns) != (current.st_size, current.st_mtime_ns):
            raise ValueError('Archive changed during installation')
        with (stage / MANIFEST).open('x', encoding='utf8') as stream:
            json.dump(data, stream, indent=2)
        if cancel():
            raise InterruptedError('Optional resource installation cancelled')
        if target.exists():
            raise FileExistsError(target)
        stage.rename(target)
        result.update(target=str(target), preference_field=FEATURES[data['feature']][1],
                      dependencies=data.get('dependencies', []), inference='NOT_RUN')
        return result
    finally:
        if stage.exists():
            shutil.rmtree(stage)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path)
    parser.add_argument('--target', type=Path, help='NEW directory; omit to verify without extraction')
    parser.add_argument('--sha256', help='Expected whole archive digest from a trusted receipt')
    args = parser.parse_args()
    if args.target:
        result = install(args.archive, args.target, expected_sha256=args.sha256)
    else:
        if args.sha256 and sha256(args.archive) != args.sha256.lower():
            raise ValueError('Whole archive SHA256 mismatch')
        result = verify(args.archive)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
