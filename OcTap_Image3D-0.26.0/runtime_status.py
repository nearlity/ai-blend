"""Cached, bounded local installation hints; never a replacement for worker SHA checks.

``get_status`` performs no filesystem access and is safe for panel drawing.
``refresh_status`` is called explicitly at lifecycle/task boundaries, never on
every draw. It reads only small metadata files and file sizes, not model bodies.
"""
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import time

_CACHE = {}
_PRO_CACHE = {}
_GEN_CACHE = {}
_HUNYUAN_CACHE = {}
_PIXAL_CACHE = {}
_PRO_DEFAULTS = {}
_CATALOGS = {}
_LIMIT = 262144
_OWNER = "image-scene-builder-runtime-v1"
DML_PROVIDER = "DmlExecutionProvider"


def _identity(root):
    """Session-only check identity; metadata refresh invalidates modified files."""
    root=Path(_key(root))
    paths=[root/name for name in ('.isb-runtime.json','environment.json','venv/pyvenv.cfg',
        'venv/Scripts/python.exe','python/tools/python.exe')]
    # Model trees are small in entry count; never enumerate venv/site-packages.
    pending=[root/'models']; count=0
    while pending and count<512:
        folder=pending.pop()
        try:
            for path in folder.iterdir():
                count+=1
                if count>=512:return None
                if path.is_symlink():return None
                if path.is_dir():pending.append(path)
                else:paths.append(path)
        except OSError:pass
    values=[]
    for path in paths:
        try:
            info=path.stat();values.append((str(path),info.st_size,info.st_mtime_ns))
        except OSError:values.append((str(path),None,None))
    return sorted(values)


def _store(cache,key,result):
    previous=cache.get(key,{})
    identity=_identity(key)
    if identity is not None and previous.get('verification_identity')==identity:
        for target in ('depth','background','upscale'):
            old=previous.get(target,{})
            if old.get('verified') and result.get(target,{}).get('installed'):
                result[target].update(verified=True,verified_at=old.get('verified_at'),state='verified',label='已校验（本次会话）')
        result['verification_identity']=identity
    cache[key]=result


def _stamp(result,root):
    result['verification_identity']=_identity(root)


def _key(root):
    # Unlike Path.resolve(), this lexical normalization does not touch the disk.
    return os.path.normcase(os.path.abspath(os.path.expanduser(str(root))))


def _small_bytes(path):
    if path.is_symlink() or not path.is_file() or path.stat().st_size > _LIMIT:
        raise ValueError("元数据不存在或大小无效")
    with path.open("rb") as stream:
        data = stream.read(_LIMIT + 1)
    if len(data) > _LIMIT:
        raise ValueError("元数据超过大小限制")
    return data


def _json(path):
    value = json.loads(_small_bytes(path).decode("utf-8"))
    if not isinstance(value, dict):
        raise ValueError("元数据不是 JSON 对象")
    return value


def _load(suffix):
    if suffix not in _CATALOGS:
        directory = Path(__file__).parent / "runtime"
        data = _small_bytes(directory / f"catalog{suffix}.json")
        lock = _small_bytes(directory / f"requirements{suffix}.lock")
        _CATALOGS[suffix] = (json.loads(data), hashlib.sha256(data).hexdigest(), hashlib.sha256(lock).hexdigest())
    return _CATALOGS[suffix]


def _catalog():
    return _load("")


_EXTRAS = None


def _extras():
    global _EXTRAS
    if _EXTRAS is None:
        _EXTRAS = json.loads(_small_bytes(Path(__file__).parent / "runtime" / "extras311.json").decode("utf-8"))
    return _EXTRAS


def _catalog311():
    return _load("311")


def _catalog_dml():
    return _load("311dml")


def _catalog_for_root(root):
    try:
        marker = _json(Path(root) / ".isb-runtime.json")
    except (OSError, ValueError):
        return _catalog_dml() if os.name == "nt" else _catalog311()
    for candidate in (_catalog(), _catalog311(), _catalog_dml()):
        catalog, catalog_hash, requirements_hash = candidate
        if (marker.get("catalog_sha256") in [catalog_hash] + catalog.get("compatible_previous_catalogs", [])
                and marker.get("requirements_sha256") == requirements_hash):
            return candidate
    return _catalog311()


def _valid_marker(root):
    try:
        marker = _json(root / ".isb-runtime.json")
        catalog, catalog_hash, requirements_hash = _catalog_for_root(root)
        return (not root.is_symlink() and marker.get("schema_version") == 1 and marker.get("owner") == _OWNER
                and marker.get("catalog_sha256") in [catalog_hash] + catalog.get("compatible_previous_catalogs", [])
                and marker.get("requirements_sha256") == requirements_hash)
    except (OSError, ValueError):
        return False


def gpu_root():
    return str(Path(os.environ.get("LOCALAPPDATA", Path.home())) / "ImageSceneBuilder" / "runtime-v3")


def default_runtime_root():
    """Prefer the GPU environment, then recognized legacy installations."""
    local = Path(os.environ.get("LOCALAPPDATA", Path.home())) / "ImageSceneBuilder"
    for name in ("runtime-v3", "runtime-v1", "runtime-v2"):
        if _valid_marker(local / name):
            return str(local / name)
    return str(local / ("runtime-v3" if os.name == "nt" else "runtime-v2"))


def default_pro_runtime_root(base_root):
    """Cached legacy selection or a lexical sibling path; no I/O while drawing."""
    base = Path(_key(base_root))
    return _PRO_DEFAULTS.get(str(base), str(base.parent / (base.name + "-pro")))


def _legacy_pro_root(root):
    from .runtime.moge3_prepare import _root
    return str(_root(root)[0])


def refresh_pro_root_selection(base_root):
    """Preserve a recognized 0.16.0 default at lifecycle/action boundaries."""
    base = Path(_key(base_root))
    _PRO_DEFAULTS.pop(str(base), None)
    try:
        _PRO_DEFAULTS[str(base)] = _legacy_pro_root(base / "moge3")
    except (OSError, ValueError, RuntimeError, KeyError, TypeError):
        pass
    return default_pro_runtime_root(base)


def _venv_problem(root):
    from .runtime.prepare import venv_problem
    return venv_problem(root)


def is_gpu_runtime(root):
    try:
        return _catalog_for_root(Path(_key(root)))[0].get("provider") == DML_PROVIDER and (Path(_key(root)) / ".isb-runtime.json").is_file()
    except (OSError, ValueError):
        return False


def _entry(issues, installed=False, state=None):
    state = state or ("installed" if installed else "missing")
    label = {"installed": "已安装（执行时校验）", "missing": "未准备",
             "invalid": "需检查", "unknown": "尚未检查"}[state]
    return {"state": state, "installed": installed, "verified": False,
            "label": label, "issues": list(issues), "verified_at": None}


def get_status(root):
    """Return an isolated cache snapshot, with no disk reads or model imports."""
    key = _key(root)
    return deepcopy(_CACHE.get(key, {"runtime_root": key, "scanned_at": None,
        "scan_kind": "metadata_and_file_size", "python": "",
        "depth": _entry([], state="unknown"), "background": _entry([], state="unknown"),
        "upscale": _entry([], state="unknown")}))


def refresh_status(root):
    """Inspect metadata/file sizes once. No network, subprocess, or model hashing."""
    key = _key(root)
    directory = Path(key)
    python = directory / "venv" / "Scripts" / "python.exe"
    result = {"runtime_root": key, "scanned_at": time.time(),
              "scan_kind": "metadata_and_file_size", "python": str(python)}
    common, invalid = [], False
    try:
        catalog, catalog_hash, requirements_hash = _catalog_for_root(directory)
        result["python_minor"] = catalog.get("python", {}).get("minor", 10)
        result["provider"] = catalog.get("provider", "CPUExecutionProvider")
        expected = {"schema_version": 1, "owner": _OWNER,
                    "catalog_sha256": catalog_hash, "requirements_sha256": requirements_hash}
        if directory.is_symlink():
            common.append("环境目录不能是符号链接")
            invalid = True
        try:
            if _json(directory / ".isb-runtime.json") != expected:
                common.append("环境标记版本不匹配")
                invalid = True
        except (OSError, ValueError):
            common.append("缺少或无法读取环境标记")
        if not python.is_file() or python.is_symlink():
            common.append("缺少独立 Python 环境")
            invalid = invalid or (directory / "venv").exists()
        else:
            problem = _venv_problem(directory)
            if problem:
                common.append(problem)
                invalid = True
        try:
            environment = _json(directory / "environment.json")
            if (environment.get("versions") != {item["name"]: item["version"] for item in catalog["dependencies"]}
                    or environment.get("catalog_sha256") != catalog_hash
                    or environment.get("requirements_sha256") != requirements_hash
                    or environment.get("provider") != catalog["provider"]):
                common.append("依赖环境记录与当前版本不匹配")
                invalid = True
        except (OSError, ValueError):
            common.append("缺少或无法读取依赖环境记录")
        for target, model_key, name in (("depth", "model", "深度模型"),
                                         ("background", "background_model", "去背景模型")):
            model = catalog[model_key]
            path = directory / "models" / (model["id"] + "-" + model["revision"]) / model["filename"]
            issues = list(common)
            mismatch = invalid
            if not path.is_file() or path.is_symlink():
                issues.append("缺少" + name)
            elif path.stat().st_size != model["size"]:
                issues.append(name + "文件大小不匹配")
                mismatch = True
            # Background preparation/inference also verifies the depth runtime.
            if target == "background" and not result["depth"]["installed"]:
                issues.extend(issue for issue in result["depth"]["issues"] if issue not in issues)
                mismatch = mismatch or result["depth"]["state"] == "invalid"
            result[target] = _entry(issues, installed=not issues,
                                   state="invalid" if mismatch else None)
        upscale = _extras().get("upscale")
        upscale_issues = list(common)
        upscale_invalid = invalid
        if upscale:
            path = directory / "models" / (upscale["id"] + "-" + upscale["revision"]) / upscale["filename"]
            if path.is_symlink():
                upscale_issues.append("高清模型不能是符号链接")
                upscale_invalid = True
            elif not path.is_file():
                upscale_issues.append("缺少高清模型")
            elif path.stat().st_size != upscale["size"]:
                upscale_issues.append("高清模型文件大小不匹配")
                upscale_invalid = True
        else:
            upscale_issues.append("缺少高清模型清单")
        result["upscale"] = _entry(upscale_issues, installed=not upscale_issues,
                                   state="invalid" if upscale_invalid else None)
        result["fp16"] = result["high_depth"] = False
        if catalog.get("provider") == DML_PROVIDER:
            extras = _extras()
            fp16 = extras["background_fp16"]
            background = catalog["background_model"]
            path = directory / "models" / (background["id"] + "-" + background["revision"]) / fp16["filename"]
            result["fp16"] = bool(fp16.get("sha256")) and not path.is_symlink() and path.is_file() and path.stat().st_size == fp16["size"]
            high = extras["depth_high"]
            path = directory / "models" / (high["id"] + "-" + high["revision"]) / high["filename"]
            result["high_depth"] = bool(high.get("sha256")) and not path.is_symlink() and path.is_file() and path.stat().st_size == high["size"]
    except (OSError, ValueError, KeyError, TypeError) as exc:
        result["depth"] = _entry(["无法检查本地环境：" + str(exc)], state="invalid")
        result["background"] = deepcopy(result["depth"])
        result["upscale"] = deepcopy(result["depth"])
    _store(_CACHE,key,result)
    return deepcopy(result)


def record_verification(root, operation, error=None):
    """Called only after a real worker verification finishes, not after a scan."""
    result = refresh_status(root)
    targets = ("depth", "background") if operation == "prepare_background" else ("depth",)
    for target in targets:
        entry = result[target]
        if error:
            entry.update(state="invalid", label="校验失败；查看任务错误", verified=False)
            entry["issues"] = list(dict.fromkeys(entry["issues"] + [str(error)]))
        elif entry["installed"]:
            entry.update(state="verified", label="已校验（本次会话）", verified=True, verified_at=time.time())
    _stamp(result,root)
    _CACHE[_key(root)] = result
    return deepcopy(result)


def get_pro_status(root, refresh=False):
    """Cached Pro hints; drawing never imports Torch or probes the GPU."""
    if refresh:
        return refresh_pro_status(root)
    key = _key(root)
    return deepcopy(_PRO_CACHE.get(key, {"runtime_root": key, "scanned_at": None,
        "scan_kind": "metadata_and_file_size", "python": "", "provider": "PyTorchCUDA",
        "depth": _entry([], state="unknown")}))


def refresh_pro_status(root):
    key = _key(root)
    try:
        from .runtime.moge3_prepare import metadata_status
        result = metadata_status(key)
    except (ImportError, OSError, ValueError, RuntimeError, KeyError, TypeError) as exc:
        result = {"runtime_root": key, "python": "", "provider": "PyTorchCUDA",
                  "scan_kind": "metadata_and_file_size",
                  "depth": _entry(["Pro 环境需要检查：" + str(exc)], state="invalid")}
    result["scanned_at"] = time.time()
    _store(_PRO_CACHE,key,result)
    return deepcopy(result)


def record_pro_verification(root, operation="prepare_runtime", error=None):
    result = refresh_pro_status(root)
    entry = result["depth"]
    if error:
        entry.update(state="invalid", label="校验失败；查看任务错误", verified=False)
        entry["issues"] = list(dict.fromkeys(entry.get("issues", []) + [str(error)]))
    elif entry["installed"]:
        entry.update(state="verified", label="已校验（本次会话）", verified=True, verified_at=time.time())
    _stamp(result,root)
    _PRO_CACHE[_key(root)] = result
    return deepcopy(result)


def clear_cache():
    _CACHE.clear()
    _PRO_CACHE.clear()
    _GEN_CACHE.clear()
    _HUNYUAN_CACHE.clear()
    _PIXAL_CACHE.clear()
    _TRELLIS2_CACHE.clear()
    _PRO_DEFAULTS.clear()


def invalidate_verification(root,backend):
    cache={'onnx':_CACHE,'moge3':_PRO_CACHE,'triposr':_GEN_CACHE,'hunyuan':_HUNYUAN_CACHE,'pixal':_PIXAL_CACHE,'trellis2':_TRELLIS2_CACHE}.get(backend,{})
    value=cache.get(_key(root),{})
    value.pop('verification_identity',None)
    for target in ('depth','background','upscale'):
        if target in value:
            value[target].update(verified=False,verified_at=None)
            if value[target].get('installed'):value[target].update(state='installed',label='已安装 · 待检查')


def get_gen_status(root, refresh=False):
    key = _key(root)
    if refresh:
        try:
            from .runtime.gen_prepare import metadata_status
            result = metadata_status(key)
        except (ImportError, OSError, ValueError, RuntimeError, KeyError, TypeError) as exc:
            result = {'runtime_root':key, 'python':'', 'provider':'PyTorchCUDA',
                      'scan_kind':'metadata_and_file_size',
                      'depth':_entry(['生成环境需要检查：' + str(exc)], state='invalid')}
        result['scanned_at'] = time.time()
        from .prepare_diagnostics import read
        from .runtime.gen_prepare import catalog_for_root
        result['prepare_failure'] = read('triposr', key, catalog_for_root()[1])
        _store(_GEN_CACHE,key,result)
    return deepcopy(_GEN_CACHE.get(key, {'runtime_root':key, 'scanned_at':None,
        'scan_kind':'metadata_and_file_size', 'python':'', 'provider':'PyTorchCUDA',
        'depth':_entry([], state='unknown')}))


def record_gen_verification(root, operation='prepare_runtime', error=None):
    result = get_gen_status(root, refresh=True)
    entry = result['depth']
    if error:
        entry.update(state='invalid', label='需检查', verified=False)
        entry['issues'] = list(dict.fromkeys(entry.get('issues', []) + [str(error)]))
    elif entry['installed']:
        entry.update(state='verified', label='已校验', verified=True, verified_at=time.time())
    _stamp(result,root)
    _GEN_CACHE[_key(root)] = result
    return deepcopy(result)


def get_hunyuan_status(root, refresh=False):
    key = _key(root)
    if refresh:
        from .runtime.hunyuan_prepare import metadata_status, catalog_for_root
        try:
            result = metadata_status(key)
        except (ImportError, OSError, ValueError, RuntimeError, KeyError, TypeError) as exc:
            result = dict(runtime_root=key, python='', provider='PyTorchCUDA',
                scan_kind='metadata_and_file_size', depth=_entry(['Hunyuan 需要检查：' + str(exc)], state='invalid'))
        from .prepare_diagnostics import read
        result.update(scanned_at=time.time(), prepare_failure=read('hunyuan', key, catalog_for_root()[1]))
        _store(_HUNYUAN_CACHE,key,result)
    return deepcopy(_HUNYUAN_CACHE.get(key, dict(runtime_root=key, scanned_at=None,
        scan_kind='metadata_and_file_size', python='', provider='PyTorchCUDA', depth=_entry([], state='unknown'))))


def record_hunyuan_verification(root, operation='prepare_runtime', error=None):
    result = get_hunyuan_status(root, refresh=True)
    entry = result['depth']
    if error:
        entry.update(state='invalid', label='需检查', verified=False)
        entry['issues'] = list(dict.fromkeys(entry.get('issues', []) + [str(error)]))
    elif entry['installed']:
        entry.update(state='verified', label='已校验', verified=True, verified_at=time.time())
    _stamp(result,root)
    _HUNYUAN_CACHE[_key(root)] = result
    return deepcopy(result)


_TRELLIS2_CACHE = {}

def get_trellis2_status(root, refresh=False):
    key = _key(root)
    if refresh or key not in _TRELLIS2_CACHE:
        from .runtime.trellis2_prepare import metadata_status
        result = metadata_status(root)
        result.update(scanned_at=time.time(), prepare_failure=None)
        _store(_TRELLIS2_CACHE,key,result)
    return deepcopy(_TRELLIS2_CACHE[key])

def get_pixal_status(root, refresh=False):
    """Connected Pixal3D generation environment (file sizes only while refreshing)."""
    key = _key(root)
    if refresh:
        try:
            from .runtime.pixal_prepare import metadata_status
            result = metadata_status(key)
        except (ImportError, OSError, ValueError, RuntimeError, KeyError, TypeError) as exc:
            result = dict(runtime_root=key, python='', provider='PyTorchCUDA', scan_kind='metadata_and_file_size',
                          depth=_entry(['Pixal3D 需要检查：' + str(exc)], state='invalid'))
        result.update(scanned_at=time.time(), prepare_failure=None)
        _store(_PIXAL_CACHE, key, result)
    return deepcopy(_PIXAL_CACHE.get(key, dict(runtime_root=key, scanned_at=None, scan_kind='metadata_and_file_size',
                                               python='', provider='PyTorchCUDA', depth=_entry([], state='unknown'))))


def record_pixal_verification(root, operation='prepare_runtime', error=None):
    result = get_pixal_status(root, refresh=True)
    entry = result['depth']
    if error:
        entry.update(state='invalid', label='需检查', verified=False)
        entry['issues'] = list(dict.fromkeys(entry.get('issues', []) + [str(error)]))
    elif entry['installed']:
        entry.update(state='verified', label='已校验', verified=True, verified_at=time.time())
    _stamp(result, root)
    _PIXAL_CACHE[_key(root)] = result
    return deepcopy(result)