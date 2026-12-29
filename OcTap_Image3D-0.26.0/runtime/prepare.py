"""Explicit, isolated CPU runtime provisioning. Importing this module does no work."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import shutil
import stat
import subprocess
import sys
import time
import urllib.request
import uuid


HERE = Path(__file__).resolve().parent
OWNER = "image-scene-builder-runtime-v1"


class CancelledError(RuntimeError):
    pass


def _cancelled(cancel):
    if cancel():
        raise CancelledError("任务已取消")


def _sha256(path, cancel=lambda: False, on_chunk=None):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            _cancelled(cancel)
            digest.update(chunk)
            if on_chunk is not None:
                on_chunk(len(chunk))
    return digest.hexdigest()


def _read_json(path, limit=65536):
    path = Path(path)
    if path.is_symlink() or not path.is_file() or path.stat().st_size > limit:
        raise RuntimeError(f"无效的 runtime 元数据：{path.name}")
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise RuntimeError("runtime 元数据必须是 JSON 对象")
    return data


def _catalog(python_minor=10, profile="cpu"):
    if python_minor not in (10, 11):
        raise ValueError("仅支持已锁定的 Python 3.10 或 3.11")
    if profile == "directml":
        if python_minor != 11:
            raise ValueError("GPU 加速环境需要 Python 3.11")
        suffix = "311dml"
    elif profile == "cpu":
        suffix = "311" if python_minor == 11 else ""
    else:
        raise ValueError("未知运行环境类型")
    catalog_path, lock_path = HERE / f"catalog{suffix}.json", HERE / f"requirements{suffix}.lock"
    return _read_json(catalog_path), _sha256(catalog_path), _sha256(lock_path)


def catalog_for_root(root=None, default_python_minor=None, profile=None):
    """Resolve immutable locks independently of Blender's host Python version.

    Legacy catalog/lock bytes remain unchanged. Marker recognition never upgrades
    a 3.10 environment to 3.11 or adopts a directory owned by another program.
    New roots use ``profile`` ("cpu" or "directml"); DirectML needs Python 3.11.
    """
    marker_path = Path(root) / ".isb-runtime.json" if root is not None else None
    if marker_path is not None and marker_path.is_file():
        marker = _read_json(marker_path)
        for candidate in (_catalog(), _catalog(11), _catalog(11, "directml")):
            catalog, catalog_hash, requirements_hash = candidate
            known_hashes = [catalog_hash] + catalog.get("compatible_previous_catalogs", [])
            if (marker.get("catalog_sha256") in known_hashes
                    and marker.get("requirements_sha256") == requirements_hash):
                return candidate
        raise RuntimeError("runtime 目录的 catalog/依赖锁不受支持，拒绝修改")
    minor = default_python_minor if default_python_minor is not None else 11
    if minor not in (10, 11):
        raise ValueError("基础环境需要 Python 3.11；已有 Python 3.10 环境继续兼容")
    if profile == "directml" and minor == 11:
        return _catalog(11, "directml")
    return _catalog(11) if minor == 11 else _catalog()


def lock_path_for_root(root=None, default_python_minor=None, profile=None):
    catalog, _, _ = catalog_for_root(root, default_python_minor, profile)
    if catalog.get("provider") == "DmlExecutionProvider":
        return HERE / "requirements311dml.lock"
    return HERE / ("requirements311.lock" if catalog.get("python", {}).get("minor") == 11 else "requirements.lock")


def _atomic_json(path, data):
    path = Path(path)
    temporary = path.with_name(path.name + "." + uuid.uuid4().hex + ".part")
    try:
        with temporary.open("x", encoding="utf-8", newline="\n") as stream:
            json.dump(data, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _no_reparse(path):
    for part in (Path(path), *Path(path).parents):
        try:
            info = part.lstat()
        except FileNotFoundError:
            continue
        if stat.S_ISLNK(info.st_mode) or getattr(info, "st_file_attributes", 0) & 0x400:
            raise RuntimeError("runtime 路径不能是符号链接或重解析目录")


def _only_legacy_pro(root):
    """An old Pro-first install may be the sole child of an unclaimed base root."""
    children = list(root.iterdir())
    if len(children) != 1 or children[0].name != "moge3" or not children[0].is_dir():
        return False
    child = children[0]
    _no_reparse(child)
    expected = {"schema_version": 1, "owner": "image-scene-builder-moge3-runtime-v1",
                "catalog_sha256": _sha256(HERE / "moge3_catalog.json"),
                "requirements_sha256": _sha256(HERE / "moge3_requirements.lock")}
    return _read_json(child / ".isb-runtime.json") == expected


def _owned_root(root, create=False, profile=None):
    root = Path(root).absolute()
    _no_reparse(root)
    catalog, catalog_hash, requirements_hash = catalog_for_root(root, profile=profile)
    marker = {"schema_version": 1, "owner": OWNER,
              "catalog_sha256": catalog_hash, "requirements_sha256": requirements_hash}
    if create:
        if not root.exists():
            root.mkdir(parents=True, exist_ok=False)
        # Claim empty folders, or only the exact owned child left by Pro-first
        # installs before 0.16.1. Never adopt other nonempty user directories.
        if (root.is_dir() and not (root / ".isb-runtime.json").exists()
                and (not any(root.iterdir()) or _only_legacy_pro(root))):
            with (root / ".isb-runtime.json").open("x", encoding="utf-8") as stream:
                json.dump(marker, stream, ensure_ascii=False)
    existing = _read_json(root / ".isb-runtime.json") if root.is_dir() else None
    if create and existing != marker and isinstance(existing, dict):
        # Explicit preparation may migrate a known catalog with the exact same wheel lock.
        # Unknown roots and arbitrary marker versions are never adopted.
        prior = dict(marker, catalog_sha256=existing.get("catalog_sha256"))
        if (existing == prior and existing["catalog_sha256"] in catalog.get("compatible_previous_catalogs", [])):
            state_path = root / "environment.json"
            if state_path.is_file():
                state = _read_json(state_path)
                if (state.get("catalog_sha256") in (existing["catalog_sha256"], marker["catalog_sha256"])
                        and state.get("requirements_sha256") == marker["requirements_sha256"]):
                    state["catalog_sha256"] = marker["catalog_sha256"]
                    _atomic_json(state_path, state)
            _atomic_json(root / ".isb-runtime.json", marker)
            existing = marker
    if not root.is_dir() or existing != marker:
        raise RuntimeError("runtime 目录不属于当前版本，拒绝修改")
    return root.resolve(), catalog, marker


def venv_problem(root):
    """Small read-only portability checks; no interpreter execution or imports."""
    root = Path(root)
    venv = root / "venv"
    try:
        _no_reparse(venv)
        python = venv / "Scripts/python.exe"
        cfg = venv / "pyvenv.cfg"
        for path in (python, cfg):
            _no_reparse(path)
        if not python.is_file():
            return "缺少独立 Python 环境"
        if not cfg.is_file() or cfg.stat().st_size > 65536:
            return "独立 Python 配置缺失或无效"
        values = dict(line.split("=", 1) for line in cfg.read_text(encoding="utf-8-sig").splitlines() if "=" in line)
        values = {key.strip().lower(): value.strip() for key, value in values.items()}
        home = Path(values.get("home", ""))
        if (not home.is_absolute() or not home.is_dir() or not (home / "python.exe").is_file()
                or home.resolve().is_relative_to(venv.resolve())):
            return "独立 Python 的原安装路径已失效，请修复环境"
        if values.get("include-system-site-packages", "").lower() != "false":
            return "独立 Python 必须禁用系统 site-packages"
        for name in ("__init__.py", "__main__.py"):
            path = venv / "Lib/site-packages/pip" / name
            _no_reparse(path)
            if not path.is_file():
                return "独立 Python 缺少 pip，请修复环境"
    except (OSError, ValueError, RuntimeError) as exc:
        return "独立 Python 需要检查：" + str(exc)
    return None


def _model_path(root, catalog, model_key="model"):
    model = catalog[model_key]
    return root / "models" / (model["id"] + "-" + model["revision"]) / model["filename"]


_VERIFIED = {}
STAMP = ".isb-verified.json"


def _stamp_location(path):
    """(root stamp file, model key) for root/models/<id-revision>/<file>."""
    path = Path(path)
    if len(path.parents) < 3:
        return None, None
    root = path.parents[2]
    return root / STAMP, path.relative_to(root).as_posix()


def _file_identity(path):
    info = path.stat()
    return {"size": info.st_size, "mtime_ns": info.st_mtime_ns, "ctime_ns": getattr(info, "st_ctime_ns", 0)}


def _read_stamp(stamp):
    if stamp is None:
        return None
    try:
        data = _read_json(stamp, limit=65536)
        return data if data.get("owner") == OWNER and isinstance(data.get("files"), dict) else None
    except (OSError, ValueError, RuntimeError):
        return None


def _write_stamp(stamp, name, entry):
    if stamp is None or name.endswith(".part") or not (stamp.parent / ".isb-runtime.json").is_file():
        return
    data = _read_stamp(stamp) or {"owner": OWNER, "files": {}}
    if entry is None:
        data["files"].pop(name, None)
    else:
        data["files"][name] = entry
    try:
        _atomic_json(stamp, data)
    except OSError:
        pass  # The stamp only saves time; verification itself already succeeded.


def _verify_model(path, model, cancel=lambda: False, full=False):
    """Verify a weight by SHA-256, hashing each file version only once.

    After one full hash the result is remembered in-process and in the
    runtime's ``.isb-verified.json`` together with size, modification and
    change times; any rewrite or replacement changes those and forces a new
    full hash. ``full=True`` (explicit environment check, preparation) always
    hashes the whole file.
    """
    path = Path(path)
    if path.is_symlink() or not path.is_file() or path.stat().st_size != model["size"]:
        raise RuntimeError("模型缺失或文件大小不匹配")
    identity = _file_identity(path)
    key = (str(path.resolve()), identity["size"], identity["mtime_ns"], identity["ctime_ns"], model["sha256"])
    stamp, name = _stamp_location(path)
    if not full:
        if _VERIFIED.get(key):
            return
        recorded = (_read_stamp(stamp) or {"files": {}})["files"].get(name)
        if recorded == dict(identity, sha256=model["sha256"]):
            _VERIFIED[key] = True
            return
    if _sha256(path, cancel) != model["sha256"]:
        _VERIFIED.pop(key, None)
        _write_stamp(stamp, name, None)
        raise RuntimeError("模型 SHA256 不匹配，拒绝加载")
    _VERIFIED[key] = True
    _write_stamp(stamp, name, dict(identity, sha256=model["sha256"]))


def verify_runtime(root, full=False, depth_model="standard"):
    """Read-only verification; never imports inference packages or starts a process.

    ``depth_model`` "high" / "auto" selects the optional MoGe ViT-B weight when
    it is present and verified (auto silently keeps ViT-S otherwise).
    """
    if depth_model not in ("auto", "standard", "high"):
        raise ValueError("depth_model 必须是 auto、standard 或 high")
    root, catalog, marker = _owned_root(root)
    python = root / "venv" / "Scripts" / "python.exe"
    problem = venv_problem(root)
    if problem:
        raise RuntimeError(problem)
    state = _read_json(root / "environment.json")
    versions = {item["name"]: item["version"] for item in catalog["dependencies"]}
    if (not python.is_file() or python.is_symlink() or state.get("versions") != versions
            or state.get("catalog_sha256") != marker["catalog_sha256"]
            or state.get("requirements_sha256") != marker["requirements_sha256"]
            or state.get("provider") != catalog["provider"]):
        raise RuntimeError("独立 Python 环境未准备完成或版本不匹配")
    model_path = _model_path(root, catalog)
    _verify_model(model_path, catalog["model"], full=full)
    model = catalog["model"]
    if depth_model in ("high", "auto"):
        high = extra_model(root, catalog, "depth_high", full=full)
        if high is not None:
            model_path, model = high, extras()["depth_high"]
        elif depth_model == "high":
            raise RuntimeError("高质量深度模型未安装")
    return {"ready": True, "runtime_root": str(root), "python": str(python),
            "model_path": str(model_path), "model_id": model["id"],
            "model_revision": model["revision"], "model_sha256": model["sha256"],
            "provider": catalog["provider"],
            "versions": versions, "catalog_sha256": marker["catalog_sha256"],
            "requirements_sha256": marker["requirements_sha256"],
            "python_version": state.get("python_version"),
            "verified_at": state.get("verified_at")}


def verify_background(root, full=False):
    """Depth remains usable when the separately prepared background weight is missing."""
    result = verify_runtime(root, full=full)
    root, catalog, _ = _owned_root(root)
    model = catalog["background_model"]
    model_path = _model_path(root, catalog, "background_model")
    _verify_model(model_path, model, full=full)
    result.update(model_path=str(model_path), model_id=model["id"], model_revision=model["revision"],
                  model_sha256=model["sha256"])
    fp16 = extra_model(root, catalog, "background_fp16", full=full)
    if fp16 is not None:
        result.update(dml_model_path=str(fp16), dml_model_sha256=extras()["background_fp16"]["sha256"])
    return result


def verify_upscale(root, full=False):
    """Verify the optional, pinned RealESRGAN model without network access."""
    result = verify_runtime(root, full=full)
    root, catalog, _ = _owned_root(root)
    path, model = _extra_path(root, catalog, "upscale")
    _verify_model(path, model, full=full)
    result.update(model_path=str(path), model_id=model["id"], model_revision=model["revision"],
                  model_sha256=model["sha256"])
    return result


def _environment():
    env = dict(os.environ)
    for name in ("PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV"):
        env.pop(name, None)
    env["PYTHONNOUSERSITE"] = "1"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return env


def _run(command, progress, cancel, stage, timeout=600):
    flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
    # The worker continuously reads its control pipe. Inheriting that synchronous
    # stdin handle can block nested Python startup on Windows; installers are
    # noninteractive and must never consume JSONL control input.
    process = subprocess.Popen([str(part) for part in command], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT, env=_environment(),
                               creationflags=flags, text=True, encoding="utf-8", errors="replace")
    started = time.monotonic()
    last_progress = started
    try:
        while True:
            _cancelled(cancel)
            if time.monotonic() - started > timeout:
                raise RuntimeError(f"{stage} 超时")
            try:
                output, _ = process.communicate(timeout=0.2)
                break
            except subprocess.TimeoutExpired:
                if time.monotonic() - last_progress >= 5:
                    progress(stage, {"elapsed_seconds": round(time.monotonic() - started, 1)})
                    last_progress = time.monotonic()
        if process.returncode:
            raise RuntimeError(f"{stage} 失败（{process.returncode}）：{output[-6000:]}")
        return output
    finally:
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=5)


_BASE_PYTHON_MODULE = None


def _base_python_module():
    # Also works for the standalone worker and source-loaded unit tests.
    global _BASE_PYTHON_MODULE
    if _BASE_PYTHON_MODULE is None:
        import importlib.util
        spec = importlib.util.spec_from_file_location("isb_base_python", HERE / "base_python.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        _BASE_PYTHON_MODULE = module
    return _BASE_PYTHON_MODULE


def _ensure_base_python(root, progress, cancel, *, archive=None, allow_network=False):
    try:
        return _base_python_module().ensure(root, progress, cancel, archive=archive, allow_network=allow_network)
    except InterruptedError as exc:
        raise CancelledError("任务已取消") from exc


def _base_python(progress, cancel, python_spec=None, *, root=None, allow_network=False):
    python_spec = python_spec or {"major": 3, "minor": 10, "bits": 64}
    expected = [python_spec["major"], python_spec["minor"], python_spec["bits"]]
    if root is not None and expected == [3, 11, 64]:
        private = _base_python_module()
        # New online installs own their interpreter; existing healthy venvs do
        # not enter here and are never migrated just because Blender changed.
        if allow_network or (Path(root) / "python").exists() or private.cached_archive(root).exists():
            return str(_ensure_base_python(root, progress, cancel, allow_network=allow_network))
    candidates = [sys.executable, shutil.which("python"), "C:/Program Files/Python310/python.exe"]
    query = "import sys,struct,json; print(json.dumps([sys.version_info.major,sys.version_info.minor,struct.calcsize('P')*8]))"
    for candidate in dict.fromkeys(item for item in candidates if item):
        if not Path(candidate).is_file():
            continue
        try:
            output = _run([candidate, "-I", "-B", "-c", query], progress, cancel, "python_check", 20)
            if json.loads(output.strip()) == expected:
                return str(Path(candidate).resolve())
        except CancelledError:
            raise
        except (RuntimeError, ValueError):
            continue
    raise RuntimeError(f"需要 Python {expected[0]}.{expected[1]} x64；请使用包含 Python 的新版基础离线包，或允许联网准备")


def _reuse_model(root, catalog, progress, cancel, model_key):
    """Copy a verified known local cache into this owned root; never mutate it."""
    model = catalog[model_key]
    local = Path(os.environ.get("LOCALAPPDATA", Path.home())) / "ImageSceneBuilder"
    candidates = [root.parent / "runtime-v1", root.parent / "runtime-v2",
                  local / "runtime-v1", local / "runtime-v2"]
    for candidate in dict.fromkeys(candidates):
        if candidate.absolute() == root.absolute() or not (candidate / ".isb-runtime.json").is_file():
            continue
        try:
            source_root, source_catalog, _ = _owned_root(candidate)
            source_model = source_catalog.get(model_key, {})
            if any(source_model.get(key) != model[key] for key in ("id", "revision", "filename", "size", "sha256")):
                continue
            source = _model_path(source_root, source_catalog, model_key)
            _verify_model(source, model, cancel, full=True)
        except CancelledError:
            raise
        except (OSError, ValueError, RuntimeError, KeyError):
            continue
        destination = _model_path(root, catalog, model_key)
        destination.parent.mkdir(parents=True, exist_ok=True)
        if destination.parent.is_symlink():
            raise RuntimeError("模型缓存目录不能是符号链接")
        temporary = destination.with_name(destination.name + "." + uuid.uuid4().hex + ".part")
        try:
            with source.open("rb") as original, temporary.open("xb") as copied:
                while chunk := original.read(1024 * 1024):
                    _cancelled(cancel)
                    copied.write(chunk)
                copied.flush()
                os.fsync(copied.fileno())
            _verify_model(temporary, model, cancel, full=True)
            _cancelled(cancel)
            os.replace(temporary, destination)
        finally:
            temporary.unlink(missing_ok=True)
        progress("model_reused", {"bytes": model["size"], "source": str(source_root), "model_id": model["id"]})
        return True
    return False


@contextmanager
def _prepare_lock(root):
    # Kernel locks are released even if the process crashes; no stale PID lock is left behind.
    stream = (root / ".prepare.lock").open("a+b")
    try:
        stream.seek(0, 2)
        if stream.tell() == 0:
            stream.write(b"0")
            stream.flush()
        stream.seek(0)
        if os.name == "nt":
            import msvcrt
            try:
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError as exc:
                raise RuntimeError("该 runtime 正在由另一个进程准备") from exc
        else:
            import fcntl
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield
    finally:
        stream.close()


def _download_model(root, catalog, progress, cancel, model_key="model", spec=None, destination=None):
    model = spec or catalog[model_key]
    destination = destination or _model_path(root, catalog, model_key)
    if destination.exists():
        _verify_model(destination, model, cancel, full=True)
        progress("model_cached", {"bytes": model["size"]})
        return
    if spec is None and _reuse_model(root, catalog, progress, cancel, model_key):
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.parent.is_symlink():
        raise RuntimeError("模型缓存目录不能是符号链接")
    temporary = destination.with_name(destination.name + "." + uuid.uuid4().hex + ".part")
    digest = hashlib.sha256()
    received = 0
    try:
        request = urllib.request.Request(model["url"], headers={"User-Agent": "ImageSceneBuilder/0.5"})
        with urllib.request.urlopen(request, timeout=30) as response, temporary.open("xb") as output:
            if response.status != 200 or not response.url.startswith("https://"):
                raise RuntimeError("模型下载响应无效")
            length = response.headers.get("Content-Length")
            if length is not None and int(length) != model["size"]:
                raise RuntimeError("模型下载 Content-Length 不匹配")
            while True:
                _cancelled(cancel)
                chunk = response.read(1024 * 1024)
                if not chunk:
                    break
                received += len(chunk)
                if received > model["size"]:
                    raise RuntimeError("模型下载超过预期大小")
                output.write(chunk)
                digest.update(chunk)
                progress("model_download", {"received": received, "total": model["size"]})
            output.flush()
            os.fsync(output.fileno())
        _cancelled(cancel)
        if received != model["size"] or digest.hexdigest() != model["sha256"]:
            raise RuntimeError("模型下载大小或 SHA256 不匹配")
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)


DML = "DmlExecutionProvider"
BUNDLE_FORMAT = "isb-runtime-bundle-1"
MAX_BUNDLE_BYTES = 4 * 1024 ** 3


def extras():
    """Optional add-ons to the DirectML catalog; not part of the runtime marker."""
    return _read_json(HERE / "extras311.json", limit=262144)


def _extra_path(root, catalog, name):
    """models/<id-revision>/<file> for an optional extra model."""
    spec = extras()[name]
    if name == "background_fp16":
        return _model_path(root, catalog, "background_model").with_name(spec["filename"]), spec
    return root / "models" / (spec["id"] + "-" + spec["revision"]) / spec["filename"], spec


def extra_model(root, catalog, name, full=False):
    """Verified path of an optional extra model, or None when absent/invalid."""
    if name != "upscale" and catalog.get("provider") != DML:
        return None
    try:
        path, spec = _extra_path(Path(root), catalog, name)
        if not spec.get("sha256") or not path.is_file():
            return None
        _verify_model(path, spec, full=full)
        return path
    except (OSError, ValueError, RuntimeError, KeyError):
        return None


def _requirements(dependencies, offline):
    if offline:
        lines = [f"{item['name']}=={item['version']} --hash=sha256:{item['sha256']}" for item in dependencies]
    else:
        lines = [f"{item['name']} @ {item['url']} --hash=sha256:{item['sha256']}" for item in dependencies]
    return "\n".join(lines) + "\n"


def _pip_install(python, requirements, progress, cancel, stage, wheels=None, force=False):
    """Hash-locked binary install from PyPI, or from a local wheel folder."""
    lock = Path(requirements)
    source = (["--no-index", "--find-links", str(wheels)] if wheels else ["--index-url", "https://pypi.org/simple"])
    _run([python, "-I", "-B", "-m", "pip", "--isolated", "install", "--disable-pip-version-check",
          "--no-cache-dir", "--only-binary=:all:", "--require-hashes", "--no-deps", *source,
          *(["--force-reinstall"] if force else []), "-r", lock], progress, cancel, stage)


def _install_environment(root, catalog, marker, progress, cancel, force_reinstall=False, wheels=None, allow_network=False):
    python = root / "venv" / "Scripts" / "python.exe"
    problem = venv_problem(root)
    if problem:
        # Resolve a usable external bootstrap before changing any files. Models
        # and an existing Pro child never belong to this rebuild target.
        _owned_root(root)
        venv = root / "venv"
        _no_reparse(venv)
        base = _base_python(progress, cancel, catalog.get("python"), root=root, allow_network=allow_network)
        if Path(base).resolve().is_relative_to(venv.resolve()):
            raise RuntimeError("修复环境需要目标 venv 以外的 Python")
        if venv.resolve() != root.resolve() / "venv":
            raise RuntimeError("venv 重建目标超出环境目录")
        _cancelled(cancel)
        if venv.exists():
            if not venv.is_dir():
                raise RuntimeError("venv 不是可重建的目录")
            progress("rebuild_venv", {"reason": problem})
            shutil.rmtree(venv)
        progress("create_venv", {"base_python": base})
        _run([base, "-I", "-B", "-m", "venv", "--copies", venv], progress, cancel, "create_venv", 120)
    progress("install_dependencies", {"count": len(catalog["dependencies"])})
    if wheels:
        lock = root / ".offline-requirements.txt"
        lock.write_text(_requirements(catalog["dependencies"], offline=True), encoding="utf-8")
        try:
            _pip_install(python, lock, progress, cancel, "install_dependencies", wheels=wheels, force=force_reinstall)
        finally:
            lock.unlink(missing_ok=True)
    else:
        _pip_install(python, lock_path_for_root(root), progress, cancel, "install_dependencies", force=force_reinstall)
    _run([python, "-I", "-B", "-m", "pip", "check"], progress, cancel, "pip_check", 60)
    names = [item["name"] for item in catalog["dependencies"]]
    query = ("import importlib.metadata as m,json,sys,onnxruntime as o,numpy,PIL; "
             f"print(json.dumps({{'versions':{{n:m.version(n) for n in {names!r}}},"
             "'providers':o.get_available_providers(),'python_version':sys.version}))")
    state = json.loads(_run([python, "-I", "-B", "-c", query], progress, cancel, "import_check", 60))
    if catalog["provider"] not in state["providers"]:
        raise RuntimeError(catalog["provider"] + " 不可用")
    if state["versions"] != {item["name"]: item["version"] for item in catalog["dependencies"]}:
        raise RuntimeError("安装后的依赖版本与锁文件不匹配")
    return state


def _write_environment(root, catalog, marker, state):
    state.update({"catalog_sha256": marker["catalog_sha256"], "requirements_sha256": marker["requirements_sha256"],
                  "provider": catalog["provider"], "verified_at": time.strftime("%Y-%m-%dT%H:%M:%S%z")})
    _atomic_json(root / "environment.json", state)


def prepare_runtime(root, progress=lambda stage, detail: None,
                    cancel=lambda: False, allow_network=False, force_reinstall=False, profile=None,
                    high_depth=False, bundle=None, upscale=False):
    """Only allow_network=True may create/install/download; a bundle installs offline."""
    _cancelled(cancel)
    if bundle:
        return install_bundle(root, bundle, progress, cancel)
    if force_reinstall and not allow_network:
        raise ValueError("修复依赖环境需要显式允许联网")
    if not allow_network:
        return verify_upscale(root, full=True) if upscale else verify_runtime(root, full=True)
    root, catalog, marker = _owned_root(root, create=True, profile=profile)
    with _prepare_lock(root):
        try:
            if force_reinstall:
                raise RuntimeError("explicit repair")
            result = verify_runtime(root, full=True)
        except (OSError, ValueError, RuntimeError):
            # A corrupt existing weight is never silently replaced by this preparer.
            model_path = _model_path(root, catalog)
            if model_path.exists():
                _verify_model(model_path, catalog["model"], cancel, full=True)
            state = _install_environment(root, catalog, marker, progress, cancel, force_reinstall, allow_network=True)
            _download_model(root, catalog, progress, cancel)
            _cancelled(cancel)
            _write_environment(root, catalog, marker, state)
            result = verify_runtime(root, full=True)
        if high_depth and catalog.get("provider") == DML:
            path, spec = _extra_path(root, catalog, "depth_high")
            _download_model(root, catalog, progress, cancel, spec=spec, destination=path)
        if upscale:
            path, spec = _extra_path(root, catalog, "upscale")
            _download_model(root, catalog, progress, cancel, spec=spec, destination=path)
        progress("ready", {"model_id": result["model_id"], "provider": result["provider"]})
        return result


def _convert_fp16(root, catalog, progress, cancel, output):
    """Run the pinned converter in a throwaway venv; returns the output SHA-256."""
    source = _model_path(root, catalog, "background_model")
    _verify_model(source, catalog["background_model"], cancel)
    converter = root / ".converter-venv"
    lock = root / ".converter-requirements.txt"
    try:
        if converter.exists():
            shutil.rmtree(converter)
        base = _base_python(progress, cancel, catalog.get("python"), root=root, allow_network=True)
        progress("create_converter", {"base_python": base})
        _run([base, "-I", "-B", "-m", "venv", "--copies", converter], progress, cancel, "create_converter", 120)
        python = converter / "Scripts" / "python.exe"
        lock.write_text(_requirements(extras()["converter"]["dependencies"], offline=False), encoding="utf-8")
        _pip_install(python, lock, progress, cancel, "install_converter")
        progress("convert_fp16", {"model_id": extras()["background_fp16"]["id"]})
        stdout = _run([python, "-I", "-B", HERE / "convert_fp16.py", source, output], progress, cancel, "convert_fp16", 600)
        return stdout.strip().splitlines()[-1].strip()
    finally:
        lock.unlink(missing_ok=True)
        if converter.exists():
            shutil.rmtree(converter, ignore_errors=True)


def ensure_fp16(root, progress=lambda stage, detail: None, cancel=lambda: False, allow_network=False):
    """Create the DirectML fp16 BiRefNet once, in a throwaway converter venv.

    The converter wheels are hash-pinned in extras311.json and installed only
    into ``.converter-venv`` (deleted afterwards); the runtime venv is untouched.
    The output must match the pinned SHA-256 of the reference conversion.
    """
    root, catalog, _ = _owned_root(root)
    if catalog.get("provider") != DML:
        return None
    existing = extra_model(root, catalog, "background_fp16")
    if existing is not None:
        return existing
    path, spec = _extra_path(root, catalog, "background_fp16")
    if not allow_network or not spec.get("sha256"):
        return None
    temporary = path.with_name(path.name + "." + uuid.uuid4().hex + ".part")
    try:
        digest = _convert_fp16(root, catalog, progress, cancel, temporary)
        if digest != spec["sha256"] or temporary.stat().st_size != spec["size"]:
            raise RuntimeError("fp16 转换结果与锁定的 SHA256 不符")
        os.replace(temporary, path)
        _verify_model(path, spec, cancel, full=True)
        return path
    finally:
        temporary.unlink(missing_ok=True)


def convert_reference(root, output, progress=lambda stage, detail: None):
    """Development: produce the reference fp16 file and report its identity."""
    root, catalog, _ = _owned_root(root)
    output = Path(output)
    digest = _convert_fp16(root, catalog, progress, lambda: False, output)
    return {"sha256": digest, "size": output.stat().st_size}


def prepare_background(root, progress=lambda stage, detail: None,
                       cancel=lambda: False, allow_network=False, force_reinstall=False, profile=None,
                       high_depth=False, bundle=None, upscale=False):
    _cancelled(cancel)
    if bundle:
        return install_bundle(root, bundle, progress, cancel)
    if force_reinstall and not allow_network:
        raise ValueError("修复依赖环境需要显式允许联网")
    if not allow_network:
        if upscale:
            verify_upscale(root, full=True)
        return verify_background(root, full=True)
    prepare_runtime(root, progress, cancel, allow_network=True, force_reinstall=force_reinstall,
                    profile=profile, high_depth=high_depth, upscale=upscale)
    root, catalog, _ = _owned_root(root)
    with _prepare_lock(root):
        _download_model(root, catalog, progress, cancel, "background_model")
        try:
            ensure_fp16(root, progress, cancel, allow_network=True)
        except CancelledError:
            raise
        except Exception as exc:
            # The fp32 model remains fully usable; fp16 only saves GPU memory/time.
            progress("fp16_skipped", {"detail": str(exc)[:300]})
        result = verify_background(root, full=True)
        progress("ready", {"model_id": result["model_id"], "provider": result["provider"]})
        return result


def _bundle_manifest(archive):
    info = archive.getinfo("manifest.json")
    if info.file_size > 1024 * 1024:
        raise RuntimeError("离线包清单过大")
    manifest = json.loads(archive.read(info).decode("utf-8"))
    if not isinstance(manifest, dict) or manifest.get("format") != BUNDLE_FORMAT:
        raise RuntimeError("不是本插件的离线依赖包")
    return manifest


def _validate_bundle_manifest(archive, manifest, catalog, catalog_hash, requirements_hash):
    """Reject incompatible or incomplete bundles before creating an environment."""
    expected_header = {"catalog_sha256": catalog_hash, "requirements_sha256": requirements_hash,
                       "provider": catalog["provider"], "python_minor": 11, "platform": "win_amd64"}
    if any(manifest.get(key) != value for key, value in expected_header.items()):
        raise RuntimeError("离线包与当前插件版本不匹配，请使用同一版本生成的依赖包")
    expected_wheels = {item["wheel"]: {"file": item["wheel"], "size": item["size"], "sha256": item["sha256"]}
                       for item in catalog["dependencies"]}
    wheels = manifest.get("wheels")
    if (not isinstance(wheels, list) or len(wheels) != len(expected_wheels)
            or any(not isinstance(item, dict) or not isinstance(item.get("file"), str)
                   or item["file"] not in expected_wheels
                   or item != expected_wheels[item["file"]] for item in wheels)
            or len({item["file"] for item in wheels}) != len(expected_wheels)):
        raise RuntimeError("离线包依赖清单与当前版本不匹配")
    models = manifest.get("models")
    required = {"model", "background_model"}
    if (not isinstance(models, dict) or not required <= set(models)
            or set(models) - required - {"background_fp16", "depth_high", "upscale"}):
        raise RuntimeError("离线包模型清单与当前版本不匹配")
    # 0.14.1-0.15.x bundles have identical pinned base/extras models, but no
    # optional upscale file. Preserve them without accepting unknown manifests.
    old_extras = "6626abe5d9e601bb30b406ab77ca5371a109472e2246fede7b62ea2a254f2800"
    if (manifest.get("extras_sha256") != _sha256(HERE / "extras311.json")
            and not (manifest.get("extras_sha256") == old_extras and "upscale" not in models)):
        raise RuntimeError("离线包与当前插件版本不匹配，请使用同一版本生成的依赖包")
    extra_specs = extras()
    members = {"wheels/" + item["file"]: item["size"] for item in wheels}
    for key, item in models.items():
        spec = catalog[key] if key in required else extra_specs[key]
        expected = {"file": f"models/{key}/{spec['filename']}", "size": spec["size"],
                    "sha256": spec["sha256"], "id": spec["id"]}
        if item != expected:
            raise RuntimeError("离线包模型清单与当前版本不匹配：" + key)
        members[expected["file"]] = spec["size"]
    names = archive.namelist()
    if len(names) != len(set(names)):
        raise RuntimeError("离线包包含重复文件")
    if "python_runtime" in manifest:
        expected_python = _base_python_module().bundle_entry()
        if manifest["python_runtime"] != expected_python:
            raise RuntimeError("离线包 Python 清单与锁定版本不匹配")
        members[expected_python["file"]] = expected_python["size"]
    for name, size in members.items():
        if name not in names or archive.getinfo(name).file_size != size:
            raise RuntimeError("离线包文件缺失或大小不匹配：" + name)


def _extract_verified(archive, name, destination, size, sha256, cancel):
    member = archive.getinfo(name)
    if member.file_size != size or "/" not in name or ".." in Path(name).parts or Path(name).is_absolute():
        raise RuntimeError("离线包文件无效：" + name)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + "." + uuid.uuid4().hex + ".part")
    digest = hashlib.sha256()
    try:
        with archive.open(member) as source, temporary.open("xb") as output:
            while chunk := source.read(1024 * 1024):
                _cancelled(cancel)
                digest.update(chunk)
                output.write(chunk)
            output.flush()
            os.fsync(output.fileno())
        if digest.hexdigest() != sha256:
            raise RuntimeError("离线包文件 SHA256 不匹配：" + name)
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)


def install_bundle(root, bundle, progress=lambda stage, detail: None, cancel=lambda: False):
    """Prepare a DirectML runtime entirely from a local bundle ZIP (no network).

    The bundle must have been built for exactly this add-on's catalog and lock;
    every wheel and model is SHA-256 verified while extracting.
    """
    import zipfile
    bundle = Path(bundle)
    if not bundle.is_absolute() or not bundle.is_file() or bundle.suffix.lower() != ".zip" or bundle.stat().st_size > MAX_BUNDLE_BYTES:
        raise RuntimeError("请选择本插件的离线依赖包 ZIP")
    catalog, catalog_hash, requirements_hash = _catalog(11, "directml")
    with zipfile.ZipFile(bundle) as archive:
        manifest = _bundle_manifest(archive)
        _validate_bundle_manifest(archive, manifest, catalog, catalog_hash, requirements_hash)
        root, catalog, marker = _owned_root(root, create=True, profile="directml")
        if marker["catalog_sha256"] != catalog_hash:
            raise RuntimeError("目标目录已是其他类型环境，请选择新的环境目录")
        with _prepare_lock(root):
            wheels = root / ".offline-wheels"
            try:
                if "python_runtime" in manifest:
                    _ensure_base_python(root, progress, cancel, archive=archive)
                expected = {item["wheel"]: item for item in catalog["dependencies"]}
                for name, item in expected.items():
                    progress("extract_wheel", {"detail": name})
                    _extract_verified(archive, "wheels/" + name, wheels / name, item["size"], item["sha256"], cancel)
                state = _install_environment(root, catalog, marker, progress, cancel, wheels=wheels)
            finally:
                if wheels.exists():
                    shutil.rmtree(wheels, ignore_errors=True)
            models = manifest.get("models", {})
            for key in ("model", "background_model"):
                spec = catalog[key]
                destination = _model_path(root, catalog, key)
                if not destination.is_file():
                    progress("extract_model", {"model_id": spec["id"]})
                    _extract_verified(archive, models[key]["file"], destination, spec["size"], spec["sha256"], cancel)
                _verify_model(destination, spec, cancel)
            for key in ("background_fp16", "depth_high", "upscale"):
                if key in models:
                    destination, spec = _extra_path(root, catalog, key)
                    if spec.get("sha256") and not destination.is_file():
                        progress("extract_model", {"model_id": spec["id"]})
                        _extract_verified(archive, models[key]["file"], destination, spec["size"], spec["sha256"], cancel)
                    _verify_model(destination, spec, cancel, full=True)
            _write_environment(root, catalog, marker, state)
            result = verify_background(root, full=True)
            progress("ready", {"model_id": result["model_id"], "provider": result["provider"]})
            return result


def main():
    parser = argparse.ArgumentParser(description="Prepare the isolated Image Scene Builder runtime")
    parser.add_argument("--root", required=True)
    parser.add_argument("--allow-network", action="store_true")
    parser.add_argument("--background", action="store_true")
    parser.add_argument("--profile", choices=("cpu", "directml"))
    parser.add_argument("--high-depth", action="store_true")
    parser.add_argument("--upscale", action="store_true")
    parser.add_argument("--bundle")
    args = parser.parse_args()
    def progress(stage, detail):
        print(json.dumps({"stage": stage, "detail": detail}, ensure_ascii=False), flush=True)
    operation = prepare_background if args.background else prepare_runtime
    result = operation(args.root, progress=progress, allow_network=args.allow_network, profile=args.profile,
                       high_depth=args.high_depth, bundle=args.bundle, upscale=args.upscale)
    print(json.dumps({"result": result}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
