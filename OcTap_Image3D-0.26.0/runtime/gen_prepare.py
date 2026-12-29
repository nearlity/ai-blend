"""Independent, pinned Windows CP311 TripoSR provisioning; never imports torch.

The installed badge describes files, not a successful CUDA inference. No legacy
ONNX environment is adopted or changed; generation never selects another model.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import platform
import shutil
import stat
import subprocess
import time
import urllib.request
import uuid
import zipfile
import tarfile

try:
    from . import prepare as common
except ImportError:
    import prepare as common

HERE = Path(__file__).resolve().parent
OWNER = "image-scene-builder-gen-runtime-v1"
PROVIDER = "PyTorchCUDA"
BUNDLE_FORMAT = "isb-gen-runtime-bundle-1"
MAX_MANIFEST = 65536
MAX_BUNDLE_BYTES = 12 * 1024 ** 3
_VERIFIED = {}


def _read(path, limit=262144):
    _no_links(path)
    return common._read_json(path, limit=limit)


def _no_links(path):
    for part in (Path(path), *Path(path).parents):
        try:
            info = part.lstat()
        except FileNotFoundError:
            continue
        if stat.S_ISLNK(info.st_mode) or getattr(info, "st_file_attributes", 0) & 0x400:
            raise RuntimeError("生成 环境不允许符号链接或重解析目录")


def _relative(value):
    if (not isinstance(value, str) or not value or "\\" in value or ":" in value
            or "\0" in value or value.startswith("/")
            or any(p in ("", ".", "..") for p in value.split("/"))):
        raise RuntimeError("生成 包含无效相对路径")
    return PurePosixPath(value)


def catalog():
    return _read(HERE / "gen_catalog.json")


def model_spec():
    return catalog()["model"]


def catalog_for_root(root=None):
    data = catalog()
    # Only small bundled metadata is hashed here, never installed model bodies.
    hashes = []
    for name in ("gen_catalog.json", "gen_requirements.lock"):
        path = HERE / name
        _no_links(path)
        if path.stat().st_size > 262144:
            raise RuntimeError("生成 锁文件过大")
        hashes.append(hashlib.sha256(path.read_bytes()).hexdigest())
    result = data, *hashes
    if root is not None and (Path(root) / ".isb-runtime.json").exists():
        if _read(Path(root) / ".isb-runtime.json") != _marker(result):
            raise RuntimeError("目标不是当前 生成 独立环境，拒绝修改")
    return result


def _marker(info):
    return {"schema_version": 1, "owner": OWNER,
            "catalog_sha256": info[1], "requirements_sha256": info[2]}


def _root(root, create=False):
    root = Path(root).absolute()
    _no_links(root)
    info = catalog_for_root(root)
    marker = _marker(info)
    if create:
        root.mkdir(parents=True, exist_ok=True)
        if not any(root.iterdir()):
            with (root / ".isb-runtime.json").open("x", encoding="utf-8") as stream:
                json.dump(marker, stream)
    if not root.is_dir() or _read(root / ".isb-runtime.json") != marker:
        raise RuntimeError("生成 环境尚未准备，或目录不属于本插件")
    return root, info[0], marker


def artifacts(data=None):
    """Fixed archive members; shared by installer and offline builder."""
    data = data or catalog()
    yield "python/" + data["python_runtime"]["filename"], data["python_runtime"]
    for item in data["dependencies"]:
        yield "wheels/" + item["wheel"], item
    for item in data["sources"]:
        yield "sources/" + item["filename"], item
    model = data["model"]
    yield "models/" + model["filename"], model
    for item in data["resources"]:
        yield item["path"], item
    yield "sources/" + data["vendor"]["filename"], data["vendor"]


def _model_path(root, data):
    return root / str(_relative(data["model"]["path"]))


def python_path(root):
    return Path(root) / "venv/Scripts/python.exe"


def _versions(data):
    return {**{d["name"]: d["version"] for d in data["dependencies"]},
            data["vendor"]["name"]: data["vendor"]["version"]}


def _check_file(path, spec, full=False, cancel=lambda: False):
    _no_links(path)
    if not path.is_file() or path.stat().st_size != spec["size"]:
        raise RuntimeError("生成 文件缺失或大小不匹配：" + path.name)
    if full:
        identity = common._file_identity(path)
        key = (str(path), tuple(identity.values()), spec["sha256"])
        # Explicit verification never trusts cached hashes.
        if common._sha256(path, cancel) != spec["sha256"]:
            _VERIFIED.pop(key, None)
            raise RuntimeError("生成 文件 SHA256 不匹配：" + path.name)
        _VERIFIED[key] = True


def _verify_file(path, spec, full=False):
    _check_file(path, spec)
    identity = common._file_identity(path)
    key = (str(path), tuple(identity.values()), spec["sha256"])
    if full or key not in _VERIFIED:
        _check_file(path, spec, full=True)


def _installed_files(root, data):
    for relative, spec in data["python_runtime"]["required_files"].items():
        yield root / "python" / str(_relative(relative)), spec
    for source in data["sources"]:
        for relative, spec in source["installed_files"].items():
            yield root / "sources" / source["id"] / str(_relative(relative)), spec
    yield _model_path(root, data), data["model"]
    for item in data["resources"]:
        yield root / str(_relative(item["path"])), item
    for relative, spec in data["vendor"]["installed_files"].items():
        yield root / "venv/Lib/site-packages" / str(_relative(relative)), spec


def _environment_record(root, data, marker):
    state = _read(root / "environment.json")
    versions = _versions(data)
    if (state.get("versions") != versions or state.get("provider") != PROVIDER
            or state.get("catalog_sha256") != marker["catalog_sha256"]
            or state.get("requirements_sha256") != marker["requirements_sha256"]):
        raise RuntimeError("生成 依赖记录与锁文件不匹配")
    python = root / "venv/Scripts/python.exe"
    _no_links(python)
    if not python.is_file():
        raise RuntimeError("缺少 生成 独立 Python")
    _venv_config(root)
    if not (root / "venv/Lib/site-packages/pip/__main__.py").is_file():
        raise RuntimeError("生成环境缺少 pip")
    return state


def _venv_config(root):
    cfg = root / "venv/pyvenv.cfg"
    _no_links(cfg)
    if not cfg.is_file() or cfg.stat().st_size > 65536:
        raise RuntimeError("缺少 生成 venv 配置")
    values = dict(line.split("=", 1) for line in cfg.read_text(encoding="utf-8").splitlines() if "=" in line)
    values = {k.strip(): v.strip() for k, v in values.items()}
    if (values.get("include-system-site-packages", "").lower() != "false"
            or Path(values.get("home", "")).resolve() != (root / "python/tools").resolve()):
        raise RuntimeError("生成 venv 必须由包内 Python 创建且禁止系统 site-packages")


def verify_runtime(root, full=False, depth_model="generate"):
    if depth_model not in ("generate", "gen", "triposr"):
        raise ValueError("生成 仅支持显式 TripoSR 模型，不允许回退")
    root, data, marker = _root(root)
    state = _environment_record(root, data, marker)
    for path, spec in _installed_files(root, data):
        _verify_file(path, spec, full=full)
    if full:
        # environment.json is not proof that installed wheels still import.
        _probe_environment(root, data, lambda *_: None, lambda: False)
    model = data["model"]
    return {"ready": True, "runtime_root": str(root), "python": str(root / "venv/Scripts/python.exe"),
            "model_path": str(_model_path(root, data)), "model_id": model["id"],
            "model_revision": model["revision"], "model_sha256": model["sha256"],
            "provider": PROVIDER, "backend": "triposr", "versions": state["versions"],
            "config_path": str(root / "models/triposr/config.yaml"),
            "dino_config_path": str(root / "models/dino/config.json"),
            "source_paths": [str(root / "sources" / s["id"]) for s in data["sources"]],
            "catalog_sha256": marker["catalog_sha256"], "requirements_sha256": marker["requirements_sha256"],
            "python_version": state.get("python_version"), "verified_at": state.get("verified_at"),
            "cuda_inference_verified": False}


def metadata_status(root):
    """Bounded JSON, file size and link checks only; no hashes/imports/processes."""
    root = Path(root).absolute()
    issues, state = [], "missing"
    try:
        data, cat_hash, lock_hash = catalog_for_root()
        marker = _read(root / ".isb-runtime.json")
        if marker != _marker((data, cat_hash, lock_hash)):
            raise RuntimeError("目标不是 生成 独立环境")
        env = _read(root / "environment.json")
        if env.get("catalog_sha256") != marker.get("catalog_sha256") or env.get("requirements_sha256") != marker.get("requirements_sha256"):
            raise RuntimeError("生成 环境记录不匹配")
        _environment_record(root, data, marker)
        for path, spec in _installed_files(root, data):
            _check_file(path, spec)
        state = "installed"
    except (OSError, ValueError, RuntimeError, KeyError) as exc:
        issues.append(str(exc))
        state = "invalid" if (root / ".isb-runtime.json").exists() else "missing"
    return {"runtime_root": str(root), "python": str(root / "venv/Scripts/python.exe"),
            "provider": PROVIDER, "scan_kind": "metadata_and_file_size",
            "backend": "triposr",
            "depth": {"state": state, "installed": state == "installed", "verified": False,
                      "issues": issues, "label": {"missing": "未准备", "invalid": "需要检查", "installed": "已安装（执行时校验）"}[state],
                      "verified_at": None}}


def _zip_manifest(archive):
    names = archive.namelist()
    if len(names) != len(set(names)) or names.count("manifest.json") != 1:
        raise RuntimeError("生成 离线包有重复或缺失清单")
    info = archive.getinfo("manifest.json")
    if info.file_size > MAX_MANIFEST or stat.S_ISLNK(info.external_attr >> 16):
        raise RuntimeError("生成 离线包清单无效")
    value = json.loads(archive.read(info))
    if not isinstance(value, dict):
        raise RuntimeError("生成 离线包清单必须是对象")
    return value


def is_gen_bundle(path):
    _no_links(path)
    with zipfile.ZipFile(path) as archive:
        return _zip_manifest(archive).get("format") == BUNDLE_FORMAT


def bundle_manifest(data=None):
    data = data or catalog()
    _, cat_hash, lock_hash = catalog_for_root()
    return {"format": BUNDLE_FORMAT, "provider": PROVIDER, "platform": data["platform"],
            "python_minor": 11, "catalog_sha256": cat_hash, "requirements_sha256": lock_hash,
            "artifacts": {name: {"size": spec["size"], "sha256": spec["sha256"]} for name, spec in artifacts(data)}}


def _validate_bundle(archive, data):
    if _zip_manifest(archive) != bundle_manifest(data):
        raise RuntimeError("生成 离线包与当前完整锁不匹配")
    expected = set(bundle_manifest(data)["artifacts"]) | {"manifest.json", "LICENSES.txt"}
    if set(archive.namelist()) != expected:
        raise RuntimeError("生成 离线包文件清单不完整或包含未知文件")
    for name, spec in artifacts(data):
        item = archive.getinfo(name)
        if item.file_size != spec["size"] or stat.S_ISLNK(item.external_attr >> 16):
            raise RuntimeError("生成 离线包文件大小或类型不匹配")


def _download(path, spec, progress, cancel):
    if path.exists():
        _check_file(path, spec, full=True, cancel=cancel)
        return
    _no_links(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + "." + uuid.uuid4().hex + ".part")
    try:
        digest, received, last = hashlib.sha256(), 0, 0.
        request = urllib.request.Request(spec["url"], headers={"User-Agent": "ImageSceneBuilder", "Accept-Encoding": "identity"})
        with urllib.request.urlopen(request, timeout=120) as response, temporary.open("xb") as output:
            if response.status != 200 or not response.url.startswith("https://"):
                raise RuntimeError("生成 下载响应无效")
            length = response.headers.get("Content-Length")
            if length is not None and int(length) != spec["size"]:
                raise RuntimeError("生成 下载长度不匹配")
            while chunk := response.read(1024 * 1024):
                common._cancelled(cancel)
                received += len(chunk)
                if received > spec["size"]:
                    raise RuntimeError("生成 下载超过预期大小")
                output.write(chunk)
                digest.update(chunk)
                if time.monotonic() - last > .5:
                    progress("download", {"detail": path.name, "completed": received, "total": spec["size"]})
                    last = time.monotonic()
            output.flush()
            os.fsync(output.fileno())
        common._cancelled(cancel)
        if received != spec["size"] or digest.hexdigest() != spec["sha256"]:
            raise RuntimeError("生成 下载大小或 SHA256 不匹配")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _extract_tree(archive_path, destination, prefix="", expected=None, cancel=lambda: False):
    """Extract fixed upstream archives without traversal, links or silent replacement."""
    _no_links(destination)
    with zipfile.ZipFile(archive_path) as archive:
        files = {}
        for item in archive.infolist():
            name = item.filename.rstrip("/")
            _relative(name)
            if stat.S_ISLNK(item.external_attr >> 16):
                raise RuntimeError("生成 源码包不允许链接")
            if item.is_dir():
                continue
            if prefix:
                if not name.startswith(prefix + "/"):
                    raise RuntimeError("生成 源码包路径前缀不匹配")
                name = name[len(prefix) + 1:]
            if name.casefold() in {n.casefold() for n in files}:
                raise RuntimeError("生成 源码包包含重复路径")
            files[name] = item
        if expected is not None and set(files) != set(expected):
            raise RuntimeError("生成 源码文件集不匹配")
        for name, item in files.items():
            common._cancelled(cancel)
            target = destination / str(_relative(name))
            _no_links(target)
            spec = expected.get(name) if expected is not None else None
            if target.exists():
                if spec:
                    _check_file(target, spec, full=True, cancel=cancel)
                elif common._sha256(target, cancel) != hashlib.sha256(archive.read(item)).hexdigest():
                    raise RuntimeError("已有 生成 Python 文件损坏，拒绝覆盖")
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            temporary = target.with_name(target.name + "." + uuid.uuid4().hex + ".part")
            try:
                with archive.open(item) as source, temporary.open("xb") as output:
                    while block := source.read(1024 * 1024):
                        common._cancelled(cancel)
                        output.write(block)
                if spec:
                    _check_file(temporary, spec, full=True, cancel=cancel)
                os.replace(temporary, target)
            finally:
                temporary.unlink(missing_ok=True)


def _patch_source(name, body):
    """Only defer optional helpers; model, tokenizer and geometry stay upstream."""
    if name != "tsr/utils.py":
        return body
    source = body.decode("utf-8")
    for old, new in (("import imageio\n", ""), ("import rembg\n", ""),
                     ("        image = rembg.remove(", "        import rembg\n        image = rembg.remove("),
                     ("    # use imageio to save video", "    import imageio\n    # use imageio to save video")):
        if source.count(old) != 1:
            raise RuntimeError("生成源码补丁与锁定版本不匹配")
        source = source.replace(old, new)
    return source.encode("utf-8")


def _write_locked(path, body, spec, cancel):
    common._cancelled(cancel)
    if len(body) != spec["size"] or hashlib.sha256(body).hexdigest() != spec["sha256"]:
        raise RuntimeError("生成解包文件 SHA256 不匹配")
    _no_links(path)
    if path.exists():
        _check_file(path, spec, full=True, cancel=cancel)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + "." + uuid.uuid4().hex + ".part")
    try:
        with temporary.open("xb") as stream:
            stream.write(body)
        common._cancelled(cancel)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _install_source(root, source, cancel):
    with zipfile.ZipFile(root / "downloads/sources" / source["filename"]) as archive:
        names = {}
        prefix = source["archive_prefix"] + "/"
        for item in archive.infolist():
            _relative(item.filename.rstrip("/"))
            if stat.S_ISLNK(item.external_attr >> 16) or not item.filename.startswith(prefix):
                raise RuntimeError("生成源码包含无效路径或链接")
            if item.is_dir():
                continue
            name = item.filename[len(prefix):]
            if name.casefold() in {n.casefold() for n in names}:
                raise RuntimeError("生成源码包含重复路径")
            names[name] = item
        if set(names) != set(source["files"]):
            raise RuntimeError("生成源码文件集不匹配")
        for name, item in names.items():
            spec = source["files"][name]
            if item.file_size != spec["size"]:
                raise RuntimeError("生成源码大小不匹配")
            body = archive.read(item)
            if hashlib.sha256(body).hexdigest() != spec["sha256"]:
                raise RuntimeError("生成原始源码 SHA256 不匹配")
            _write_locked(root / "sources" / source["id"] / str(_relative(name)),
                          _patch_source(name, body), source["installed_files"][name], cancel)


def _install_vendor(root, data, cancel):
    """Copy locked pure Python and original egg-info; never run setup/build."""
    vendor = data["vendor"]
    prefix = vendor["archive_prefix"] + "/"
    with tarfile.open(root / "downloads/sources" / vendor["filename"], "r:gz") as archive:
        names = {}
        for item in archive.getmembers():
            _relative(item.name.rstrip("/"))
            if item.isdir():
                continue
            if not item.isfile() or not item.name.startswith(prefix):
                raise RuntimeError("生成纯 Python 包包含无效路径或链接")
            name = item.name[len(prefix):]
            if name.casefold() in {n.casefold() for n in names}:
                raise RuntimeError("生成纯 Python 包包含重复路径")
            names[name] = item
        if set(names) != set(vendor["files"]):
            raise RuntimeError("生成纯 Python 包文件集不匹配")
        for name, item in names.items():
            spec = vendor["files"][name]
            if item.size != spec["size"]:
                raise RuntimeError("生成纯 Python 文件大小不匹配")
            body = archive.extractfile(item).read()
            if hashlib.sha256(body).hexdigest() != spec["sha256"]:
                raise RuntimeError("生成纯 Python 文件 SHA256 不匹配")
            if name.startswith("src/"):
                relative = name[4:]
                _write_locked(root / "venv/Lib/site-packages" / str(_relative(relative)),
                              body, vendor["installed_files"][relative], cancel)


def _run(root, command, progress, cancel, stage, timeout=1800):
    # Never inherit Blender's TMP pointing at a synced checkout.
    temporary = root / "cache/temp"
    _no_links(temporary)
    temporary.mkdir(parents=True, exist_ok=True)
    env = common._environment()
    env.update(TEMP=str(temporary), TMP=str(temporary), TMPDIR=str(temporary),
               PIP_CACHE_DIR=str(root / "cache/pip"), HF_HOME=str(root / "cache/hf"),
               HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_DATASETS_OFFLINE="1",
               PYTHONDONTWRITEBYTECODE="1")
    process = subprocess.Popen([str(p) for p in command], stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env,
        creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
        text=True, encoding="utf-8", errors="replace")
    start = last = time.monotonic()
    try:
        while True:
            common._cancelled(cancel)
            if time.monotonic() - start > timeout:
                raise RuntimeError("生成 " + stage + " 超时")
            try:
                output, _ = process.communicate(timeout=.2)
                break
            except subprocess.TimeoutExpired:
                if time.monotonic() - last > 5:
                    progress(stage, {"elapsed_seconds": round(time.monotonic() - start, 1)})
                    last = time.monotonic()
        if process.returncode:
            raise RuntimeError("生成 " + stage + " 失败：" + output[-6000:])
        return output
    finally:
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=5)


def _probe_environment(root, data, progress, cancel):
    python = root / "venv/Scripts/python.exe"
    _no_links(python)
    names = list(_versions(data))
    query = ("import warnings; warnings.filterwarnings('ignore'); "
             "import sys,json,importlib.metadata as m,torch,torchvision,mcubes,scipy,PIL,antlr4,omegaconf,transformers,einops,trimesh; "
             f"print(json.dumps({{'versions':{{n:m.version(n) for n in {names!r}}},"
             "'python_version':sys.version,'cuda_build':torch.version.cuda,'prefix':sys.prefix}))")
    state = json.loads(_run(root, [python, "-I", "-B", "-c", query], progress, cancel, "import_check", 180))
    if (state["versions"] != _versions(data)
            or state["cuda_build"] != data["cuda"] or Path(state["prefix"]).resolve() != (root / "venv").resolve()):
        raise RuntimeError("生成 Python/CUDA 依赖与锁文件不匹配")
    return state


def _install_environment(root, data, progress, cancel, force=False):
    python = root / "venv/Scripts/python.exe"
    _no_links(root / "venv")
    _no_links(python)
    _no_links(root / "venv/pyvenv.cfg")
    if (root / "venv/pyvenv.cfg").exists():
        _venv_config(root)
    # venv creates python.exe before ensurepip finishes. Re-running its owned
    # creation is safe and repairs cancellation during that first bootstrap.
    _run(root, [root / "python/tools/python.exe", "-I", "-B", "-m", "venv", "--copies", root / "venv"], progress, cancel, "create_venv", 180)
    _install_vendor(root, data, cancel)
    requirements = root / ".offline-requirements.txt"
    _no_links(requirements)
    requirements.write_text(common._requirements(data["dependencies"], offline=True), encoding="utf-8")
    try:
        _run(root, [python, "-I", "-B", "-m", "pip", "--isolated", "install", "--disable-pip-version-check",
                   "--no-cache-dir", "--only-binary=:all:", "--require-hashes", "--no-deps", "--no-index",
                   "--find-links", root / "downloads/wheels", *(["--force-reinstall"] if force else []),
                   "-r", requirements], progress, cancel, "install_dependencies")
    finally:
        requirements.unlink(missing_ok=True)
    _run(root, [python, "-I", "-B", "-m", "pip", "check"], progress, cancel, "pip_check", 120)
    return _probe_environment(root, data, progress, cancel)


def _check_platform():
    if os.name != "nt" or platform.machine().lower() not in {"amd64", "x86_64"}:
        raise RuntimeError("生成 安装只支持 Windows x64")


def prepare_runtime(root, progress=lambda stage, detail: None, cancel=lambda: False,
                    allow_network=False, force_reinstall=False, profile=None,
                    high_depth=False, bundle=None, upscale=False):
    if profile not in (None, "cuda") or high_depth or upscale:
        raise ValueError("生成 仅准备独立 TripoSR CUDA 环境")
    common._cancelled(cancel)
    if not bundle and not allow_network:
        if force_reinstall:
            raise ValueError("生成 修复需要联网或明确提供离线包")
        return verify_runtime(root, full=True)
    _check_platform()
    data = catalog()
    archive = None
    if bundle:
        path = Path(bundle)
        _no_links(path)
        if not path.is_absolute() or not path.is_file() or path.stat().st_size > MAX_BUNDLE_BYTES:
            raise RuntimeError("请选择有效的 生成 离线包")
        archive = zipfile.ZipFile(path)
        try:
            _validate_bundle(archive, data)
        except Exception:
            archive.close()
            raise
    try:
        root, data, marker = _root(root, create=True)
        with common._prepare_lock(root):
            if not force_reinstall:
                try:
                    return verify_runtime(root, full=True)
                except (OSError, ValueError, RuntimeError, KeyError):
                    pass
            # Full archives + expanded torch + temporary wheel extraction.
            needed = sum(s["size"] for _, s in artifacts(data)) * 3
            if shutil.disk_usage(root).free < needed:
                raise RuntimeError(f"生成 安装需要约 {needed / 1024**3:.1f} GiB 可用空间")
            for name, spec in artifacts(data):
                target = root / "downloads" / name
                progress("prepare_file", {"detail": name, "total": spec["size"]})
                if target.exists():
                    _check_file(target, spec, full=True, cancel=cancel)
                elif archive:
                    _no_links(target)
                    common._extract_verified(archive, name, target, spec["size"], spec["sha256"], cancel)
                else:
                    _download(target, spec, progress, cancel)
            progress("extract_python", {"detail": "Python 3.11（含编译头文件）"})
            _extract_tree(root / "downloads/python" / data["python_runtime"]["filename"], root / "python", cancel=cancel)
            for source in data["sources"]:
                progress("extract_source", {"detail": source["id"]})
                _install_source(root, source, cancel)
            for resource in data["resources"]:
                _write_locked(root / str(_relative(resource["path"])),
                              (root / "downloads" / resource["path"]).read_bytes(), resource, cancel)
            target = _model_path(root, data)
            progress("verify_model", {"detail": data["model"]["id"]})
            if not target.exists():
                _no_links(target)
                target.parent.mkdir(parents=True, exist_ok=True)
                temporary = target.with_name(target.name + "." + uuid.uuid4().hex + ".part")
                try:
                    with (root / "downloads/models" / data["model"]["filename"]).open("rb") as source, temporary.open("xb") as output:
                        while block := source.read(1024 * 1024):
                            common._cancelled(cancel)
                            output.write(block)
                    _check_file(temporary, data["model"], full=True, cancel=cancel)
                    os.replace(temporary, target)
                finally:
                    temporary.unlink(missing_ok=True)
            _check_file(target, data["model"], full=True, cancel=cancel)
            state = _install_environment(root, data, progress, cancel, force_reinstall)
            common._cancelled(cancel)
            state.update(marker, provider=PROVIDER, verified_at=time.strftime("%Y-%m-%dT%H:%M:%S%z"))
            common._atomic_json(root / "environment.json", state)
            result = verify_runtime(root, full=True)
            progress("ready", {"model_id": result["model_id"], "provider": PROVIDER})
            return result
    finally:
        if archive:
            archive.close()
