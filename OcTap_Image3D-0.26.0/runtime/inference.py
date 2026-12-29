"""Local MoGe/BiRefNet inference; package import is stdlib-only and never imports bpy.

The runtime catalog decides the execution provider: CPU-only environments use
``CPUExecutionProvider``; DirectML environments try ``DmlExecutionProvider``
first and fall back to the CPU provider of the same package when no usable
GPU exists or the GPU run fails. The provider actually used is recorded.
"""
from __future__ import annotations

import hashlib
import importlib.metadata
import json
import logging
import math
import os
from pathlib import Path
import shutil
import sys
import threading
import time
import uuid

try:
    from .prepare import CancelledError, _cancelled, verify_runtime, verify_background
    from .dml_devices import selected_adapter
except ImportError:
    from prepare import CancelledError, _cancelled, verify_runtime, verify_background
    from dml_devices import selected_adapter


MAX_PIXELS = 16_777_216
DEFAULT_PARAMS = {"max_side": 1024, "num_tokens": 1200, "mask_threshold": 0.5,
                  "percentile_low": 2.0, "percentile_high": 98.0,
                  "near_is_high": True, "intra_op_threads": 8,
                  "source_orientation": None, "accelerator": "auto", "depth_model": "auto"}
CPU = "CPUExecutionProvider"
DML = "DmlExecutionProvider"
_SESSIONS = {}
# ORT-DirectML can crash when another Session runs after one is destroyed.
# Keep every constructed DML Session alive until this worker process ends,
# including failed validation, cancellation and discarded cache entries.
_DML_LIFETIME = []
_RUN_LOCK = threading.Lock()
LAST_PROVIDER = CPU
LAST_MODEL = None
LOG = logging.getLogger(__name__)
_CAMERA_MODULE = None


def _camera_module():
    """Load the packaged pure-numpy camera math only when inference needs it.

    Workers run this directory as standalone scripts, so a parent-package
    import would execute Blender registration. The path is fixed by the
    installed extension, never supplied by a job or model output.
    """
    global _CAMERA_MODULE
    if _CAMERA_MODULE is None:
        import importlib.util
        path = Path(__file__).resolve().parent.parent / 'geometry' / 'camera.py'
        spec = importlib.util.spec_from_file_location('_isb_runtime_camera', path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        _CAMERA_MODULE = module
    return _CAMERA_MODULE


def camera_metadata(points=None, valid=None, *, intrinsics=None):
    """Add a normalized camera contract without changing the v1 depth assets."""
    camera = _camera_module()
    if intrinsics is None:
        try:
            matrix, shift = camera.infer_intrinsics(points, valid, return_shift=True)
        except ValueError as exc:
            # Old orthographic consumers remain usable when point maps are
            # degenerate or cannot reliably determine a pinhole camera.
            LOG.debug('No reliable camera intrinsics: %s', exc)
            return {}
    else:
        matrix = camera.validate_intrinsics(intrinsics)
        shift = 0.
    return {'intrinsics': matrix.tolist(), 'intrinsics_convention': 'normalized-top-left',
            'camera_axes': 'x-right,y-down,z-forward', 'camera_z_shift': shift}


def _publish_staging(staging, final, cancel):
    # Antivirus/sync clients may briefly hold a new directory on Windows.
    # This is an external-worker wait, never a Blender UI timer wait.
    for attempt in range(8):
        _cancelled(cancel)
        try:
            staging.rename(final)
            return
        except PermissionError as exc:
            if getattr(exc, "winerror", None) not in (5, 32, 33) or attempt == 7:
                raise
            time.sleep(.1 * (attempt + 1))


def _cleanup_staging(staging):
    # Only the fresh UUID directory from this invocation is ever passed here.
    for attempt in range(8):
        try:
            if staging.is_dir():
                shutil.rmtree(staging)
            return
        except PermissionError:
            if attempt == 7:
                logging.getLogger(__name__).exception("Temporary result retained after failed cleanup: %s", staging)
                return
            time.sleep(.1 * (attempt + 1))


def preload_dependencies():
    """Load native extensions on the worker main thread before it starts job threads.

    The pinned Windows NumPy build can stall inside DLL initialization when its
    first import happens on a daemon job thread. This does not create a Session.
    """
    import numpy
    import onnxruntime
    import PIL.Image


def run_upscale(input_path, output_directory, runtime_root, params=None,
                progress=lambda stage, detail: None, cancel=lambda: False):
    """Optional RealESRGAN; kept separate from the depth/background algorithms."""
    if __package__:
        from .upscale import run_upscale as implementation
    else:
        from upscale import run_upscale as implementation
    return implementation(input_path, output_directory, runtime_root, params, progress, cancel)


def _params(params):
    if params is not None and not isinstance(params, dict):
        raise ValueError("推理参数必须为对象")
    if set(params or {}) - set(DEFAULT_PARAMS):
        raise ValueError("未知推理参数；当前仅支持固定 CPU 模型")
    result = dict(DEFAULT_PARAMS, **(params or {}))
    if result["num_tokens"] == 0:
        result["num_tokens"] = 1200  # Resolved per provider in _tokens().
        result["_auto_tokens"] = True
    for name, low, high in (("max_side", 64, 2048), ("num_tokens", 1200, 3600),
                            ("intra_op_threads", 1, 32)):
        if type(result[name]) is not int or not low <= result[name] <= high:
            raise ValueError(f"{name} 必须是 {low}..{high} 的整数")
    if result["accelerator"] not in ("auto", "cpu"):
        raise ValueError("accelerator 必须是 auto 或 cpu")
    if result["depth_model"] not in ("auto", "standard", "high"):
        raise ValueError("depth_model 必须是 auto、standard 或 high")
    for name in ("mask_threshold", "percentile_low", "percentile_high"):
        value = result[name]
        if type(value) not in (int, float) or not math.isfinite(value):
            raise ValueError(f"{name} 必须为有限数值")
    if not 0 <= result["mask_threshold"] <= 1:
        raise ValueError("mask_threshold 超出 0..1")
    if not 0 <= result["percentile_low"] < result["percentile_high"] <= 100:
        raise ValueError("百分位范围无效")
    if type(result["near_is_high"]) is not bool:
        raise ValueError("near_is_high 必须为布尔值")
    orientation = result["source_orientation"]
    if orientation is not None and (type(orientation) is not int or not 1 <= orientation <= 8):
        raise ValueError("source_orientation 必须是 1..8")
    return result


def peak_rss_bytes():
    """Process high-water working set, not instantaneous nor a sampled estimate."""
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes
        class Counters(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD)] + [
                (name, ctypes.c_size_t) for name in (
                    "PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage",
                    "QuotaPagedPoolUsage", "QuotaPeakNonPagedPoolUsage", "QuotaNonPagedPoolUsage",
                    "PagefileUsage", "PeakPagefileUsage")]
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        psapi = ctypes.WinDLL("psapi", use_last_error=True)
        kernel.GetCurrentProcess.restype = wintypes.HANDLE
        psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD]
        info = Counters()
        info.cb = ctypes.sizeof(info)
        if not psapi.GetProcessMemoryInfo(kernel.GetCurrentProcess(), ctypes.byref(info), info.cb):
            raise OSError(ctypes.get_last_error(), "GetProcessMemoryInfo")
        return int(info.PeakWorkingSetSize)
    import resource
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(value if sys.platform == "darwin" else value * 1024)


def _session_options(ort, params, info, provider):
    options = ort.SessionOptions()
    options.intra_op_num_threads = params["intra_op_threads"]
    options.inter_op_num_threads = 1
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    options.log_severity_level = 3
    if provider == DML:
        # DirectML requires sequential execution without memory patterns.
        # Graph fusion is disabled: measured on BiRefNet Swin-T 0.22 s instead
        # of 3.7 s per 1024² run with identical alpha (ORT-DirectML 1.24.4).
        options.enable_mem_pattern = False
        options.add_session_config_entry("ep.dml.disable_graph_fusion", "1")
    elif info["model_id"] == "birefnet-lite-tiny-general":
        # The static 1024px BiRefNet graph otherwise retains a large CPU arena
        # and adds a second allocation pattern on warm runs. Fresh-process
        # regression reduced the repeated-run peak from 10.79 to 5.12 GiB,
        # with byte-identical alpha/RGB and an explicit CPU speed trade-off.
        options.enable_cpu_mem_arena = False
        options.enable_mem_pattern = False
    return options


def _check_contract(candidate, info):
    inputs = {item.name: item for item in candidate.get_inputs()}
    outputs = {item.name: item for item in candidate.get_outputs()}
    if info["model_id"] == "realesr-general-x4v3":
        if (set(inputs) != {"input"} or set(outputs) != {"output"}
                or inputs["input"].type != "tensor(float)" or outputs["output"].type != "tensor(float)"
                or len(inputs["input"].shape) != 4 or inputs["input"].shape[:2] != [1, 3]
                or len(outputs["output"].shape) != 4 or outputs["output"].shape[:2] != [1, 3]):
            raise RuntimeError("模型实际输入输出合同与所选 RealESRGAN 版本不符")
    elif info["model_id"] == "birefnet-lite-tiny-general":
        if (set(inputs) != {"input_image"} or set(outputs) != {"output_image"}
                or inputs["input_image"].type != "tensor(float)"
                or inputs["input_image"].shape != [1, 3, 1024, 1024]
                or outputs["output_image"].type != "tensor(float)"
                or outputs["output_image"].shape != [1, 1, 1024, 1024]):
            raise RuntimeError("模型实际输入输出合同与所选 BiRefNet Tiny General 版本不符")
    elif (set(inputs) != {"image", "num_tokens"}
            or inputs["image"].type != "tensor(float)" or inputs["num_tokens"].type != "tensor(int64)"
            or not {"points", "mask", "normal"}.issubset(outputs)):
        raise RuntimeError("模型实际输入输出合同与所选 MoGe 版本不符")


def _optimized_dml_session(info, params, ort):
    """BiRefNet on DirectML: reuse a locally pre-optimized graph.

    Loading the saved basic-optimized graph with further optimization disabled
    measured 3.1 s instead of 4.9 s per cold session (identical output). The
    derived file lives next to the verified weight, is keyed by the source
    SHA-256 and ONNX Runtime version, and is itself SHA-verified like a model.
    BASIC rewrites run before EP partitioning and are hardware-independent;
    DML graph fusion is disabled. The derived file does not need an adapter key.
    """
    try:
        from .prepare import _verify_model, _sha256, _atomic_json
    except ImportError:
        from prepare import _verify_model, _sha256, _atomic_json
    source = Path(info["model_path"])
    target = source.with_name(source.stem + f".dml-basic-ort{ort.__version__}.onnx")
    sidecar = target.with_suffix(".json")
    try:
        meta = json.loads(sidecar.read_text(encoding="utf-8")) if sidecar.is_file() else None
    except (OSError, ValueError):
        meta = None
    if (isinstance(meta, dict) and meta.get("source_sha256") == info.get("model_sha256")
            and meta.get("ort") == ort.__version__ and target.is_file()):
        _verify_model(target, {"size": meta.get("size"), "sha256": meta.get("sha256")})
        options = _session_options(ort, params, info, DML)
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
        return _retain_dml(ort.InferenceSession(str(target), sess_options=options, providers=_dml_providers()))
    temporary = target.with_name(target.name + "." + uuid.uuid4().hex + ".part")
    options = _session_options(ort, params, info, DML)
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
    options.optimized_model_filepath = str(temporary)
    try:
        session = _retain_dml(ort.InferenceSession(info["model_path"], sess_options=options, providers=_dml_providers()))
        if temporary.is_file():
            os.replace(temporary, target)
            _atomic_json(sidecar, {"source_sha256": info.get("model_sha256"), "ort": ort.__version__,
                                   "size": target.stat().st_size, "sha256": _sha256(target)})
        return session
    finally:
        temporary.unlink(missing_ok=True)


def _retain_dml(session):
    if not any(existing is session for existing in _DML_LIFETIME):
        _DML_LIFETIME.append(session)
    return session


def _dml_providers():
    adapter = selected_adapter()
    if adapter is None:
        raise RuntimeError("未检测到可用显卡，使用 CPU")
    return [(DML, {"device_id": adapter["device_id"]}), CPU]


def _create(info, params, ort, provider):
    options = _session_options(ort, params, info, provider)
    if provider == DML:
        candidate = None
        if info.get("dml_model_path"):
            # fp16 BiRefNet: half the GPU memory, ~30% faster on DirectML.
            info = dict(info, model_path=info["dml_model_path"], model_sha256=info["dml_model_sha256"])
        if info["model_id"] == "birefnet-lite-tiny-general" and info.get("model_sha256"):
            try:
                candidate = _optimized_dml_session(info, params, ort)
            except Exception:
                LOG.exception("Pre-optimized DirectML graph unavailable; loading the original")
        if candidate is None:
            candidate = _retain_dml(ort.InferenceSession(info["model_path"], sess_options=options,
                                             providers=_dml_providers()))
        # A software adapter silently yields CPU only; treat it as CPU.
        actual = candidate.get_providers()[0]
    else:
        candidate = ort.InferenceSession(info["model_path"], sess_options=options, providers=[CPU])
        candidate.disable_fallback()
        if candidate.get_providers() != [CPU]:
            raise RuntimeError("模型实际 provider 不是 CPUExecutionProvider")
        actual = CPU
    _check_contract(candidate, info)
    return candidate, actual


def wanted_provider(info, params):
    return DML if (info.get("provider") == DML and params.get("accelerator", "auto") == "auto"
                   and selected_adapter() is not None) else CPU


# BiRefNet Swin-T at 1024² allocates ~8.8 GiB fp32 / ~5.2 GiB fp16 on DirectML
# (measured RTX 3080 Ti). Smaller cards would page video memory; use the CPU.
BACKGROUND_MIN_VRAM = 10.5 * 2 ** 30
BACKGROUND_MIN_VRAM_FP16 = 7.0 * 2 ** 30
def adapter_memory():
    """Dedicated video memory of the same hardware used by every DML Session."""
    adapter = selected_adapter()
    return adapter["dedicated_video_memory"] if adapter is not None else 0


def _provider_for(kind, info, params):
    provider = wanted_provider(info, params)
    if provider == DML and kind == "background":
        need = BACKGROUND_MIN_VRAM_FP16 if info.get("dml_model_path") else BACKGROUND_MIN_VRAM
        if adapter_memory() < need:
            return CPU
    return provider


def _session(kind, info, params, ort, progress, cancel, provider=None):
    """One cached Session per model kind, so depth and background stay warm."""
    provider = provider or _provider_for(kind, info, params)
    adapter = selected_adapter() if provider == DML else None
    key = (info["model_path"], info.get("dml_model_path"), info["catalog_sha256"], params["intra_op_threads"], provider,
           adapter["device_id"] if adapter is not None else None)
    cached = _SESSIONS.get(kind)
    if cached is not None and cached[0] == key:
        cached[3] = time.monotonic()
        return cached[1], cached[2], True
    _cancelled(cancel)
    progress("load_model", {"model_id": info["model_id"], "provider": provider, "dml_adapter": adapter})
    if adapter is not None:
        LOG.info("Loading %s with DirectML device_id=%d name=%s VendorId=0x%04x dedicated_video_memory=%d",
            info["model_id"], adapter["device_id"], adapter["name"], adapter["vendor_id"], adapter["dedicated_video_memory"])
    drop_session(kind)
    ort.disable_telemetry_events()
    try:
        candidate, actual = _create(info, params, ort, provider)
    except Exception:
        if provider != DML:
            raise
        LOG.exception("DirectML session failed; using CPU for %s", info["model_id"])
        candidate, actual = _create(info, params, ort, CPU)
    if actual == DML:
        _retain_dml(candidate)
    _cancelled(cancel)
    _SESSIONS[kind] = [key, candidate, actual, time.monotonic()]
    return candidate, actual, False


def drop_session(kind):
    cached = _SESSIONS.pop(kind, None)
    if cached is not None and cached[2] == DML:
        _retain_dml(cached[1])


IDLE_RELEASE = {"background": 120.0, "depth": 900.0}


def release_idle_sessions(limits=None):
    """Drop only CPU sessions unused for their idle limit.

    The worker does not call this: with ORT-DirectML 1.24.4, running one
    session after releasing another in the same process crashed (0xC0000005).
    The host frees memory by ending idle worker processes instead.
    """
    limits = IDLE_RELEASE if limits is None else limits
    now = time.monotonic()
    if not _RUN_LOCK.acquire(blocking=False):
        return []
    try:
        released = [kind for kind, item in _SESSIONS.items()
                    if item[2] != DML and now - item[3] > limits.get(kind, 900.0)]
        for kind in released:
            drop_session(kind)
        return released
    finally:
        _RUN_LOCK.release()


def _run_kind(kind, info, params, ort, progress, cancel, outputs, feeds):
    """Run once; a failing GPU run is retried on CPU within the same job."""
    global LAST_PROVIDER, LAST_MODEL
    session, provider, cached = _session(kind, info, params, ort, progress, cancel)
    progress("inference", {"provider": provider, "model_id": info["model_id"],
                           "dml_adapter": selected_adapter() if provider == DML else None})
    try:
        result, seconds = _run_ort(session, outputs, feeds, ort, cancel)
    except CancelledError:
        raise
    except Exception:
        if provider != DML:
            raise
        LOG.exception("DirectML run failed; retrying %s on CPU", info["model_id"])
        requested_key = _SESSIONS[kind][0]
        drop_session(kind)
        session, provider, cached = _session(kind, info, params, ort, progress, cancel, provider=CPU)
        result, seconds = _run_ort(session, outputs, feeds, ort, cancel)
        # Keep this job's successful CPU fallback for the original request key.
        # Retrying GPU each job would retain another failed DML allocation.
        _SESSIONS[kind][0] = requested_key
    LAST_PROVIDER = provider
    LAST_MODEL = (info["model_id"], info["model_revision"])
    return result, seconds, session, provider, cached


def _run_ort(session, outputs, feeds, ort, cancel):
    options = ort.RunOptions()
    done = threading.Event()
    # This helper lives solely in the external worker process; no Blender thread is created.
    def watch_cancel():
        while not done.wait(0.05):
            if cancel():
                options.terminate = True
                return
    watcher = threading.Thread(target=watch_cancel, name="isb-ort-cancel", daemon=True)
    watcher.start()
    started = time.perf_counter()
    try:
        result = session.run(outputs, feeds, options)
    except Exception:
        _cancelled(cancel)
        raise
    finally:
        done.set()
        watcher.join(timeout=1)
    _cancelled(cancel)
    return result, time.perf_counter() - started


BACKGROUND_PARAMS = {"intra_op_threads": 8, "source_orientation": None, "accelerator": "auto"}


def _background_params(params):
    if params is not None and not isinstance(params, dict):
        raise ValueError("去背景参数必须为对象")
    if set(params or {}) - set(BACKGROUND_PARAMS):
        raise ValueError("未知去背景参数；首版保留连续 alpha，不做自动二值化")
    result = dict(BACKGROUND_PARAMS, **(params or {}))
    if type(result["intra_op_threads"]) is not int or not 1 <= result["intra_op_threads"] <= 32:
        raise ValueError("intra_op_threads 必须是 1..32 的整数")
    orientation = result["source_orientation"]
    if orientation is not None and (type(orientation) is not int or not 1 <= orientation <= 8):
        raise ValueError("source_orientation 必须是 1..8")
    if result["accelerator"] not in ("auto", "cpu"):
        raise ValueError("accelerator 必须是 auto 或 cpu")
    return result


_VERSIONS_CHECKED = set()


def _check_versions(info):
    # Installed distributions cannot change underneath a running process
    # without a restart; check each verified environment once per worker.
    key = (info["runtime_root"], tuple(sorted(info["versions"].items())))
    if key in _VERSIONS_CHECKED:
        return
    if Path(sys.prefix).resolve() != (Path(info["runtime_root"]) / "venv").resolve():
        raise RuntimeError("请使用独立 runtime 的 Python 执行推理")
    for name, version in info["versions"].items():
        if importlib.metadata.version(name) != version:
            raise RuntimeError(f"runtime 依赖版本发生变化：{name}")
    _VERSIONS_CHECKED.add(key)


def run_background(input_path, output_directory, runtime_root, params=None,
                   progress=lambda stage, detail: None, cancel=lambda: False):
    """Preserve oriented RGB exactly; publish continuous predicted alpha times source alpha."""
    if not _RUN_LOCK.acquire(blocking=False):
        raise RuntimeError("本 worker 已有推理任务")
    try:
        return _run_background(input_path, output_directory, runtime_root, params, progress, cancel)
    except CancelledError:
        # Termination belongs to this RunOptions, not the shared Session. Keep the
        # Session for an explicit next job; releasing it inside cancellation can
        # spend an unbounded time joining native thread pools on Windows.
        raise
    except BaseException:
        drop_session("background")
        raise
    finally:
        _RUN_LOCK.release()


def _run_background(input_path, output_directory, runtime_root, params, progress, cancel):
    started = time.perf_counter()
    params = _background_params(params)
    _cancelled(cancel)
    progress("verify_runtime", {})
    info = verify_background(runtime_root)
    _check_versions(info)
    import numpy as np
    import onnxruntime as ort
    from PIL import Image, ImageOps
    source = Path(input_path).resolve(strict=True)
    if not source.is_file() or source.stat().st_size > 256 * 1024 * 1024:
        raise ValueError("输入图片不存在或超过 256 MiB")
    progress("decode_image", {})
    with Image.open(source) as original:
        if original.width * original.height > MAX_PIXELS or min(original.size) < 1:
            raise ValueError("去背景输入最多 16,777,216 像素，请先缩小图片")
        orientation = params["source_orientation"]
        if orientation is None:
            orientation = int(original.getexif().get(274, 1))
            oriented = ImageOps.exif_transpose(original)
        else:
            transforms = {2: Image.Transpose.FLIP_LEFT_RIGHT, 3: Image.Transpose.ROTATE_180,
                          4: Image.Transpose.FLIP_TOP_BOTTOM, 5: Image.Transpose.TRANSPOSE,
                          6: Image.Transpose.ROTATE_270, 7: Image.Transpose.TRANSVERSE,
                          8: Image.Transpose.ROTATE_90}
            oriented = original.transpose(transforms[orientation]) if orientation != 1 else original.copy()
        rgba = oriented.convert("RGBA")
    _cancelled(cancel)
    original_array = np.asarray(rgba, dtype=np.uint8)
    rgb = rgba.convert("RGB").resize((1024, 1024), Image.Resampling.BICUBIC)
    values = np.asarray(rgb, dtype=np.float32) / 255.0
    values = (values - np.array([.485, .456, .406], dtype=np.float32)) / np.array([.229, .224, .225], dtype=np.float32)
    tensor = np.ascontiguousarray(values.transpose(2, 0, 1)[None])
    (logits,), infer_seconds, session, provider, cached = _run_kind(
        "background", info, params, ort, progress, cancel, ["output_image"], {"input_image": tensor})
    if logits.shape != (1, 1, 1024, 1024) or not np.isfinite(logits).all():
        raise RuntimeError("去背景输出尺寸不符或包含非有限数值")
    # Clip before exp to avoid float32 overflow; this preserves 8-bit sigmoid accuracy.
    predicted = 1.0 / (1.0 + np.exp(-np.clip(logits[0, 0], -80.0, 80.0)))
    predicted = np.asarray(Image.fromarray(predicted).resize(rgba.size, Image.Resampling.BILINEAR))
    predicted = np.clip(predicted, 0.0, 1.0)
    alpha = np.rint(predicted * original_array[:, :, 3]).astype(np.uint8)
    result_array = original_array.copy()
    result_array[:, :, 3] = alpha
    result_image = Image.fromarray(result_array)
    _cancelled(cancel)
    root = Path(output_directory).resolve()
    root.mkdir(parents=True, exist_ok=True)
    asset_id = uuid.uuid4().hex
    staging, final = root / ("." + asset_id + ".part"), root / asset_id
    staging.mkdir(exist_ok=False)
    try:
        def save_png(image, name, level=6):
            _cancelled(cancel)
            with (staging / name).open("xb") as stream:
                image.save(stream, format="PNG", compress_level=level)
                stream.flush()
                os.fsync(stream.fileno())
            return hashlib.sha256((staging / name).read_bytes()).hexdigest()
        # The RGBA result is packed into the .blend: moderate compression keeps
        # it small while encoding several times faster than the PNG default.
        hashes = {"rgba": save_png(result_image, "rgba.png", 3), "alpha": save_png(Image.fromarray(alpha), "alpha.png", 1)}
        # Same background on both panels: left original, right predicted alpha result.
        preview_scale = min(1.0, 1000 / max(2 * rgba.width, rgba.height))
        preview_size = (max(1, round(rgba.width * preview_scale)), max(1, round(rgba.height * preview_scale)))
        before = rgba.resize(preview_size, Image.Resampling.BILINEAR)
        after = result_image.resize(preview_size, Image.Resampling.BILINEAR)
        previews = {}
        yy, xx = np.indices((preview_size[1], preview_size[0]))
        for style in ("black", "white", "checker"):
            if style == "checker":
                checker = np.where(((xx // 16 + yy // 16) % 2)[:, :, None], 192, 112).astype(np.uint8)
                background = Image.fromarray(np.repeat(checker, 3, axis=2)).convert("RGBA")
            else:
                background = Image.new("RGBA", preview_size, (0, 0, 0, 255) if style == "black" else (255, 255, 255, 255))
            pair = Image.new("RGB", (2 * preview_size[0], preview_size[1]))
            pair.paste(Image.alpha_composite(background, before).convert("RGB"), (0, 0))
            pair.paste(Image.alpha_composite(background, after).convert("RGB"), (preview_size[0], 0))
            name = "preview_" + style + ".png"
            previews[style] = {"file": name, "sha256": save_png(pair, name, 1)}
        metadata = {
            "producer": "BiRefNet Tiny General epoch 232 ONNX", "model_id": info["model_id"],
            "model_revision": info["model_revision"], "provider": provider,
            "dml_adapter": selected_adapter() if provider == DML else None,
            "precision": "fp16" if provider == DML and info.get("dml_model_path") else "fp32",
            "versions": info["versions"], "params": params, "source_orientation_applied": orientation,
            "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
            "source_size": list(rgba.size), "inference_size": [1024, 1024],
            "alpha_semantics": "sigmoid(logits), bilinear resize, multiply original alpha, round to uint8; no threshold",
            "rgb_preserved": True, "preview_layout": "left original; right background removed; identical background",
            "statistics": {"alpha_min": int(alpha.min()), "alpha_max": int(alpha.max()),
                           "alpha_mean": float(alpha.mean()), "transparent_count": int((alpha == 0).sum()),
                           "opaque_count": int((alpha == 255).sum()), "partial_count": int(((alpha > 0) & (alpha < 255)).sum())},
            "timing": {"inference_seconds": infer_seconds, "total_seconds": time.perf_counter() - started, "session_reused": cached},
            "peak_rss_bytes": peak_rss_bytes(),
            "model_inputs": [{"name": item.name, "shape": item.shape, "type": item.type} for item in session.get_inputs()],
            "model_outputs": [{"name": item.name, "shape": item.shape, "type": item.type} for item in session.get_outputs()]}
        manifest = {"schema_version": 1, "kind": "background", "width": rgba.width, "height": rgba.height,
                    "origin": "top-left", "rgba_file": "rgba.png", "alpha_file": "alpha.png",
                    "rgba_sha256": hashes["rgba"], "alpha_sha256": hashes["alpha"], "previews": previews, "metadata": metadata}
        with (staging / "manifest.json").open("x", encoding="utf-8") as stream:
            json.dump(manifest, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.flush()
            os.fsync(stream.fileno())
        _cancelled(cancel)
        _publish_staging(staging, final, cancel)
        progress("completed", {"manifest": str(final / "manifest.json"), "partial_count": metadata["statistics"]["partial_count"]})
        return str(final / "manifest.json")
    except BaseException:
        _cleanup_staging(staging)
        raise
def run_depth(input_path, output_directory, runtime_root, params=None,
              progress=lambda stage, detail: None, cancel=lambda: False):
    """Return a new v1 depth asset manifest. No source image or scene is modified."""
    if not _RUN_LOCK.acquire(blocking=False):
        raise RuntimeError("本 worker 已有推理任务")
    try:
        return _run_depth(input_path, output_directory, runtime_root, params, progress, cancel)
    except CancelledError:
        # A cancelled RunOptions does not poison the Session; retain it for an
        # explicit next job, matching the already verified background policy.
        raise
    except BaseException:
        drop_session("depth")
        raise
    finally:
        _RUN_LOCK.release()


def relief_ratio(points, raw_z, valid, low, high, np):
    """Depth range per crop width from the point map (perspective-aware).

    Each column's x/z is its view angle; the crop width at the median valid
    distance is that angular span times the distance. Returns None when the
    point map is degenerate so callers can fall back to a neutral ratio.
    """
    with np.errstate(divide="ignore", invalid="ignore"):
        angle = np.asarray(points[0, :, :, 0], dtype=np.float64) / raw_z
    span = angle[:, -1] - angle[:, 0]
    span = span[np.isfinite(span) & (span > 0)]
    distance = raw_z[valid]
    distance = distance[np.isfinite(distance) & (distance > 0)]
    if not len(span) or not len(distance):
        return None
    width = float(np.median(span)) * float(np.median(distance))
    if not math.isfinite(width) or width <= 0:
        return None
    # Capped at one crop width: far backgrounds otherwise make cutouts very deep.
    return float(min(1.0, max(.02, (high - low) / width)))


def normal_rgb(normal, valid, np):
    """MoGe camera normals (x right, y down, z forward) -> object space RGB.

    Object space for a cutout is x right, y up, z toward the viewer; invalid
    pixels become the flat normal. Returns uint8 HxWx3, top-left origin.
    """
    n = np.asarray(normal[0], dtype=np.float32)
    converted = np.stack((n[:, :, 0], -n[:, :, 1], -n[:, :, 2]), axis=-1)
    length = np.linalg.norm(converted, axis=-1, keepdims=True)
    good = valid & np.isfinite(length[:, :, 0]) & (length[:, :, 0] > 1e-6)
    converted = np.where(good[:, :, None], converted / np.maximum(length, 1e-6), np.array([0., 0., 1.], dtype=np.float32))
    # Surfaces visible to the camera face it; a flipped convention would put
    # most valid normals away from the viewer.
    if good.any() and float(converted[good][:, 2].mean()) < 0:
        converted[:, :, 1:] *= -1
    return np.clip(np.rint((converted * .5 + .5) * 255), 0, 255).astype(np.uint8), converted


def _run_depth(input_path, output_directory, runtime_root, params, progress, cancel):
    started = time.perf_counter()
    params = _params(params)
    _cancelled(cancel)
    progress("verify_runtime", {})
    info = verify_runtime(runtime_root, depth_model=params["depth_model"])
    _check_versions(info)
    import numpy as np
    import onnxruntime as ort
    from PIL import Image, ImageOps

    source = Path(input_path).resolve(strict=True)
    if not source.is_file() or source.stat().st_size > 256 * 1024 * 1024:
        raise ValueError("输入图片不存在或超过 256 MiB")
    progress("decode_image", {})
    from depth_input import open_depth_image
    with open_depth_image(source) as original:
        if original.width * original.height > MAX_PIXELS or min(original.size) < 1:
            raise ValueError("AI 深度输入最多 16,777,216 像素，请先缩小图片")
        orientation = params["source_orientation"]
        if orientation is None:
            orientation = int(original.getexif().get(274, 1))
            oriented = ImageOps.exif_transpose(original)
        else:
            transforms = {2: Image.Transpose.FLIP_LEFT_RIGHT, 3: Image.Transpose.ROTATE_180,
                          4: Image.Transpose.FLIP_TOP_BOTTOM, 5: Image.Transpose.TRANSPOSE,
                          6: Image.Transpose.ROTATE_270, 7: Image.Transpose.TRANSVERSE,
                          8: Image.Transpose.ROTATE_90}
            oriented = original.transpose(transforms[orientation]) if orientation != 1 else original.copy()
        rgba = oriented.convert("RGBA")
        display_size = rgba.size
        # Soft cutout rims keep the original background RGB; their depth belongs
        # to the background, so only mostly-opaque pixels count as valid. The
        # host fills the rim from the object interior.
        alpha_values = np.asarray(rgba.getchannel("A"), dtype=np.uint8)
        alpha = alpha_values >= 128
        if not alpha.any():
            alpha = alpha_values > 0
        rgb = rgba.convert("RGB")
    _cancelled(cancel)
    scale = min(1.0, params["max_side"] / max(display_size))
    inference_size = (max(1, round(display_size[0] * scale)), max(1, round(display_size[1] * scale)))
    # Very extreme aspect ratios are rejected before model allocation.
    if min(inference_size) < 16:
        raise ValueError("图片比例过于狭长，请裁剪后重试")
    reduced = rgb.resize(inference_size, Image.Resampling.LANCZOS) if rgb.size != inference_size else rgb
    tensor = np.ascontiguousarray(np.asarray(reduced, dtype=np.float32).transpose(2, 0, 1)[None] / 255.0)
    if params.pop("_auto_tokens", False):
        # More ViT tokens give finer depth; on GPU 2500 costs ~0.3 s, on CPU ~2.5 s.
        high = info["model_id"] != "moge-2-vits-normal"
        params["num_tokens"] = (1800 if high else 2500) if wanted_provider(info, params) == DML else 1200
    (points, mask, normal), infer_seconds, session, provider, cached = _run_kind(
        "depth", info, params, ort, progress, cancel, ["points", "mask", "normal"],
        {"image": tensor, "num_tokens": np.array(params["num_tokens"], dtype=np.int64)})
    expected = (1, inference_size[1], inference_size[0])
    if points.shape != expected + (3,) or mask.shape != expected or normal.shape != expected + (3,):
        raise RuntimeError(f"模型输出尺寸不符：points={points.shape}, mask={mask.shape}")
    raw_z = np.asarray(points[0, :, :, 2], dtype=np.float32)
    native_alpha = np.asarray(Image.fromarray(alpha.astype(np.uint8) * 255).resize(
        inference_size, Image.Resampling.NEAREST)) > 0
    native_valid = np.isfinite(raw_z) & np.isfinite(mask[0]) & (mask[0] > params["mask_threshold"]) & native_alpha
    if not native_valid.any():
        raise ValueError("模型没有产生有效深度，请使用有清晰空间结构的图片")
    low, high = [float(value) for value in np.percentile(
        raw_z[native_valid], [params["percentile_low"], params["percentile_high"]])]
    if not math.isfinite(high - low) or high - low <= 1e-8 * max(1.0, abs(low), abs(high)):
        raise ValueError("模型深度范围近乎为零，无法归一化")
    progress("normalize_depth", {"raw_low": low, "raw_high": high})
    normalized = np.clip((np.where(native_valid, raw_z, low) - low) / (high - low), 0.0, 1.0)
    if params["near_is_high"]:
        normalized = 1.0 - normalized
    normalized = np.where(native_valid, normalized, 0.0).astype(np.float32)
    if display_size != inference_size:
        # Mask-weighted interpolation prevents invalid zero samples from polluting valid depth.
        weight = np.asarray(Image.fromarray(native_valid.astype(np.float32)).resize(display_size, Image.Resampling.BILINEAR))
        numerator = np.asarray(Image.fromarray(normalized).resize(display_size, Image.Resampling.BILINEAR))
        depth = np.divide(numerator, weight, out=np.zeros_like(numerator), where=weight > 1e-6)
        valid = (np.asarray(Image.fromarray(native_valid.astype(np.uint8)).resize(display_size, Image.Resampling.NEAREST)) > 0) & (weight > 1e-6) & alpha
    else:
        depth, valid = normalized, native_valid & alpha
    valid &= np.isfinite(depth)
    if not valid.any():
        raise ValueError("重采样后没有有效深度")
    depth = np.where(valid, np.clip(depth, 0.0, 1.0), 0.0).astype("<f4")
    ratio = relief_ratio(points, raw_z, native_valid, low, high, np)
    normal_pixels, _ = normal_rgb(normal, native_valid, np)
    _cancelled(cancel)
    root = Path(output_directory).resolve()
    root.mkdir(parents=True, exist_ok=True)
    asset_id = uuid.uuid4().hex
    staging = root / ("." + asset_id + ".part")
    final = root / asset_id
    staging.mkdir(exist_ok=False)
    try:
        payloads = {"depth.f32": depth[::-1].tobytes(),
                    "valid.u8": valid[::-1].astype(np.uint8).tobytes(),
                    "raw_z.f32": raw_z[::-1].astype("<f4").tobytes()}
        hashes = {}
        for name, payload in payloads.items():
            _cancelled(cancel)
            with (staging / name).open("xb") as stream:
                stream.write(payload)
                stream.flush()
                os.fsync(stream.fileno())
            hashes[name] = hashlib.sha256(payload).hexdigest()
        with (staging / "normal.png").open("xb") as stream:
            Image.fromarray(normal_pixels, "RGB").save(stream, format="PNG", compress_level=1)
            stream.flush()
            os.fsync(stream.fileno())
        hashes["normal.png"] = hashlib.sha256((staging / "normal.png").read_bytes()).hexdigest()
        valid_z = raw_z[native_valid]
        metadata = {"producer": "MoGe-2 ViT-B Normal ONNX" if info["model_id"] == "moge-2-vitb-normal" else "MoGe-2 ViT-S Normal ONNX",
                    "model_id": info["model_id"],
                    "model_revision": info["model_revision"], "provider": provider,
                    "dml_adapter": selected_adapter() if provider == DML else None,
                    "versions": info["versions"], "relative_depth": True, "metric_depth": False,
                    "depth_semantics": "near-high" if params["near_is_high"] else "far-high",
                    "params": params, "source_orientation_applied": orientation,
                    "source_size": list(display_size), "inference_size": list(inference_size),
                    "relief_ratio": ratio,
                    "normal_map": {"file": "normal.png", "width": inference_size[0], "height": inference_size[1],
                                   "sha256": hashes["normal.png"], "origin": "top-left",
                                   "space": "object: x right, y up, z toward viewer; rgb = n*0.5+0.5"},
                    "raw_depth": {"file": "raw_z.f32", "width": inference_size[0], "height": inference_size[1],
                                  "dtype": "float32-le", "origin": "bottom-left", "sha256": hashes["raw_z.f32"],
                                  "semantics": "affine point-map z; unnormalized, including masked pixels"},
                    "normalization": {"percentile_low": params["percentile_low"], "percentile_high": params["percentile_high"],
                                      "raw_low": low, "raw_high": high,
                                      "clipped_low_fraction": float(np.mean(valid_z < low)),
                                      "clipped_high_fraction": float(np.mean(valid_z > high))},
                    "statistics": {"valid_count": int(valid.sum()), "invalid_count": int(valid.size - valid.sum()),
                                   "valid_fraction": float(valid.mean()), "min": float(depth[valid].min()),
                                   "max": float(depth[valid].max()), "mean": float(depth[valid].mean()),
                                   "raw_min": float(valid_z.min()), "raw_max": float(valid_z.max())},
                    "timing": {"inference_seconds": infer_seconds, "total_seconds": time.perf_counter() - started,
                               "session_reused": cached}, "peak_rss_bytes": peak_rss_bytes(),
                    "model_inputs": [{"name": item.name, "shape": item.shape, "type": item.type} for item in session.get_inputs()],
                    "model_outputs": [{"name": item.name, "shape": item.shape, "type": item.type} for item in session.get_outputs()]}
        metadata.update(camera_metadata(points[0], native_valid))
        manifest = {"schema_version": 1, "width": display_size[0], "height": display_size[1],
                    "dtype": "float32-le", "origin": "bottom-left", "depth_file": "depth.f32",
                    "mask_file": "valid.u8", "depth_sha256": hashes["depth.f32"],
                    "mask_sha256": hashes["valid.u8"], "metadata": metadata}
        with (staging / "manifest.json").open("x", encoding="utf-8") as stream:
            json.dump(manifest, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.flush()
            os.fsync(stream.fileno())
        _cancelled(cancel)
        _publish_staging(staging, final, cancel)
        progress("completed", {"manifest": str(final / "manifest.json"), "valid_fraction": float(valid.mean())})
        return str(final / "manifest.json")
    except BaseException:
        # Only this invocation's new staging directory is owned by this cleanup.
        _cleanup_staging(staging)
        raise


def run_warmup(runtime_root, params=None, progress=lambda stage, detail: None, cancel=lambda: False):
    """Load and compile sessions ahead of the first real request.

    ``params["targets"]`` lists "depth" and/or "background". Missing optional
    background weights are skipped. Returns {target: provider}.
    """
    params = dict(params or {})
    targets = params.pop("targets", ["depth"])
    if not isinstance(targets, list) or not set(targets) <= {"depth", "background"} or not targets:
        raise ValueError("预热目标无效")
    if not _RUN_LOCK.acquire(blocking=False):
        raise RuntimeError("本 worker 已有推理任务")
    try:
        import numpy as np
        import onnxruntime as ort
        result = {}
        for target in targets:
            _cancelled(cancel)
            try:
                info = (verify_background(runtime_root) if target == "background"
                        else verify_runtime(runtime_root, depth_model=params.get("depth_model", "auto")))
            except RuntimeError:
                if target == "background":
                    continue
                raise
            _check_versions(info)
            if target == "background":
                settings = _background_params({key: value for key, value in params.items() if key in BACKGROUND_PARAMS})
                feeds = {"input_image": np.zeros((1, 3, 1024, 1024), dtype=np.float32)}
                outputs = ["output_image"]
            else:
                settings = _params({key: value for key, value in params.items() if key in DEFAULT_PARAMS})
                feeds = {"image": np.full((1, 3, 224, 224), .5, dtype=np.float32),
                         "num_tokens": np.array(settings["num_tokens"], dtype=np.int64)}
                outputs = ["points", "mask", "normal"]
            session, provider, cached = _session(target, info, settings, ort, progress, cancel)
            seconds = 0.0
            if provider == DML and not cached:
                # GPU kernels compile on the first run; CPU needs no dummy run.
                _, seconds, _, provider, cached = _run_kind(target, info, settings, ort, progress, cancel, outputs, feeds)
            result[target] = {"provider": provider, "seconds": seconds, "session_reused": cached,
                              "dml_adapter": selected_adapter() if provider == DML else None}
        return result
    except BaseException:
        raise
    finally:
        _RUN_LOCK.release()
