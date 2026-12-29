"""Complete official MoGe-3 inference in its independent CUDA worker.

Importing this module loads only standard-library helpers. The pinned upstream
model, including all three sparse refinement steps, is retained until process
exit. CPU and legacy MoGe models are never substituted for Pro.
"""
from __future__ import annotations

import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import threading
import time
import uuid

try:
    from . import inference as common
    from . import moge3_prepare as prepare
    from .errors import JobError
except ImportError:
    import inference as common
    import moge3_prepare as prepare
    from errors import JobError

PROVIDER = "PyTorchCUDA"
LAST_PROVIDER = None
LAST_MODEL = None
_MODELS = {}
_RUN_LOCK = threading.Lock()


def preload_dependencies():
    """Initialize native libraries before the worker starts its stdin reader.

    Windows SciPy _fblas initialization stalls when first imported on the job
    thread while the control thread is blocked reading the pipe. Load MoGe's
    signal/optimization dependencies here; this does not load a model or CUDA.
    """
    import numpy
    import torch
    import PIL.Image
    import scipy.signal
    import scipy.optimize


def parameters(params=None):
    if params is not None and not isinstance(params, dict):
        raise ValueError("Pro 推理参数必须为对象")
    values = dict(common.DEFAULT_PARAMS, num_tokens=0, depth_model="pro")
    if set(params or {}) - set(values):
        raise ValueError("未知 Pro 推理参数")
    values.update(params or {})
    if type(values["num_tokens"]) is not int:
        raise ValueError("num_tokens 必须为整数")
    if values["depth_model"] != "pro":
        raise ValueError("Pro 仅支持 MoGe-3，不允许替换模型")
    if values["accelerator"] != "auto":
        raise JobError("PROVIDER_UNAVAILABLE", "Pro 需要 NVIDIA CUDA，请开启 GPU 或选择 S/B")
    # Reuse numeric and EXIF validation; model selection remains explicitly Pro.
    result = common._params(dict(values, depth_model="standard"))
    if result.pop("_auto_tokens", False):
        result["num_tokens"] = 3600  # Official v3 resolution_level=9 default.
    result["depth_model"] = "pro"
    return result


def _environment(info):
    root = Path(info["runtime_root"]).resolve()
    if Path(sys.prefix).resolve() != root / "venv":
        raise RuntimeError("请使用 Pro 独立环境的 Python 执行推理")
    if info.get("provider") != PROVIDER:
        raise RuntimeError("Pro 环境没有使用 PyTorch CUDA")
    for name, expected in info["versions"].items():
        if importlib.metadata.version(name) != expected:
            raise RuntimeError(f"Pro 依赖版本发生变化：{name}")
    paths = [Path(path).resolve() for path in info["source_paths"]]
    expected = [root / "sources" / name for name in ("moge", "flex_gemm", "utils3d")]
    if paths != expected or not all(path.is_dir() for path in paths):
        raise RuntimeError("Pro 官方源码目录不完整")
    for path in reversed(paths):
        value = str(path)
        if value not in sys.path:
            sys.path.insert(0, value)
    # These caches belong to this worker/root, never HOME or a shared AI runtime.
    for key, name in {"TRITON_CACHE_DIR": "triton", "TORCH_HOME": "torch",
                      "TORCHINDUCTOR_CACHE_DIR": "inductor", "HF_HOME": "hf",
                      "XDG_CACHE_HOME": "xdg", "CUDA_CACHE_PATH": "cuda",
                      "TEMP": "temp", "TMP": "temp"}.items():
        path = root / "cache" / name
        path.mkdir(parents=True, exist_ok=True)
        os.environ[key] = str(path)
    tempfile.tempdir = str(root / "cache/temp")
    sys.dont_write_bytecode = True
    os.environ["FLEX_GEMM_AUTOTUNE_CACHE_PATH"] = str(root / "cache/flex-autotune.json")
    # Official bounded fallback configurations; no expensive interactive tuning.
    os.environ["FLEX_GEMM_AUTOTUNE_MODE"] = "never"
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["XFORMERS_DISABLED"] = "1"
    # Use pinned Triton-wheel CUDA tools and TinyCC, not an unrelated installation.
    for key in ("CUDA_PATH", "CUDA_HOME", "CC", "TRITON_CUDACRT_PATH", "TRITON_CUDART_PATH"):
        os.environ.pop(key, None)
    return root


def _require_cuda(torch):
    if not torch.cuda.is_available():
        raise JobError("PROVIDER_UNAVAILABLE", "Pro 需要 NVIDIA CUDA；当前显卡或驱动不可用，请选择 S/B")
    # Pinned Triton 3.4 dropped Volta/Turing support (upstream triton-windows
    # GPU matrix); this also admits Ampere/Hopper professional/data-center GPUs.
    if torch.cuda.get_device_capability()[0] < 8:
        raise JobError("PROVIDER_UNAVAILABLE", "当前 Pro 环境要求 NVIDIA Ampere 或更新架构（SM80+，如 RTX 30 系列及以后）")


def _model(info, params, progress, cancel):
    root = _environment(info)
    import torch
    if not Path(torch.__file__).resolve().is_relative_to(root / "venv"):
        raise RuntimeError("Pro 不能借用其他 Python 环境的 Torch")
    _require_cuda(torch)
    torch.set_num_threads(params["intra_op_threads"])
    key = (str(root), info["model_sha256"])
    if key in _MODELS:
        return _MODELS[key], True
    common._cancelled(cancel)
    progress("load_model", {"model_id": info["model_id"], "provider": PROVIDER})
    from moge.model.v3 import MoGeModel
    module_file = Path(sys.modules[MoGeModel.__module__].__file__).resolve()
    if not module_file.is_relative_to(root / "sources/moge"):
        raise RuntimeError("Pro 加载了错误的 MoGe 源码")

    class ObservedModel(MoGeModel):
        def forward(self, *args, **kwargs):
            output = super().forward(*args, **kwargs)
            # Read only: infer uses this same output and its original .5 mask
            # for focal recovery. User threshold affects our final valid map.
            self._isb_mask = output.get("mask")
            return output

    checkpoint = torch.load(info["model_path"], map_location="cpu", weights_only=True)
    candidate = ObservedModel(**checkpoint["model_config"])
    candidate.load_state_dict(checkpoint["model"], strict=True)
    del checkpoint
    if not all(hasattr(candidate, name) for name in ("refiner", "normal_head", "mask_head", "scale_head")):
        raise RuntimeError("MoGe-3 权重缺少完整细化或深度法线模块")
    common._cancelled(cancel)
    candidate.eval().to("cuda")
    _MODELS[key] = candidate
    common._cancelled(cancel)
    return candidate, False


def _predict(model, rgb, params, progress, cancel):
    import numpy as np
    import torch
    common._cancelled(cancel)
    tensor = torch.from_numpy(np.asarray(rgb, dtype=np.uint8).copy()).permute(2, 0, 1).float().div(255).cuda()
    steps = []

    def before_refine(module, args):
        common._cancelled(cancel)
        steps.append(len(steps) + 1)
        progress("infer_depth", {"provider": PROVIDER, "refine_step": len(steps), "refine_steps": 3})

    hook = model.refiner.register_forward_pre_hook(before_refine)
    model._isb_mask = None
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    try:
        with torch.inference_mode():
            result = model.infer(tensor, num_tokens=params["num_tokens"], refine_steps=3,
                                 return_per_step=False, apply_mask=False, use_fp16=True)
        torch.cuda.synchronize()
        seconds = time.perf_counter() - started
        common._cancelled(cancel)
        if len(steps) != 3 or model._isb_mask is None:
            raise RuntimeError("MoGe-3 未完成三轮细化或置信度输出")
        output = {key: result[key].float().cpu().numpy() for key in ("points", "depth", "normal", "intrinsics")}
        output["confidence"] = model._isb_mask[0].float().cpu().numpy()
        output["official_mask"] = result["mask"].cpu().numpy()
        output["peak_gpu_allocated_bytes"] = torch.cuda.max_memory_allocated()
        output["peak_gpu_reserved_bytes"] = torch.cuda.max_memory_reserved()
        model._isb_inferred = True
        return output, seconds
    finally:
        hook.remove()
        model._isb_mask = None


def normalized_maps(prediction, alpha, display_size, params):
    """Convert actual camera-z into the existing relative, bottom-left asset contract."""
    import numpy as np
    from PIL import Image
    raw_z = np.asarray(prediction["depth"], dtype=np.float32)
    points = np.asarray(prediction["points"], dtype=np.float32)
    normal = np.asarray(prediction["normal"], dtype=np.float32)
    confidence = np.asarray(prediction["confidence"], dtype=np.float32)
    if (raw_z.ndim != 2 or points.shape != raw_z.shape + (3,) or normal.shape != points.shape
            or confidence.shape != raw_z.shape or np.asarray(prediction["intrinsics"]).shape != (3, 3)):
        raise RuntimeError("MoGe-3 输出尺寸不符")
    if (not np.isfinite(confidence).all() or not np.isfinite(prediction["intrinsics"]).all()
            or np.any((confidence < 0) | (confidence > 1))):
        raise RuntimeError("MoGe-3 输出置信度或相机参数无效")
    try:
        common._camera_module().validate_intrinsics(prediction['intrinsics'])
    except ValueError as exc:
        raise RuntimeError('MoGe-3 输出相机参数无效') from exc
    # infer() already applied metric_scale. Do not multiply it a second time.
    if not np.allclose(points[:, :, 2], raw_z, rtol=1e-5, atol=1e-6, equal_nan=True):
        raise RuntimeError("MoGe-3 camera-z 与点云深度不一致")
    if not np.array_equal(prediction["official_mask"], (confidence > .5) & (raw_z > 0)):
        raise RuntimeError("MoGe-3 连续置信度与官方有效区域不一致")
    inference_size = raw_z.shape[1], raw_z.shape[0]
    native_alpha = np.asarray(Image.fromarray(alpha.astype(np.uint8) * 255).resize(
        inference_size, Image.Resampling.NEAREST)) > 0
    native_valid = (np.isfinite(raw_z) & (raw_z > 0) & np.isfinite(normal).all(axis=-1)
                    & (confidence > params["mask_threshold"]) & native_alpha)
    if not native_valid.any():
        raise ValueError("模型没有产生有效深度，请使用有清晰空间结构的图片")
    low, high = (float(value) for value in np.percentile(raw_z[native_valid],
                 [params["percentile_low"], params["percentile_high"]]))
    if not math.isfinite(high - low) or high - low <= 1e-8 * max(1., abs(low), abs(high)):
        raise ValueError("模型深度范围近乎为零，无法归一化")
    normalized = np.clip((np.where(native_valid, raw_z, low) - low) / (high - low), 0., 1.)
    if params["near_is_high"]:
        normalized = 1. - normalized
    normalized = np.where(native_valid, normalized, 0.).astype(np.float32)
    if display_size != inference_size:
        weight = np.asarray(Image.fromarray(native_valid.astype(np.float32)).resize(display_size, Image.Resampling.BILINEAR))
        numerator = np.asarray(Image.fromarray(normalized).resize(display_size, Image.Resampling.BILINEAR))
        depth = np.divide(numerator, weight, out=np.zeros_like(numerator), where=weight > 1e-6)
        valid = (np.asarray(Image.fromarray(native_valid.astype(np.uint8)).resize(
            display_size, Image.Resampling.NEAREST)) > 0) & (weight > 1e-6) & alpha
    else:
        depth, valid = normalized, native_valid & alpha
    valid &= np.isfinite(depth)
    if not valid.any():
        raise ValueError("重采样后没有有效深度")
    depth = np.where(valid, np.clip(depth, 0., 1.), 0.).astype("<f4")
    normal_pixels, _ = common.normal_rgb(normal[None], native_valid, np)
    return {"depth": depth, "valid": valid, "raw_z": raw_z, "native_valid": native_valid,
            "normal_pixels": normal_pixels, "low": low, "high": high,
            "relief_ratio": common.relief_ratio(points[None], raw_z, native_valid, low, high, np)}


def _decode(source, params):
    import numpy as np
    from PIL import Image, ImageOps
    if not source.is_file() or source.stat().st_size > 256 * 1024 * 1024:
        raise ValueError("输入图片不存在或超过 256 MiB")
    from depth_input import open_depth_image
    with open_depth_image(source) as original:
        if not 0 < original.width * original.height <= common.MAX_PIXELS:
            raise ValueError("AI 深度输入最多 16,777,216 像素，请先缩小图片")
        orientation = params["source_orientation"]
        if orientation is None:
            orientation = int(original.getexif().get(274, 1))
            oriented = ImageOps.exif_transpose(original)
        else:
            transforms = {2: Image.Transpose.FLIP_LEFT_RIGHT, 3: Image.Transpose.ROTATE_180,
                          4: Image.Transpose.FLIP_TOP_BOTTOM, 5: Image.Transpose.TRANSPOSE,
                          6: Image.Transpose.ROTATE_270, 7: Image.Transpose.TRANSVERSE, 8: Image.Transpose.ROTATE_90}
            oriented = original.transpose(transforms[orientation]) if orientation != 1 else original.copy()
        rgba = oriented.convert("RGBA")
    alpha_values = np.asarray(rgba.getchannel("A"), dtype=np.uint8)
    alpha = alpha_values >= 128
    if not alpha.any():
        alpha = alpha_values > 0
    scale = min(1., params["max_side"] / max(rgba.size))
    inference_size = tuple(max(1, round(value * scale)) for value in rgba.size)
    if min(inference_size) < 16:
        raise ValueError("图片比例过于狭长，请裁剪后重试")
    rgb = rgba.convert("RGB")
    if rgb.size != inference_size:
        rgb = rgb.resize(inference_size, Image.Resampling.LANCZOS)
    return rgb, alpha, rgba.size, orientation


def _publish(output_directory, maps, metadata, cancel):
    import numpy as np
    from PIL import Image
    root = Path(output_directory).resolve()
    root.mkdir(parents=True, exist_ok=True)
    asset_id = uuid.uuid4().hex
    staging, final = root / ("." + asset_id + ".part"), root / asset_id
    staging.mkdir(exist_ok=False)
    try:
        payloads = {"depth.f32": maps["depth"][::-1].tobytes(),
                    "valid.u8": maps["valid"][::-1].astype(np.uint8).tobytes(),
                    "raw_z.f32": maps["raw_z"][::-1].astype("<f4").tobytes()}
        hashes = {}
        for name, body in payloads.items():
            common._cancelled(cancel)
            with (staging / name).open("xb") as stream:
                stream.write(body)
                stream.flush()
                os.fsync(stream.fileno())
            hashes[name] = hashlib.sha256(body).hexdigest()
        with (staging / "normal.png").open("xb") as stream:
            Image.fromarray(maps["normal_pixels"]).save(stream, format="PNG", compress_level=1)
            stream.flush()
            os.fsync(stream.fileno())
        hashes["normal.png"] = hashlib.sha256((staging / "normal.png").read_bytes()).hexdigest()
        height, width = maps["raw_z"].shape
        metadata["normal_map"] = {"file": "normal.png", "width": width, "height": height,
            "sha256": hashes["normal.png"], "origin": "top-left",
            "space": "object: x right, y up, z toward viewer; rgb = n*0.5+0.5"}
        metadata["raw_depth"] = {"file": "raw_z.f32", "width": width, "height": height,
            "dtype": "float32-le", "origin": "bottom-left", "sha256": hashes["raw_z.f32"],
            "semantics": "metric camera-z in meters from official MoGe-3 infer; unnormalized, including masked pixels",
            "metric_depth": True, "units": "meters", "metric_scale_applied_by": "official infer"}
        height, width = maps["depth"].shape
        manifest = {"schema_version": 1, "width": width, "height": height, "dtype": "float32-le",
                    "origin": "bottom-left", "depth_file": "depth.f32", "mask_file": "valid.u8",
                    "depth_sha256": hashes["depth.f32"], "mask_sha256": hashes["valid.u8"], "metadata": metadata}
        with (staging / "manifest.json").open("x", encoding="utf-8") as stream:
            json.dump(manifest, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.flush()
            os.fsync(stream.fileno())
        common._cancelled(cancel)
        common._publish_staging(staging, final, cancel)
        return str(final / "manifest.json")
    except BaseException:
        common._cleanup_staging(staging)
        raise


def run_depth(input_path, output_directory, runtime_root, params=None,
              progress=lambda stage, detail: None, cancel=lambda: False):
    global LAST_PROVIDER, LAST_MODEL
    if not _RUN_LOCK.acquire(blocking=False):
        raise RuntimeError("本 worker 已有推理任务")
    try:
        import numpy as np
        started = time.perf_counter()
        params = parameters(params)
        common._cancelled(cancel)
        progress("verify_runtime", {})
        info = prepare.verify_runtime(runtime_root)
        source = Path(input_path).resolve(strict=True)
        if not source.is_file() or source.stat().st_size > 256 * 1024 * 1024:
            raise ValueError("输入图片不存在或超过 256 MiB")
        source_hash = hashlib.sha256(source.read_bytes()).hexdigest()
        progress("decode_image", {})
        rgb, alpha, display_size, orientation = _decode(source, params)
        model, reused = _model(info, params, progress, cancel)
        prediction, seconds = _predict(model, rgb, params, progress, cancel)
        common._cancelled(cancel)
        if prediction["depth"].shape != (rgb.height, rgb.width):
            raise RuntimeError("MoGe-3 输出尺寸与输入不一致")
        maps = normalized_maps(prediction, alpha, display_size, params)
        low, high = maps["low"], maps["high"]
        valid, depth = maps["valid"], maps["depth"]
        valid_z = maps["raw_z"][maps["native_valid"]]
        metadata = {"producer": "MoGe-3 ViT-L official PyTorch", "backend": "moge3", "provider": PROVIDER,
            "model_id": info["model_id"], "model_revision": info["model_revision"], "model_sha256": info["model_sha256"],
            "input_sha256": source_hash, "source_sha256": source_hash, "versions": info["versions"],
            "relative_depth": True, "metric_depth": False, "precision": "fp16 autocast; official fp32 geometry",
            "depth_semantics": "near-high" if params["near_is_high"] else "far-high", "params": params,
            "refine_steps": 3, "source_orientation_applied": orientation,
            "source_size": list(display_size), "inference_size": list(rgb.size),
            "relief_ratio": maps["relief_ratio"],
            "normalization": {"percentile_low": params["percentile_low"], "percentile_high": params["percentile_high"],
                "raw_low": low, "raw_high": high, "clipped_low_fraction": float(np.mean(valid_z < low)),
                "clipped_high_fraction": float(np.mean(valid_z > high))},
            "statistics": {"valid_count": int(valid.sum()), "invalid_count": int(valid.size - valid.sum()),
                "valid_fraction": float(valid.mean()), "min": float(depth[valid].min()), "max": float(depth[valid].max()),
                "mean": float(depth[valid].mean()), "raw_min": float(valid_z.min()), "raw_max": float(valid_z.max())},
            "timing": {"inference_seconds": seconds, "total_seconds": time.perf_counter() - started, "session_reused": reused},
            "peak_gpu_allocated_bytes": prediction["peak_gpu_allocated_bytes"],
            "peak_gpu_reserved_bytes": prediction["peak_gpu_reserved_bytes"], "peak_rss_bytes": common.peak_rss_bytes()}
        metadata.update(common.camera_metadata(intrinsics=prediction['intrinsics']))
        common._cancelled(cancel)
        if hashlib.sha256(source.read_bytes()).hexdigest() != source_hash:
            raise RuntimeError("推理期间输入图片发生变化")
        manifest = _publish(output_directory, maps, metadata, cancel)
        LAST_PROVIDER, LAST_MODEL = PROVIDER, (info["model_id"], info["model_revision"])
        progress("completed", {"manifest": manifest, "valid_fraction": float(valid.mean())})
        return manifest
    finally:
        _RUN_LOCK.release()


def run_warmup(runtime_root, params=None, progress=lambda stage, detail: None, cancel=lambda: False):
    if params is not None and not isinstance(params, dict):
        raise ValueError("Pro 预热参数必须为对象")
    values = dict(params or {})
    if values.pop("targets", ["depth"]) != ["depth"]:
        raise ValueError("Pro 仅支持深度预热")
    settings = parameters(values)
    if not _RUN_LOCK.acquire(blocking=False):
        raise RuntimeError("本 worker 已有推理任务")
    try:
        import numpy as np
        from PIL import Image
        common._cancelled(cancel)
        info = prepare.verify_runtime(runtime_root)
        model, reused = _model(info, settings, progress, cancel)
        common._cancelled(cancel)
        seconds = 0.
        if not getattr(model, "_isb_inferred", False):
            yy, xx = np.indices((128, 128))
            rgb = Image.fromarray(np.stack((xx * 2, yy * 2, (xx + yy)), axis=-1).astype(np.uint8))
            _, seconds = _predict(model, rgb, settings, progress, cancel)
        common._cancelled(cancel)
        return {"depth": {"provider": PROVIDER, "seconds": seconds, "session_reused": reused}}
    finally:
        _RUN_LOCK.release()
