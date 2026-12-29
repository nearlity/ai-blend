"""Tiled RealESRGAN RGB inference with a separately resampled alpha channel."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import time
import uuid

MAX_OUTPUT_PIXELS = 16_777_216
TILE_HALO = 40  # 34 convolutions' receptive radius plus the optional 2x resize.
DEFAULT_PARAMS = {"scale": 2, "tile_size": 128, "accelerator": "auto",
                  "intra_op_threads": 8, "source_orientation": None}


def parameters(params=None):
    if params is not None and not isinstance(params, dict):
        raise ValueError("高清参数必须为对象")
    if set(params or {}) - set(DEFAULT_PARAMS):
        raise ValueError("未知高清参数")
    result = dict(DEFAULT_PARAMS, **(params or {}))
    if type(result["scale"]) is not int or result["scale"] not in (2, 4):
        raise ValueError("高清倍率只支持 2 或 4")
    for key, low, high in (("tile_size", 32, 256), ("intra_op_threads", 1, 32)):
        if type(result[key]) is not int or not low <= result[key] <= high:
            raise ValueError(f"{key} 必须是 {low}..{high} 的整数")
    if result["accelerator"] not in ("auto", "cpu"):
        raise ValueError("accelerator 必须是 auto 或 cpu")
    orientation = result["source_orientation"]
    if orientation is not None and (type(orientation) is not int or not 1 <= orientation <= 8):
        raise ValueError("source_orientation 必须是 1..8")
    return result


def output_size(width, height, scale):
    if type(width) is not int or type(height) is not int or min(width, height) < 1:
        raise ValueError("输入图片尺寸无效")
    if type(scale) is not int or scale not in (2, 4):
        raise ValueError("高清倍率只支持 2 或 4")
    size = (width * scale, height * scale)
    if size[0] * size[1] > MAX_OUTPUT_PIXELS:
        raise ValueError("高清结果最多 16,777,216 像素，请选择较低倍率或缩小输入")
    return size


def tiles(width, height, tile_size):
    """Disjoint core rectangles plus bounded context; no full-image float buffer."""
    for y in range(0, height, tile_size):
        for x in range(0, width, tile_size):
            right, bottom = min(x + tile_size, width), min(y + tile_size, height)
            yield ((x, y, right, bottom),
                   (max(0, x - TILE_HALO), max(0, y - TILE_HALO),
                    min(width, right + TILE_HALO), min(height, bottom + TILE_HALO)))


def run_upscale(input_path, output_directory, runtime_root, params=None,
                progress=lambda stage, detail: None, cancel=lambda: False):
    if __package__:
        from . import inference
    else:
        import inference
    if not inference._RUN_LOCK.acquire(blocking=False):
        raise RuntimeError("本 worker 已有推理任务")
    try:
        return _run(input_path, output_directory, runtime_root, parameters(params), progress, cancel, inference)
    except inference.CancelledError:
        raise
    except BaseException:
        inference.drop_session("upscale")  # DML is retained until this process exits.
        raise
    finally:
        inference._RUN_LOCK.release()


def _run(input_path, output_directory, runtime_root, params, progress, cancel, engine):
    if __package__:
        from .prepare import verify_upscale
    else:
        from prepare import verify_upscale
    started = time.perf_counter()
    engine._cancelled(cancel)
    source = Path(input_path).resolve(strict=True)
    final = Path(output_directory).resolve()
    if final.exists():
        raise ValueError("高清输出目录已存在，不能覆盖")
    if not source.is_file() or source.stat().st_size > 256 * 1024 * 1024:
        raise ValueError("输入图片不存在或超过 256 MiB")
    import numpy as np
    from PIL import Image, ImageOps
    progress("decode_image", {})
    with Image.open(source) as original:
        # The host converts non-PNG Blender references before enqueueing. Keep
        # this worker boundary strict: a .png suffix is not proof of PNG bytes.
        if original.format != "PNG":
            raise ValueError("高清输入未转为 PNG，请重新发起高清任务")
        output_size(original.width, original.height, params["scale"])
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
    width, height = rgba.size
    size = output_size(width, height, params["scale"])
    engine._cancelled(cancel)
    progress("verify_runtime", {})
    info = verify_upscale(runtime_root)
    engine._check_versions(info)
    import onnxruntime as ort
    rgb = rgba.convert("RGB")
    result_rgb = Image.new("RGB", size)
    scale = params["scale"]
    total = ((width + params["tile_size"] - 1) // params["tile_size"]
             * ((height + params["tile_size"] - 1) // params["tile_size"]))
    inference_seconds, all_cached = 0.0, True
    for index, (core, expanded) in enumerate(tiles(width, height, params["tile_size"]), 1):
        engine._cancelled(cancel)
        values = np.asarray(rgb.crop(expanded), dtype=np.float32) / 255.0
        feeds = {"input": np.ascontiguousarray(values.transpose(2, 0, 1)[None])}
        outputs, seconds, session, provider, cached = engine._run_kind(
            "upscale", info, params, ort, progress, cancel, ["output"], feeds)
        inference_seconds += seconds
        all_cached = all_cached and cached
        prediction = outputs[0]
        ew, eh = expanded[2] - expanded[0], expanded[3] - expanded[1]
        if prediction.shape != (1, 3, eh * 4, ew * 4) or not np.isfinite(prediction).all():
            raise RuntimeError("高清模型输出尺寸或数值无效")
        array = np.rint(np.clip(prediction[0].transpose(1, 2, 0), 0, 1) * 255).astype(np.uint8)
        tile = Image.fromarray(array)
        if scale == 2:
            tile = tile.resize((ew * 2, eh * 2), Image.Resampling.LANCZOS)
        crop = ((core[0] - expanded[0]) * scale, (core[1] - expanded[1]) * scale,
                (core[2] - expanded[0]) * scale, (core[3] - expanded[1]) * scale)
        result_rgb.paste(tile.crop(crop), (core[0] * scale, core[1] * scale))
        progress("upscale_tiles", {"completed": index, "total": total, "provider": provider})
    alpha = rgba.getchannel("A").resize(size, Image.Resampling.BILINEAR)
    result_image = result_rgb.convert("RGBA")
    result_image.putalpha(alpha)
    engine._cancelled(cancel)
    final.parent.mkdir(parents=True, exist_ok=True)
    staging = final.with_name(final.name + ".staging-" + uuid.uuid4().hex)
    staging.mkdir()
    try:
        image_path = staging / "rgba.png"
        with image_path.open("xb") as stream:
            result_image.save(stream, format="PNG", compress_level=3)
            stream.flush()
            os.fsync(stream.fileno())
        digest = hashlib.sha256(image_path.read_bytes()).hexdigest()
        input_hash = hashlib.sha256(source.read_bytes()).hexdigest()
        metadata = {"producer": "RealESRGAN general-x4v3 ONNX", "model_id": info["model_id"],
                    "model_revision": info["model_revision"], "model_sha256": info["model_sha256"],
                    "provider": provider, "precision": "fp32", "versions": info["versions"], "params": params,
                    "dml_adapter": engine.selected_adapter() if provider == engine.DML else None,
                    "input_sha256": input_hash, "source_sha256": input_hash, "source_size": [width, height],
                    "output_size": list(size), "scale": scale, "model_scale": 4,
                    "source_orientation_applied": orientation, "tile_halo": TILE_HALO,
                    "rgb_semantics": "RealESRGAN 4x neural inference; 2x optionally downsamples neural output with Lanczos",
                    "alpha_semantics": "original alpha resized bilinearly, not neural inference",
                    "timing": {"inference_seconds": inference_seconds, "total_seconds": time.perf_counter() - started,
                               "session_reused": all_cached}, "tiles": total, "peak_rss_bytes": engine.peak_rss_bytes()}
        manifest = {"schema_version": 1, "kind": "upscale", "width": size[0], "height": size[1],
                    "origin": "top-left", "rgba_file": "rgba.png", "rgba_sha256": digest, "metadata": metadata}
        with (staging / "manifest.json").open("x", encoding="utf-8") as stream:
            json.dump(manifest, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.flush()
            os.fsync(stream.fileno())
        engine._cancelled(cancel)
        engine._publish_staging(staging, final, cancel)
        progress("completed", {"manifest": str(final / "manifest.json")})
        return str(final / "manifest.json")
    except BaseException:
        engine._cleanup_staging(staging)
        raise
