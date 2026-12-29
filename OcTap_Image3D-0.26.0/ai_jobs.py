"""Blender main-thread job orchestration. Workers never receive RNA objects."""
from array import array
import atexit
from collections import deque
import hashlib
import json
import os
from pathlib import Path
import time
import uuid

import bpy
from bpy.app.handlers import persistent

from . import log, runtime_status
from .adapters.depth import read_depth_asset
from .adapters.images import copy_pixels
from .adapters.meshes import mesh_signature
from .depth_ops import depth_parameters
from .image_ops import _uuid_for
from .runtime.protocol import JsonLineFramer, SequenceGuard, canonical_hash, encode_message
from .runtime.transport import ProcessTransport
from .runtime.errors import JobError, describe_error

JOBS = []
SESSION_TASK_IDS = set()  # Never evicted with the bounded UI history during this process.
TERMINAL = {"SUCCEEDED", "FAILED", "STALE", "CANCELLED"}
PREPARATION = {"prepare_runtime", "prepare_background"}
GLOBAL = PREPARATION | {"warmup"}
PROVIDERS = {"CPUExecutionProvider": ("cpu", "CPU"), "DmlExecutionProvider": ("gpu", "GPU DirectML"),
             "PyTorchCUDA": ("gpu", "GPU CUDA")}
CUDA_BACKENDS = frozenset({'moge3', 'triposr', 'hunyuan', 'pixal', 'trellis2'})
GENERATION_BACKENDS = frozenset({'triposr', 'hunyuan', 'pixal', 'trellis2'})
IDLE_SECONDS = 300
STAGES = {"verify_runtime": "校验环境", "decode_image": "读取图片", "load_model": "加载模型",
          "inference": "推理中", "normalize_depth": "整理深度", "upscale_tiles": "高清放大", "completed": "完成",
          "infer_generate": "生成中", "extract_mesh": "整理网格", "align_generate": "对齐轮廓"}
STAGES.update(shape='生成形状', mesh_uv='工作网格 / UV', appearance='处理外观', validate='校验资产')
_session = str(uuid.uuid4())
_epoch = 0
_client = None
_active_id = None
_events = deque()
WARM = {}
WARM_AT = {}
# Slightly below the worker's own session release limits.
WARM_LIMIT = {"background": 55., "depth": 880.}


def preferences():
    return bpy.context.preferences.addons[__package__].preferences


def jobs_root():
    from .runtime.data_paths import subdirectory
    return subdirectory('tasks')


def recipe(obj):
    p = obj.isb
    return {"depth": json.loads(depth_parameters(p)), "geometry_type": p.geometry_type,
            "contour_points": p.contour_points, "contour_thickness": p.contour_thickness,
            "contour_resolution": p.contour_resolution}


def image_fingerprint(image, *, refresh=False):
    from .adapters.images import image_fingerprint as fingerprint
    return fingerprint(image, refresh=refresh)


def _save_input(image, path):
    # A .png suffix is not a conversion. Only copy bytes already encoded as
    # PNG; export other formats from Blender without changing the source image.
    raw = None
    if not image.is_dirty:
        if image.packed_file:
            raw = image.packed_file.data
        else:
            source = Path(bpy.path.abspath(image.filepath))
            if source.is_file() and source.stat().st_size <= 256 * 1024 * 1024:
                raw = source.read_bytes()
    if raw is not None and raw[:8] == b"\x89PNG\r\n\x1a\n":
        path.write_bytes(raw)
    else:
        width, height = image.size
        copy = bpy.data.images.new("ISB input", width=width, height=height,
                                   alpha=True, float_buffer=image.is_float)
        try:
            copy.colorspace_settings.name = image.colorspace_settings.name
            copy.alpha_mode = image.alpha_mode
            copy_pixels(image, copy)
            copy.update()
            copy.filepath_raw = str(path)
            copy.file_format = "PNG"
            copy.save()
        finally:
            bpy.data.images.remove(copy)
    if not path.is_file() or not 0 < path.stat().st_size <= 256 * 1024 * 1024:
        raise ValueError("推理输入文件为空或超过 256 MiB")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_record(job):
    from .ai_job_persistence import save_record
    return save_record(globals(), job)


def change(job, status, detail="", error=None):
    if error is None and status in {"CANCELLED", "STALE"}:
        error = describe_error(JobError("CANCELLED" if status == "CANCELLED" else "STALE_RESULT", detail),
                               stage="host", operation=job.get("operation"))
    if error is not None:
        job.update(error_code=error["code"], error_stage=error["stage"],
                   retryable=bool(error["retryable"]), technical_detail=error["technical_detail"])
    job.update(status=status, detail=detail)
    if job.get('operation') == 'generate' and status in TERMINAL | {'READY_TO_IMPORT'}:
        try:
            from .runtime.generation_stages import load
            job['pipeline_state'] = load(Path(job['directory']).parent, job['job_id'])
        except (OSError, ValueError, KeyError, ImportError):
            pass
    timeline = job.setdefault("timeline", [])
    if len(timeline) < 48:
        # Seconds since creation per state/stage change: shows where time goes.
        timeline.append([status, round(time.time() - job.get("created_at", time.time()), 3), detail[:24]])
    try:
        save_record(job)
        if (job.get('backend') in GENERATION_BACKENDS and job.get('operation') in PREPARATION
                and not job.get('verify_only') and status in TERMINAL):
            from .prepare_diagnostics import record
            record(job)
            _runtime_state(job['runtime_root'], job['backend'], refresh=True)
    except OSError as exc:
        # A diagnostic write must never turn a committed scene change into a
        # reported cancellation or resurrect a completed/cancelled task.
        job["detail"] += "；任务记录写入失败，请检查磁盘权限和空间"
        job["diagnostic_error_code"] = "IO_ERROR"
        log.logger().warning("Cannot persist job %s: %s", job["job_id"], exc)
    for window in bpy.context.window_manager.windows:
        for area in window.screen.areas:
            if area.type == "VIEW_3D":
                area.tag_redraw()
    from .reference_ai import refresh_progress
    refresh_progress()


def find_job(job_id):
    return next((job for job in JOBS if job["job_id"] == job_id), None)


def validate_target(job):
    if job.get('draft_request'):
        from .generation_draft import validate_target as validate_draft
        return validate_draft(job)
    if job.get('operation') in {'asset_appearance','asset_structure','asset_refine'}:
        from .appearance_jobs import target
        return target(job)
    if job.get('artifact_request'):
        identity = job['identity']
        if identity['project_session_id'] != _session or identity['mutation_epoch'] != _epoch:
            raise ValueError('工程或撤销状态已改变，阶段结果已过期')
        return None
    if job.get('auto_request'):
        from .reference_ai import validate_target as validate_reference
        return validate_reference(job)
    identity = job["identity"]
    if identity is None:
        return None
    if identity["project_session_id"] != _session or identity["mutation_epoch"] != _epoch:
        raise ValueError("工程或撤销状态已改变，请重新运行任务")
    objects = [obj for obj in bpy.data.objects if obj.isb.managed and obj.isb.object_uuid == identity["object_uuid"]]
    if len(objects) != 1:
        raise ValueError("目标已删除或对象身份重复，结果已过期")
    obj = objects[0]
    p = obj.isb
    if p.source_revision != identity["source_revision"] or p.source_hash != identity["source_hash"]:
        raise ValueError("源图片已改变，结果已过期")
    if canonical_hash(recipe(obj)) != identity["geometry_params_hash"]:
        raise ValueError("几何参数已改变，结果已过期")
    if mesh_signature(obj.data) != identity["mesh_signature"]:
        raise ValueError("网格或 UV 已改变，结果已过期")
    if image_fingerprint(p.source_image) != job["image_fingerprint"]:
        raise ValueError("图片内容已改变，结果已过期")
    return obj


def provider_label(provider):
    return PROVIDERS.get(provider, ("", "本地"))[1]


def depth_model_choice(prefs):
    return {"AUTO": "auto", "FAST": "standard", "STANDARD": "standard", "HIGH": "high", "PRO": "pro"}.get(getattr(prefs, "ai_depth_quality", "AUTO"), "auto")


def runtime_route(prefs, operation, *, runtime_root=None, moge3=False, triposr=False, hunyuan=False, pixal=False, trellis2=False, warm_targets=None):
    depth = operation == "depth" or (operation == "warmup" and list(warm_targets or ["depth"]) == ["depth"])
    backend = 'trellis2' if trellis2 else 'pixal' if pixal else 'hunyuan' if hunyuan else 'triposr' if triposr or operation == 'generate' else "moge3" if moge3 or (depth and depth_model_choice(prefs) == "pro") else "onnx"
    if backend in GENERATION_BACKENDS and operation not in {'generate', 'prepare_runtime'}:
        raise ValueError('生成环境仅用于整物体生成')
    if backend in GENERATION_BACKENDS and operation == 'generate' and not getattr(prefs, 'ai_use_gpu', True):
        raise ValueError('生成需要 NVIDIA CUDA，请开启 GPU')
    if backend == "moge3" and operation not in {"depth", "warmup", "prepare_runtime"}:
        raise ValueError("Pro 环境仅用于深度")
    if backend == "moge3" and depth and not getattr(prefs, "ai_use_gpu", True):
        raise ValueError("Pro 需要 NVIDIA CUDA，请开启 GPU 或选择 S/B")
    base = Path(bpy.path.abspath(prefs.runtime_root)).resolve()
    selected = runtime_root or base
    if backend == "moge3" and not runtime_root:
        selected = getattr(prefs, "pro_runtime_root", "").strip() or runtime_status.default_pro_runtime_root(base)
    if backend == 'triposr' and not runtime_root:
        selected = getattr(prefs, 'gen_runtime_root', '').strip() or base.parent / (base.name + '-gen')
    if backend == 'hunyuan' and not runtime_root:
        selected = getattr(prefs, 'hunyuan_runtime_root', '').strip() or base.parent / (base.name + '-hunyuan')
    root = Path(bpy.path.abspath(str(selected))).resolve()
    if backend == 'trellis2':
        configured = runtime_root or getattr(prefs, 'trellis2_runtime_root', '').strip()
        if not configured: raise ValueError('请在设置中连接 TRELLIS.2 资源目录')
        return backend, Path(bpy.path.abspath(str(configured))).resolve()
    if backend == 'pixal':
        configured = runtime_root or getattr(prefs, 'pixal_runtime_root', '').strip()
        if not configured:
            raise ValueError('请先安装 Pixal3D：在设置中连接 Pixal3D 目录')
        return backend, Path(bpy.path.abspath(str(configured))).resolve()
    if backend == "moge3" and root == base:
        raise ValueError("Pro 需要独立目录，不能使用现有 AI 环境目录")
    if backend in {'triposr', 'hunyuan'}:
        pro = Path(bpy.path.abspath(getattr(prefs, 'pro_runtime_root', '').strip() or runtime_status.default_pro_runtime_root(base))).resolve()
        if root == base or root == pro or root.is_relative_to(base) or root.is_relative_to(pro):
            raise ValueError('生成需要独立目录，不能放在基础或 Pro 环境中')
        other = (getattr(prefs, 'gen_runtime_root', '').strip() or base.parent / (base.name + '-gen')) if backend == 'hunyuan' else (getattr(prefs, 'hunyuan_runtime_root', '').strip() or base.parent / (base.name + '-hunyuan'))
        other = Path(bpy.path.abspath(str(other))).resolve()
        if root == other or root.is_relative_to(other) or other.is_relative_to(root):
            raise ValueError('两个生成模型需要独立目录')
    return backend, root


def _prepare_module(backend):
    if backend == 'trellis2':
        from .runtime import trellis2_prepare
        return trellis2_prepare
    if backend == 'pixal':
        from .runtime import pixal_prepare
        return pixal_prepare
    if backend == 'hunyuan':
        from .runtime import hunyuan_prepare
        return hunyuan_prepare
    if backend == 'triposr':
        from .runtime import gen_prepare
        return gen_prepare
    if backend == "moge3":
        from .runtime import moge3_prepare
        return moge3_prepare
    if backend != "onnx":
        raise ValueError("未知推理后端")
    from .runtime import prepare
    return prepare


def _runtime_state(root, backend, refresh=False):
    if backend == 'trellis2':
        return runtime_status.get_trellis2_status(root, refresh=refresh)
    if backend == 'pixal':
        return runtime_status.get_pixal_status(root, refresh=refresh)
    if backend == 'hunyuan':
        return runtime_status.get_hunyuan_status(root, refresh=refresh)
    if backend == 'triposr':
        return runtime_status.get_gen_status(root, refresh=refresh)
    if backend == "moge3":
        return runtime_status.get_pro_status(root, refresh=refresh)
    return runtime_status.refresh_status(root) if refresh else runtime_status.get_status(root)


def _model_snapshot(root, backend, operation, params):
    if backend=='hunyuan' and params.get('model_variant')=='SINGLE21':
        from .runtime import hunyuan21_shape
        return hunyuan21_shape.identity(root)
    prepare = _prepare_module(backend)
    catalog, _, _ = prepare.catalog_for_root(root)
    if operation == "background":
        model = catalog["background_model"]
    elif operation == "upscale":
        model = prepare.extras()["upscale"]
    elif backend == "onnx" and params.get("depth_model") == "high":
        model = prepare.extras()["depth_high"]
    else:
        model = catalog["model"]
    return {"id": model["id"], "revision": model["revision"], "sha256": model["sha256"]}


def depth_settings_match(job):
    """A speculative result belongs to the exact settings visible now."""
    try:
        if job["operation"] != "depth":
            return False
        prefs = preferences()
        backend, root = runtime_route(prefs, "depth")
        if job.get("backend", "onnx") != backend or Path(job["runtime_root"]).resolve() != root:
            return False
        choice = depth_model_choice(prefs)
        if choice == "auto":
            choice = "high" if _runtime_state(root, backend).get("high_depth") else "standard"
        params = {"depth_model": choice, "max_side": prefs.ai_max_side, "num_tokens": prefs.ai_num_tokens,
                  "accelerator": "auto" if getattr(prefs, "ai_use_gpu", True) else "cpu", "intra_op_threads": 8}
        return (all(job["params"].get(key) == value for key, value in params.items())
                and job.get("expected_model") == _model_snapshot(root, backend, "depth", params))
    except Exception:
        return False


def enqueue(operation, obj=None, *, verify_only=False, force_prepare=False, auto_request=None,
            profile=None, switch_root=None, warm_targets=None, runtime_root=None, high_depth=False, bundle=None,
            upscale=False, upscale_scale=2, moge3=False, triposr=False, hunyuan=False, pixal=False, trellis2=False,
            draft_request=None, _chain_parent=None, explicit=False, _installation=False):
    from .runtime.data_paths import require_available
    if not _installation:require_available()
    if operation in {'depth', 'background', 'upscale', 'generate', 'warmup'}:
        from .licensing import require_active
        require_active()
    if _chain_parent is not None and not (
            any(job is _chain_parent for job in JOBS) and operation == 'generate'
            and _chain_parent['operation'] == 'background' and _chain_parent['status'] == 'READY_TO_IMPORT'
            and _chain_parent.get('auto_request', {}).get('gen_chain')
            and (auto_request or {}).get('gen_background_job') == _chain_parent['job_id']):
        raise ValueError('生成前景任务已失效')
    # A continuation replaces its finished background stage in queue capacity.
    # Keep the parent's actual state intact until capture/enqueue succeeds.
    if sum(job is not _chain_parent and job["status"] not in TERMINAL and not job.get("speculative") for job in JOBS) >= 8:
        raise ValueError("最多保留 8 个待处理任务，请先应用或取消已有结果")
    prefs = preferences()
    if explicit:
        from .request_policy import action_preferences
        prefs = action_preferences(prefs, operation, explicit=True)
    from .ai_ops import effective_bootstrap_python
    if draft_request is None and getattr(prefs, 'ai_depth_quality', 'AUTO') == 'FREE' and operation in {'depth', 'background', 'upscale', 'generate', 'warmup'}:
        raise ValueError('极快不调用 AI；请选择 Fast、Basic 或 Pro 后重试')
    if operation not in GLOBAL | {"depth", "background", "upscale", "generate"}:
        raise ValueError("未知本地任务类型")
    if force_prepare and (verify_only or operation not in PREPARATION):
        raise ValueError("修复环境不能同时执行仅校验或图片推理")
    if force_prepare and not bpy.app.online_access:
        raise ValueError("修复依赖环境需要下载锁定依赖；请先允许 Blender 联网，普通检查仍可离线进行")
    backend, root = runtime_route(prefs, operation, runtime_root=runtime_root,
                                  moge3=moge3, triposr=triposr, hunyuan=hunyuan, pixal=pixal, trellis2=trellis2, warm_targets=warm_targets)
    if backend in CUDA_BACKENDS and (high_depth or upscale or profile not in (None, "cuda")):
        raise ValueError("请使用独立 CUDA 环境准备入口")
    state = _runtime_state(root, backend, refresh=True)
    installed_python = _prepare_module(backend).python_path(root) if backend == 'trellis2' else root / 'venv/Scripts/python.exe'
    online_access = False
    external_bootstrap = operation in PREPARATION
    if operation in PREPARATION:
        component = state["background" if operation == "prepare_background" else "depth"]
        # Installed caches take the read-only verifier path even when Blender
        # permits online access; verification never authorizes downloads.
        online_access = bool(bpy.app.online_access) and not verify_only and (
            force_prepare or high_depth or upscale or not component["installed"]) and not bundle
        if not component["installed"] and not online_access and not bundle:
            missing = "；".join(component["issues"])
            action = "本次仅校验，不会下载" if verify_only else "当前离线，不会下载；如需准备缺失内容，请允许 Blender 联网后点击准备"
            raise ValueError(missing + "。" + action)
        # Both preparers can repair a broken venv. Never hold its python.exe
        # open in the process responsible for rebuilding it on Windows.
        python = Path(effective_bootstrap_python(prefs))
    else:
        python = installed_python
    if not python.is_file():
        if external_bootstrap:
            raise ValueError("环境准备需要可用的独立 Python（默认使用 Blender 自带解释器）；请检查高级路径")
        raise ValueError("本地 AI 环境尚未准备，请点击准备本地 AI；将使用 Blender 自带 Python")
    if external_bootstrap and python.resolve() == installed_python.resolve():
        raise ValueError("环境准备需要 AI 环境之外的独立 Python，不能使用目标环境自身的 Python")
    identity = None
    accelerator = "auto" if getattr(prefs, "ai_use_gpu", True) else "cpu"
    params = {"max_side": prefs.ai_max_side, "num_tokens": prefs.ai_num_tokens,
              "mask_threshold": .5, "percentile_low": 2.0, "percentile_high": 98.0,
              "near_is_high": True, "intra_op_threads": 8, "accelerator": accelerator,
              "depth_model": depth_model_choice(prefs)}
    if operation == "background":
        params = {"intra_op_threads": 8, "accelerator": accelerator}
    if operation == 'generate':
        if auto_request is None and draft_request is None:
            raise ValueError('请从图片参考生成')
        if not state['depth']['installed']:
            raise ValueError('请先准备生成环境')
        params = {'accelerator':accelerator, 'mc_resolution':256, 'max_faces':100000, 'intra_op_threads':8}
        if auto_request and auto_request.get('cutout_complete'):
            params=dict(accelerator=accelerator,quality='FAST',max_faces=100000,intra_op_threads=8,seed=12345,view_policy='ALL')
        if draft_request is not None:
            params = dict(draft_request['params'], accelerator=accelerator, intra_op_threads=8)
    if operation == "upscale":
        if type(upscale_scale) is not int or upscale_scale not in (2, 4):
            raise ValueError("高清放大仅支持 2× 或 4×")
        if auto_request is None:
            raise ValueError("请从图片参考执行高清放大")
        if not state.get("upscale", {}).get("installed"):
            raise ValueError("高清模型未准备，请打开“下载模型”或安装新版离线包")
        params = {"scale": upscale_scale, "tile_size": 128, "intra_op_threads": 8, "accelerator": accelerator}
        auto_request = {**auto_request, "upscale_scale": upscale_scale}
    if operation == "warmup":
        params = {"targets": list(warm_targets or ["depth"]), "num_tokens": prefs.ai_num_tokens,
                  "intra_op_threads": 8, "accelerator": accelerator, "depth_model": depth_model_choice(prefs)}
    if backend == "moge3":
        params["depth_model"] = "pro"
    elif params.get("depth_model") == "auto":
        # Freeze AUTO when queued; a later model install must not change this job.
        params["depth_model"] = "high" if state.get("high_depth") else "standard"
    if operation in PREPARATION:
        params = {"force_prepare": bool(force_prepare)}
        if profile:
            params["profile"] = profile
        if high_depth:
            params["high_depth"] = True
        if upscale:
            params["upscale"] = True
        if bundle:
            params["bundle"] = str(Path(bundle).resolve())
    model_operation = "background" if operation == "warmup" and params.get("targets") == ["background"] else operation
    expected_model = None if operation in PREPARATION else _model_snapshot(root, backend, model_operation, params)
    job_id = str(uuid.uuid4())
    SESSION_TASK_IDS.add(job_id)
    directory = jobs_root() / job_id
    directory.mkdir()
    image_hash = ""
    try:
        if draft_request is not None:
            from .generation_draft import capture
            draft_request, identity = capture(draft_request, directory, operation, params, backend, expected_model)
        elif auto_request is not None:
            from .reference_ai import capture
            capture_options = {'max_side': prefs.ai_max_side} if explicit else {}
            auto_request, image_hash, input_hash = capture(obj, directory, operation, auto_request,
                                                         **capture_options)
            params['source_orientation'] = 1
            identity = {'project_session_id': _session, 'mutation_epoch': _epoch,
                        'object_uuid': str(uuid.uuid4()), 'source_revision': 0,
                        'source_hash': image_hash, 'input_hash': input_hash,
                        'geometry_params_hash': canonical_hash(auto_request),
                        'inference_params_hash': canonical_hash({"params": params, "backend": backend, "model": expected_model}),
                        'mesh_signature': canonical_hash(auto_request.get('target_mesh_signature', 'reference'))}
        elif obj is not None:
            obj.isb.object_uuid = _uuid_for(obj)
            image_hash = image_fingerprint(obj.isb.source_image)
            params["source_orientation"] = obj.isb.source_orientation
            input_hash = _save_input(obj.isb.source_image, directory / "input.png")
            if image_fingerprint(obj.isb.source_image) != image_hash:
                raise ValueError("准备输入期间图片发生变化，请重试")
            identity = {"project_session_id": _session, "mutation_epoch": _epoch,
                        "object_uuid": obj.isb.object_uuid, "source_revision": obj.isb.source_revision,
                        "source_hash": obj.isb.source_hash, "input_hash": input_hash,
                        "geometry_params_hash": canonical_hash(recipe(obj)),
                        "inference_params_hash": canonical_hash({"params": params, "backend": backend, "model": expected_model}), "mesh_signature": mesh_signature(obj.data)}
        job = {"job_id": job_id, "identity": identity, "operation": operation,
               "params": params, "image_fingerprint": image_hash, "directory": str(directory),
               "runtime_root": str(root), "python": str(python.resolve()), "backend": backend,
               "expected_model": expected_model,
               "online_access": online_access, "verify_only": bool(verify_only), "status": "QUEUED", "detail": "排队中",
               "provider": "auto", "result": None, "created_at": time.time()}
        job.update(error_code=None, error_stage="", retryable=False, technical_detail="")
        if operation in PREPARATION and backend in GENERATION_BACKENDS:
            job['catalog_sha256'] = _prepare_module(backend).catalog_for_root()[1]
        if draft_request is not None:
            job['draft_request'] = draft_request
            job['input_filename'] = 'input.json' if operation == 'generate' else 'input.png'
            job['import_transform'] = draft_request.get('import_transform')
        if auto_request is not None:
            job['auto_request'] = auto_request
            job['speculative'] = bool(auto_request.get('speculative'))
            if operation == 'generate':
                job['import_transform'] = auto_request.get('import_transform')
                if auto_request.get('cutout_complete'):job['input_filename']='input-set/input.json'
        if switch_root:
            job['switch_root'] = True
        if operation == "warmup":
            job['hidden'] = True
        save_record(job)
        JOBS.append(job)
        if operation in PREPARATION:runtime_status.invalidate_verification(str(root),backend)
        if len(JOBS) > 50:
            retained = {(pending.get('auto_request') or {}).get('gen_background_job') for pending in JOBS
                        if pending['status'] not in TERMINAL}
            oldest = next((old for old in JOBS if old["status"] in TERMINAL
                           and old.get('job_id') not in retained), None)
            if oldest is not None:
                JOBS.remove(oldest)
        if not bpy.app.timers.is_registered(tick):
            bpy.app.timers.register(tick, first_interval=.1, persistent=True)
        return job
    except Exception:
        # Only the newly created task's known files can be removed here.
        for name in ("input.png", "appearance.png", "input.npy", "job.json", "job.tmp"):
            (directory / name).unlink(missing_ok=True)
        if not any(directory.iterdir()):
            directory.rmdir()
        raise


def _worker_environment():
    # Keep device/cache paths but exclude Python settings inherited from other
    # creative tools. -E/-s also protect interpreter startup and user site.
    return {key: value for key, value in os.environ.items() if not key.upper().startswith("PYTHON")}


def enqueue_generation_retry(parent):
    """A new attempt in the existing queue, with copied input and fixed upstream."""
    from .licensing import require_active
    from .runtime import generation_stages, mesh_asset
    from .runtime.data_paths import require_available
    require_available()
    import shutil
    require_active()
    if (not any(job is parent for job in JOBS) or parent['operation'] != 'generate'
            or parent['status'] not in TERMINAL):
        raise ValueError('请等待当前生成任务结束')
    if sum(job['status'] not in TERMINAL for job in JOBS) >= 8:
        raise ValueError('最多保留 8 个待处理任务')
    root = jobs_root()
    previous = generation_stages.load(root, parent['job_id'])
    first = next((stage for stage in generation_stages.STAGES
                  if previous['stages'][stage]['state'] != 'SUCCEEDED'), None)
    if first == 'shape' and not preferences().ai_use_gpu:
        raise ValueError('重新生成形状需要开启 GPU')
    input_filename = parent.get('input_filename', 'input.png')
    if input_filename not in {'input.json', 'input.png'}:
        raise ValueError('原任务输入类型无效')
    source = mesh_asset.no_links(Path(parent['directory']) / input_filename)
    if mesh_asset.sha256(source) != parent['identity']['input_hash']:
        raise ValueError('原任务输入已改变，请重新生成')
    executable = mesh_asset.no_links(parent['python'])
    if not executable.is_file():
        raise ValueError('原生成环境不存在，请先准备模型')
    job_id = str(uuid.uuid4())
    directory = root / job_id
    directory.mkdir()
    try:
        if input_filename == 'input.json':
            from .runtime.multiview_inputs import copy_snapshot
            copy_snapshot(source, directory)
        else:
            shutil.copyfile(source, directory / input_filename)
        if mesh_asset.sha256(directory / input_filename) != parent['identity']['input_hash']:
            raise ValueError('复制期间输入改变')
        appearance_hash = parent.get('appearance_hash') or (parent.get('auto_request') or {}).get('appearance_input_hash')
        if appearance_hash:
            appearance = mesh_asset.no_links(Path(parent['directory']) / 'appearance.png')
            if mesh_asset.sha256(appearance) != appearance_hash:
                raise ValueError('原任务外观图片已改变')
            shutil.copyfile(appearance, directory / 'appearance.png')
            if mesh_asset.sha256(directory / 'appearance.png') != appearance_hash:
                raise ValueError('复制期间外观图片改变')
        identity = dict(parent['identity'], project_session_id=_session, mutation_epoch=_epoch,
                        geometry_params_hash=canonical_hash(previous))
        if identity.get('target_kind', 'object') == 'object':
            identity['object_uuid'] = str(uuid.uuid4())
        job = dict(job_id=job_id, identity=identity, operation='generate', artifact_request=True,
            resume_job=parent['job_id'], params=json.loads(json.dumps(parent['params'])),
            directory=str(directory), runtime_root=parent['runtime_root'], python=str(executable),
            backend=parent['backend'], expected_model=parent['expected_model'], online_access=False,
            verify_only=False, status='QUEUED', detail='重试 ' + (STAGES.get(first, first) if first else '结果发布'),
            provider='auto', result=None, created_at=time.time(), error_code=None, error_stage='',
            retryable=False, technical_detail='', import_transform=parent.get('import_transform'),
            appearance_hash=appearance_hash, input_filename=input_filename)
        save_record(job)
        JOBS.append(job); SESSION_TASK_IDS.add(job_id)
        if not bpy.app.timers.is_registered(tick):
            bpy.app.timers.register(tick, first_interval=.1, persistent=True)
        return job
    except Exception:
        for name in ('input.png', 'appearance.png', 'job.json', 'job.tmp'):
            (directory / name).unlink(missing_ok=True)
        if not any(directory.iterdir()):
            directory.rmdir()
        raise


class Client:
    def __init__(self, job):
        from .ai_job_worker import initialize_client
        return initialize_client(globals(), self, job)

    def send(self, type_, job=None, payload=None):
        from .ai_job_worker import send_client
        return send_client(globals(), self, type_, job, payload)


def _client_key(job):
    # configure permissions are immutable for a worker instance. A prior online
    # preparer must never be reused for a later read-only verification request.
    # Changing model/provider/thread settings must replace the worker process,
    # never destroy a DirectML Session inside a process that will run again.
    params = job.get("params", {})
    background = job["operation"] == "background" or params.get("targets") == ["background"]
    depth_model = None if background or job["operation"] == "upscale" else params.get("depth_model", "auto")
    state = runtime_status.get_status(job["runtime_root"]) if job.get("backend", "onnx") == "onnx" else {}
    optional_model = bool(state.get("fp16")) if background else (
        bool(state.get("high_depth")) if depth_model == "auto" else None)
    return (job["python"], job["runtime_root"], job["online_access"] and bool(bpy.app.online_access),
            depth_model, params.get("accelerator", "auto"), params.get("intra_op_threads", 8), optional_model,
            job.get("backend", "onnx"), tuple(sorted((job.get("expected_model") or {}).items())), job.get('install_temp'))


class _MainLane:
    """Depth, preparation and depth warmup; state stays in module globals."""
    name = "main"
    targets = ("depth",)
    # MoGe is small (about 2 GiB of GPU memory); keep it warm for a while.
    idle = 900.

    @property
    def client(self):
        return _client

    @client.setter
    def client(self, value):
        global _client
        _client = value

    @property
    def active_id(self):
        return _active_id

    @active_id.setter
    def active_id(self, value):
        global _active_id
        _active_id = value

    @property
    def events(self):
        return _events


class _Lane:
    """Background removal runs in its own worker so it never blocks depth."""

    def __init__(self, name, targets, idle):
        self.name, self.targets, self.idle = name, targets, idle
        self.client = None
        self.active_id = None
        self.events = deque()


MAIN = _MainLane()
# BiRefNet holds ~9 GiB on DirectML; kept loaded it starves MoGe and the
# viewport (measured depth 0.3 s -> 3-4 s). Its worker ends after one idle
# minute or as soon as depth work starts; ending the process frees the memory.
BACKGROUND = _Lane("background", ("background",), 60.)
UPSCALE = _Lane("upscale", ("upscale",), 60.)
LANES = (MAIN, BACKGROUND, UPSCALE)


def lane_for(job):
    if job["operation"] == "upscale":
        return UPSCALE
    if job["operation"] == "background" or (
            job["operation"] == "warmup" and job.get("params", {}).get("targets") == ["background"]):
        return BACKGROUND
    return MAIN


def _close_worker(lane=None):
    from .ai_job_worker import _close_worker
    return _close_worker(globals(), lane)


def _warm_key(root, target, job=None):
    if job is None:
        prefs = preferences()
        backend, selected = runtime_route(prefs, "warmup", warm_targets=[target])
        state = _runtime_state(selected, backend)
        choice = depth_model_choice(prefs)
        if choice == "auto":
            choice = "high" if state.get("high_depth") else "standard"
        params = {"depth_model": choice, "accelerator": "auto" if getattr(prefs, "ai_use_gpu", True) else "cpu",
                  "intra_op_threads": 8, "num_tokens": prefs.ai_num_tokens}
        model = _model_snapshot(selected, backend, target, params)
        root = selected
    else:
        backend, params, model = job.get("backend", "onnx"), job["params"], job.get("expected_model")
        root = job["runtime_root"]
    return (str(root), target, backend, canonical_hash(model), params.get("accelerator", "auto"),
            params.get("intra_op_threads", 8), params.get("num_tokens", 0) if target == "depth" else 0)


def mark_warm(root, target, provider, job=None):
    key = _warm_key(root, target, job)
    WARM[key] = provider
    WARM_AT[key] = time.monotonic()


def is_warm(root, target):
    at = WARM_AT.get(_warm_key(root, target))
    return at is not None and time.monotonic() - at < WARM_LIMIT.get(target, 600.)


def warm(targets):
    """Queue one hidden session warmup for installed models; never raises.

    Called from interaction entry points (paste, cutout tool, image menu) so
    the first real request does not pay process start, verification, model
    load and GPU shader compilation.
    """
    from .licensing import is_active
    if not is_active():
        return None
    try:
        prefs = preferences()
        if getattr(prefs, 'ai_depth_quality', 'AUTO') == 'FREE' or not getattr(prefs, "ai_preload", True):
            return None
        if any(job["status"] not in TERMINAL and job["operation"] in PREPARATION for job in JOBS):
            return None
        queued = []
        for target in targets:
            backend, selected = runtime_route(prefs, "warmup", warm_targets=[target])
            root = str(selected)
            status = _runtime_state(root, backend)
            if not status.get(target, {}).get("installed") or is_warm(root, target):
                continue
            # One job per target: each lane warms its own worker in parallel.
            if any(job["operation"] == "warmup" and job["status"] not in TERMINAL
                   and job["params"].get("targets") == [target]
                   and _warm_key(job["runtime_root"], target, job) == _warm_key(root, target) for job in JOBS):
                continue
            queued.append(enqueue("warmup", warm_targets=[target]))
        return queued or None
    except Exception as exc:
        log.logger().info("AI warmup skipped: %s", exc)
        return None


def cancel(job):
    if job["status"] in TERMINAL:
        return
    lane = lane_for(job)
    if job["job_id"] == lane.active_id and lane.client:
        if not lane.client.running:
            # No run_job command exists yet, so the worker cannot know this ID.
            _close_worker(lane)
            lane.active_id = None
            change(job, "CANCELLED", "已取消准备中的任务")
            return
        change(job, "CANCELLING", "正在取消；不会应用此任务结果")
        job["_cancel_at"] = time.monotonic()
        lane.client.send("cancel_job", job, {"reason": "user_cancel"})
    else:
        change(job, "CANCELLED", "已取消")


def validate_result(job, payload):
    validate_target(job)
    manifest_name = payload.get("manifest_relative_path") or payload.get("manifest")
    if not isinstance(manifest_name, str):
        raise ValueError("结果缺少 manifest 路径")
    path = (Path(job["directory"]).parent / manifest_name).resolve()
    directory = Path(job["directory"]).resolve()
    if not path.is_relative_to(directory) or not path.is_file() or path.stat().st_size > 1024 * 1024:
        raise ValueError("结果路径越出任务目录或大小无效")
    if type(payload.get("manifest_bytes")) is not int or path.stat().st_size != payload["manifest_bytes"]:
        raise ValueError("结果 manifest 大小错误")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if payload.get("manifest_sha256") != digest:
        raise ValueError("结果 manifest 哈希错误")
    if job['operation'] == 'asset_appearance':
        from .appearance_jobs import validate
        return validate(job, path, payload)
    if job['operation'] == 'asset_structure':
        from .structure_jobs import validate
        return validate(job,path,payload)
    if job['operation'] == 'asset_refine':
        from .refine_jobs import validate
        return validate(job,path,payload)
    backend = job.get("backend", "onnx")
    catalog, _, _ = _prepare_module(backend).catalog_for_root(job['runtime_root'])
    model = job.get("expected_model") or _model_snapshot(job['runtime_root'], backend, job["operation"], job["params"])
    provider = payload.get("provider")
    if (payload.get("kind") != job["operation"] or
            (payload.get("model_id"), payload.get("model_revision")) != (model["id"], model["revision"]) or
            (job.get("expected_model") is not None and payload.get("model_sha256") != model["sha256"]) or
            payload.get("backend", "onnx") != backend or provider not in PROVIDERS or
            payload.get("device") != PROVIDERS[provider][0] or
            (backend in CUDA_BACKENDS and provider != "PyTorchCUDA") or
            (backend == "onnx" and provider == "PyTorchCUDA") or
            (provider == "DmlExecutionProvider" and catalog.get("provider") != "DmlExecutionProvider")):
        raise ValueError("结果模型、版本或推理后端不匹配")
    if job['operation'] == 'generate':
        from .adapters.generated import read_generated_asset
        info = read_generated_asset(path)
        width, height = info['width'], info['height']
        metadata = info['metadata']
        if (metadata.get('backend') != backend or metadata.get('provider') != provider
                or metadata.get('input_sha256') != job['identity']['input_hash']
                or metadata.get('model_sha256') != model['sha256']
                or (metadata.get('model_id'), metadata.get('model_revision')) != (model['id'], model['revision'])):
            raise ValueError('生成资产来源或模型不匹配')
    elif job["operation"] == "upscale":
        from .adapters.upscale import read_upscale_asset
        info = read_upscale_asset(path)
        width, height = info["width"], info["height"]
        metadata = info["metadata"]
        if ((metadata.get("model_id"), metadata.get("model_revision")) != (payload["model_id"], payload["model_revision"])
                or metadata.get("input_sha256") != job["identity"]["input_hash"]
                or metadata.get("scale") != job["params"]["scale"]):
            raise ValueError("高清资产来源或倍率不匹配")
    elif job["operation"] == "background":
        from .adapters.background import read_background_asset
        info = read_background_asset(path)
        width, height = info["width"], info["height"]
    else:
        field, metadata = read_depth_asset(path)
        width, height = field.width, field.height
        if (metadata.get("model_id"), metadata.get("model_revision")) != (payload["model_id"], payload["model_revision"]):
            raise ValueError("深度资产模型来源不匹配")
        if backend == "moge3" and (metadata.get("backend") != backend or metadata.get("provider") != provider
                or metadata.get("input_sha256") != job["identity"]["input_hash"]):
            raise ValueError("Pro 深度资产来源或后端不匹配")
    obj = validate_target(job)
    expected_size = tuple(job['auto_request']['input_size']) if job.get('auto_request') else (
        (obj.isb.image_width, obj.isb.image_height) if obj else None)
    if expected_size and job["operation"] == "upscale":
        if tuple(info["metadata"].get("source_size", ())) != expected_size:
            raise ValueError("高清资产源尺寸不匹配")
        expected_size = tuple(n * job["params"]["scale"] for n in expected_size)
    if expected_size and (width, height) != expected_size:
        raise ValueError("结果尺寸与源图不符")
    job["result"] = {**payload, "manifest_absolute_path": str(path)}
    if job['operation'] == 'generate':
        job['result_validated'] = True
        job.setdefault('import_intent', str(uuid.uuid4()))


def _note_progress(job, stage, metadata=None):
    # Repeated heartbeats (including elapsed-only subprocess polls) are not
    # evidence of forward progress. New stages, bytes, tiles or output are.
    metadata = {key: value for key, value in (metadata or {}).items()
                if key not in {"elapsed_seconds", "elapsed", "timestamp"}}
    key = canonical_hash({"stage": stage, "metadata": metadata})
    if key != job.get("_progress_key"):
        job["_progress_key"] = key
        job["_progress_at"] = time.monotonic()


def _handle(event, job, lane=None):
    from .ai_job_worker import handle_event
    return handle_event(globals(), event, job, lane)


def _next_queued(lane):
    """User requests run before background warmups and speculative depth."""
    queued = [job for job in JOBS if job["status"] == "QUEUED" and lane_for(job) is lane]
    for rank in (lambda j: not j.get("hidden") and not j.get("speculative"),
                 lambda j: j.get("speculative"), lambda j: True):
        found = next((job for job in queued if rank(job)), None)
        if found is not None:
            return found
    return None


def tick():
    from .generation_draft import advance, ACTIVE
    advance()
    for pending in JOBS:
        if (pending['status'] == 'READY_TO_IMPORT' and pending.get('auto_request')
                and not pending.get('speculative') and (pending['operation'] != 'generate' or pending['auto_request'].get('cutout_complete'))):
            try:
                from .reference_ai import auto_apply
                validate_target(pending)
                auto_apply(pending)
            except Exception as exc:
                from .error_reporting import describe_operator_error
                error = describe_operator_error(exc, stage='auto_apply', operation=pending['operation'])
                change(pending, 'STALE' if error['code'] == 'STALE_RESULT' else 'FAILED', error['message'], error)
    intervals = [interval for interval in (_drive(lane) for lane in LANES) if interval is not None]
    # A worker can fail during _drive, after advance already ran. Keep one
    # further tick to settle the foreground intent and release its busy state.
    return min(intervals) if intervals else .05 if ACTIVE else None


def _resident(job):
    """fp16 BiRefNet (~5 GiB) can stay loaded next to MoGe on the GPU."""
    try:
        return bool(runtime_status.get_status(job["runtime_root"]).get("fp16"))
    except Exception:
        return False


def _gpu_conflict(lane, job):
    """A CUDA Pro job owns the GPU; never interrupt another running job."""
    if job["operation"] in PREPARATION or job["params"].get("accelerator") == "cpu":
        return False
    for other in LANES:
        if other is lane:
            continue
        active = find_job(other.active_id)
        if active and active["operation"] not in PREPARATION and active["params"].get("accelerator") != "cpu":
            if (job.get("backend") in CUDA_BACKENDS or active.get("backend") in CUDA_BACKENDS
                    or job['params'].get('method') in ('PAINT','HI3D','FLUX') or active['params'].get('method') in ('PAINT','HI3D','FLUX')):
                return True
    return False


def _drive(lane):
    active = None
    try:
        if lane is BACKGROUND and lane.client is not None:
            lane.idle = 300. if runtime_status.get_status(lane.client.key[1]).get("fp16") else 60.
            WARM_LIMIT["background"] = lane.idle - 5.
        active = find_job(lane.active_id)
        if active is None:
            active = _next_queued(lane)
            if active is None:
                idle_limit = 60. if lane.client and lane.client.key[7] in GENERATION_BACKENDS else lane.idle
                if lane.client and time.monotonic() - lane.client.last_work > idle_limit:
                    _close_worker(lane)
                waiting = any(j['status']=='READY_TO_IMPORT' and j.get('auto_request') and not j.get('speculative') for j in JOBS)
                return .5 if lane.client or waiting else None
            if _gpu_conflict(lane, active):
                return .1
            lane.active_id = active["job_id"]
            try:
                if active['operation'] not in PREPARATION:
                    from .licensing import require_active
                    require_active()
                validate_target(active)
            except (ValueError, ReferenceError) as exc:
                change(active, 'STALE', str(exc))
                lane.active_id = None
                return .05
            if lane.client and lane.client.key != _client_key(active):
                _close_worker(lane)
            if lane is MAIN and BACKGROUND.client and BACKGROUND.active_id is None and not _resident(active):
                _close_worker(BACKGROUND)
            if (active.get("backend") in CUDA_BACKENDS or active['params'].get('method') in ('PAINT','HI3D','FLUX')) and active["operation"] not in PREPARATION:
                for other in (BACKGROUND, UPSCALE):
                    if other.client and other.active_id is None:
                        _close_worker(other)
            elif lane is not MAIN and MAIN.client and MAIN.active_id is None and MAIN.client.key[7] in CUDA_BACKENDS:
                _close_worker(MAIN)
            if lane.client is None:
                lane.client = Client(active)
            lane.active_id = active["job_id"]
            active["_started"] = time.monotonic()
            active["_progress_at"] = active["_started"]
            active.pop("_progress_key", None)
            change(active, "PREPARING", "启动并核对本地 Worker")
        client = lane.client
        client.last_work = time.monotonic()
        out, err, returncode = client.transport.poll(max_bytes=262144)
        if err:
            log.logger().warning("Worker: %s", err.decode("utf-8", errors="replace")[:8192])
        lane.events.extend(client.framer.feed(out))
        if len(lane.events) > 256:
            raise ValueError("Worker 事件队列超过限制")
        for _ in range(min(32, len(lane.events))):
            _handle(lane.events.popleft(), active, lane)
        if client.recycle_required:
            _close_worker(lane)
            return .05
        if returncode is not None:
            if active["status"] not in TERMINAL | {"READY_TO_IMPORT"}:
                raise JobError("WORKER_EXITED", f"Worker 意外退出，代码 {returncode}")
            _close_worker(lane)
        elif client.configured and not client.running and lane.active_id:
            try:
                if active['operation'] not in PREPARATION:
                    from .licensing import require_active
                    require_active()
                validate_target(active)
            except (ValueError, ReferenceError) as exc:
                change(active, 'STALE', str(exc))
                _close_worker(lane)
                lane.active_id = None
                return .05
            payload = {"operation": active["operation"], "provider": "auto", "backend": active.get("backend", "onnx"),
                "input_relative_path": active["job_id"] + (
                    "/input.npy" if (active.get('auto_request') or {}).get('input_format') == 'rgba-u8-npy-v1' else "/input.png"),
                "output_relative_path": active["job_id"] + "/output",
                "params": active["params"]}
            if active.get("expected_model"):
                payload.update(model_id=active["expected_model"]["id"], model_revision=active["expected_model"]["revision"],
                               model_sha256=active["expected_model"]["sha256"])
            if active.get('input_filename'):
                payload['input_relative_path'] = active['job_id'] + '/' + active['input_filename']
            if active.get('resume_job'):
                payload['resume_job'] = active['resume_job']
            if active['operation'] in {'asset_appearance','asset_structure','asset_refine'}:
                payload['blender_executable'] = bpy.app.binary_path
                payload['input_relative_path'] = active['job_id'] + '/input/manifest.json'
            if active['operation'] == 'generate':
                payload['blender_executable'] = bpy.app.binary_path
                appearance_hash = active.get('appearance_hash') or (active.get('auto_request') or {}).get('appearance_input_hash')
                if appearance_hash:
                    payload.update(appearance_relative_path=active['job_id'] + '/appearance.png',
                                   appearance_sha256=appearance_hash)
            client.send("run_job", active, payload)
            client.running = True
            _note_progress(active, "run_job")
        idle = time.monotonic() - active.get("_progress_at", active["_started"])
        # A fresh Windows ONNX environment can take over 30 s to load its
        # native DLLs (52 s measured after offline installation). Give every
        # backend the same bounded startup window, without relaxing job stalls.
        if lane.client and not lane.client.configured and idle > 120:
            raise TimeoutError("Worker 握手超时")
        if active["status"] == "CANCELLING" and time.monotonic() - active["_cancel_at"] > 3:
            _close_worker(lane)
            change(active, "CANCELLED", "已终止本任务 Worker")
            lane.active_id = None
        else:
            pro = active.get("backend") in CUDA_BACKENDS
            limit = (7200 if pro else 1200) if active["operation"] in PREPARATION else (900 if pro or active['operation'] in {'asset_appearance','asset_structure','asset_refine'} else 300)
            if active["status"] not in TERMINAL | {"READY_TO_IMPORT"} and idle > limit:
                raise TimeoutError("任务长时间无进度，请检查后重试")
        # Short polling while a job is active keeps result pickup under ~50 ms.
        return .05
    except Exception as exc:
        log.logger().exception("AI job failed")
        _close_worker(lane)
        job = find_job(lane.active_id)
        if job and job["status"] not in TERMINAL:
            error = describe_error(exc, stage="host", operation=job["operation"])
            change(job, "STALE" if error["code"] == "STALE_RESULT" else "FAILED", error["message"], error)
        lane.active_id = None
        # A process failure belongs to its active job. The next queued job
        # gets a fresh process; never cascade a failure into unrelated work.
        return .05 if _next_queued(lane) is not None else None


@persistent
def invalidate(*args, preserve_preparation=False):
    global _epoch, _session, _active_id
    _epoch += 1
    _session = str(uuid.uuid4())
    from .background_ops import close_previews
    from .contour_edit import cancel_editors
    close_previews()
    cancel_editors()
    from .cutout_tool import cancel_editors as cancel_cutout
    cancel_cutout()
    for lane in LANES:
        active = find_job(lane.active_id)
        if (preserve_preparation and active and active["operation"] in PREPARATION
                and active["status"] not in TERMINAL):
            continue
        _close_worker(lane)
        lane.active_id = None
    for job in JOBS:
        if preserve_preparation and job["operation"] in PREPARATION:
            continue
        if job["status"] not in TERMINAL:
            change(job, "STALE", "工程、Undo 或插件生命周期已改变；请重新运行")


@persistent
def before_load(*args):
    """Only image jobs belong to a .blend; environment preparation does not."""
    invalidate(preserve_preparation=True)


@persistent
def after_load(*args):
    if any(job["operation"] in PREPARATION and job["status"] not in TERMINAL for job in JOBS):
        if not bpy.app.timers.is_registered(tick):
            bpy.app.timers.register(tick, first_interval=.1, persistent=True)


@persistent
def after_undo(*args):
    """Reference requests survive unrelated undo; legacy mesh recipes do not."""
    global _epoch, _active_id
    _epoch += 1
    from .cutout_tool import cancel_editors
    cancel_editors()
    from .background_ops import close_previews
    from .contour_edit import cancel_editors as cancel_legacy
    close_previews()
    cancel_legacy()
    for job in JOBS:
        if job['status'] in TERMINAL or job['operation'] in GLOBAL:
            continue
        if job.get('auto_request'):
            try:
                validate_target(job)
                continue
            except (ValueError, ReferenceError):
                detail = '目标已删除或图片已改变，结果已过期'
        else:
            detail = '旧版对象撤销状态已改变，请重新运行'
        lane = lane_for(job)
        if job['job_id'] == lane.active_id:
            _close_worker(lane)
            lane.active_id = None
        change(job, 'STALE', detail)


def migrate_to_gpu(prefs):
    """Once: move a legacy default CPU root to a prepared GPU root.

    Only the add-on's own default locations are migrated; a custom root or a
    later manual choice (after the flag is set) is never changed. The old
    environment stays on disk untouched.
    """
    if getattr(prefs, "gpu_migrated", True):
        return False
    prefs.gpu_migrated = True
    local = Path(os.environ.get("LOCALAPPDATA", Path.home())) / "ImageSceneBuilder"
    current = os.path.normcase(os.path.abspath(bpy.path.abspath(prefs.runtime_root)))
    legacy = {os.path.normcase(str(local / name)) for name in ("runtime-v1", "runtime-v2")}
    target = Path(runtime_status.gpu_root())
    if current not in legacy or not runtime_status.is_gpu_runtime(target):
        return False
    state = runtime_status.refresh_status(target)
    if not state["depth"]["installed"]:
        return False
    previous = runtime_status.refresh_status(current)
    if previous["background"]["installed"] and not state["background"]["installed"]:
        return False
    prefs.runtime_root = str(target)
    log.logger().info("Switched local AI runtime to the GPU environment %s", target)
    return True


def register():
    try:
        from . import runtime_locations
        runtime_locations.restore(preferences())
    except (OSError, ValueError, RuntimeError) as exc:
        log.logger().warning('AI installation locations need checking: %s', exc)
    try:
        from .runtime import optional_engines
        filled = optional_engines.fill(preferences(), bpy.path.abspath)
        if filled:
            log.logger().info('Connected optional engines found next to existing AI folders: %s', filled)
    except Exception as exc:
        log.logger().warning('Optional engine discovery skipped: %s', exc)
    try:
        migrate_to_gpu(preferences())
    except Exception as exc:
        log.logger().warning("GPU runtime migration skipped: %s", exc)
    runtime_status.refresh_status(bpy.path.abspath(preferences().runtime_root))
    try:
        runtime_status.refresh_pro_root_selection(bpy.path.abspath(preferences().runtime_root))
        _, pro_root = runtime_route(preferences(), "prepare_runtime", moge3=True)
        runtime_status.refresh_pro_status(pro_root)
    except Exception as exc:
        log.logger().warning("Pro runtime status unavailable: %s", exc)
    try:
        from .runtime.gen_feature import ENABLED
        if ENABLED:
            _, gen_root = runtime_route(preferences(), 'prepare_runtime', triposr=True)
            runtime_status.get_gen_status(gen_root, refresh=True)
            _, multi_root = runtime_route(preferences(), 'prepare_runtime', hunyuan=True)
            runtime_status.get_hunyuan_status(multi_root, refresh=True)
    except Exception as exc:
        log.logger().warning('Generation runtime status unavailable: %s', exc)
    load_history()
    atexit.unregister(_close_worker)
    atexit.register(_close_worker)
    for handlers, callback in ((bpy.app.handlers.load_pre, before_load), (bpy.app.handlers.load_post, after_load),
            (bpy.app.handlers.undo_post, after_undo), (bpy.app.handlers.redo_post, after_undo)):
        if callback not in handlers:
            handlers.append(callback)


def load_history():
    from .ai_job_persistence import load_history
    return load_history(globals())


def unregister():
    from .adapters.images import clear_fingerprint_cache
    clear_fingerprint_cache()
    invalidate()
    atexit.unregister(_close_worker)
    runtime_status.clear_cache()
    if bpy.app.timers.is_registered(tick):
        bpy.app.timers.unregister(tick)
    for handlers, callback in ((bpy.app.handlers.load_pre, before_load), (bpy.app.handlers.load_post, after_load),
            (bpy.app.handlers.undo_post, after_undo), (bpy.app.handlers.redo_post, after_undo)):
        if callback in handlers:
            handlers.remove(callback)
