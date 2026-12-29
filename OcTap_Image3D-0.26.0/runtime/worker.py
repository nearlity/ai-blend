"""Single-job local JSONL worker. No bpy, automatic downloads, or backend imports from input."""
from __future__ import annotations

import argparse
from collections import OrderedDict
import contextlib
import hashlib
import json
import logging
import os
from pathlib import Path, PureWindowsPath
import platform
import queue
import stat
import sys
import threading
import time

try:
    from . import protocol
    from .errors import JobError, describe_error
except ImportError:
    import protocol
    from errors import JobError, describe_error

HERE = Path(__file__).resolve().parent
LOG = logging.getLogger("image_scene_worker")
CUDA_BACKENDS = frozenset({'moge3', 'triposr', 'hunyuan', 'pixal', 'trellis2'})
GENERATION_BACKENDS = frozenset({'triposr', 'hunyuan', 'pixal', 'trellis2'})


class JobCancelled(Exception):
    pass


def sha256_file(path, cancel=lambda: False):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        while True:
            if cancel():
                raise JobCancelled()
            block = stream.read(1024 * 1024)
            if not block:
                return digest.hexdigest()
            digest.update(block)


def _reparse(path):
    try:
        info = path.lstat()
    except FileNotFoundError:
        return False
    return stat.S_ISLNK(info.st_mode) or bool(getattr(info, "st_file_attributes", 0) & 0x400)


def resolve_job_path(root, job_id, relative, must_exist=False):
    """Reject Windows ADS/drives, traversal, links and escaped task paths on every OS."""
    protocol.validate_uuid(job_id, "job_id")
    if not isinstance(relative, str) or not relative or "\\" in relative or ":" in relative or "\0" in relative:
        raise protocol.ProtocolError("Task path must be a forward-slash relative path without ADS")
    parts = relative.split("/")
    if (len(parts) < 2 or any(part in ("", ".", "..") for part in parts)
            or parts[0].lower() != job_id.lower() or PureWindowsPath(relative).drive
            or Path(relative).is_absolute()):
        raise protocol.ProtocolError("Task path must remain inside its UUID job directory")
    root = Path(root).resolve()
    current = root
    for part in parts:
        current = current / part
        if _reparse(current):
            raise protocol.ProtocolError("Symlink/reparse task path is not permitted")
    resolved = current.resolve()
    if not resolved.is_relative_to(root / parts[0]):
        raise protocol.ProtocolError("Task path escaped its job directory")
    if must_exist and not resolved.is_file():
        raise protocol.ProtocolError("Task input does not exist or is not a regular file")
    return resolved


def _local_module(name):
    # Fixed sibling imports only; no protocol field can choose a module or path.
    if name == 'hunyuan_prepare':
        if __package__:
            from . import hunyuan_prepare
        else:
            import hunyuan_prepare
        return hunyuan_prepare
    if name == 'hunyuan_inference':
        if __package__:
            from . import hunyuan_inference
        else:
            import hunyuan_inference
        return hunyuan_inference
    if name in ('trellis2_prepare', 'trellis2_inference'):
        import importlib
        return importlib.import_module(('.' if __package__ else '') + name, package=__package__ or None)
    if name == 'pixal_prepare':
        if __package__:
            from . import pixal_prepare
        else:
            import pixal_prepare
        return pixal_prepare
    if name == 'pixal_inference':
        if __package__:
            from . import pixal_inference
        else:
            import pixal_inference
        return pixal_inference
    if name == "prepare":
        if __package__:
            from . import prepare
        else:
            import prepare
        return prepare
    if name == "inference":
        if __package__:
            from . import inference
        else:
            import inference
        return inference
    if name == "moge3_prepare":
        if __package__:
            from . import moge3_prepare
        else:
            import moge3_prepare
        return moge3_prepare
    if name == "moge3_inference":
        if __package__:
            from . import moge3_inference
        else:
            import moge3_inference
        return moge3_inference
    if name == "gen_prepare":
        if __package__:
            from . import gen_prepare
        else:
            import gen_prepare
        return gen_prepare
    if name == "gen_inference":
        if __package__:
            from . import gen_inference
        else:
            import gen_inference
        return gen_inference
    raise RuntimeError("Unknown internal module")


def _backend_module(name, backend):
    if backend not in ("onnx", "moge3", "triposr", "hunyuan", "pixal", "trellis2") or name not in ("prepare", "inference"):
        raise protocol.ProtocolError("Unknown fixed backend")
    return _local_module({'onnx':'', 'moge3':'moge3_', 'triposr':'gen_', 'hunyuan':'hunyuan_', 'pixal':'pixal_', 'trellis2':'trellis2_'}[backend] + name)


def runtime_info(root, backend="onnx"):
    marker = root / ".isb-runtime.json"
    result = {
        "runtime_id": "image-scene-builder-runtime-v1", "backend": backend, "python_version": platform.python_version(),
        "python_executable": str(Path(sys.executable).resolve()),
        "worker_sha256": sha256_file(Path(__file__)),
        "runtime_manifest_sha256": sha256_file(marker) if marker.is_file() else None,
        "catalog_sha256": None, "requirements_sha256": None,
        "operations": (["prepare_runtime", "generate"] if backend in GENERATION_BACKENDS else
                       ["prepare_runtime", "depth", "warmup"] if backend == "moge3" else
                       ["prepare_runtime", "prepare_background", "depth", "background", "upscale", "warmup", "asset_appearance", "asset_structure", "asset_refine"]),
        "providers": [], "ready": False, "reason": "Runtime is not prepared",
    }
    try:
        prepare = _backend_module("prepare", backend)
        catalog, catalog_hash, requirements_hash = prepare.catalog_for_root(root)
        result.update(catalog_sha256=catalog_hash, requirements_sha256=requirements_hash,
                      target_python=catalog["python"])
        verified = prepare.verify_runtime(root, metadata_only=True) if backend in ('hunyuan', 'pixal', 'trellis2') else prepare.verify_runtime(root)
        result["runtime"] = verified
        if Path(verified["python"]).resolve() == Path(sys.executable).resolve():
            result.update(ready=True, reason="", providers=[verified["provider"]])
        else:
            result["reason"] = "Runtime is installed; restart worker with its verified Python"
    except Exception as exc:
        result["reason"] = str(exc)[:1024]
        result["error_code"] = describe_error(exc, stage="verify_runtime")["code"]
    return result


class Worker:
    def __init__(self, instance_id, runtime_root, jobs_root, input_stream, output_stream, backend="onnx"):
        if backend not in ("onnx", "moge3", "triposr", "hunyuan", "pixal", "trellis2"):
            raise protocol.ProtocolError("Unknown fixed backend")
        self.backend = backend
        self.instance_id = protocol.validate_uuid(instance_id)
        self.runtime_root = Path(runtime_root).resolve()
        self.jobs_root = Path(jobs_root).resolve()
        self.input = input_stream
        self.output = output_stream
        self.commands = queue.Queue(maxsize=128)
        self.events = queue.Queue(maxsize=128)
        self.guard = protocol.SequenceGuard(instance_id)
        self.seq = 0
        self.config = None
        self.active = None
        self.jobs = OrderedDict()
        self.requests = {}
        self.stopping = False
        self.shutdown_request = None
        self.exit_code = 0

    def emit(self, kind, payload, command=None, request_id=None):
        self.seq += 1
        message = {"protocol_version": 1, "type": kind, "worker_instance_id": self.instance_id,
                   "seq": self.seq, "request_id": request_id if request_id is not None else command["request_id"] if command else None,
                   "job_id": command["job_id"] if command else None, "identity": command["identity"] if command else None,
                   "payload": payload}
        self.output.write(protocol.encode_message(message))
        self.output.flush()

    def _reader(self):
        try:
            pending = bytearray()
            # Do not hold BufferedReader's Python lock while waiting on stdin: a
            # daemon readline thread can deadlock interpreter shutdown on Windows.
            fd = self.input.fileno()
            while True:
                data = os.read(fd, 4096)
                if not data:
                    if pending:
                        raise protocol.ProtocolError("Truncated stdin protocol line")
                    self.commands.put(("eof", None))
                    return
                pending.extend(data)
                while (newline := pending.find(b"\n")) >= 0:
                    if newline + 1 > protocol.MAX_LINE_BYTES:
                        raise protocol.ProtocolError("Oversized stdin protocol line")
                    line = bytes(pending[:newline + 1])
                    del pending[:newline + 1]
                    self.commands.put(("line", line))
                if len(pending) >= protocol.MAX_LINE_BYTES:
                    raise protocol.ProtocolError("Oversized stdin protocol line")
        except Exception as exc:
            self.commands.put(("error", str(exc)))

    def _error(self, command, code, message, stage="validation", retryable=False):
        LOG.error("%s at %s: %s", code, stage, message)
        payload = describe_error(JobError(code, message), stage=stage)
        payload["retryable"] = retryable
        payload["log_reference"] = None
        self.emit("job_error", payload, command)

    def _configure(self, command):
        payload = command["payload"]
        if type(payload.get("online_access")) is not bool:
            raise protocol.ProtocolError("configure.online_access must be explicit bool")
        if payload.get("max_line_bytes", protocol.MAX_LINE_BYTES) != protocol.MAX_LINE_BYTES:
            raise protocol.ProtocolError("Unsupported max_line_bytes")
        if payload.get("backend", "onnx") != self.backend:
            raise protocol.ProtocolError("Configured backend differs from launch backend")
        info = runtime_info(self.runtime_root, self.backend)
        expected_keys = {"expected_worker_sha256": "worker_sha256", "expected_runtime_manifest_sha256": "runtime_manifest_sha256",
                         "expected_runtime_marker_sha256": "runtime_manifest_sha256", "expected_catalog_sha256": "catalog_sha256",
                         "expected_model_manifest_sha256": "catalog_sha256", "expected_requirements_sha256": "requirements_sha256"}
        if "expected_worker_sha256" not in payload:
            raise protocol.ProtocolError("configure requires expected_worker_sha256")
        for expected, actual in expected_keys.items():
            if expected in payload:
                protocol.validate_hash(payload[expected], expected)
                if payload[expected] != info.get(actual):
                    raise protocol.ProtocolError("Handshake checksum mismatch: " + expected)
        for name, actual in (("runtime_root", self.runtime_root), ("jobs_root", self.jobs_root)):
            if name in payload and Path(payload[name]).resolve() != actual:
                raise protocol.ProtocolError("Configured directory differs from launch directory")
        if self.config is not None and self.config != payload:
            raise protocol.ProtocolError("Reconfiguration requires a fresh worker instance")
        self.config = payload.copy()
        self.emit("configured", info, request_id=command["request_id"])

    def _start(self, command):
        if self.config is None or self.stopping:
            raise protocol.ProtocolError("Worker is not configured to accept jobs")
        job_id = command["job_id"]
        if job_id in self.jobs:
            previous = self.jobs[job_id]["command"]
            if command["identity"] == previous["identity"] and command["payload"] == previous["payload"]:
                return
            raise protocol.ProtocolError("job_id cannot be reused with different input")
        if self.active is not None:
            self._error(command, "WORKER_BUSY", "One job is already active; queue jobs in the host")
            return
        if len(self.jobs) >= 256:
            raise protocol.ProtocolError("Worker job-history budget reached; create a new instance")
        operation = command["payload"].get("operation")
        if operation not in ("depth", "background", "upscale", "generate", "asset_appearance", "asset_structure", "asset_refine", "prepare_runtime", "prepare_background", "warmup"):
            raise protocol.ProtocolError("Unsupported operation")
        if command["payload"].get("backend", "onnx") != self.backend:
            raise protocol.ProtocolError("Job backend differs from launch backend")
        if self.backend == "moge3" and operation not in ("depth", "warmup", "prepare_runtime"):
            raise protocol.ProtocolError("MoGe-3 supports depth only")
        if (self.backend in GENERATION_BACKENDS and operation not in ('generate', 'prepare_runtime')
                or operation == 'generate' and self.backend not in GENERATION_BACKENDS):
            raise protocol.ProtocolError('Generation requires a fixed generation backend')
        if operation in ("depth", "background", "upscale", "generate", "asset_appearance", "asset_structure", "asset_refine"):
            protocol.validate_identity(command["identity"])
        elif command["identity"] is not None:
            raise protocol.ProtocolError("Runtime preparation and warmup are global jobs with null identity")
        record = {"command": command, "cancel": threading.Event(), "status": "PREPARING"}
        self.jobs[job_id] = record
        self.active = record
        record["thread"] = threading.Thread(target=self._execute, args=(record,), daemon=True, name="ISB-one-job")
        record["thread"].start()

    def _execute(self, record):
        command, cancel = record["command"], record["cancel"]
        payload = command["payload"]
        started = time.monotonic()
        stage_name = "validation"
        def check():
            if cancel.is_set():
                raise JobCancelled()
        def progress(stage, detail):
            nonlocal stage_name
            stage_name = stage
            check()
            if not isinstance(stage, str) or not isinstance(detail, dict):
                raise RuntimeError("Backend progress must be (str, dict)")
            data = {"stage": stage, "completed": detail.get("completed"), "total": detail.get("total"),
                    "detail": detail.get("detail", detail.get("message", stage)), "metadata": detail}
            if len(protocol.canonical_bytes(data)) > 8192:
                raise RuntimeError("Backend progress exceeded 8 KiB budget")
            try:
                self.events.put_nowait((record, "progress", data))
            except queue.Full:
                pass  # Only redundant progress may be dropped, never terminal events.
        try:
            check()
            operation = payload["operation"]
            if payload.get("backend", "onnx") != self.backend:
                raise protocol.ProtocolError("Job backend differs from launch backend")
            if self.backend == "moge3" and operation not in ("depth", "warmup", "prepare_runtime"):
                raise protocol.ProtocolError("MoGe-3 supports depth only")
            if (self.backend in GENERATION_BACKENDS and operation not in ('generate', 'prepare_runtime')
                    or operation == 'generate' and self.backend not in GENERATION_BACKENDS):
                raise protocol.ProtocolError('Generation requires a fixed generation backend')
            if operation in ("prepare_runtime", "prepare_background"):
                params = payload.get("params", {})
                if not isinstance(params, dict) or type(params.get("force_prepare", False)) is not bool:
                    raise protocol.ProtocolError("Preparation params.force_prepare must be a bool")
                profile = params.get("profile")
                if profile not in ((None, "cuda") if self.backend in CUDA_BACKENDS else (None, "cpu", "directml")):
                    raise protocol.ProtocolError("Preparation profile does not match the fixed backend")
                if type(params.get("high_depth", False)) is not bool:
                    raise protocol.ProtocolError("Preparation params.high_depth must be a bool")
                if type(params.get("upscale", False)) is not bool:
                    raise protocol.ProtocolError("Preparation params.upscale must be a bool")
                bundle = params.get("bundle")
                if self.backend in CUDA_BACKENDS and (params.get("high_depth") or params.get("upscale")):
                    raise protocol.ProtocolError("CUDA backends cannot install ONNX models")
                if bundle is not None and (not isinstance(bundle, str) or not Path(bundle).is_absolute()
                                           or not bundle.lower().endswith(".zip") or "\0" in bundle):
                    raise protocol.ProtocolError("Preparation params.bundle must be an absolute ZIP path")
                force_prepare = params.get("force_prepare", False)
                if force_prepare and not self.config["online_access"]:
                    raise ValueError("修复依赖环境需要显式允许联网")
                self.events.put((record, "accepted", {"operation": operation, "provider": None, "input_verified": True}))
                with contextlib.redirect_stdout(sys.stderr):
                    prepare_module = _backend_module("prepare", self.backend)
                    prepare_fn = prepare_module.prepare_background if operation == "prepare_background" else prepare_module.prepare_runtime
                    result = prepare_fn(self.runtime_root, progress=progress,
                              cancel=cancel.is_set, allow_network=self.config["online_access"],
                              force_reinstall=force_prepare, profile=profile,
                              high_depth=params.get("high_depth", False), bundle=bundle,
                              upscale=params.get("upscale", False))
                check()
                result = {"kind": "runtime", "backend": self.backend, "runtime": result, "elapsed_seconds": time.monotonic() - started}
                if isinstance(result["runtime"], dict) and "python" in result["runtime"]:
                    result["python"] = result["runtime"]["python"]
            elif operation in {'asset_appearance','asset_structure','asset_refine'}:
                if self.backend != 'onnx': raise protocol.ProtocolError('Appearance requires CPU worker')
                if __package__:
                    from . import mesh_asset, headless_blender
                else:
                    import mesh_asset, headless_blender
                source = resolve_job_path(self.jobs_root, command['job_id'], payload.get('input_relative_path'), must_exist=True)
                output = resolve_job_path(self.jobs_root, command['job_id'], payload.get('output_relative_path'))
                if mesh_asset.sha256(source) != command['identity']['input_hash']:
                    raise protocol.ProtocolError('INPUT_HASH_MISMATCH')
                before = mesh_asset.read_asset(source)
                params = dict(payload.get('params', {})); params.pop('accelerator', None)
                cage = params.get('cage_manifest')
                if cage:
                    expected = resolve_job_path(self.jobs_root, command['job_id'], command['job_id']+'/cage/manifest.json', must_exist=True)
                    if mesh_asset.no_links(cage) != expected: raise protocol.ProtocolError('Cage escaped task')
                paint=operation=='asset_appearance' and params.get('method')=='PAINT'
                flux=operation=='asset_appearance' and params.get('method')=='FLUX'
                refine=operation=='asset_refine'
                provider='PyTorchCUDA' if paint or refine or flux else 'CPUExecutionProvider'
                self.events.put((record, 'accepted', dict(operation=operation, provider=provider, input_verified=True)))
                with contextlib.redirect_stdout(sys.stderr):
                    if refine:
                        if __package__:from . import hi3d_runtime
                        else:import hi3d_runtime
                        manifest=hi3d_runtime.run(source,output,params,cancel=cancel.is_set,progress=progress,
                                                  blender_executable=payload.get('blender_executable'))
                    elif flux:
                        if __package__:from . import flux_runtime
                        else:import flux_runtime
                        manifest=flux_runtime.run(source,output,params,cancel=cancel.is_set,progress=progress)
                    elif paint:
                        if __package__:from . import paint_runtime
                        else:import paint_runtime
                        manifest=paint_runtime.run(source,output,params,cancel=cancel.is_set,progress=progress)
                    else:
                        manifest = headless_blender.run_stage(payload.get('blender_executable'),
                            'structure' if operation=='asset_structure' else 'appearance', source, output,
                            settings=params, cancel=cancel.is_set, progress=progress, timeout=900)
                after = mesh_asset.read_asset(manifest)
                if mesh_asset.sha256(source) != command['identity']['input_hash']:
                    raise protocol.ProtocolError('INPUT_HASH_MISMATCH')
                for key in (() if operation in ('asset_structure','asset_refine') else ('geometry', 'topology', 'uv')):
                    if before['digests'][key] != after['digests'][key]: raise protocol.ProtocolError('Appearance changed geometry/UV')
                if operation in ('asset_structure','asset_refine') and (after['asset_id']!=before['asset_id'] or after['parent_revision_id']!=before['revision_id']):
                    raise protocol.ProtocolError('Structure revision identity changed')
                result = dict(kind=operation, manifest_relative_path=manifest.relative_to(self.jobs_root).as_posix(),
                    manifest_sha256=mesh_asset.sha256(manifest), manifest_bytes=manifest.stat().st_size,
                    backend='onnx', provider=provider, device='gpu' if paint or refine or flux else 'cpu', elapsed_seconds=time.monotonic()-started)
            elif operation == "warmup":
                params = payload.get("params", {})
                if not isinstance(params, dict):
                    raise protocol.ProtocolError("params must be an object")
                if self.backend == "moge3" and (params.get("targets", ["depth"]) != ["depth"] or params.get("accelerator") == "cpu"):
                    raise JobError("PROVIDER_UNAVAILABLE", "Pro 需要 NVIDIA CUDA，且仅支持深度预热")
                progress('verify_runtime', {})
                info = runtime_info(self.runtime_root, self.backend)
                if not info["ready"]:
                    raise JobError(info.get("error_code", "RUNTIME_NOT_READY"), "RUNTIME_NOT_READY: " + info["reason"])
                prepare_module = _backend_module("prepare", self.backend)
                if params.get("targets") == ["background"]:
                    warmed_runtime = prepare_module.verify_background(self.runtime_root)
                elif self.backend == "onnx":
                    warmed_runtime = prepare_module.verify_runtime(self.runtime_root, depth_model=params.get("depth_model", "standard"))
                else:
                    warmed_runtime = info["runtime"]
                for key in ("model_id", "model_revision", "model_sha256"):
                    if key in payload and payload[key] != warmed_runtime.get(key):
                        raise protocol.ProtocolError("Warmup model identity mismatch: " + key)
                self.events.put((record, "accepted", {"operation": operation, "provider": None, "input_verified": True}))
                with contextlib.redirect_stdout(sys.stderr):
                    warmed = _backend_module("inference", self.backend).run_warmup(self.runtime_root, params=params,
                                                                   progress=progress, cancel=cancel.is_set)
                if self.backend == "moge3" and (set(warmed) != {"depth"} or warmed["depth"].get("provider") != "PyTorchCUDA"):
                    raise JobError("PROVIDER_UNAVAILABLE", "Pro 预热未使用 CUDA")
                check()
                result = {"kind": "warmup", "backend": self.backend, "sessions": warmed, "elapsed_seconds": time.monotonic() - started}
            else:
                params = payload.get("params", {})
                if not isinstance(params, dict):
                    raise protocol.ProtocolError("params must be an object")
                if payload.get("provider", "auto") not in ("auto", "CPUExecutionProvider"):
                    raise protocol.ProtocolError("provider must be auto or CPUExecutionProvider")
                if payload.get("device", "auto") not in ("auto", "cpu", "CPU"):
                    raise protocol.ProtocolError("device must be auto or cpu")
                if payload.get("provider") == "CPUExecutionProvider" or payload.get("device") in ("cpu", "CPU"):
                    params = dict(params, accelerator="cpu")
                if self.backend in CUDA_BACKENDS and params.get("accelerator") == "cpu":
                    raise JobError("PROVIDER_UNAVAILABLE", "此模式需要 NVIDIA CUDA，请开启 GPU")
                progress('verify_runtime', {})
                info = runtime_info(self.runtime_root, self.backend)
                if not info["ready"]:
                    raise JobError(info.get("error_code", "RUNTIME_NOT_READY"), "RUNTIME_NOT_READY: " + info["reason"])
                runtime = info["runtime"]
                if self.backend=='hunyuan' and operation=='generate' and params.get('model_variant')=='SINGLE21':
                    import hunyuan21_shape
                    model=hunyuan21_shape.identity(self.runtime_root)
                    runtime=dict(runtime,model_id=model['id'],model_revision=model['revision'],model_sha256=model['sha256'])
                if operation == "background":
                    runtime = _backend_module("prepare", self.backend).verify_background(self.runtime_root)
                elif operation == "upscale":
                    runtime = _backend_module("prepare", self.backend).verify_upscale(self.runtime_root)
                elif self.backend == "onnx":
                    runtime = _backend_module("prepare", self.backend).verify_runtime(self.runtime_root,
                        depth_model=params.get("depth_model", "standard"))
                for key in ("model_id", "model_revision", "model_sha256"):
                    if key in payload and payload[key] != runtime.get(key):
                        raise protocol.ProtocolError("Model identity mismatch: " + key)
                source = resolve_job_path(self.jobs_root, command["job_id"], payload.get("input_relative_path"), must_exist=True)
                output = resolve_job_path(self.jobs_root, command["job_id"], payload.get("output_relative_path"))
                if output.exists():
                    raise protocol.ProtocolError("Output already exists; jobs never overwrite previous results")
                if sha256_file(source, cancel.is_set) != command["identity"]["input_hash"]:
                    raise protocol.ProtocolError("INPUT_HASH_MISMATCH")
                check()
                self.events.put((record, "accepted", {"operation": operation, "model_id": runtime.get("model_id"),
                    "model_revision": runtime.get("model_revision"), "provider": runtime.get("provider"), "device": "auto", "input_verified": True}))
                with contextlib.redirect_stdout(sys.stderr):
                    inference_module = _backend_module("inference", self.backend)
                    # Resolve only the operation admitted above. The Pro module
                    # intentionally has no background/upscale attributes.
                    inference_fn = getattr(inference_module, {"background": "run_background", "depth": "run_depth",
                                    "upscale": "run_upscale", "generate":"run_generate"}[operation])
                    if operation == 'generate' and hasattr(inference_module, 'run_generate_stages'):
                        appearance = None
                        if payload.get('appearance_relative_path') is not None:
                            appearance = resolve_job_path(self.jobs_root, command['job_id'],
                                payload['appearance_relative_path'], must_exist=True)
                            protocol.validate_hash(payload.get('appearance_sha256'), 'appearance_sha256')
                            if sha256_file(appearance, cancel.is_set) != payload['appearance_sha256']:
                                raise protocol.ProtocolError('APPEARANCE_HASH_MISMATCH')
                        manifest = inference_module.run_generate_stages(source, output, self.runtime_root,
                            params=params, progress=progress, cancel=cancel.is_set,
                            resume_job=payload.get('resume_job'), blender_executable=payload.get('blender_executable'),
                            appearance_path=appearance)
                    else:
                        manifest = inference_fn(source, output, self.runtime_root,
                                   params=params, progress=progress, cancel=cancel.is_set)
                check()
                manifest = Path(manifest).resolve()
                relative = manifest.relative_to(self.jobs_root).as_posix()
                validated = resolve_job_path(self.jobs_root, command["job_id"], relative, must_exist=True)
                if not validated.is_relative_to(output) or validated.stat().st_size > 1024 * 1024:
                    raise RuntimeError("Result manifest escaped output directory or exceeded 1 MiB")
                if sha256_file(source, cancel.is_set) != command["identity"]["input_hash"]:
                    raise protocol.ProtocolError("Input changed during inference")
                provider = inference_module.LAST_PROVIDER
                model_id, model_revision = inference_module.LAST_MODEL or (runtime.get("model_id"), runtime.get("model_revision"))
                if self.backend in CUDA_BACKENDS and provider != "PyTorchCUDA":
                    raise JobError("PROVIDER_UNAVAILABLE", "未使用 CUDA，结果已拒绝")
                for key, actual in (("model_id", model_id), ("model_revision", model_revision)):
                    if key in payload and payload[key] != actual:
                        raise protocol.ProtocolError("Result model identity mismatch: " + key)
                result = {"kind": operation, "manifest_relative_path": relative,
                          "manifest_sha256": sha256_file(validated, cancel.is_set), "manifest_bytes": validated.stat().st_size,
                          "model_id": model_id, "model_revision": model_revision,
                          "model_sha256": runtime.get("model_sha256"),
                          "backend": self.backend, "provider": provider,
                          "device": "gpu" if provider in ("DmlExecutionProvider", "PyTorchCUDA") else "cpu",
                          "elapsed_seconds": time.monotonic() - started}
                if self.backend == "onnx":
                    result["dml_adapter"] = inference_module.selected_adapter() if provider == "DmlExecutionProvider" else None
            check()
            self.events.put((record, "result", result))
        except Exception as exc:
            if cancel.is_set() or isinstance(exc, JobCancelled):
                self.events.put((record, "cancelled", {"stage": "stopped", "temporary_files": "backend_owned; no result is published"}))
            else:
                LOG.exception("Job failed: %s", command["job_id"])
                error = describe_error(exc, stage=stage_name, operation=payload.get("operation"))
                error["log_reference"] = None
                self.events.put((record, "error", error))

    def _cancel(self, command):
        record = self.jobs.get(command["job_id"])
        if record is None or not protocol.identity_matches(record["command"]["identity"], command["identity"]):
            raise protocol.ProtocolError("Cancellation identity does not match an existing task")
        if record is self.active:
            record["cancel"].set()
            record["status"] = "CANCELLING"
        self.emit("cancel_ack", {"received": True, "state": record["status"]}, command)

    def handle(self, message):
        protocol.validate_message(message, "command")
        if not self.guard.accept(message):
            return
        digest = protocol.canonical_hash({k: v for k, v in message.items() if k != "seq"})
        request_id = message["request_id"]
        if request_id in self.requests:
            if self.requests[request_id] != digest:
                raise protocol.ProtocolError("request_id reused with different command")
            return
        if len(self.requests) >= 2048:
            raise protocol.ProtocolError("Request history budget reached")
        self.requests[request_id] = digest
        if message["type"] == "configure":
            self._configure(message)
        elif message["type"] == "run_job":
            self._start(message)
        elif message["type"] == "cancel_job":
            self._cancel(message)
        elif message["type"] == "shutdown":
            self.shutdown_request = message["request_id"]
            self.stopping = True
            if self.active:
                self.active["cancel"].set()

    def _drain(self):
        for _ in range(32):
            try:
                record, kind, data = self.events.get_nowait()
            except queue.Empty:
                return
            command = record["command"]
            if kind in ("accepted", "progress"):
                if record["cancel"].is_set():
                    continue
                if kind == "accepted":
                    record["status"] = "RUNNING"
                self.emit("job_accepted" if kind == "accepted" else "job_progress", data, command)
                continue
            if record["cancel"].is_set():
                kind, data = "cancelled", {"stage": "stopped", "temporary_files": "result not published; job directory retained"}
            record["status"] = {"result": "FINISHED", "error": "FAILED", "cancelled": "CANCELLED"}[kind]
            # Native inference has returned before a terminal event is published.
            # Join its Python frame before allowing shutdown to finalize ORT DLLs.
            record["thread"].join(timeout=5)
            if record["thread"].is_alive():
                raise RuntimeError("Job did not release its thread after terminal result")
            self.emit({"result": "job_result", "error": "job_error", "cancelled": "job_cancelled"}[kind], data, command)
            if self.active is record:
                self.active = None

    def run(self):
        info = runtime_info(self.runtime_root, self.backend)
        self.emit("hello", info)
        if info["ready"]:
            _backend_module("inference", self.backend).preload_dependencies()
        threading.Thread(target=self._reader, daemon=True, name="ISB-control-reader").start()
        while True:
            try:
                kind, value = self.commands.get(timeout=.02)
                if kind == "eof":
                    self.stopping = True
                    if self.active:
                        self.active["cancel"].set()
                elif kind == "error":
                    raise protocol.ProtocolError(value)
                else:
                    message = protocol.decode_message(value, "command")
                    self.handle(message)
            except queue.Empty:
                pass
            except protocol.ProtocolError as exc:
                self._error(None, "PROTOCOL_ERROR", str(exc), "protocol")
                self.exit_code = 1
                self.stopping = True
                if self.active:
                    self.active["cancel"].set()
            self._drain()
            if self.stopping and self.active is None:
                self.emit("shutdown_ack", {"session_released": True}, request_id=self.shutdown_request)
                return self.exit_code


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--instance", required=True)
    parser.add_argument("--runtime-root", required=True)
    parser.add_argument("--jobs-root", required=True)
    parser.add_argument("--backend", choices=("onnx", "moge3", "triposr", "hunyuan", "pixal", "trellis2"), default="onnx")
    args = parser.parse_args(argv)
    logging.basicConfig(stream=sys.stderr, level=logging.INFO, format="%(levelname)s: %(message)s")
    return Worker(args.instance, args.runtime_root, args.jobs_root, sys.stdin.buffer, sys.stdout.buffer, backend=args.backend).run()


if __name__ == "__main__":
    raise SystemExit(main())
