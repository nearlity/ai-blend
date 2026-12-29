"""Owned worker-process lifecycle; DirectML sessions end with the process.

Scheduling state and replaceable transport hooks stay in ai_jobs.
"""
def initialize_client(host, self, job):
    JsonLineFramer = host['JsonLineFramer']
    Path = host['Path']
    ProcessTransport = host['ProcessTransport']
    SequenceGuard = host['SequenceGuard']
    __file__ = host['__file__']
    _client_key = host['_client_key']
    _worker_environment = host['_worker_environment']
    hashlib = host['hashlib']
    time = host['time']
    uuid = host['uuid']
    self.instance = str(uuid.uuid4())
    self.seq = 0
    self.key = _client_key(job)
    self.root = str(Path(job["directory"]).parent)
    worker = Path(__file__).parent / "runtime" / "worker.py"
    self.worker_hash = hashlib.sha256(worker.read_bytes()).hexdigest()
    command = [job["python"], "-E", "-s", "-B", "-X", "utf8", "-u", str(worker), "--instance", self.instance,
               "--runtime-root", job["runtime_root"], "--jobs-root", self.root,
               "--backend", job.get("backend", "onnx")]
    environment=_worker_environment()
    if job.get('install_temp'):
        from .runtime.mesh_asset import no_links
        temporary=no_links(job['install_temp'])
        temporary.mkdir(parents=True,exist_ok=True)
        environment.update(TEMP=str(temporary),TMP=str(temporary),TMPDIR=str(temporary),
                           PIP_CACHE_DIR=str(temporary/'pip'),HF_HOME=str(temporary/'hf'),TORCH_HOME=str(temporary/'torch'))
    self.transport = ProcessTransport(command, cwd=str(worker.parent), env=environment)
    self.framer = JsonLineFramer()
    self.guard = SequenceGuard(self.instance)
    self.configured = False
    self.running = False
    self.recycle_required = False
    self.started = time.monotonic()
    self.last_work = self.started


def send_client(host, self, type_, job=None, payload=None):
    encode_message = host['encode_message']
    uuid = host['uuid']
    self.seq += 1
    message = {"protocol_version": 1, "type": type_, "worker_instance_id": self.instance,
               "seq": self.seq, "request_id": str(uuid.uuid4()), "job_id": job["job_id"] if job else None,
               "identity": job["identity"] if job else None, "payload": payload or {}}
    self.transport.send(encode_message(message))


def _close_worker(host, lane=None):
    LANES = host['LANES']
    WARM = host['WARM']
    WARM_AT = host['WARM_AT']
    for current in (LANES if lane is None else (lane,)):
        if current.client is not None:
            current.client.transport.terminate()
            current.client.transport.close()
            current.client = None
        current.events.clear()
        for key in [key for key in WARM if key[1] in current.targets]:
            WARM.pop(key, None)
            WARM_AT.pop(key, None)


def handle_event(host, event, job, lane=None):
    JobError = host['JobError']
    PREPARATION = host['PREPARATION']
    PROVIDERS = host['PROVIDERS']
    Path = host['Path']
    STAGES = host['STAGES']
    TERMINAL = host['TERMINAL']
    _note_progress = host['_note_progress']
    _prepare_module = host['_prepare_module']
    _runtime_state = host['_runtime_state']
    bpy = host['bpy']
    change = host['change']
    describe_error = host['describe_error']
    find_job = host['find_job']
    hashlib = host['hashlib']
    lane_for = host['lane_for']
    log = host['log']
    mark_warm = host['mark_warm']
    preferences = host['preferences']
    provider_label = host['provider_label']
    runtime_status = host['runtime_status']
    validate_result = host['validate_result']
    lane = lane or lane_for(job)
    client = lane.client
    if not client.guard.accept(event):
        return
    type_ = event["type"]
    payload = event["payload"]
    if type_ == "hello":
        backend = job.get("backend", "onnx")
        if payload.get("worker_sha256") != client.worker_hash or payload.get("backend", "onnx") != backend:
            raise JobError("PROTOCOL_ERROR", "Worker 代码版本不匹配")
        configuration = {"online_access": job["online_access"] and bool(bpy.app.online_access), "max_line_bytes": 65536,
            "expected_worker_sha256": client.worker_hash, "jobs_root": client.root, "runtime_root": job["runtime_root"],
            "backend": backend}
        _, catalog_hash, requirements_hash = _prepare_module(backend).catalog_for_root(job['runtime_root'])
        configuration['expected_catalog_sha256'] = catalog_hash
        configuration['expected_requirements_sha256'] = requirements_hash
        marker = Path(job["runtime_root"]) / ".isb-runtime.json"
        if marker.is_file():
            configuration["expected_runtime_manifest_sha256"] = hashlib.sha256(marker.read_bytes()).hexdigest()
        client.send("configure", payload=configuration)
        _note_progress(job, "hello")
        return
    if type_ == "configured":
        if payload.get("backend", "onnx") != job.get("backend", "onnx"):
            raise JobError("PROTOCOL_ERROR", "Worker 推理后端不匹配")
        client.configured = True
        _note_progress(job, "configured")
        return
    if type_ == "job_error" and event["job_id"] is None:
        raise JobError(payload.get("code", "PROTOCOL_ERROR"),
                       str(payload.get("technical_detail", payload.get("message", "Worker 协议错误"))))
    if event["job_id"] != job["job_id"] or event["identity"] != job["identity"]:
        previous = find_job(event["job_id"])
        if previous and previous["status"] in TERMINAL and event["identity"] == previous["identity"]:
            return
        raise JobError("PROTOCOL_ERROR", "Worker 返回了错误的任务身份")
    if job["status"] in TERMINAL:
        return
    if type_ == "job_accepted":
        _note_progress(job, "accepted")
        if job["status"] != "CANCELLING":
            change(job, "RUNNING", "本地处理中")
    elif type_ == "job_progress":
        if job["status"] != "CANCELLING":
            metadata = payload.get("metadata") or {}
            if metadata.get("provider") in PROVIDERS:
                job["provider"] = metadata["provider"]
            stage = str(payload.get("stage", ""))
            job['progress'] = dict(stage=stage, metadata=metadata)
            _note_progress(job, stage, {**metadata, "detail": payload.get("detail", "")})
            label = STAGES.get(stage)
            if stage == "upscale_tiles" and type(metadata.get("total")) is int and metadata["total"] > 0:
                label += f' {min(100, round(100 * metadata.get("completed", 0) / metadata["total"]))}%'
            if label and job["provider"] in PROVIDERS:
                label += " · " + provider_label(job["provider"])
            change(job, "RUNNING", label or str(payload.get("detail", stage or "处理中"))[:500])
    elif type_ == "job_result":
        if job["status"] == "CANCELLING":
            change(job, "CANCELLED", "取消后的结果已忽略")
        elif job["operation"] == "warmup":
            if payload.get("backend", "onnx") != job.get("backend", "onnx"):
                raise JobError("PROTOCOL_ERROR", "预热后端不匹配")
            job["result"] = payload
            for target, info in (payload.get("sessions") or {}).items():
                if target not in job["params"].get("targets", []) or info.get("provider") not in PROVIDERS:
                    raise JobError("PROTOCOL_ERROR", "预热结果不匹配")
                if job.get("backend") == "moge3" and info.get("provider") != "PyTorchCUDA":
                    raise JobError("PROTOCOL_ERROR", "Pro 预热后端不匹配")
                mark_warm(job["runtime_root"], target, info.get("provider"), job)
                job["provider"] = info.get("provider", job["provider"])
            change(job, "SUCCEEDED", "模型已预热")
        elif job["operation"] in PREPARATION:
            if payload.get("backend", "onnx") != job.get("backend", "onnx"):
                raise JobError("PROTOCOL_ERROR", "环境后端不匹配")
            job["result"] = payload
            if job.get('backend') == 'trellis2':
                runtime_status.get_trellis2_status(job['runtime_root'],refresh=True)
            elif job.get('backend') == 'pixal':
                runtime_status.record_pixal_verification(job['runtime_root'], job['operation'])
            elif job.get('backend') == 'hunyuan':
                runtime_status.record_hunyuan_verification(job['runtime_root'], job['operation'])
            elif job.get('backend') == 'triposr':
                runtime_status.record_gen_verification(job['runtime_root'], job['operation'])
            elif job.get("backend") == "moge3":
                runtime_status.record_pro_verification(job["runtime_root"], job["operation"])
            else:
                runtime_status.record_verification(job["runtime_root"], job["operation"])
            if job.get("switch_root"):
                setattr(preferences(), {'moge3':'pro_runtime_root', 'triposr':'gen_runtime_root', 'hunyuan':'hunyuan_runtime_root', 'pixal':'pixal_runtime_root','trellis2':'trellis2_runtime_root'}.get(job.get('backend'), 'runtime_root'), job["runtime_root"])
                _runtime_state(job["runtime_root"], job.get("backend", "onnx"), refresh=True)
            if not job.get('install_session_id') and job.get('backend') not in {'pixal','trellis2'}:
                from . import runtime_locations
                feature = {'moge3':'pro', 'triposr':'triposr', 'hunyuan':'hunyuan'}.get(job.get('backend'), 'base')
                runtime_locations.changed(preferences(), feature)
            change(job, "SUCCEEDED", "本机环境与模型校验通过（未下载）" if not job["online_access"] else "AI 环境与模型准备完成并已校验")
        else:
            job["provider"] = payload.get("provider", job["provider"])
            change(job, "VALIDATING", "校验结果与对象身份")
            try:
                validate_result(job, payload)
                mark_warm(job["runtime_root"], job["operation"], payload["provider"], job)
                detail = ('结果已校验；点击导入结果' if job['operation'] == 'generate' else
                          '结果已校验；等待物体模式自动应用' if job.get('auto_request') else '结果已校验；点击应用')
                change(job, "READY_TO_IMPORT", detail)
            except Exception as exc:
                error = describe_error(exc, stage="result_validation", operation=job["operation"])
                log.logger().error("Result validation %s: %s", error["code"], error["technical_detail"])
                change(job, "STALE" if error["code"] == "STALE_RESULT" else "FAILED", error["message"], error)
        client.running = False
        lane.active_id = None
    elif type_ == "job_cancelled":
        change(job, "CANCELLED", "已取消")
        client.running = False
        lane.active_id = None
    elif type_ == "job_error":
        error = describe_error(JobError(payload.get("code", "JOB_FAILED"),
            str(payload.get("technical_detail", payload.get("message", "Worker 失败")))),
            stage=payload.get("stage", "execution"), operation=job["operation"])
        log.logger().error("Worker task %s %s: %s", job["job_id"], error["code"], error["technical_detail"])
        if job["operation"] in PREPARATION:
            if job.get('backend') == 'trellis2':
                runtime_status.get_trellis2_status(job['runtime_root'],refresh=True)
            elif job.get('backend') == 'pixal':
                runtime_status.record_pixal_verification(job['runtime_root'], job['operation'], error['message'])
            elif job.get('backend') == 'hunyuan':
                runtime_status.record_hunyuan_verification(job['runtime_root'], job['operation'], error['message'])
            elif job.get('backend') == 'triposr':
                runtime_status.record_gen_verification(job['runtime_root'], job['operation'], error['message'])
            elif job.get("backend") == "moge3":
                runtime_status.record_pro_verification(job["runtime_root"], job["operation"], error["message"])
            else:
                runtime_status.record_verification(job["runtime_root"], job["operation"], error["message"])
        change(job, "STALE" if error["code"] == "STALE_RESULT" else "FAILED", error["message"], error)
        if error["code"] == "OOM" or job["operation"] in {"depth", "background", "upscale", "generate", "warmup"}:
            # Recycle this owned process after draining the current event batch.
            # A fresh process releases native allocation pools as well as Session
            # references retained after an inference failure; queued user requests
            # remain queued and failed jobs stay failed.
            client.recycle_required = True
        client.running = False
        lane.active_id = None
    elif type_ != "cancel_ack":
        raise JobError("PROTOCOL_ERROR", "未知 Worker 事件：" + type_)

