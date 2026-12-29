"""Small, side-effect-free presentation and preparation choices for local models."""

DML = "DmlExecutionProvider"


def generation_access(use_gpu, quality, status):
    """A visible entry with one explicit next action, using cached state only."""
    depth = status.get('depth', {})
    failure = status.get('prepare_failure')
    if depth.get('state') == 'invalid':
        if failure:
            return failure['reason'], 'INSTALL'
        return next(iter(depth.get('issues') or []), '生成环境需要重新准备'), 'INSTALL'
    if not depth.get('installed') or depth.get('state') == 'unknown':
        return failure['reason'] if failure else '生成模型未安装', 'INSTALL'
    if not use_gpu:
        return '完整生成需要开启 GPU', 'GPU'
    if quality == 'FREE':
        return '完整生成需要切换到 Fast', 'FAST'
    return '', 'READY'


def depth_availability(use_gpu, base, pro):
    """One cached readiness definition for the J cycle and local-AI panel."""
    small, large = base.get('depth', {}), (pro or {}).get('depth', {})
    base_ready = bool(small.get('installed')) and small.get('state') not in {'invalid', 'unknown'}
    pro_ready = bool(large.get('installed')) and large.get('state') not in {'invalid', 'unknown'}
    available = {'FAST': base_ready, 'HIGH': base_ready and bool(base.get('high_depth')),
                 'PRO': bool(use_gpu) and pro_ready}
    reasons = []
    if not base_ready:
        reasons.append('基础 AI 未就绪')
    elif not base.get('high_depth'):
        reasons.append('Basic 档未准备')
    if not use_gpu:
        reasons.append('Pro 需开启 GPU')
    elif not pro_ready:
        reasons.append('Pro 需检查' if large.get('state') == 'invalid' else 'Pro 未准备')
    return available, '；'.join(reasons)


def selected_depth_preset(quality, high_available=False):
    """Display legacy enum values without rewriting their saved behavior."""
    if quality == 'AUTO':
        return 'HIGH' if high_available else 'FAST'
    return quality if quality in {'FREE', 'HIGH', 'PRO'} else 'FAST'


def drawing_uses_depth(quality, available):
    """FREE is local-only; other drawing choices require their selected model."""
    if quality == 'FREE':
        return False
    if available:
        return True
    label = {'HIGH': 'Basic B', 'PRO': 'Pro L'}.get(quality, 'Fast S')
    raise ValueError(f'{label} 模型未就绪；请安装或检查对应模型后重试')


def drawing_quality_label(quality, base):
    if quality == 'FREE':
        return '极快'
    available, _ = depth_availability(True, base, None)
    selected = selected_depth_preset(quality, available['HIGH'])
    if selected == 'PRO':
        return 'Pro · L'
    if selected == 'HIGH':
        label = 'Basic · B'
    else:
        label = 'Fast · S' + ('' if available['FAST'] else '（未就绪）')
    suffix = '（自动）' if quality == 'AUTO' else ''
    return label + suffix


def readiness_label(status, use_gpu=True, depth_quality='AUTO', pro_status=None):
    if depth_quality == 'FREE':
        return '极快', 'CHECKMARK'
    available, _ = depth_availability(use_gpu, status, pro_status)
    selected = selected_depth_preset(depth_quality, available['HIGH'])
    if available[selected]:
        label = 'AI 已就绪 · ' + selection_label(status, use_gpu, depth_quality, pro_status)
        if not status.get('background', {}).get('installed'):
            label += ' · 去背景未准备'
        return label, 'CHECKMARK'
    if selected == 'PRO':
        entry = (pro_status or {}).get('depth', {})
        return ('Pro 需开启 GPU' if not use_gpu else 'Pro 需检查' if entry.get('state') == 'invalid'
                else 'Pro 未准备'), 'INFO'
    if selected == 'HIGH':
        return 'Basic · B 未准备 · 可按 J 切换 Fast', 'INFO'
    return 'Fast · S 未就绪 · 请安装或检查 S 模型', 'INFO'


def selection_label(status, use_gpu=True, depth_quality="AUTO", pro_status=None):
    """Describe the requested device/model, not an observed inference backend."""
    if depth_quality == 'FREE':
        return drawing_quality_label(depth_quality, status)
    device = "GPU 优先" if use_gpu and status.get("provider") == DML else "CPU"
    high = bool(status.get("high_depth"))
    if depth_quality == "PRO":
        ready = (pro_status or {}).get("depth", {}).get("installed", False)
        if not use_gpu:
            return "Pro · L（需 GPU）"
        return "NVIDIA GPU · Pro · L" + ("" if ready else "（未安装）")
    if depth_quality == "HIGH":
        quality = "Basic · B" if high else "Basic · B（未安装）"
    elif depth_quality == "FAST":
        quality = "Fast · S"
    elif depth_quality == "STANDARD":
        quality = "Fast · S（兼容设置）"
    else:
        quality = "Basic · B（自动）" if high else "Fast · S（自动）"
    return device + " · " + quality


def model_rows(status, profile=None, pro_status=None):
    """Installation hints only; full hashes are checked by the existing worker."""
    directml = profile == "directml" or status.get("provider") == DML
    rows = []
    for key, label in (("depth", "Fast · MoGe-2 S"), ("high_depth", "Basic · MoGe-2 B"),
                       ("background", "去背景"), ("fp16", "快速去背景 · fp16"),
                       ("upscale", "高清放大 · 2× / 4×")):
        if key in {"depth", "background", "upscale"}:
            entry = status.get(key, {})
            hint = "需检查" if entry.get("state") == "invalid" else (
                "已安装" if entry.get("installed") else "未安装")
        else:
            hint = ("已安装" if status.get(key) else "未安装") if directml else "需 GPU 环境"
        rows.append((key, label, hint))
    if pro_status is not None:
        entry = pro_status.get("depth", {})
        hint = "需检查" if entry.get("state") == "invalid" else (
            "已安装" if entry.get("installed") else "未安装")
        rows.insert(2, ("pro", "Pro · MoGe-3 L", hint))
    return rows


def prepare_retry_kwargs(job):
    """A preparation retry keeps its original backend, directory and source."""
    if job.get("operation") not in {"prepare_runtime", "prepare_background"}:
        raise ValueError("仅支持准备任务重试")
    params = job.get("params") or {}
    result = {"runtime_root": job["runtime_root"], "moge3": job.get("backend") == "moge3",
              "verify_only": bool(job.get("verify_only", not job.get("online_access") and not params.get("bundle"))),
              "force_prepare": bool(params.get("force_prepare"))}
    if job.get('backend') == 'triposr':
        result['triposr'] = True
    for key in ("profile", "bundle", "high_depth", "upscale"):
        if key in params:
            result[key] = params[key]
    if job.get("switch_root"):
        result["switch_root"] = job["runtime_root"]
    return result


def missing_models_plan(status, profile=None):
    """Reuse preparation tasks without force-reinstalling a complete runtime.

    high_depth also explicitly opens the online preparation path when only the
    optional fp16 file is missing. The already installed B weight is SHA-checked
    and reused; prepare_background then creates the missing fp16 file.
    """
    for key in ("depth", "background", "upscale"):
        if status.get(key, {}).get("state") == "invalid":
            raise ValueError("本地文件需要检查，请先检查本地文件并查看任务错误")
    directml = profile == "directml" or status.get("provider") == DML
    depth_missing = not status.get("depth", {}).get("installed", False)
    background_missing = not status.get("background", {}).get("installed", False)
    high_missing = directml and not status.get("high_depth", False)
    fp16_missing = directml and not status.get("fp16", False)
    upscale_missing = not status.get("upscale", {}).get("installed", False)
    if not any((depth_missing, background_missing, high_missing, fp16_missing, upscale_missing)):
        return None
    return {"operation": "prepare_background" if background_missing or fp16_missing else "prepare_runtime",
            "high_depth": bool(high_missing or fp16_missing), "profile": profile, "upscale": upscale_missing}
