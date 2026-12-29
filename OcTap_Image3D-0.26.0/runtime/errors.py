"""Stable local error codes and Chinese recovery guidance; stdlib only."""
import errno


# Retryable means the user can explicitly try again after resolving the cause.
# It never authorizes automatic execution, downloads, or provider fallback.
MESSAGES = {
    "INPUT_INVALID": "输入文件或参数无效。请检查图片格式与参数后重新运行。",
    "SIZE_LIMIT": "输入尺寸或文件大小超过限制。请缩小图片后重新运行。",
    "INVALID_DEPTH": "没有可用的深度结果。请换用空间结构清晰的图片，或检查深度数值和有效域。",
    "TOPOLOGY_UNSUPPORTED": "轮廓或拓扑不受支持。请使用单一闭合、无自交、无孔轮廓后重建。",
    "MODEL_MISSING": "模型文件缺失或不完整。请显式准备对应模型后重新运行。",
    "HASH_MISMATCH": "文件完整性校验失败，已拒绝加载。请重新导入资产；模型损坏时先移走该损坏文件，再显式准备模型。",
    "PROTOCOL_ERROR": "本地任务协议或版本不兼容。请重新启用插件后手动运行；仍失败时检查插件与运行环境版本。",
    "WORKER_EXITED": "本地处理进程意外退出，原场景已保留。请检查日志后手动重新运行。",
    "OOM": "本机内存不足，原场景已保留。请关闭占用内存的程序后手动重新运行。",
    "CANCELLED": "任务已取消，结果不会应用。需要时请手动新建任务。",
    "STALE_RESULT": "图片、参数或工程状态已改变，结果已过期。请按当前状态重新运行。",
    "IO_ERROR": "文件读写失败。请检查磁盘空间、目录权限及文件占用后重新运行。",
    "TIMEOUT": "本地任务超时，原场景已保留。请检查环境或降低深度推理尺寸后手动重新运行。",
    "RUNTIME_NOT_READY": "独立运行环境尚未准备完成或版本不匹配。请显式准备 AI 环境后重新运行。",
    "PROVIDER_UNAVAILABLE": "所选推理后端不可用。请检查独立环境和显卡驱动；Pro 需要 NVIDIA CUDA，不会替换成 S/B 模型。",
    "WORKER_BUSY": "本地处理进程正忙。请等待当前任务结束后手动重新运行。",
    "RESULT_INVALID": "模型产物格式或数值无效，原场景已保留。请检查日志并手动重新运行。",
    "MESH_PROCESSING": "网格或 UV 处理失败，已生成的源模型已保留。请从任务详情重试失败阶段。",
    "JOB_FAILED": "本地处理失败，原场景已保留。请查看诊断日志，解决原因后手动重新运行。",
}


class JobError(RuntimeError):
    def __init__(self, code, technical_detail=""):
        self.code = code if code in MESSAGES else "JOB_FAILED"
        super().__init__(technical_detail or self.code)


def error_code(exc, stage="execution"):
    """Normalize known boundary exceptions without importing NumPy, ORT or bpy."""
    if isinstance(exc, JobError):
        return exc.code
    detail = str(exc).casefold()
    name = type(exc).__name__
    if isinstance(exc, MemoryError) or any(word in detail for word in (
            "out of memory", "not enough memory", "bad_alloc", "failed to allocate memory",
            "failed to allocate buffer", "内存不足")):
        return "OOM"
    if name in {"CancelledError", "JobCancelled"}:
        return "CANCELLED"
    if isinstance(exc, TimeoutError) or "超时" in detail:
        return "TIMEOUT"
    if any(word in detail for word in ("sha256", "哈希", "hash_mismatch", "checksum mismatch", "content-length", "下载大小")):
        return "HASH_MISMATCH"
    if any(word in detail for word in ("过期", "已改变", "已删除", "身份重复", "input changed")):
        return "STALE_RESULT"
    if name == "ProtocolError":
        return "PROTOCOL_ERROR"
    if isinstance(exc, PermissionError) or (isinstance(exc, OSError) and
            (exc.errno in {errno.ENOSPC, errno.EACCES, errno.EPERM, errno.EROFS, getattr(errno, "EDQUOT", -1)}
             or getattr(exc, "winerror", None) in {5, 32, 33, 112})):
        return "IO_ERROR"
    if "模型缺失" in detail:
        return "MODEL_MISSING"
    if any(word in detail for word in ("16,777,216", "16777216", "256 mib", "预算", "不能超过", "不得超过", "尺寸超限", "像素上限", "图片过大", "目标细分预计", "超过顶点上限", "最终顶点，超过")):
        return "SIZE_LIMIT"
    if any(word in detail for word in ("有效深度", "有限深度值", "深度范围近乎为零", "没有有效像素", "无有效", "有效采样", "全部无效", "连续有效", "深度无效区")):
        return "INVALID_DEPTH"
    if any(word in detail for word in ("自交", "无孔", "拓扑", "轮廓", "孔洞", "self-intersect", "三角化", "非流形", "封闭实体")):
        return "TOPOLOGY_UNSUPPORTED"
    if "校验失败" in detail and any(word in detail for word in ("文件", "资产", "摘要", "png", "crc")):
        return "HASH_MISMATCH"
    if any(word in detail for word in ("provider", "only explicit cpu", "后端")):
        return "PROVIDER_UNAVAILABLE"
    if any(word in detail for word in ('工作 uv', 'uv 微面', '预留 uv', 'uv 退化', 'uv 碎片')):
        return "MESH_PROCESSING"
    if stage == "verify_runtime" or any(word in detail for word in ("runtime", "独立 python", "依赖版本")):
        return "RUNTIME_NOT_READY"
    if any(word in detail for word in ("输出尺寸", "输出格式", "输出合同", "输出非有限", "去背景输出")):
        return "RESULT_INVALID"
    if isinstance(exc, FileNotFoundError) or name == "UnidentifiedImageError" or "cannot identify image" in detail:
        return "INPUT_INVALID"
    if isinstance(exc, OSError):
        return "IO_ERROR"
    if isinstance(exc, (ValueError, TypeError)):
        return "INPUT_INVALID"
    return "JOB_FAILED"


def describe_error(exc, stage="execution", operation=None):
    code = error_code(exc, stage)
    message = MESSAGES[code]
    if code == 'SIZE_LIMIT' and operation == 'generate' and stage == 'extract_mesh':
        message = '生成网格超过上限；请改用较低质量后重试。输入和已有结果已保留。'
    if code == 'OOM' and operation == 'generate':
        message = '显存或内存不足；降低质量或释放资源后重试。输入和已有结果已保留。'
    if code == "OOM" and operation == "depth":
        message += "也可降低推理最长边和采样量。"
    elif code == "OOM" and operation == "background":
        message += "去背景模型的推理尺寸固定，释放内存后再试。"
    return {"code": code, "message": message, "technical_detail": str(exc)[:2048],
            "stage": str(stage)[:80], "retryable": code in {"OOM", "IO_ERROR", "TIMEOUT", "WORKER_EXITED", "WORKER_BUSY", "JOB_FAILED", "MESH_PROCESSING"}}
