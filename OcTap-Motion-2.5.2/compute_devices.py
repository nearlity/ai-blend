"""CUDA selection by stable UUID, shared by local checks and video workers."""
import csv
import os
import re
import shutil
import subprocess
try:
    from .storage import atomic_json, data_root, read_json
except ImportError:
    from storage import atomic_json, data_root, read_json

_devices=[]
_items=[('AUTO','自动','沿用 CUDA 默认设备，不按当前空闲显存禁用功能')]
_message='尚未刷新'


def capture_cuda_scope():
    """The launching process may select physical GPUs by index, UUID, or explicitly disable them."""
    return {key: os.environ.get(key) for key in ('CUDA_VISIBLE_DEVICES', 'CUDA_DEVICE_ORDER')}


def apply_cuda_scope(environment, scope):
    for key, value in scope.items():
        if value is None:
            environment.pop(key, None)
        else:
            environment[key] = value


def predict_on_cpu(model, image, **options):
    """Ultralytics writes a process-wide CUDA mask even for a temporary CPU-only prediction."""
    scope = capture_cuda_scope()
    try:
        return model.predict(image, device='cpu', **options)
    finally:
        apply_cuda_scope(os.environ, scope)


def selected():
    return (read_json(data_root()/'settings.json',{}) or {}).get('video_gpu','AUTO') or 'AUTO'


_RUNTIME_HINTS = {
    'cuda_driver_too_old': '当前 NVIDIA 驱动版本过低，请更新显卡驱动，重启后再检查环境。',
    'cuda_driver_missing': '未能加载兼容的 NVIDIA 驱动，请安装显卡驱动，重启后再检查环境。',
    'cuda_driver_mismatch': '当前 NVIDIA 驱动与 CUDA 不兼容，请更新或重新安装显卡驱动，重启后再检查环境。',
    'cuda_provider_unavailable': 'CUDA 运行组件未能加载，请在资源管理中校验视频离线包并重新检查环境。',
    'cuda_out_of_memory': '显存不足，请关闭占用显存的程序，或选择显存更大的显卡后重试。',
    'cuda_device_unavailable': '没有可用的 CUDA 显卡，请在高级设置中检查所选 NVIDIA 显卡，重新选择后再检查环境。',
    'cuda_architecture_unsupported': '当前 CUDA 组件缺少这张显卡的计算架构支持，请选择兼容的 NVIDIA 显卡，或使用支持该架构的视频环境包。',
}


def _runtime_code(detail):
    for code, message in _RUNTIME_HINTS.items():
        if message.casefold() in detail:
            return code
    if any(s in detail for s in ('nvidia driver on your system is too old', 'driver version is insufficient for cuda runtime version',
                                'cuda_error_insufficient_driver', 'cudaerrorinsufficientdriver')):
        code='cuda_driver_too_old'
    elif any(s in detail for s in ('cuda_error_system_driver_mismatch', 'cudaerrorsystemdrivermismatch',
                                   'system has unsupported display driver / cuda driver combination')):
        code='cuda_driver_mismatch'
    elif ('found no nvidia driver on your system' in detail or
          re.search(r'(?:could not|cannot|failed to) (?:find|load) (?:the )?(?:cuda driver library|libcuda\.so|nvcuda\.dll)',detail)):
        code='cuda_driver_missing'
    elif any(s in detail for s in ('no kernel image is available for execution on the device', 'cuda_error_no_binary_for_gpu',
                                   'cudaerrornokernelimagefordevice')):
        code='cuda_architecture_unsupported'
    elif (any(s in detail for s in ('no cuda gpus are available', 'no cuda-capable device is detected',
                                    'cuda error: invalid device ordinal','当前环境没有可用的 cuda 设备','所选视频显卡未检测到')) or
          re.search(r'\b(?:cuda_error_no_device|cudaerrornodevice|cuda_error_invalid_device|cudaerrorinvaliddevice)\b',detail)):
        code='cuda_device_unavailable'
    elif re.search(r'\b(?:cuda|gpu)(?: (?:error|failure)(?:\s+\d+)?|\s+\d+)?\s*:?\s*(?:ran )?out of memory\b|\bcuda_error_out_of_memory\b|\bcudaerrormemoryallocation\b',detail):
        code='cuda_out_of_memory'
    elif (any(s in detail for s in ('failed to create cudaexecutionprovider','cuda provider 不可用','cudaexecutionprovider 不可用',
                                    'rtmpose 未启用 cuda','torch not compiled with cuda enabled',
                                    'cuda_path is set but cuda wasn\'t able to be loaded')) or
          ('cudaexecutionprovider' in detail and 'is not in available provider names' in detail) or
          (re.search(r'(?:onnxruntime_providers_cuda|torch_cuda|(?:lib)?(?:cudnn|cublas|cudart))[\w.-]*\.(?:dll|so)\b',detail) and
           any(s in detail for s in ('error loading', 'loadlibrary failed', 'failed to load', 'cannot load', 'cannot open shared object file',
                                      'could not be located', 'cannot find', 'not found', '找不到指定的模块')))):
        code='cuda_provider_unavailable'
    else:
        return None
    return code


def runtime_issue(error):
    """Classify a native error, a wrapped exception, or a hint relayed by another process."""
    seen=set()
    while error is not None and id(error) not in seen:
        seen.add(id(error))
        for line in str(error).casefold().splitlines():
            code=_runtime_code(line)
            if code:
                return {'code':code,'message':_RUNTIME_HINTS[code]}
        if not isinstance(error,BaseException):
            break
        error=error.__cause__ or (None if error.__suppress_context__ else error.__context__)
    return None


def record_device_issue(folder, issue):
    """Keep a local snapshot of the cards at failure time even if a later check succeeds."""
    path = folder/'gpu-diagnostic.json'
    if path.is_file():
        return
    try:
        cards = [{key: card[key] for key in ('name', 'driver', 'memory')} for card in refresh()]
        atomic_json(path, dict(issue=issue, devices=cards))
    except OSError:
        # A diagnostic write must not replace the original generation error.
        pass


def driver_hint(error):
    """The installer records driver-specific hints separately from other runtime failures."""
    issue=runtime_issue(error)
    return issue['message'] if issue and issue['code'].startswith('cuda_driver_') else ''


def require_cuda(cuda):
    if not cuda.is_available():
        # is_available suppresses the native initialization diagnostic.
        cuda.init()
        raise RuntimeError('当前环境没有可用的 CUDA 设备，请在设置中检查环境。')


def native_cuda_bf16(torch):
    """Exclude PyTorch's emulated BF16 support on older CUDA architectures."""
    if not torch.cuda.is_available():
        return False
    supports = getattr(torch.cuda, 'is_bf16_supported', None)
    if supports is not None:
        try:
            return supports(including_emulation=False)
        except TypeError:  # Older torch has no switch to exclude software emulation.
            pass
    return bool(torch.version.cuda and torch.cuda.get_device_capability()[0] >= 8)


def optional_bf16_resources(torch, minimum_free_gib, *, skip_total_gib=0):
    """Read the selected worker device; never infer a GPU tier from the model name."""
    gib = 1024**3
    info = dict(required_precision='bfloat16', minimum_free_mib=minimum_free_gib*1024)
    if skip_total_gib:
        info['skip_at_or_below_total_mib'] = skip_total_gib*1024
    if not torch.cuda.is_available():
        return 'cuda_unavailable', info
    free, total = torch.cuda.mem_get_info()
    info.update(free_mib=round(free/2**20), total_mib=round(total/2**20))
    if skip_total_gib and total <= skip_total_gib*gib:
        return 'limited_total_vram', info
    if free < minimum_free_gib*gib:
        return 'insufficient_vram', info
    native = native_cuda_bf16(torch)
    info['native_bf16'] = native
    return (None if native else 'native_bf16_unavailable'), info


def optional_cuda_failure(error):
    """Only resource exhaustion or an explicit BF16 compatibility rejection is recoverable."""
    issue = runtime_issue(error)
    if issue and issue['code'] == 'cuda_out_of_memory':
        return issue['code']
    detail = str(error).casefold()
    if (('cuda' in detail or 'gpu' in detail) and
            re.search(r'(?:does not support bfloat16|bfloat16 is (?:not supported|unsupported)|'
                      r'does not have support for bfloat16)', detail)):
        return 'native_bf16_unavailable'
    return None


def probe():
    executable=shutil.which('nvidia-smi')
    devices=[]
    if executable:
        try:
            result=subprocess.run([executable,'--query-gpu=index,uuid,name,memory.total,driver_version',
                '--format=csv,noheader,nounits'],capture_output=True,text=True,encoding='utf-8',errors='replace',
                timeout=6,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0),check=True)
            for row in csv.reader(result.stdout.splitlines()):
                if len(row)!=5:continue
                index,uuid,name,memory,driver=(value.strip() for value in row)
                if not uuid.startswith('GPU-'):continue
                devices.append(dict(index=index,uuid=uuid,name=name,memory=int(float(memory)),driver=driver))
            message='已读取显卡，运行兼容性以实际检查为准'
        except (OSError,ValueError,subprocess.SubprocessError):message='显卡信息未读取；可重试环境检查'
    else:message='未发现 NVIDIA 驱动工具；文字环境单独检查'
    return devices,message


def apply_probe(devices,message,*,pending=False):
    global _devices,_items,_message
    choices=[('AUTO','自动','沿用 CUDA 默认设备，不按当前空闲显存禁用功能')]
    choices.extend((d['uuid'],d['name']+f" · {d['memory']/1024:g} GB",'驱动 '+d['driver']) for d in devices)
    current=selected()
    if current!='AUTO' and current not in {d['uuid'] for d in devices}:
        label='已选显卡 · 检测中' if pending else '已选显卡 · 未检测到'
        choices.append((current,label,'保留手动选择；不会静默换卡'))
    _devices,_items,_message=devices,choices,message
    return devices


def refresh():
    return apply_probe(*probe())


def items(_self=None,_context=None):
    return _items


def environment(selection=None, *, verify=True):
    selection=selected() if selection is None else selection
    if selection=='AUTO':return {}
    if verify and selection not in {d['uuid'] for d in refresh()}:
        raise ValueError('所选视频显卡未检测到，请重新连接或在高级设置选择设备')
    if not str(selection).startswith('GPU-') or any(c.isspace() for c in selection):
        raise ValueError('视频显卡标识无效')
    # Both ONNX and PyTorch see the same physical GPU as logical CUDA device 0.
    return {'CUDA_VISIBLE_DEVICES':selection,'CUDA_DEVICE_ORDER':'PCI_BUS_ID'}
