"""Windows C++ runtime detection and user-initiated Microsoft installer launch."""
from pathlib import Path
import os
import re
import subprocess
import time

try:
    from .storage import data_root, file_hash, read_json, atomic_json
except ImportError:
    from storage import data_root, file_hash, read_json, atomic_json

DOWNLOAD_URL = 'https://learn.microsoft.com/en-us/cpp/windows/latest-supported-vc-redist/'
BUNDLED_SHA256 = 'cc0ff0eb1dc3f5188ae6300faef32bf5beeba4bdd6e8e445a9184072096b713b'
RECOMMENDED = (14, 44, 35211, 0)
_cache = (0, {})


def installed_version():
    import winreg
    versions = []
    for view in (winreg.KEY_WOW64_64KEY, winreg.KEY_WOW64_32KEY):
        try:
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                    r'SOFTWARE\Microsoft\VisualStudio\14.0\VC\Runtimes\x64', 0,
                    winreg.KEY_READ | view) as key:
                if winreg.QueryValueEx(key, 'Installed')[0]:
                    versions.append(tuple(int(winreg.QueryValueEx(key, name)[0])
                                          for name in ('Major', 'Minor', 'Bld', 'Rbld')))
        except OSError:
            continue
    return max(versions, default=())


def snapshot(refresh=False):
    global _cache
    if not refresh and time.monotonic() - _cache[0] < 10:
        return _cache[1]
    if os.name != 'nt':
        value = dict(state='unsupported', message='离线环境需要 Windows 64 位')
    else:
        version = installed_version()
        system = Path(os.environ.get('SystemRoot', 'C:/Windows')) / 'System32'
        missing = [name for name in ('msvcp140.dll', 'vcruntime140.dll', 'vcruntime140_1.dll')
                   if not (system / name).is_file()]
        state = 'missing' if missing or not version else ('outdated' if version < RECOMMENDED else 'installed')
        label = {'missing': '需要安装', 'outdated': '建议更新', 'installed': '已安装'}[state]
        value = dict(state=state, version='.'.join(map(str, version)), missing=missing, message='C++ 运行库 · ' + label)
    _cache = time.monotonic(), value
    return value


def find_installer(roots):
    """Bounded sibling lookup: accept a bundle root or one of its numbered folders."""
    for raw in roots:
        if not raw:
            continue
        base = Path(raw).expanduser().resolve()
        if base.is_file():base=base.parent
        bases = [base]
        if base.name in ('01_Plugin', '02_AI_Offline', '03_SMPLX', '04_Mixamo_Library', '05_Setup'):
            bases.append(base.parent)
        if base.name == 'Prerequisites':
            bases.append(base.parent)
        for parent in bases:
            for relative in ('05_Setup/Prerequisites/VC_redist.x64.exe', 'Prerequisites/VC_redist.x64.exe', 'VC_redist.x64.exe'):
                path = parent / relative
                if path.is_file():
                    return path
    return None


def configured_installer():
    latest = read_json(data_root() / 'offline/latest.json', {}) or {}
    session = read_json(latest.get('session', ''), {}) or {}
    prefs = read_json(data_root() / 'settings.json', {}) or {}
    return find_installer([session.get('source'), prefs.get('resource_root'), prefs.get('install_root')])


def verify_installer(path):
    path = Path(path).resolve(strict=True)
    if not re.fullmatch(r'vc_redist\.x64(?:\s*\(\d+\))?\.exe', path.name, re.I):
        raise ValueError('请选择微软 VC_redist.x64.exe 安装程序')
    if file_hash(path) == BUNDLED_SHA256:
        return path
    # Official newer downloads are allowed only after checking Authenticode.
    # Pass the user path as data, never interpolate it into PowerShell code.
    script = "$s=Get-AuthenticodeSignature -LiteralPath $env:OCTAP_VC_INSTALLER; if ($s.Status -eq 'Valid' -and $s.SignerCertificate.Subject -match '(^|, )O=Microsoft Corporation(,|$)') {exit 0}; exit 1"
    result = subprocess.run(['powershell.exe', '-NoProfile', '-NonInteractive', '-Command', script],
        env=dict(os.environ, OCTAP_VC_INSTALLER=str(path)), capture_output=True, timeout=30,
        creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
    if result.returncode:
        raise ValueError('安装程序未通过微软签名检查，请从微软官方下载')
    return path


def launch_installer(path):
    if os.name != 'nt':
        raise ValueError('此安装程序仅适用于 Windows')
    path = verify_installer(path)
    # Interactive Microsoft installer + normal UAC. Never silently install/reboot.
    os.startfile(str(path), 'runas', '/install /norestart')


def run_installer(path, log_path, cancelled, progress):
    """Wait on our elevated installer handle, without terminating Windows setup."""
    import ctypes
    from ctypes import wintypes as w

    class ExecuteInfo(ctypes.Structure):
        _fields_ = [('cbSize', w.DWORD), ('fMask', w.ULONG), ('hwnd', w.HWND),
                    ('lpVerb', w.LPCWSTR), ('lpFile', w.LPCWSTR), ('lpParameters', w.LPCWSTR),
                    ('lpDirectory', w.LPCWSTR), ('nShow', ctypes.c_int), ('hInstApp', w.HINSTANCE),
                    ('lpIDList', ctypes.c_void_p), ('lpClass', w.LPCWSTR), ('hkeyClass', w.HKEY),
                    ('dwHotKey', w.DWORD), ('hIcon', w.HANDLE), ('hProcess', w.HANDLE)]

    shell = ctypes.WinDLL('shell32', use_last_error=True)
    kernel = ctypes.WinDLL('kernel32', use_last_error=True)
    shell.ShellExecuteExW.argtypes = [ctypes.POINTER(ExecuteInfo)]
    shell.ShellExecuteExW.restype = w.BOOL
    kernel.WaitForSingleObject.argtypes = [w.HANDLE, w.DWORD]
    kernel.WaitForSingleObject.restype = w.DWORD
    kernel.GetExitCodeProcess.argtypes = [w.HANDLE, ctypes.POINTER(w.DWORD)]
    kernel.GetExitCodeProcess.restype = w.BOOL
    kernel.CloseHandle.argtypes = [w.HANDLE]
    info = ExecuteInfo()
    info.cbSize = ctypes.sizeof(info)
    info.fMask = 0x40 | 0x100  # SEE_MASK_NOCLOSEPROCESS | SEE_MASK_NOASYNC
    info.lpVerb = 'runas'
    info.lpFile = str(path)
    info.lpParameters = subprocess.list2cmdline(['/install', '/passive', '/norestart', '/log', str(log_path)])
    info.nShow = 1
    if not shell.ShellExecuteExW(ctypes.byref(info)):
        error = ctypes.get_last_error()
        if error == 1223:
            raise InterruptedError('已取消系统安装；可继续安装')
        raise ctypes.WinError(error)
    if not info.hProcess:
        raise RuntimeError('未取得系统安装进程，请稍后继续安装')
    try:
        while True:
            result = kernel.WaitForSingleObject(info.hProcess, 250)
            if result == 0:
                break
            if result == 0xFFFFFFFF:
                raise ctypes.WinError(ctypes.get_last_error())
            if cancelled():
                progress('等待系统安装结束后取消')
        code = w.DWORD()
        if not kernel.GetExitCodeProcess(info.hProcess, ctypes.byref(code)):
            raise ctypes.WinError(ctypes.get_last_error())
        return code.value
    finally:
        kernel.CloseHandle(info.hProcess)


def ensure(source, folder, cancelled=lambda: False, progress=lambda message: None):
    """Offline installation prepares C++ automatically, then resumes AI setup."""
    status = snapshot(True)
    if status['state'] == 'installed':
        return dict(state='already_installed', version=status['version'])
    if status['state'] == 'unsupported':
        raise RuntimeError(status['message'])
    if cancelled():
        raise InterruptedError('已取消安装')
    path = find_installer([source])
    if path is None:
        import zipfile
        base=Path(source);base=base.parent if base.is_file() else base
        if base.name in ('02_AI_Offline','03_SMPLX','04_Mixamo_Library'):base=base.parent
        archive=base/'05_Setup.zip'
        if archive.is_file():
            with zipfile.ZipFile(archive) as bundle:
                info=bundle.getinfo('05_Setup/Prerequisites/VC_redist.x64.exe')
                if info.file_size>64*1024**2:raise ValueError('C++ 安装程序大小异常')
                path=Path(folder)/'prerequisites/VC_redist.x64.exe';path.parent.mkdir(parents=True,exist_ok=True)
                with bundle.open(info) as incoming,path.open('xb') as outgoing:
                    while block:=incoming.read(1024**2):
                        if cancelled():raise InterruptedError('已取消安装')
                        outgoing.write(block)
    if path is None:
        raise RuntimeError('缺少 C++ 安装程序，请选择包含 05_Setup 的完整离线包后继续安装')
    progress('正在准备系统运行库')
    path = verify_installer(path)
    if cancelled():
        raise InterruptedError('已取消安装')
    marker = Path(folder) / 'external-installer.json'
    atomic_json(marker, dict(active=True, kind='microsoft-vc-x64', started=time.time()))
    try:
        progress('正在安装系统运行库')
        code = run_installer(path, Path(folder) / 'cpp-install.log', cancelled, progress)
    finally:
        atomic_json(marker, dict(active=False, kind='microsoft-vc-x64'))
    if cancelled() or code in (1602, 1223, 0x80070642):
        raise InterruptedError('已取消安装；完成的组件保留')
    if code in (3010, 1641):
        raise RuntimeError('系统运行库需要重启；保存工作并重启电脑后，点击继续安装')
    after = snapshot(True)
    if code in (1638, 0x80070666) and after['state'] == 'installed':
        return dict(state='already_installed', version=after['version'])
    if code != 0 or after['state'] != 'installed':
        raise RuntimeError(f'系统运行库安装未完成（{code}），可继续安装；日志：{Path(folder) / "cpp-install.log"}')
    return dict(state='installed', version=after['version'])


def draw(layout, context, *, expanded=False):
    if not expanded:
        return
    value = snapshot()
    row = layout.row(align=True)
    row.label(text=value['message'], icon='CHECKMARK' if value['state'] == 'installed' else 'INFO')
    if value['state'] == 'installed':
        return
    row.operator('octap_motion.check_cpp', text='', icon='FILE_REFRESH')
    controls = layout.row(align=True)
    state = getattr(context.scene, 'octap_motion', None)
    controls.enabled = not bool(state and state.busy)
    controls.operator('octap_motion.install_cpp', text='安装运行库')
    controls.operator('wm.url_open', text='微软官方下载', icon='URL').url = DOWNLOAD_URL


def blender_classes():
    import bpy
    from bpy.props import StringProperty

    class OM_OT_CheckCpp(bpy.types.Operator):
        bl_idname = 'octap_motion.check_cpp'
        bl_label = '重新检测 C++ 运行库'

        def execute(self, context):
            self.report({'INFO'}, snapshot(True)['message'])
            for window in context.window_manager.windows:
                for area in window.screen.areas:
                    area.tag_redraw()
            return {'FINISHED'}

    class OM_OT_InstallCpp(bpy.types.Operator):
        bl_idname = 'octap_motion.install_cpp'
        bl_label = '安装 C++ 运行库'
        bl_description = '打开微软安装程序；安装完成后重新检测。如无离线安装程序，可从微软官方下载'
        filepath: StringProperty(subtype='FILE_PATH')
        filter_glob: StringProperty(default='*.exe', options={'HIDDEN'})

        @classmethod
        def poll(cls, context):
            state = getattr(context.scene, 'octap_motion', None)
            return os.name == 'nt' and not bool(state and state.busy)

        def invoke(self, context, event):
            path = configured_installer()
            if path:
                self.filepath = str(path)
                return self.execute(context)
            self.filepath = 'VC_redist.x64.exe'
            context.window_manager.fileselect_add(self)
            return {'RUNNING_MODAL'}

        def execute(self, context):
            try:
                launch_installer(bpy.path.abspath(self.filepath))
            except (OSError, ValueError, subprocess.SubprocessError) as exc:
                self.report({'ERROR'}, '未启动安装：' + str(exc))
                return {'CANCELLED'}
            self.report({'INFO'}, '已打开微软安装程序，完成后点击重新检测')
            return {'FINISHED'}

    return OM_OT_CheckCpp, OM_OT_InstallCpp
