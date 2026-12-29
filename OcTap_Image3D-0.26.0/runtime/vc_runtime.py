"""Windows component detection and explicit official-installer invocation."""
import base64
import ctypes
from ctypes import wintypes
import json
import os
from pathlib import Path
import subprocess
import urllib.request

try:
    from .mesh_asset import no_links,sha256
except ImportError:
    from mesh_asset import no_links,sha256

URL='https://aka.ms/vc14/vc_redist.x64.exe'
# Baseline verified with the locked Windows environments; dependency imports
# are still checked by the existing prepare worker after this system check.
MINIMUM=(14,44,35211,0)


def status():
    result=dict(ready=False,version=None,reason='需要安装微软运行组件')
    if os.name!='nt':return result
    import winreg
    for view in (winreg.KEY_WOW64_64KEY,winreg.KEY_WOW64_32KEY):
        try:
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,r'SOFTWARE\Microsoft\VisualStudio\14.0\VC\Runtimes\x64',0,winreg.KEY_READ|view) as key:
                version=tuple(int(winreg.QueryValueEx(key,name)[0]) for name in ('Major','Minor','Bld','Rbld'))
                installed=bool(winreg.QueryValueEx(key,'Installed')[0])
            folder=Path(os.environ.get('SystemRoot','C:/Windows'))/'System32'
            present=all((folder/name).is_file() for name in ('vcruntime140.dll','vcruntime140_1.dll','msvcp140.dll'))
            if installed and version>=MINIMUM and present:
                return dict(ready=True,version=list(version),reason='')
            result['version']=list(version)
        except (OSError,ValueError):continue
    return result


def verify_installer(path):
    path=no_links(Path(path).absolute())
    if not path.is_file() or not 1024**2<path.stat().st_size<100*1024**2:
        raise ValueError('运行组件安装文件大小无效')
    script="""$ErrorActionPreference='Stop'
$env:PSModulePath = Join-Path $PSHOME 'Modules'
$p=$env:ISB_COMPONENT_FILE
$s=Get-AuthenticodeSignature -LiteralPath $p
$v=[System.Diagnostics.FileVersionInfo]::GetVersionInfo($p)
@{status=[string]$s.Status;subject=[string]$s.SignerCertificate.Subject;description=$v.FileDescription;product=$v.ProductName}|ConvertTo-Json -Compress
"""
    encoded=base64.b64encode(script.encode('utf-16-le')).decode('ascii')
    shell=Path(os.environ.get('SystemRoot','C:/Windows'))/'System32/WindowsPowerShell/v1.0/powershell.exe'
    result=subprocess.run([str(shell),'-NoProfile','-NonInteractive','-EncodedCommand',encoded],
        env=dict(os.environ,ISB_COMPONENT_FILE=str(path)),stdin=subprocess.DEVNULL,stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,timeout=30,creationflags=subprocess.CREATE_NO_WINDOW)
    if result.returncode:raise ValueError('无法检查运行组件数字签名')
    value=json.loads(result.stdout.decode('utf-8-sig',errors='replace'))
    identity=(value.get('description','')+' '+value.get('product','')).lower()
    if (value.get('status')!='Valid' or 'CN=Microsoft Corporation' not in value.get('subject','')
            or 'visual c++' not in identity or 'redistributable' not in identity or 'x64' not in identity):
        raise ValueError('请选择微软官方 x64 运行组件安装程序')
    return dict(path=str(path),sha256=sha256(path),signature=value)


def candidates(folder):
    """Find the optional system installer beside resources in the total folder."""
    folder=no_links(Path(folder).absolute());found=[]
    if not folder.is_dir():return found
    directories=[folder,folder/'AI离线包',folder/'02_离线资源',folder/'OctapImage3D离线模型包',folder/'03_安装说明']
    # The current delivery keeps the installer beside the resource ZIPs.
    # Also accept the previous support folder for existing offline copies.
    if folder.name=='02_离线资源':directories.append(folder.parent/'03_安装说明')
    for directory in directories:
        no_links(directory)
        if directory.is_dir():found.extend(directory.glob('vc_redist*.exe'))
    if len(found)>8:raise ValueError('运行组件文件过多，请保留需要的一份')
    return found


def obtain(folder,target,online=False):
    folder=no_links(Path(folder).absolute());target=no_links(Path(target).absolute())
    if folder.is_dir():
        for candidate in candidates(folder):
            return verify_installer(candidate)
    if not online:raise ValueError('缺少通用运行组件，请选择含官方 vc_redist.x64.exe 的文件夹')
    target.mkdir(parents=True,exist_ok=True)
    path=no_links(target/'vc_redist.x64.exe');temporary=no_links(target/'vc_redist.x64.exe.part')
    try:
        request=urllib.request.Request(URL,headers={'User-Agent':'OcTap-Image2Scene'})
        with urllib.request.urlopen(request,timeout=30) as response,temporary.open('wb') as output:
            if not response.url.startswith('https://'):raise ValueError('运行组件下载地址无效')
            size=0
            while True:
                data=response.read(1024**2)
                if not data:break
                size+=len(data)
                if size>100*1024**2:raise ValueError('运行组件超过大小限制')
                output.write(data)
        verify_installer(temporary);temporary.replace(path)
        return verify_installer(path)
    finally:temporary.unlink(missing_ok=True)


class Installer:
    """Observe only this explicit elevated installer; never reboot or terminate."""
    def __init__(self,verified,log_directory):
        path=no_links(verified['path'])
        if sha256(path)!=verified['sha256']:raise ValueError('运行组件文件已改变')
        log_directory=no_links(log_directory);log_directory.mkdir(parents=True,exist_ok=True)
        class ExecuteInfo(ctypes.Structure):
            _fields_=[('cbSize',wintypes.DWORD),('fMask',ctypes.c_ulong),('hwnd',wintypes.HWND),
                ('lpVerb',wintypes.LPCWSTR),('lpFile',wintypes.LPCWSTR),('lpParameters',wintypes.LPCWSTR),
                ('lpDirectory',wintypes.LPCWSTR),('nShow',ctypes.c_int),('hInstApp',wintypes.HINSTANCE),
                ('lpIDList',ctypes.c_void_p),('lpClass',wintypes.LPCWSTR),('hkeyClass',wintypes.HKEY),
                ('dwHotKey',wintypes.DWORD),('hIcon',wintypes.HANDLE),('hProcess',wintypes.HANDLE)]
        info=ExecuteInfo();info.cbSize=ctypes.sizeof(info);info.fMask=0x40|0x100
        info.lpVerb='runas';info.lpFile=str(path)
        info.lpParameters=subprocess.list2cmdline(['/install','/passive','/norestart','/log',str(log_directory/'vc-install.log')])
        info.nShow=0
        shell=ctypes.WinDLL('shell32',use_last_error=True)
        shell.ShellExecuteExW.argtypes=[ctypes.POINTER(ExecuteInfo)];shell.ShellExecuteExW.restype=wintypes.BOOL
        if not shell.ShellExecuteExW(ctypes.byref(info)):
            code=ctypes.get_last_error()
            raise OSError('已取消管理员确认' if code==1223 else '运行组件启动失败：'+str(code))
        self.handle=info.hProcess

    def poll(self):
        kernel=ctypes.WinDLL('kernel32',use_last_error=True);code=wintypes.DWORD()
        kernel.GetExitCodeProcess.argtypes=[wintypes.HANDLE,ctypes.POINTER(wintypes.DWORD)]
        kernel.CloseHandle.argtypes=[wintypes.HANDLE]
        if not kernel.GetExitCodeProcess(self.handle,ctypes.byref(code)):raise OSError('无法读取运行组件安装结果')
        if code.value==259:return None
        kernel.CloseHandle(self.handle);self.handle=None
        if code.value in (3010,1641):return dict(status='RESTART_REQUIRED',detail='请自行重启电脑后继续安装')
        if code.value not in (0,1638):raise ValueError('运行组件安装失败：'+str(code.value))
        check=status()
        if not check['ready']:raise ValueError('运行组件仍需检查，请查看安装日志')
        return dict(status='READY',detail='运行组件可以使用',component=check)

    def close(self):
        if self.handle:
            kernel=ctypes.WinDLL('kernel32',use_last_error=True)
            kernel.CloseHandle.argtypes=[wintypes.HANDLE]
            kernel.CloseHandle(self.handle);self.handle=None


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--folder',required=True);parser.add_argument('--target',required=True)
    parser.add_argument('--online',action='store_true');args=parser.parse_args()
    print(json.dumps(obtain(args.folder,args.target,args.online),ensure_ascii=False),flush=True)
