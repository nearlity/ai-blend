"""Per-instance loopback bridge; Blender access only on the main thread."""
import atexit,json,os,queue,secrets,sys,threading,time,uuid
from pathlib import Path
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
import bpy
from bpy.props import StringProperty,EnumProperty,PointerProperty
from .storage import data_root,atomic_json

_server=None
_pending=queue.Queue(maxsize=16)
_session=None
_registry=None
_active_review=None


class Handler(BaseHTTPRequestHandler):
    def log_message(self,*args):pass
    def do_POST(self):
        if self.path!='/motion' or not _session or not secrets.compare_digest(self.headers.get('Authorization',''), 'Bearer '+_session['token']):self.send_error(403);return
        if self.headers.get('Origin'):self.send_error(403);return
        try:
            length=int(self.headers.get('Content-Length','0'))
            if not 1<=length<=1024*1024:raise ValueError('请求过大')
            request=json.loads(self.rfile.read(length));event=threading.Event();entry=dict(request=request,event=event,cancelled=threading.Event())
            _pending.put_nowait(entry)
            from .agent_client import response_timeout
            timeout=response_timeout(request.get('name'),request.get('arguments',{}))
            if not event.wait(timeout):
                entry['cancelled'].set()
                raise TimeoutError('Blender 忙，请稍后查询状态')
            result=entry['result']
        except Exception as exc:result=dict(ok=False,error=str(exc))
        raw=json.dumps(result,ensure_ascii=False).encode();self.send_response(200);self.send_header('Content-Type','application/json');self.send_header('Content-Length',str(len(raw)));self.end_headers()
        try:self.wfile.write(raw)
        except OSError:pass


def _finish_review(stopping=False):
    global _active_review
    if _active_review is None:
        return
    entry,thread,record = _active_review
    if stopping:
        entry['cancelled'].set()
        thread.join()
    elif thread.is_alive():
        return
    _active_review=None
    reply=entry['result']
    if entry['cancelled'].is_set() and reply.get('ok'):
        for path in reply['result'].get('images',[]):
            try:
                Path(path).unlink(missing_ok=True)
            except OSError:
                pass
        reply=entry['result']=dict(ok=False,error='同帧审片已停止')
    record(reply.get('result',{}),not reply['ok'])
    entry['event'].set()


def _start_review(entry,args):
    global _active_review
    from .agent_api import prepare_comparison
    if _active_review is not None:
        raise ValueError('已有同帧审片正在渲染，请等待完成')
    task,record=prepare_comparison(args,_session['id'])
    def render():
        try:entry['result']=dict(ok=True,result=task.render(entry['cancelled']))
        except Exception as exc:entry['result']=dict(ok=False,error=str(exc))
    thread=threading.Thread(target=render,name='OcTap review renderer',daemon=True)
    try:thread.start()
    except Exception:
        task.temporary.cleanup()
        record({},True)
        raise
    _active_review=(entry,thread,record)


def pump():
    if _server is None:return None
    _finish_review()
    try:
        entry=_pending.get_nowait()
    except queue.Empty:return .1
    if entry['cancelled'].is_set():return .1
    try:
        from .agent_api import dispatch
        r=entry['request']
        if r['name']=='motion_compare_frames':
            _start_review(entry,r.get('arguments',{}))
            return .05
        entry['result']=dict(ok=True,result=dispatch(r['name'],r.get('arguments',{}),_session['id']))
    except Exception as exc:entry['result']=dict(ok=False,error=str(exc))
    entry['event'].set()
    return .05


def start():
    global _server,_session,_registry
    if _server:return _session
    registry_dir=data_root()/'agent'/'instances'
    server=ThreadingHTTPServer(('127.0.0.1',0),Handler)
    server.daemon_threads=True
    session=dict(id=uuid.uuid4().hex,token=secrets.token_urlsafe(32),pid=os.getpid(),
                 blender=bpy.app.binary_path,created=time.time(),port=server.server_address[1])
    registry=registry_dir/(session['id']+'.json')
    try:
        atomic_json(registry,session)
        bpy.app.timers.register(pump,first_interval=.1,persistent=True)
        _server,_session,_registry=server,session,registry
        threading.Thread(target=server.serve_forever,daemon=True,name='OcTap Motion bridge').start()
    except Exception:
        _server=_session=_registry=None
        if bpy.app.timers.is_registered(pump):bpy.app.timers.unregister(pump)
        server.server_close()
        registry.unlink(missing_ok=True)
        raise
    return _session


def _remove_registry():
    global _registry
    if _registry:
        _registry.unlink(missing_ok=True)
        _registry=None


def _auto_start():
    try:start()
    except OSError:return 3.0
    return None


def stop():
    global _server,_session,_registry
    _finish_review(stopping=True)
    if _server:_server.shutdown();_server.server_close()
    _server=None;_session=None
    _remove_registry()
    if bpy.app.timers.is_registered(pump):bpy.app.timers.unregister(pump)
    while not _pending.empty():
        entry=_pending.get_nowait();entry['result']=dict(ok=False,error='连接已关闭');entry['event'].set()


def python_executable():
    candidates=[Path(sys.prefix)/'bin/python.exe',Path(sys.prefix)/'bin/python3',Path(sys.prefix)/'python.exe']
    for path in candidates:
        if path.is_file():return str(path)
    from .runtime import runtime_python
    path=runtime_python()
    if path.is_file():return str(path)
    raise ValueError('未找到本机 Python')


def configuration(client):
    from .agent_client import configure
    return configure(client,python_executable(),str(Path(__file__).with_name('agent_client.py')),data_root())


class OM_AgentSettings(bpy.types.PropertyGroup):
    # Kept for scripts using the explicit CONFIGURE action.
    client:EnumProperty(name='客户端',items=[
        ('CODEX','Codex','复制 TOML 配置'),
        ('CLAUDE','Claude Code','复制 MCP JSON 配置'),
        ('WORKBUDDY','WorkBuddy','复制到 WorkBuddy 的 mcp.json'),
        ('MCP','其他 MCP 客户端','复制本机 stdio 服务配置'),
    ],default='CODEX',options={'SKIP_SAVE'})
    message:StringProperty(options={'SKIP_SAVE'})


class OM_OT_AgentConnect(bpy.types.Operator):
    bl_idname='octap_motion.agent_connect';bl_label='AI 助手连接'
    action:StringProperty()
    def execute(self,context):
        value=context.window_manager.octap_motion_agent
        try:
            if self.action=='START':start();value.message='本机连接已开启'
            elif self.action=='STOP':stop();value.message='连接已关闭'
            elif self.action=='CONFIGURE':
                configuration(value.client);value.message='已配置，重开客户端连接'
            elif self.action=='COPY':
                from .agent_client import clipboard_config
                session=start()
                context.window_manager.clipboard=clipboard_config('CODEX',python_executable(),Path(__file__).with_name('agent_client.py'),data_root(),session_id=session['id'])
                value.message='已复制，请和需求、视频或工程一起发给助手'
                self.report({'INFO'},value.message)
            elif self.action=='TEST':
                start()
                from .agent_api import dispatch
                dispatch('motion_capabilities',{},_session['id']);value.message='插件接口就绪'
            else:raise ValueError('未知连接操作')
            return {'FINISHED'}
        except Exception as exc:value.message=str(exc);self.report({'ERROR'},str(exc));return {'CANCELLED'}


def draw(layout,context):
    layout.operator('octap_motion.agent_connect',text='复制配置（AI助手）',icon='COPYDOWN').action='COPY'


def register():
    bpy.utils.register_class(OM_AgentSettings);bpy.utils.register_class(OM_OT_AgentConnect)
    bpy.types.WindowManager.octap_motion_agent=PointerProperty(type=OM_AgentSettings)
    atexit.register(_remove_registry)
    if not bpy.app.background and os.environ.get('OCTAP_MOTION_DISABLE_AGENT')!='1':
        if _auto_start() is not None:
            bpy.app.timers.register(_auto_start,first_interval=3.0,persistent=True)


def unregister():
    if bpy.app.timers.is_registered(_auto_start):bpy.app.timers.unregister(_auto_start)
    atexit.unregister(_remove_registry)
    stop();del bpy.types.WindowManager.octap_motion_agent
    bpy.utils.unregister_class(OM_OT_AgentConnect);bpy.utils.unregister_class(OM_AgentSettings)
