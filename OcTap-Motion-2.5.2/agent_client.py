"""Motion CLI + MCP stdio adapter, runnable with plain Python (no Blender import)."""
import argparse,base64,json,os,re,shutil,socket,subprocess,sys,tempfile,time,urllib.request
from pathlib import Path
try:from .agent_protocol import CUSTOMER_PROMPT, WORKFLOW, catalog
except ImportError:from agent_protocol import CUSTOMER_PROMPT, WORKFLOW, catalog


def server_version():
    manifest=Path(__file__).with_name('blender_manifest.toml').read_text(encoding='utf-8-sig')
    version=re.search(r'^version\s*=\s*"([^"]+)"',manifest,re.M)
    if version is None:
        raise ValueError('Motion 插件版本无效')
    return version.group(1)


def sessions(home,session_id=None):
    result=[]
    for path in (Path(home)/'agent/instances').glob('*.json'):
        try:
            row=json.loads(path.read_text('utf8'))
            if session_id:
                if row['id']!=session_id:continue
            else:
                with socket.create_connection(('127.0.0.1',row['port']),timeout=.3):pass
            result.append(row)
        except (ValueError,OSError,KeyError):continue
    return result


def review_timeout(count):
    """Hard deadline for one isolated renderer, with time for shader setup and each exposure."""
    return 90 + 90*max(1,min(6,count))


def response_timeout(name,args):
    if name=='motion_build_scene_splats':
        return 270
    if name=='motion_compare_frames':
        frames=args.get('frames')
        return review_timeout(len(frames) if isinstance(frames,list) else 3)+45
    if name=='motion_acceptance_check' and args.get('refresh') is True:
        return review_timeout(6)+45
    if name=='motion_recover_person':
        return 155
    return 125 if name in {'motion_refine_with_motion_bricks','motion_preview_action_edit'} else 45


def call(home,name,args):
    # A caller already bound to a session should use the authenticated request
    # timeout. A separate 300 ms discovery probe can fail while inference loads
    # the machine and incorrectly discard an otherwise reachable Blender.
    rows=sessions(home,None if name=='motion_list_sessions' else args.get('session_id'))
    if name=='motion_list_sessions':return dict(sessions=[{k:v for k,v in r.items() if k!='token'} for r in rows])
    sid=args.get('session_id');rows=[r for r in rows if not sid or r['id']==sid]
    if not rows:raise ValueError('未找到当前 Blender 连接，请打开已启用 OcTap Motion 的 Blender 工程')
    if len(rows)>1:raise ValueError('有多个 Blender 实例，请读取 motion_list_sessions 并指定 session_id')
    row=rows[0];raw=json.dumps(dict(name=name,arguments=args),ensure_ascii=False).encode()
    req=urllib.request.Request('http://127.0.0.1:%d/motion'%row['port'],data=raw,headers={'Authorization':'Bearer '+row['token'],'Content-Type':'application/json'})
    # Loopback calls must not be routed through a user's HTTP proxy.
    timeout = response_timeout(name,args)+5
    with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(req,timeout=timeout) as response:result=json.loads(response.read())
    if not result.get('ok'):raise ValueError(result.get('error','Motion 调用失败'))
    return result['result']


def tool_content(result):
    content=[dict(type='text',text=json.dumps(result,ensure_ascii=False))]
    for name in result.get('images',[])[:4]:
        p=Path(name)
        if p.is_file() and p.stat().st_size<=6*1024*1024 and p.suffix.lower() in {'.png','.jpg','.jpeg'}:
            content.append(dict(type='image',mimeType='image/png' if p.suffix.lower()=='.png' else 'image/jpeg',data=base64.b64encode(p.read_bytes()).decode()))
    return content


def handle(request,home):
    ident=request.get('id');method=request.get('method');params=request.get('params',{})
    if ident is None:return None
    try:
        if method=='initialize':
            requested=params.get('protocolVersion','2024-11-05')
            supported={'2024-11-05','2025-03-26','2025-06-18','2025-11-25'}
            result=dict(protocolVersion=requested if requested in supported else '2025-11-25',capabilities=dict(tools=dict(listChanged=False)),serverInfo=dict(name='octap-motion',version=server_version()),instructions=WORKFLOW)
        elif method=='ping':result={}
        elif method=='tools/list':
            result=dict(tools=[dict(name='motion_list_sessions',description='列出已显式开启连接的 Blender 实例',inputSchema=dict(type='object',properties={},additionalProperties=False),annotations=dict(readOnlyHint=True))]+catalog())
        elif method=='tools/call':
            try:result=dict(content=tool_content(call(home,params['name'],params.get('arguments',{}))),isError=False)
            except Exception as exc:result=dict(content=[dict(type='text',text=str(exc))],isError=True)
        else:return dict(jsonrpc='2.0',id=ident,error=dict(code=-32601,message='Method not found'))
        return dict(jsonrpc='2.0',id=ident,result=result)
    except Exception as exc:return dict(jsonrpc='2.0',id=ident,error=dict(code=-32602,message=str(exc)))


def backup(path):
    if path.exists():
        target=path.with_name(path.name+'.octap-backup-'+str(time.time_ns()));shutil.copy2(path,target)

def clipboard_config(client,python,script,home,*,session_id=None):
    args=[str(script),'--mcp','--home',str(home)]
    if client=='CODEX':
        target = ('# 本次 Blender 会话 session_id = '+session_id+'\n'
                  if session_id and re.fullmatch(r'[0-9a-f]{32}',session_id) else '')
        return ('# 请根据同一条消息中的需求和视频或 .blend 文件，用本机 OcTap Motion 处理。\n'
                '# 直接使用下方连接信息，不修改客户端配置。先核对目标工程。多个窗口时按会话选择，找不到时先确认。\n'
                +target+
                '# 已接入可直接调用工具。未接入时用下方 command 执行 args，按 MCP stdio 调用。\n'
                '# 也可把 args 中的 --mcp 换为 --tool motion_list_sessions，保留 --home。再用 --tool 和 --args 传工具名和 JSON 参数。\n'
                '# 先读取 motion_capabilities 和 motion_scene_state。附件是工程时保留原件，使用副本。\n'
                '# '+CUSTOMER_PROMPT+'\n'
                '[mcp_servers.octap-motion]\ncommand = '+json.dumps(str(python),ensure_ascii=False)+
                '\nargs = '+json.dumps(args,ensure_ascii=False)+'\ntool_timeout_sec = '+str(review_timeout(6)+70)+'\n')
    if client in {'CLAUDE','WORKBUDDY','MCP'}:
        return json.dumps(dict(mcpServers={'octap-motion':dict(type='stdio',command=str(python),args=args)}),ensure_ascii=False,indent=2)
    raise ValueError('不支持的客户端')


def configure(client,python,script,home,profile=None):
    root=Path(profile) if profile else Path.home();config=dict(command=str(python),args=[str(script),'--mcp','--home',str(home)])
    if client=='CODEX':
        path=root/'.codex/config.toml';old=path.read_text('utf8') if path.exists() else ''
        # Remove only our own table (and nested tables), preserving all other servers/settings.
        lines=old.splitlines(keepends=True);kept=[];skip=False
        for line in lines:
            if line.lstrip().startswith('['):
                heading=line.strip().split('#',1)[0].strip()
                skip=bool(re.match(r'^\[mcp_servers\.(?:octap-motion|"octap-motion")(?:\.|\])',heading))
            if not skip:kept.append(line)
        table=clipboard_config(client,python,script,home)
        text=''.join(kept).rstrip()+'\n\n'+table[table.index('[mcp_servers.'):]
        skill=root/'.agents/skills/octap-motion/SKILL.md'
    elif client=='CLAUDE':
        path=root/'.claude.json';value=json.loads(path.read_text('utf8')) if path.exists() else {}
        value.setdefault('mcpServers',{})['octap-motion']=dict(type='stdio',**config)
        text=json.dumps(value,ensure_ascii=False,indent=2)+'\n';skill=root/'.claude/skills/octap-motion/SKILL.md'
    elif client in {'WORKBUDDY','MCP'}:
        raise ValueError('请复制配置，添加到客户端 MCP 设置')
    else:raise ValueError('不支持的客户端')
    path.parent.mkdir(parents=True,exist_ok=True);backup(path)
    temporary=path.with_name(path.name+'.octap-tmp');temporary.write_text(text,'utf8');os.replace(temporary,path)
    skill.parent.mkdir(parents=True,exist_ok=True);backup(skill)
    skill.write_bytes(Path(script).with_name('agent-skill.md').read_bytes())
    topics=skill.with_name('agent-workflow-topics.md');backup(topics)
    topics.write_bytes(Path(script).with_name(topics.name).read_bytes())
    return dict(config=str(path),skill=str(skill))


def prepare_plate(home, video, rect, output):
    """Extract a confirmed panel for recognition without rescaling or changing frame rate."""
    source = Path(video).resolve(strict=True)
    target = Path(output).resolve()
    if target.suffix.lower() != '.mp4' or target.exists():
        raise ValueError('请指定一个新的 MP4 文件')
    try:from . import source_plate
    except ImportError:import source_plate
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as folder:
        partial = Path(folder)/'plate.mp4'
        cmd = source_plate.command(home,source,partial,'RECT',rect)
        result = subprocess.run(cmd, capture_output=True, creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        if result.returncode or not partial.is_file() or not partial.stat().st_size:
            raise ValueError('无法裁切原片，请检查画幅及范围。' + result.stderr.decode('utf8','replace')[-320:])
        source_plate.publish(partial,target)
    return dict(source=str(source), video=str(target), rect_xywh=list(rect))


def serve(home,source,output):
    """Keep the stdio transport available for state queries during a long comparison."""
    import threading
    output_lock=threading.Lock()
    worker=None
    def write(response):
        if response is not None:
            raw=(json.dumps(response,ensure_ascii=False)+'\n').encode()
            with output_lock:
                output.write(raw)
                output.flush()
    def respond(request):
        write(handle(request,home))
    try:
        for line in source:
            try:
                request=json.loads(line)
                if request.get('method')=='tools/call' and request.get('params',{}).get('name')=='motion_compare_frames':
                    if worker and worker.is_alive():
                        write(dict(jsonrpc='2.0',id=request.get('id'),result=dict(isError=True,
                                   content=[dict(type='text',text='已有同帧审片正在渲染，请等待完成')])))
                    else:
                        worker=threading.Thread(target=respond,args=(request,),name='OcTap review request')
                        worker.start()
                else:
                    respond(request)
            except (ValueError,TypeError,AttributeError):
                write(dict(jsonrpc='2.0',id=None,error=dict(code=-32700,message='Parse error')))
    finally:
        if worker:
            worker.join()


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--mcp',action='store_true');parser.add_argument('--home',default=str(Path(os.environ.get('LOCALAPPDATA',Path.home()))/'OcTap/Motion2ImgVid'));parser.add_argument('--tool');parser.add_argument('--args',default='{}')
    parser.add_argument('--prepare-plate',metavar='VIDEO')
    parser.add_argument('--rect',type=int,nargs=4,metavar=('X','Y','WIDTH','HEIGHT'))
    parser.add_argument('--output')
    opts=parser.parse_args()
    if opts.prepare_plate:
        if not opts.rect or not opts.output:
            parser.error('--prepare-plate requires --rect and --output')
        try: print(json.dumps(prepare_plate(opts.home,opts.prepare_plate,opts.rect,opts.output),ensure_ascii=False))
        except (OSError,ValueError,KeyError) as exc: parser.exit(1,str(exc)+'\n')
        return
    if opts.mcp:
        serve(opts.home,sys.stdin.buffer,sys.stdout.buffer)
    else:
        try:print(json.dumps(call(opts.home,opts.tool or 'motion_list_sessions',json.loads(opts.args)),ensure_ascii=False))
        except Exception as exc:print(json.dumps(dict(ok=False,error=str(exc)),ensure_ascii=False));sys.exit(1)


if __name__=='__main__':main()
