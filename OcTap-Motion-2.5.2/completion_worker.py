"""Owned completion task; serial native inference, cooperative cancellation."""
from pathlib import Path
import argparse
import os
import subprocess
import sys
import time
import traceback

try:
    from .storage import atomic_json, read_json, file_hash
    from . import motion_asset, motion_completion as completion
except ImportError:
    from storage import atomic_json, read_json, file_hash
    import motion_asset
    import motion_completion as completion


def complete_generated(summary, manifest, folder, cancel):
    """Keep generation evidence immutable; a bridge failure cannot discard it."""
    folder = Path(folder)
    original = folder / 'people-original.json'
    atomic_json(original, summary)
    cancel()
    try:
        result = completion.complete_summary(summary, manifest, folder / 'completion' / 'motions', cancel=cancel)
        cancel()
        report = result['completion']['report']
        count = sum(r['state'] == 'completed' and r['end'] > r['first'] for r in report)
        skipped = sum(r['state'] != 'completed' for r in report)
        # A no-op must not offer an identical "original/completed" comparison.
        if count:
            result['completion'].update(original_result=str(original), automatic=True)
        else:
            result = summary
        message = f'已衔接 {count} 处空档' if count else ''
        if skipped:
            message += ('；' if message else '') + f'{skipped} 处保留原空档'
        return result, message
    except InterruptedError:
        raise
    except Exception:
        (folder / 'completion-error.txt').write_text(traceback.format_exc(), encoding='utf-8')
        return summary, '衔接未完成，已保留原始动作'


def generate_candidate(request, folder, text_root, runtime_root, cancel):
    """Reuse the existing text worker and its runtime lease, including validation."""
    from version_guard import disk_stamp
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=False)
    request=dict(request,**disk_stamp(),runtime_root=str(runtime_root))
    atomic_json(folder/'job.json',request)
    command=[sys.executable,'-B',str(Path(__file__).with_name('text_worker.py')),
             '--root',str(text_root),'--request',str(folder/'job.json'),'--output',str(folder)]
    with (folder/'worker.log').open('wb') as log:
        process=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT,cwd=folder,
            creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        atomic_json(folder/'owned-process.json',dict(pid=process.pid,command=command))
        try:
            while process.poll() is None:
                cancel();time.sleep(.2)
        except BaseException:
            (folder/'cancel.request').touch()
            try:process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                if os.name=='nt':
                    subprocess.run(['taskkill','/PID',str(process.pid),'/T','/F'],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,
                                   creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
                else:process.terminate()
                process.wait(timeout=10)
            raise
    cancel()
    result=read_json(folder/'result.json',{})
    if process.returncode or not result.get('ok'):
        raise RuntimeError(result.get('message','AI 补全失败，原动作已保留'))
    return motion_asset.read_asset(result['motion_path'])[1]


def run(job_path):
    job_path=Path(job_path);folder=job_path.parent;job=read_json(job_path,{})
    def cancel():
        if any((folder/name).exists() for name in ('cancel','cancel.request')):raise InterruptedError('已取消补全，原动作保留')
    cancel()
    source=Path(job['completion_source'])
    if file_hash(source)!=job['completion_sha256']:raise ValueError('原动作结果已变化，请重新补全')
    summary=read_json(source,{})
    if not summary.get('results'):raise ValueError('请先生成动作')
    # Always repair original evidence, not another completion's synthesized frames.
    if summary.get('completion'):raise ValueError('请切回原始动作再补全')
    from person_tracking import validate_manifest
    manifest=validate_manifest(read_json(summary['manifest'],{}))
    if file_hash(summary['manifest'])!=job['manifest_sha256']:raise ValueError('人物清单已变化，请重新生成动作')
    counter=0
    def ai(arrays,first,end,ident):
        nonlocal counter
        cancel();counter+=1
        atomic_json(folder/'progress.json',dict(state='running',progress_known=False,message=f'补全人物 {ident} 遮挡动作'))
        request,lo,hi=completion.kimodo_request(arrays,first,end,job['completion_prompt'],job.get('seed',42))
        candidate=generate_candidate(request,folder/f'ai-{counter}',job['text_root'],job['runtime_root'],cancel)
        return candidate,lo
    atomic_json(folder/'progress.json',dict(state='running',progress_known=False,message='检查遮挡与动作衔接'))
    result=completion.complete_summary(summary,manifest,folder/'motions',mode=job.get('completion_mode','BRIDGE'),
                                      prompt=job.get('completion_prompt',''),ai=ai,cancel=cancel)
    cancel()
    if file_hash(source)!=job['completion_sha256'] or file_hash(summary['manifest'])!=job['manifest_sha256']:
        raise ValueError('处理期间原结果已变化，未替换预览')
    result['completion']['original_result']=str(source)
    atomic_json(folder/'people-result.json',result)
    count=sum(r['state']=='completed' and r['end']>r['first'] for r in result['completion']['report'])
    skipped=sum(r['state']!='completed' for r in result['completion']['report'])
    message=(f'已衔接 {count} 处空档' if count else '没有可衔接的空档')+(f'；{skipped} 处保留原空档' if skipped else '')
    response=dict(ok=True,state='completed',message=message,people_result=str(folder/'people-result.json'))
    atomic_json(folder/'result.json',response);atomic_json(folder/'progress.json',dict(response,progress=1))
    return response


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--job',type=Path,required=True);args=parser.parse_args()
    try:
        from version_guard import validate
        validate(read_json(args.job,{}));run(args.job);return 0
    except Exception as exc:
        state='cancelled' if isinstance(exc,InterruptedError) else 'failed'
        result=dict(ok=False,state=state,message=str(exc))
        atomic_json(args.job.parent/'result.json',result);atomic_json(args.job.parent/'progress.json',result)
        (args.job.parent/'error.txt').write_text(traceback.format_exc(),encoding='utf-8')
        return 2 if state=='cancelled' else 1


if __name__=='__main__':sys.exit(main())
