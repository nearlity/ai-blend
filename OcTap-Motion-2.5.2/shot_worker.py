"""CPU shot analysis worker with durable original-source timing and cancellation."""
from pathlib import Path
import sys,argparse,traceback
from storage import read_json,atomic_json,file_hash
import shot_detection


def analyze(source,folder,cancel,progress,*,use_semantics=True):
    """Write the reusable shot sheet and thumbnails without completing an outer job."""
    cancel()
    digest=file_hash(source)
    result=shot_detection.analyze(source,cancel=cancel,progress=progress)
    result['source_sha256']=digest
    import scene_continuity
    progress(.96,'核对各镜头的场地与可见物体')
    result['scene_continuity']=scene_continuity.analyze(source,result,cancel,use_semantics=use_semantics)
    import cv2
    cap=shot_detection.ReferenceFrames(source,result['timestamps_s'],cancel)
    try:
        for row in result['shots']:
            img=cap.read((row['first']+row['end']-1)//2)
            img=cv2.resize(img,(320,max(32,round(result['height']*320/result['width']))))
            ok,encoded=cv2.imencode('.jpg',img)
            if not ok:raise ValueError('无法保存镜头缩略图')
            target=folder/f"shot-{row['id']}.jpg";encoded.tofile(str(target));row['thumbnail']=str(target)
    finally:cap.release()
    cancel()
    if file_hash(source)!=digest:raise ValueError('视频已变化，请重新解析')
    shot_detection.validate(result);cancel();atomic_json(folder/'shots.json',result)
    return result


def run(job_path):
    folder=Path(job_path).parent;job=read_json(job_path,{})
    def cancel():
        if any((folder/name).exists() for name in ('cancel','cancel.request')):raise InterruptedError('已取消镜头解析')
    def progress(value,message):
        atomic_json(folder/'progress.json',dict(state='running',progress=value,message=message))
    from source_plate import recognition_source
    from contextlib import nullcontext
    from runtime import runtime_root, wait_runtime
    from previs_semantics import component_path
    source=recognition_source(job,folder,cancel)
    component=component_path(runtime_root())
    use_semantics=not job.get('fast_mode')
    lease=wait_runtime('shot-semantics',folder) if use_semantics and (component/'model'/'config.json').is_file() else nullcontext()
    with lease:
        result=analyze(source,folder,cancel,progress,use_semantics=use_semantics)
    cancel()
    response=dict(ok=True,state='completed',message=f"已解析 {len(result['shots'])} 个镜头",shot_manifest=str(folder/'shots.json'))
    atomic_json(folder/'result.json',response);atomic_json(folder/'progress.json',dict(response,progress=1))
    return response


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--job',type=Path,required=True);args=p.parse_args()
    try:
        from version_guard import validate
        validate(read_json(args.job,{}));run(args.job)
    except Exception as exc:
        state='cancelled' if isinstance(exc,InterruptedError) else 'failed'
        response=dict(ok=False,state=state,message=str(exc))
        atomic_json(args.job.parent/'result.json',response);atomic_json(args.job.parent/'progress.json',response)
        (args.job.parent/'error.txt').write_text(traceback.format_exc(),encoding='utf8');sys.exit(1)
