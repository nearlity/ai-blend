"""CloseInt backend behind the existing supervised people job protocol."""
import gc,json,shutil
from pathlib import Path
from storage import atomic_json,read_json,file_hash
from people_worker import cancelled,write_review
import person_tracking
import interaction_runtime


def run(job_path,video):
    job_path=Path(job_path);directory=job_path.parent;job=read_json(job_path,{})
    work=directory/'interaction';work.mkdir(parents=True,exist_ok=True)
    check=lambda:cancelled(directory)
    progress=video.Progress(directory);progress.emit('interaction_check',.01,'检查双人互动资源')
    component=interaction_runtime.activate(work,check)
    video.configure_environment()
    if job.get('device','cuda')!='cuda':raise ValueError('双人互动需要 NVIDIA 显卡')
    if job['people_operation']=='analyze':
        source,_,start,end=video.validate_job(job)
        if source.suffix.lower() in video.IMAGE_EXTENSIONS:raise ValueError('双人互动请选择视频')
        if job.get('check_runtime'):video.check_generation_runtime(job_path,hands=False)
        prepared=directory/'people-input.mp4'
        import cv2
        cap=cv2.VideoCapture(str(source))
        try: source_fps=cap.get(cv2.CAP_PROP_FPS)
        finally: cap.release()
        # Keep native temporal evidence up to 30 Hz. Duplicating 24 Hz frames
        # before tracking changes occlusion decisions and diffusion windows.
        fps=min(source_fps,30.) if source_fps>0 else 30.
        timing=video.prepare_video(source,prepared,start,end,target_fps=fps,lossless=True,
                                   record_source_frames=bool(job.get('pair_source_exposures')))
        check()
        from interaction_track import run as track
        report=track(prepared,work,component,video);n=report['frames']
        people=[]
        for p,rows in enumerate(report['tracks']):
            people.append(dict(id=str(p+1),first=0,end=n,observed_frames=sum(r['observed'] for r in rows),
                runs=[dict(first=0,end=n,boxes=[r['box'] for r in rows],observed=[r['observed'] for r in rows])]))
        manifest=dict(schema=person_tracking.SCHEMA,source=str(source),source_sha256=file_hash(source),
            start_seconds=start,end_seconds=end,prepared=str(prepared),prepared_sha256=file_hash(prepared),
            fps=report['fps'],frames=n,width=report['width'],height=report['height'],tracks=people,
            tracking=dict(policy=interaction_runtime.BACKEND),interaction_tracking=str(work/'tracking.json'),
            interaction_tracking_sha256=file_hash(work/'tracking.json'),interaction_masks_sha256=file_hash(work/'pair-masks.npz'))
        decoded=(timing or {}).get('decoded_source_frames', ())
        if len(decoded)==n and min(decoded,default=-1)>=0:
            manifest['decoded_source_frames']=decoded
        write_review(manifest,directory,video);person_tracking.validate_manifest(manifest)
        atomic_json(directory/'people.json',manifest)
        result=dict(ok=True,state='completed',message='找到 2 个人物',people_manifest=str(directory/'people.json'))
    else:
        manifest_path=Path(job['people_manifest']);manifest=person_tracking.validate_manifest(read_json(manifest_path,{}))
        if (file_hash(manifest_path)!=job['people_manifest_sha256'] or file_hash(manifest['prepared'])!=manifest['prepared_sha256']
                or file_hash(job['input'])!=manifest['source_sha256']):raise ValueError('视频已变化，请重新分析人物')
        if manifest.get('tracking',{}).get('policy')!=interaction_runtime.BACKEND:raise ValueError('请用双人互动重新解析视频')
        selected=set(job.get('people_ids',[]))
        if not selected or not selected.issubset({'1','2'}):raise ValueError('请选择有效人物')
        tracking=Path(manifest['interaction_tracking']);report=read_json(tracking,{})
        if file_hash(tracking)!=manifest['interaction_tracking_sha256'] or file_hash(report['masks'])!=manifest['interaction_masks_sha256']:
            raise ValueError('人物跟踪已变化，请重新分析')
        # Analysis files are immutable and remain owned by their original task.
        atomic_json(work/'tracking.json',report)
        import torch
        torch.set_num_threads(4)
        from interaction_infer import features,recover,BACKBONE
        progress.emit('interaction_features',.05,'提取双人动作');arrays=features('pair');check()
        progress.emit('interaction_raw',.25,'恢复原始动作');recover('pair',arrays);check();del arrays;gc.collect();torch.cuda.empty_cache()
        from interaction_windows import run as windows
        progress.emit('interaction_windows',.4,'恢复双人互动');windows('pair');check();gc.collect();torch.cuda.empty_cache()
        from interaction_temporal import run as temporal
        progress.emit('interaction_temporal',.65,'稳定人物编号');temporal('pair');check();gc.collect();torch.cuda.empty_cache()
        from interaction_bridge import run as bridge
        bridge('pair');check();gc.collect();torch.cuda.empty_cache()
        from interaction_stabilize import run as stabilize
        progress.emit('interaction_stabilize',.8,'稳定动作与落脚');stabilize('pair','stable');check();gc.collect();torch.cuda.empty_cache()
        from interaction_asset import export
        # The comparison preserves original model rotations and translations.
        # Fixed-body retargeting uses a constant rest shape for both variants.
        raw,origin=export('closeint-'+BACKBONE)
        progress.emit('interaction_contacts',.93,'细化接触与落脚')
        fixed,_=export('stable',origin)
        base=dict(schema=person_tracking.SCHEMA,source=manifest['source'],start_seconds=manifest['start_seconds'],
                  manifest=str(manifest_path),fps=manifest['fps'],frames=manifest['frames'],failures=[],backend=interaction_runtime.BACKEND)
        def results(items):return [dict(person_id=str(r['person']),run=0,first=0,end=manifest['frames'],motion_asset=r['asset'],ok=True) for r in items if str(r['person']) in selected]
        raw_path=directory/'people-original.json'
        atomic_json(raw_path,dict(base,results=results(raw)))
        summary=dict(base,results=results(fixed),completion=dict(original_result=str(raw_path),automatic=True,method='interaction_stability'))
        atomic_json(directory/'people-result.json',summary)
        result=dict(ok=True,state='completed',message='动作已就绪，可播放预览',people_result=str(directory/'people-result.json'))
    check();atomic_json(directory/'result.json',result);atomic_json(directory/'progress.json',dict(result,progress=1))
    return result
