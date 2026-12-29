"""Executed by a dedicated Blender process, not imported by the interactive UI."""
import json
from pathlib import Path
import sys
import traceback

sys.path.insert(0, str(Path(__file__).resolve().parent))

job_path=Path(sys.argv[sys.argv.index('--')+1]);folder=job_path.parent
def write(name,data):
    from storage import atomic_json
    atomic_json(folder/name,data)

stage='载入渲染快照'
try:
    write('progress.json',dict(state='running',stage=stage,message=stage,progress=0))
    import bpy
    from compat import set_render_media
    from version_guard import validate
    job=json.loads(job_path.read_text(encoding='utf-8'))
    validate(job)
    scene=bpy.data.scenes[job['scene']]
    bpy.context.window.scene=scene
    scene.frame_start=job['start'];scene.frame_end=job['end'];scene.frame_set(job['frame'])
    dest=Path(job['output']);dest.parent.mkdir(parents=True,exist_ok=True)
    mode=job['mode']
    template=None
    stage='设置场景和材质'
    write('progress.json',dict(state='running',stage=stage,message=stage,progress=0))
    if job.get('render_template','SCENE')=='TENNIS_STUDIO':
        sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
        from octap_motion2imgvid.render_template import apply_template, studio_look
        def framing(done,total):
            write('progress.json',{'state':'running','stage':'framing',
                'message':f'自动取景 {done} / {total}','progress':0})
        appearance=job.get('render_appearance','MATERIAL')
        if job.get('preserve_shot_cameras'):
            from octap_motion2imgvid.previs_lighting import apply_background_palette
            lighting=studio_look(scene,appearance)
            apply_background_palette(scene)
            template=dict(preset='TENNIS_STUDIO',camera=scene.camera.name,
                          preserve_shot_cameras=True,lighting=lighting,appearance=appearance)
        else:
            template=apply_template(scene,scene.objects.get(job.get('target','')),mode=mode,progress=framing,
                                    mapping=job.get('target_mapping'),appearance=appearance)
    elif job.get('render_template','SCENE')=='SCENE':
        from render_template import light_default_previs
        light_default_previs(scene)
    else:
        raise ValueError('未知场景模板')
    reference=job.get('reference')
    if mode=='VIDEO':
        set_render_media(scene, 'VIDEO')
        scene.render.filepath=str(folder/'rendered.mp4') if reference else str(dest)
    elif mode=='SEQUENCE':
        dest.mkdir(parents=True,exist_ok=False);set_render_media(scene, 'IMAGE');scene.render.filepath=str(dest/'frame_')
    else:
        set_render_media(scene, 'IMAGE');scene.render.filepath=str(dest)
    def progress(sc,*args):
        write('progress.json',{'state':'running','stage':'render','message':f'渲染 {sc.frame_current} / {sc.frame_end}',
                             'progress':(sc.frame_current-sc.frame_start+1)/max(1,sc.frame_end-sc.frame_start+1)})
    stage='render'
    bpy.app.handlers.render_post.append(progress)
    write('progress.json',{'state':'running','stage':'render','message':'正在渲染','progress':0})
    from runtime import wait_runtime
    with wait_runtime('render', folder):
        if 'FINISHED' not in bpy.ops.render.render(animation=mode!='IMAGE',write_still=True):
            raise RuntimeError('Blender 未完成渲染，请查看本次渲染日志')
    composition=None
    if mode=='VIDEO' and reference:
        stage='compose'
        write('progress.json',dict(state='running',stage=stage,message='正在合成并校验输出视频',progress=.99))
        sys.path.insert(0,str(Path(__file__).resolve().parent))
        from media import compose_reference,compose_review
        options=dict(fps=scene.render.fps/scene.render.fps_base,
                frames=scene.frame_end-scene.frame_start+1,
                height=round(scene.render.resolution_y*scene.render.resolution_percentage/100),
                start_seconds=reference['start_seconds'],speed=reference['speed'],audio=reference['audio'])
        if reference.get('review'):
            composition=compose_review(reference['ffmpeg'],folder/'rendered.mp4',dest,reference['path'],
                reference['review_directory'],review_start_seconds=reference.get('review_start_seconds',0),**options)
        else:
            composition=compose_reference(reference['ffmpeg'],folder/'rendered.mp4',dest,reference['path'],
                compare=reference['compare'],layout=reference.get('layout','HORIZONTAL'),**options)
    stage='校验渲染输出'
    files=list(dest.glob('*.png')) if mode=='SEQUENCE' else [dest]
    if not files or any(not f.is_file() or not f.stat().st_size for f in files):raise RuntimeError('渲染输出缺失')
    if mode=='SEQUENCE' and len(files)!=scene.frame_end-scene.frame_start+1:raise RuntimeError('渲染序列帧数不完整')
    write('result.json',{'ok':True,'state':'complete','message':'渲染完成','output':str(dest),'files':len(files),'reference':composition,'template':template})
except Exception as exc:
    traceback.print_exc()
    message=str(exc) or type(exc).__name__
    write('result.json',{'ok':False,'state':'failed','stage':stage,'message':message,'reason':message})
    sys.exit(1)
