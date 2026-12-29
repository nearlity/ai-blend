"""Scoped media drop target and asynchronous, local-only source thumbnails."""
import os
import time
import tempfile
import subprocess
from pathlib import Path
import bpy
from bpy.props import StringProperty, CollectionProperty, EnumProperty

IMAGES={'.png','.jpg','.jpeg','.webp','.bmp','.tif','.tiff','.exr'}
VIDEOS={'.mp4','.mov','.avi','.mkv','.webm','.m4v'}
_records={};_patched=[];_enabled=False


def _release(record):
    process=record.get('process')
    if process and process.poll() is None:
        process.kill()
        try:process.wait(timeout=.5)
        except subprocess.TimeoutExpired:pass
    if record.get('log'):record['log'].close()
    image=record.get('image')
    if image is not None:
        try:
            if image.users==0:bpy.data.images.remove(image)
        except ReferenceError:pass


def request_preview(settings):
    if not _enabled:return
    from .storage import data_root
    from .video_info import ffprobe_executable, _redraw
    key=settings.id_data.as_pointer()
    _release(_records.pop(key,{}))
    record=dict(raw=settings.video_path,scene=settings.id_data,status='',image=None)
    _records[key]=record
    if not settings.video_path:_redraw();return
    path=Path(bpy.path.abspath(settings.video_path))
    if not path.is_file() or path.suffix.lower() not in IMAGES|VIDEOS:
        record['status']='文件不可用';_redraw();return
    try:
        cache=data_root()/'cache/media-preview';cache.mkdir(parents=True,exist_ok=True)
        folder=Path(tempfile.mkdtemp(prefix='source-',dir=cache));output=folder/'preview.png'
        probe=ffprobe_executable();ffmpeg=Path(probe).with_name('ffmpeg.exe' if os.name=='nt' else 'ffmpeg') if probe else None
        if ffmpeg and ffmpeg.is_file():
            command=[str(ffmpeg),'-v','error','-nostdin','-i',str(path),'-frames:v','1','-vf','scale=512:512:force_original_aspect_ratio=decrease','-y',str(output)]
            env=None
        else:
            command=[bpy.app.binary_path,'--background','--factory-startup','--offline-mode','--disable-autoexec','--python-exit-code','1','--python',__file__,'--',str(path),str(output)]
            env=dict(os.environ,PYTHONUTF8='1')
            for var in ('BLENDER_USER_CONFIG','BLENDER_USER_SCRIPTS','BLENDER_USER_DATAFILES','BLENDER_USER_EXTENSIONS'):
                directory=folder/var;directory.mkdir();env[var]=str(directory)
        record['log']=(folder/'preview.log').open('wb')
        record.update(process=subprocess.Popen(command,env=env,cwd=folder,stdout=record['log'],stderr=subprocess.STDOUT,
                      creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0)),output=output,started=time.monotonic(),status='读取预览…')
        if not bpy.app.timers.is_registered(_poll):bpy.app.timers.register(_poll,first_interval=.1)
    except (OSError,RuntimeError,ValueError):
        _release(record);record.pop('process',None);record['status']='预览不可用，可重新选择'
    _redraw()


def _poll():
    from .video_info import _redraw
    pending=False;changed=False
    for key,record in list(_records.items()):
        try:valid=record['scene'].octap_motion.video_path==record['raw']
        except ReferenceError:valid=False
        if not valid:_release(record);_records.pop(key,None);continue
        process=record.get('process')
        if process is None:continue
        code=process.poll()
        if code is None and time.monotonic()-record['started']<20:pending=True;continue
        changed=True;_release(record);record.pop('process',None)
        try:
            if code!=0:raise ValueError('Thumbnail unavailable')
            image=bpy.data.images.load(str(record['output']),check_existing=False)
            image.name='OcTap Media Preview';record.update(image=image,status='')
        except (OSError,RuntimeError,ValueError):record['status']='预览不可用，可重新选择'
    if changed:_redraw()
    return .1 if pending else None


def draw_input(layout,context):
    from . import plate_picker
    s=context.scene.octap_motion
    column=layout.column();column.enabled=not s.busy
    column.label(text='视频 / 照片')
    if hasattr(column,'leaf'):column.leaf('media',data=s,prop='video_path',text='')
    else:
        row=column.row(align=True);row.prop(s,'video_path',text='')
        if s.video_path:row.operator('octap_motion.media_input',text='',icon='X',emboss=False).action='CLEAR'
    if s.video_path and Path(s.video_path).suffix.lower() in VIDEOS:
        if plate_picker.busy(context.scene):
            column.label(text='正在提取真人画面…',icon='TIME')
            return True
    return False


def paint_preview(card,row,rect):
    from . import sidebar_widgets as paint,preview_images
    s=card['scale'];x,y,w,h=rect;settings=row['data']
    record=_records.get(settings.id_data.as_pointer(),{})
    paint.rounded(rect,paint.ORANGE if card['hover']==row['key'] else paint.CONTROL,radius=8*s)
    paint.rounded((x+s,y+s,w-2*s,h-2*s),paint.CONTROL,radius=7*s)
    image=record.get('image') if record.get('raw')==settings.video_path else None
    if image is not None:
        preview_images.paint(0,(x+6*s,y+24*s,w-12*s,h-30*s),image=image)
        paint.label(record.get('status') or Path(settings.video_path).name,(x+8*s,y+3*s,w-16*s,20*s),10*s,paint.MUTED,True)
    else:
        paint.icon('IMAGE_DATA',(x+w/2-11*s,y+h/2+5*s,22*s,22*s),paint.MUTED,s)
        paint.label(record.get('status') or '添加视频 / 照片',(x+8*s,y+h/2-27*s,w-16*s,24*s),12*s,paint.TEXT,True)


def drop_target(context,point=None):
    from . import sidebar_style as style
    area=context.area;region=context.region;s=getattr(context.scene,'octap_motion',None)
    if not area or area.type!='VIEW_3D' or not region or region.type!='UI' or not s:return False
    if region.active_panel_category!=style.CATEGORY or s.source_mode!='VIDEO' or s.generation_mode!='MEDIA' or s.sidebar_settings or s.busy:return False
    point=point or style._pointer.get(context.window.as_pointer())
    card=style._cards.get((context.window.as_pointer(),area.as_pointer()))
    if not point or not card:return False
    mx,my=point[0]-region.x,point[1]-region.y
    if not 0<=mx<region.width or not 0<=my<region.height:return False
    for row in card['rows']:
        if row['kind']=='media':
            x,y,w,h=style.rectangle(card,row)
            return x<=mx<=x+w and y<=my<=y+h
    return False


class OM_OT_MediaInput(bpy.types.Operator):
    bl_idname='octap_motion.media_input';bl_label='视频 / 照片';bl_options={'INTERNAL','UNDO'}
    filepath:StringProperty(subtype='FILE_PATH',options={'SKIP_SAVE'})
    directory:StringProperty(subtype='DIR_PATH',options={'SKIP_SAVE'})
    files:CollectionProperty(type=bpy.types.OperatorFileListElement,options={'SKIP_SAVE'})
    filter_glob:StringProperty(default=';'.join('*'+x for x in sorted(IMAGES|VIDEOS)),options={'HIDDEN'})
    action:EnumProperty(items=[('SELECT','选择',''),('OPEN','打开',''),('CLEAR','清除',''),('RELINK','重新选择原片','')],options={'SKIP_SAVE'})
    def invoke(self,context,event):
        if self.filepath or len(self.files):
            if not drop_target(context,(event.mouse_x,event.mouse_y)):return {'CANCELLED'}
            return self.execute(context)
        if self.action not in {'SELECT','RELINK'}:return self.execute(context)
        self.filepath=bpy.path.abspath(context.scene.octap_motion.video_path)
        context.window_manager.fileselect_add(self);return {'RUNNING_MODAL'}
    def execute(self,context):
        s=context.scene.octap_motion
        if s.busy:return {'CANCELLED'}
        try:
            if self.action=='CLEAR':s.video_path=''
            elif self.action=='OPEN':bpy.ops.wm.path_open(filepath=bpy.path.abspath(s.video_path))
            else:
                path=Path(bpy.path.abspath(self.directory))/self.files[0].name if self.files else Path(bpy.path.abspath(self.filepath))
                if path.suffix.lower() not in IMAGES|VIDEOS or not path.is_file():raise ValueError('请选择有效的视频或照片')
                path=path.resolve()
                from . import previs_resume
                if not (path.suffix.lower() in VIDEOS and previs_resume.reconnect(context.scene,path)):
                    if self.action=='RELINK':
                        self.report({'WARNING'},'所选视频与保存的原片不一致')
                        return {'CANCELLED'}
                    s.video_path=str(path)
            return {'FINISHED'}
        except (OSError,RuntimeError,ValueError):
            record=_records.setdefault(s.id_data.as_pointer(),dict(raw=s.video_path,scene=s.id_data,image=None))
            record['status']='文件不可用，请重新选择'
            from .video_info import _redraw
            _redraw();return {'CANCELLED'}


class OM_FH_Media(bpy.types.FileHandler):
    bl_idname='OM_FH_Media';bl_label='OcTap 视频 / 照片';bl_import_operator='octap_motion.media_input'
    bl_file_extensions=';'.join(sorted(IMAGES|VIDEOS))
    @classmethod
    def poll_drop(cls,context):return drop_target(context)


def clear(_unused=None):
    from . import plate_picker
    plate_picker.clear()
    for record in _records.values():_release(record)
    _records.clear()
    if bpy.app.timers.is_registered(_poll):bpy.app.timers.unregister(_poll)
    if bpy.app.timers.is_registered(refresh):bpy.app.timers.unregister(refresh)


def refresh(_unused=None):
    if _enabled:
        scenes=getattr(bpy.data,'scenes',None)
        if scenes is None:return .1
        for scene in scenes:
            if hasattr(scene,'octap_motion') and scene.octap_motion.video_path:request_preview(scene.octap_motion)


def restore_history(_unused):
    # Undo can replace both the Scene and the generated Image datablock.
    # Rebind the cached thumbnail to the restored scene without decoding the clip again.
    if bpy.app.background:
        return
    cached = {r['raw']: r['output'] for r in _records.values()
              if r.get('output') and not r.get('process') and r['output'].is_file()}
    for key, record in list(_records.items()):
        try:
            scene = record['scene']
            image = record.get('image')
            if (scene.as_pointer() == key and scene.octap_motion.video_path == record['raw']
                    and (image is None or bpy.data.images.get(image.name) == image)):
                continue
        except ReferenceError:
            pass
        _release(record)
        _records.pop(key)
    for scene in bpy.data.scenes:
        path = scene.octap_motion.video_path
        key = scene.as_pointer()
        if not path or key in _records:
            continue
        output = cached.get(path)
        if output:
            try:
                image = bpy.data.images.load(str(output),check_existing=False)
                image.name = 'OcTap Media Preview'
                _records[key] = dict(scene=scene,raw=path,output=output,image=image,status='')
                continue
            except (OSError,RuntimeError):
                pass
        request_preview(scene.octap_motion)


def _scoped_poll(previous):
    def scoped(cls,context):return False if drop_target(context) else previous(context)
    return classmethod(scoped)


def register():
    from .plate_picker import OM_OT_PickSourcePlate
    global _enabled
    _enabled=True
    for cls in (OM_OT_MediaInput,OM_FH_Media,OM_OT_PickSourcePlate):bpy.utils.register_class(cls)
    # Only the source rectangle suppresses Blender's competing image import
    # choices. The viewport and every other add-on keep their existing handlers.
    for name in ('VIEW3D_FH_empty_image','VIEW3D_FH_camera_background_image'):
        cls=getattr(bpy.types,name,None)
        if cls is None:continue
        original=cls.__dict__['poll_drop'];previous=cls.poll_drop
        bpy.utils.unregister_class(cls)
        try:
            cls.poll_drop=_scoped_poll(previous);bpy.utils.register_class(cls)
        except Exception:
            cls.poll_drop=original;bpy.utils.register_class(cls);raise
        _patched.append((cls,original,cls.__dict__['poll_drop']))
    for name,callback in [('load_pre',clear),('quit_pre',clear),('load_post',refresh),
                          ('undo_post',restore_history),('redo_post',restore_history)]:
        handlers=getattr(bpy.app.handlers,name,None)
        if handlers is not None:bpy.app.handlers.persistent(callback);handlers.append(callback)
    if refresh() is not None and not bpy.app.timers.is_registered(refresh):
        bpy.app.timers.register(refresh,first_interval=.1)


def unregister():
    from .plate_picker import OM_OT_PickSourcePlate
    global _enabled
    _enabled=False;clear()
    for name,callback in [('load_pre',clear),('quit_pre',clear),('load_post',refresh),
                          ('undo_post',restore_history),('redo_post',restore_history)]:
        handlers=getattr(bpy.app.handlers,name,None)
        if handlers is not None and callback in handlers:handlers.remove(callback)
    while _patched:
        cls,original,ours=_patched.pop()
        if cls.__dict__.get('poll_drop') is ours:
            bpy.utils.unregister_class(cls);cls.poll_drop=original;bpy.utils.register_class(cls)
    for cls in (OM_OT_PickSourcePlate,OM_FH_Media,OM_OT_MediaInput):bpy.utils.unregister_class(cls)


if __name__=='__main__':
    import sys
    import bpy.utils.previews
    path,output=sys.argv[sys.argv.index('--')+1:]
    previews=bpy.utils.previews.new()
    thumb=previews.load('source',path,'MOVIE' if Path(path).suffix.lower() in VIDEOS else 'IMAGE',force_reload=True)
    width,height=thumb.image_size
    if not width or not height:raise ValueError('No media thumbnail')
    image=bpy.data.images.new('Source thumbnail',width,height,alpha=True)
    image.pixels.foreach_set(thumb.image_pixels_float[:]);image.filepath_raw=output;image.file_format='PNG';image.save()
    bpy.utils.previews.remove(previews)
