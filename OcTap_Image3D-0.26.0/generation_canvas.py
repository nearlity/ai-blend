"""A scoped sidebar card with native operators and RNA settings underneath."""
import math
import time
import bpy
import gpu
from bpy.props import EnumProperty, IntProperty
from . import generation_widgets as paint

CATEGORY='OcTap Image3D'
_handler=None
_windows=set()
_pending=set()
_cards={}
_epoch=0
_failed=False


def _animate():
    from .generation_draft import ACTIVE
    from . import settings_page
    if ACTIVE or settings_page.busy():
        for window in bpy.context.window_manager.windows:
            for area in window.screen.areas:
                if area.type=='VIEW_3D' and area.spaces.active.show_region_ui:area.tag_redraw()
    return .2


def specification(draft, width, running=False, install='', gpu_off=False, context=None):
    """Logical top-down rectangles also define the exact clickable areas."""
    from . import settings_page
    if context and settings_page.active(context): return settings_page.specification(context,width)
    rows=[]; y=10; x=12; w=width-24
    def add(kind,key,text,height,**kw):
        nonlocal y
        rows.append(dict(kind=kind,key=key,text=text,rect=(x,y,w,height),**kw));y+=height+6
    def choices(key,items,value):
        nonlocal y
        cell=(w-8*(len(items)-1))/len(items)
        for i,(choice,text) in enumerate(items):
            rows.append(dict(kind='button',key=key+':'+choice,text=text,rect=(x+i*(cell+8),y,cell,27),selected=choice==value,enabled=not running))
        y+=35
    add('title','','OcTap Image3D',25)
    rows[-1]['rect']=(x,10,w-36,25)
    rows.append(dict(kind='button',key='tools:settings',text='⚙',rect=(x+w-30,10,30,25),enabled=True))
    from . import sidebar_sections
    modes=sidebar_sections.Rows(rows,width,y)
    mode=getattr(draft,'sidebar_mode','GENERATE')
    modes.group([('mode:GENERATE','Generate 3D',mode=='GENERATE'),('mode:CUTOUT','Cutout 3D',mode=='CUTOUT')],30)
    y=modes.y+5
    if mode=='CUTOUT' and context:
        y=sidebar_sections.cutout(rows,width,y,context)
        return rows,sidebar_sections.common(rows,width,y,context)
    add('section','toggle:show_images','IMAGE',24,expanded=draft.show_images)
    if draft.show_images:
        add('image','image:front','Front',min(170,w*.78),view='front',enabled=not running)
        cell=(w-6-(26 if draft.front else 0))/2
        for i,(key,text) in enumerate((('image:front','更换' if draft.front else '添加主图'),('paste:front','粘贴'))):
            rows.append(dict(kind='button',key=key,text=text,rect=(x+i*(cell+6),y,cell,24),enabled=not running))
        if draft.front:rows.append(dict(kind='button',key='remove:front',text='×',rect=(x+w-22,y,22,24),enabled=not running))
        y+=32
        single=draft.engine in {'TRIPOSR','TRELLIS2'}
        visible=[] if single else [v for v in ('left','right','back') if draft.show_empty_views or getattr(draft,v)]
        if visible:
            cell=(w-8*(len(visible)-1))/len(visible)
            for i,v in enumerate(visible):
                xx=x+i*(cell+8);image_height=min(62,cell)
                rows.append(dict(kind='image',key='image:'+v,text=dict(left='Left',right='Right',back='Back')[v],
                    rect=(xx,y,cell,image_height),view=v,enabled=not running))
                rows.append(dict(kind='button',key=('remove:' if getattr(draft,v) else 'image:')+v,
                    text='移除' if getattr(draft,v) else '+ 添加',rect=(xx,y+image_height+4,cell,23),enabled=not running))
            y+=min(62,cell)+35
        if not single and len(visible)<3:add('button','views','+ 补充视图',23,enabled=not running)
    if install:add('button','install',install,27,enabled=not running)
    if gpu_off:add('button','gpu','开启 GPU',27,enabled=not running)
    if running:
        add('progress','','',38)
        from .generation_draft import current
        kind=current(context.scene)[1].get('task_kind') if context else None
        add('button','cancel','取消贴图' if kind=='texture' else '取消增强' if kind=='refine' else '取消生成',27,enabled=True)
    else:
        add('button','generate','Generate 3D',38,primary=True,enabled=True)
        if draft.detail:add('label','','',54 if len(draft.detail)>28 else 24,status=True)
    # Visibility controls only: opening a tool never queues inference.
    add('switch','toggle:show_refine','模型细化',27,selected=draft.show_refine,enabled=True)
    add('switch','toggle:show_texture_tools','增强贴图',27,selected=draft.show_texture_tools,enabled=True)
    y+=5
    add('section','toggle:show_settings','生成设置',24,expanded=draft.show_settings)
    if draft.show_settings:
        add('label','','引擎',16)
        choices('engine',[('TRELLIS2','TRELLIS.2'),('HUNYUAN','Hunyuan'),('PIXAL','Pixal3D')],draft.engine)
        add('label','','质量',16)
        choices('quality',[('FAST','快速'),('HIGH','高'),('ULTRA','超高')],draft.quality)
        add('button','faces','面数   {:,}'.format(draft.max_faces),29,enabled=not running,
            factor=min(1,draft.max_faces/2000000))
        add('label','','贴图',16)
        choices('texture',[('ON','On'),('OFF','Off')],'ON' if draft.texture else 'OFF')
        if draft.texture:
            choices('resolution',[('1024','1K'),('2048','2K'),('4096','4K')],draft.texture_resolution)
        add('label','','贴图绘制',16)
        choices('paint_family',[('HUNYUAN','Hunyuan'),('PIXAL','Pixal3D')],draft.paint_family)
        if draft.paint_family=='HUNYUAN':
            choices('paint_engine',[('HUNYUAN20','快速'),('HUNYUAN21','高')],draft.paint_engine)
        add('button','seed','种子   '+str(draft.seed),27,enabled=not running)
    if context and context.active_object and context.active_object.get('isb_generated_version')==2:
        add('button','texture:generate','重新绘制贴图',29,enabled=not running)
        undo=_undo(context.active_object,'Paint')
        if undo:add('button','undo:'+undo,'恢复上一贴图',27,enabled=not running)
    if context:y=enhance_section(rows,width,y,context,draft,running)
    if context:y=sidebar_sections.common(rows,width,y,context)
    return rows,y+6


def _undo(obj,prefix):
    """The snapshot just before the current version, if it was made by `prefix`."""
    from . import texture_history
    versions=list(obj.get(texture_history.KEY,{}).items()) if obj else []
    keys=[k for k,_ in versions];current=obj.get('isb_texture_current') if obj else None
    if current not in keys or keys.index(current)==0:return None
    if not dict(versions)[current]['label'].startswith(prefix):return None
    return keys[keys.index(current)-1]


def enhance_section(rows,width,y,context,draft,running):
    """Direct actions on the selected generated model; no nested switches."""
    from . import sidebar_sections
    from .generation_draft import ACTIVE
    from . import ai_jobs
    obj=context.active_object
    generated=bool(obj and obj.type=='MESH' and obj.get('isb_generated_version')==2)
    busy=running or bool(ACTIVE) or any(j.get('operation') in ('asset_appearance','asset_refine')
                                        and j['status'] not in ai_jobs.TERMINAL for j in ai_jobs.JOBS)
    enabled=generated and not busy
    r=sidebar_sections.Rows(rows,width,y)
    if (draft.show_texture_tools or draft.show_refine) and not generated:
        r.add('','选中生成的模型后可处理',18)
    if draft.show_texture_tools:
        r.add('','增强贴图',16)
        r.group([('flux_quality:FAST','快速',draft.flux_quality=='FAST'),('flux_quality:HIGH','高',draft.flux_quality=='HIGH')],enabled=not busy)
        r.add('flux:enhance','增强贴图',enabled=enabled)
        undo=_undo(obj,'FLUX') if generated else None
        if undo:r.add('undo:'+undo,'恢复上一贴图',enabled=not busy)
    if draft.show_refine:
        r.add('','模型细化 · Hi3D',16)
        r.group([('refine_mode:SHAPE','仅模型',draft.refine_mode=='SHAPE'),
                 ('refine_mode:REPAINT','同时重绘贴图',draft.refine_mode=='REPAINT')],enabled=not busy)
        r.group([('refine_quality:'+v,label,draft.refine_quality==v) for v,label in
                 [('512','快速'),('1024','高'),('1536','超高')]],enabled=not busy)
        r.add('refine:detail','细化模型',enabled=enabled)
        undo=_undo(obj,'Hi3D') if generated else None
        if undo:r.add('undo:'+undo,'恢复上一模型',enabled=not busy)
    return r.y+5


def model(context):
    from . import generation_ui, generation_draft
    draft=context.scene.isb_generation
    from . import settings_page
    if settings_page.active(context): return draft,False,'',False
    if draft.sidebar_mode=='CUTOUT':return draft,False,'',False
    install,gpu_off=generation_ui.availability(draft)
    return draft,bool(generation_draft.current(context.scene)[1]),install,gpu_off


def reserve(layout,context):
    global _handler
    if bpy.app.background or _failed or context.region.type!='UI':return False
    if _handler is None:
        _handler=bpy.types.SpaceView3D.draw_handler_add(draw,(),'UI','POST_PIXEL')
        if not bpy.app.timers.is_registered(_animate):bpy.app.timers.register(_animate,first_interval=.2)
    draft,running,install,gpu_off=model(context)
    scale=context.preferences.system.ui_scale
    # UI panel units are 20px before UI scale and region zoom.
    view=context.region.view2d
    width=(view.region_to_view(context.region.width,0)[0]-view.region_to_view(0,0)[0])/scale-26
    _,height=specification(draft,width,running,install,gpu_off,context=context)
    col=layout.column(align=True)
    for _ in range(math.ceil(height/20)):col.label(text='')
    key=context.window.as_pointer()
    if key not in _windows and key not in _pending:
        _pending.add(key);window=context.window;area=context.area;epoch=_epoch
        def start():
            _pending.discard(key)
            if epoch!=_epoch:return None
            try:
                if area in list(window.screen.areas):
                    with bpy.context.temp_override(window=window,area=area):bpy.ops.isb.generation_events('INVOKE_DEFAULT')
            except ReferenceError:pass
            return None
        bpy.app.timers.register(start,first_interval=.01)
    return True


def draw():
    global _failed
    context=bpy.context;region=context.region
    if region.type!='UI' or region.active_panel_category!=CATEGORY:return
    if not hasattr(context.scene,'isb_generation'):return
    if context.scene.isb_generation.sidebar_mode != 'CUTOUT':return
    key=(context.window.as_pointer(),context.area.as_pointer())
    try:
        draft,running,install,gpu_off=model(context)
        view=region.view2d
        zoom=(view.view_to_region(0,0,clip=False)[1]-view.view_to_region(0,-100,clip=False)[1])/100
        scale=context.preferences.system.ui_scale*zoom
        width=region.width/scale-26
        rows,height=specification(draft,width,running,install,gpu_off,context=context)
        top=view.view_to_region(0,0,clip=False)[1]-6*scale
        left=7*scale
        state=_cards.get(key,{})
        card=dict(rows=rows,scale=scale,top=top,left=left,region=region,hover=state.get('hover',''),press=state.get('press',''))
        _cards[key]=card
        gpu.state.blend_set('ALPHA')
        paint.rounded((left,top-height*scale,width*scale,height*scale),(.10,.11,.12,1.),radius=9*scale)
        for row in rows:
            x,y,w,h=row['rect'];rect=(left+x*scale,top-(y+h)*scale,w*scale,h*scale)
            text=row['text'];kind=row['kind']
            if kind=='button':
                paint.button(rect,text,scale,selected=row.get('selected',False),primary=row.get('primary',False),
                    hover=card['hover']==row['key'],pressed=card['press']==row['key'],enabled=row.get('enabled',True))
                if row['key']=='faces':
                    rx,ry,rw,rh=rect
                    paint.rounded((rx+3*scale,ry+2*scale,(rw-6*scale)*draft.max_faces/2000000,2*scale),paint.ORANGE,radius=scale)
                if row.get('factor',0)>0:
                    rx,ry,rw,rh=rect
                    paint.rounded((rx+3*scale,ry+2*scale,(rw-6*scale)*min(1,row['factor']),2*scale),paint.ORANGE,radius=scale)
                if 'swatch' in row:
                    rx,ry,rw,rh=rect
                    paint.rounded((rx+9*scale,ry+6*scale,20*scale,rh-12*scale),(*row['swatch'],1.),radius=3*scale)
            elif kind=='switch':
                paint.switch(rect,text,scale,selected=row.get('selected',False),
                             hover=card['hover']==row['key'],enabled=row.get('enabled',True))
            elif kind=='image':
                paint.rounded(rect,paint.ORANGE if row.get('view')=='front' else (.28,.30,.32,1.),radius=5*scale)
                rx,ry,rw,rh=rect;inner=(rx+scale,ry+scale,rw-2*scale,rh-2*scale)
                paint.rounded(inner,(.075,.083,.09,1.),radius=4*scale)
                image=row.get('image')
                if 'view' in row:image=getattr(draft,row['view']+'_preview') if getattr(draft,row['view']) else None
                if image:paint.picture(image,(rx+5*scale,ry+18*scale,rw-10*scale,rh-23*scale))
                else:paint.empty_slot((rx+7*scale,ry+20*scale,rw-14*scale,rh-27*scale),scale)
                paint.label(text,(rx,ry,rw,18*scale),9*scale,paint.MUTED,True)
            elif kind=='settings_progress':
                paint.progress(rect,text,scale,row.get('fraction'),time.monotonic())
            elif kind=='section':
                paint.section(rect,text,scale,expanded=row['expanded'],hover=card['hover']==row['key'])
            elif kind in {'progress','elapsed'}:
                from . import ai_jobs,generation_draft
                state=generation_draft.current(context.scene)[1]
                job=ai_jobs.find_job(state.get('job_id')) or {}
                started=state.get('started',time.time())
                if kind=='elapsed':
                    paint.label('%d:%02d'%divmod(int(max(0,time.time()-started)),60),rect,10*scale,paint.MUTED,True)
                else:
                    from .generation_progress import fraction as workflow_fraction
                    fraction=workflow_fraction(state,job)
                    elapsed='%d:%02d'%divmod(int(max(0,time.time()-started)),60)
                    detail=job.get('progress',{}).get('metadata',{}).get('detail') or job.get('detail','准备输入')
                    paint.progress(rect,detail,scale,fraction,time.monotonic(),caption='流程 %d%% · %s'%(round(fraction*100),elapsed))
            else:
                if row.get('status'):
                    paint.status(rect,draft.detail,scale)
                else:
                    paint.label(text,rect,(14 if kind=='title' else 11)*scale,
                        paint.ORANGE if kind=='title' else paint.TEXT)
    except Exception:
        # Keep the existing native panel usable on an unsupported GPU driver.
        import traceback
        traceback.print_exc();_failed=True;close();context.area.tag_redraw()
    finally:gpu.state.blend_set('NONE')


def hit(context,event):
    """No event outside the drawn sidebar card is consumed."""
    if context.scene.isb_generation.sidebar_mode != 'CUTOUT':
        return None
    for area in context.window.screen.areas:
        if area.type!='VIEW_3D' or not area.spaces.active.show_region_ui:continue
        card=_cards.get((context.window.as_pointer(),area.as_pointer()))
        if not card:continue
        region=next((r for r in area.regions if r.type=='UI'),None)
        if not region or region.active_panel_category!=CATEGORY:continue
        px,py=event.mouse_x-region.x,event.mouse_y-region.y
        if not (0<=px<region.width and 0<=py<region.height):continue
        x=(px-card['left'])/card['scale'];y=(card['top']-py)/card['scale']
        for row in card['rows']:
            rx,ry,w,h=row['rect']
            if row['key'] and row.get('enabled',True) and rx<=x<=rx+w and ry<=y<=ry+h:
                return area,region,card,row['key']
    return None


def activate(context,key):
    from . import sidebar_sections,settings_page
    if settings_page.activate(context,key):return
    if sidebar_sections.activate(context,key):return
    draft=context.scene.isb_generation
    prefix,_,value=key.partition(':')
    if prefix in {'image','paste','remove'}:
        return bpy.ops.isb.generation_image('INVOKE_DEFAULT',view=value,action=dict(image='FILE',paste='PASTE',remove='REMOVE')[prefix])
    if prefix in {'engine','quality','texture','texture_method','resolution','paint_engine','paint_family','refine_quality','refine_mode','flux_quality'}:
        setattr(draft,dict(texture='texture_mode',resolution='texture_resolution').get(prefix,prefix),value)
    elif key=='flux:enhance':
        bpy.ops.isb.enhance_flux()
    elif key=='generate':bpy.ops.isb.generate_images()
    elif prefix=='undo':bpy.ops.isb.restore_texture(revision=value)
    elif key=='cancel':bpy.ops.isb.cancel_generation()
    elif key=='install':settings_page.navigate(context,'install')
    elif key=='gpu':
        from . import ai_jobs
        ai_jobs.preferences().ai_use_gpu=True
    elif key=='views':draft.show_empty_views=True
    elif key in {'faces','seed'}:bpy.ops.isb.generation_number('INVOKE_DEFAULT',field=key)


class ISB_OT_generation_number(bpy.types.Operator):
    bl_idname='isb.generation_number'
    bl_label='设置'
    field:EnumProperty(items=[('faces','目标面数',''),('seed','种子','')])
    faces:IntProperty(name='目标面数',min=1000,max=2000000,default=100000)
    seed:IntProperty(name='种子',min=0,default=12345)
    def invoke(self,context,event):
        draft=context.scene.isb_generation;self.faces=draft.max_faces;self.seed=draft.seed
        return context.window_manager.invoke_props_dialog(self,width=230)
    def draw(self,context):self.layout.prop(self,self.field,slider=self.field=='faces')
    def execute(self,context):
        setattr(context.scene.isb_generation,'max_faces' if self.field=='faces' else 'seed',getattr(self,self.field))
        return {'FINISHED'}


class ISB_OT_generation_events(bpy.types.Operator):
    bl_idname='isb.generation_events'
    bl_label='OcTap Image3D Sidebar'
    bl_options={'INTERNAL'}
    def invoke(self,context,event):
        self.key=context.window.as_pointer();self.epoch=_epoch
        if self.key in _windows:return {'CANCELLED'}
        _windows.add(self.key);self.pressed=None;self.dragging=False;self.number_edit=False
        context.window_manager.modal_handler_add(self)
        return {'RUNNING_MODAL'}
    def modal(self,context,event):
        if self.epoch!=_epoch:
            return {'CANCELLED'}
        if self.number_edit:
            draft=context.scene.isb_generation
            from .generation_ui import set_refine_target
            obj=context.active_object
            if not obj or obj.isb.object_uuid!=self.edit_object_uuid:
                draft.refine_face_input='';self.number_edit=False
                return {'PASS_THROUGH'}
            if event.value=='PRESS':
                if event.type in {'RET','NUMPAD_ENTER','TAB','ESC'}:
                    if event.type!='ESC' and draft.refine_face_input:
                        set_refine_target(draft,obj,int(draft.refine_face_input))
                    draft.refine_face_input='';self.number_edit=False
                    if context.area:context.area.tag_redraw()
                    return {'RUNNING_MODAL'}
                if event.type=='BACK_SPACE':
                    draft.refine_face_input='' if self.number_replace else draft.refine_face_input[:-1]
                    self.number_replace=False
                elif event.unicode and event.unicode.isascii() and event.unicode.isdigit():
                    draft.refine_face_input=(( '' if self.number_replace else draft.refine_face_input)+event.unicode)[-7:]
                    self.number_replace=False
                elif event.type=='LEFTMOUSE':
                    if draft.refine_face_input:set_refine_target(draft,obj,int(draft.refine_face_input))
                    draft.refine_face_input='';self.number_edit=False
                if context.area:context.area.tag_redraw()
            if self.number_edit:return {'RUNNING_MODAL'}
        if self.pressed and event.type=='ESC':
            if self.dragging:
                if self.pressed[1]=='refine_faces':
                    from .generation_ui import set_refine_target
                    obj=context.active_object
                    if obj and obj.isb.object_uuid==self.edit_object_uuid:set_refine_target(context.scene.isb_generation,obj,self.original_faces)
                else:context.scene.isb_generation.max_faces=self.original_faces
            self.pressed=None;self.dragging=False
            for (window,_),card in _cards.items():
                if window==self.key:card['press']=''
            if context.area:context.area.tag_redraw()
            return {'RUNNING_MODAL'}
        if event.type not in {'MOUSEMOVE','LEFTMOUSE','RIGHTMOUSE'}:return {'PASS_THROUGH'}
        target=hit(context,event)
        for (window,area),card in _cards.items():
            if window==self.key:
                hover=target[3] if target and card is target[2] else ''
                if card['hover']!=hover:
                    card['hover']=hover
                    try:card['region'].tag_redraw()
                    except ReferenceError:pass
        if event.type=='RIGHTMOUSE' and target:
            prefix,_,view=target[3].partition(':')
            if prefix in {'image','remove','paste'}:
                if event.value=='PRESS':
                    with context.temp_override(area=target[0],region=target[1]):
                        bpy.ops.isb.generation_image('INVOKE_DEFAULT',view=view,action='PASTE')
                    target[0].tag_redraw()
                return {'RUNNING_MODAL'}
        if event.type=='MOUSEMOVE' and self.pressed and self.pressed[1] in {'faces','refine_faces'}:
            dx=event.mouse_x-self.start_x
            if abs(dx)>3:self.dragging=True
            if self.dragging:
                value=max(1000,min(2000000,round((self.original_faces+dx*2000000/self.face_width)/1000)*1000))
                if self.pressed[1]=='refine_faces':
                    from .generation_ui import set_refine_target
                    obj=context.active_object
                    if obj and obj.isb.object_uuid==self.edit_object_uuid:set_refine_target(context.scene.isb_generation,obj,value)
                else:context.scene.isb_generation.max_faces=value
                if context.area:context.area.tag_redraw()
                return {'RUNNING_MODAL'}
        if event.type=='LEFTMOUSE' and event.value=='PRESS' and target:
            area,region,card,key=target;self.pressed=(area.as_pointer(),key);card['press']=key;area.tag_redraw()
            self.dragging=False;self.start_x=event.mouse_x
            draft=context.scene.isb_generation
            if key=='refine_faces':
                from .generation_ui import refine_target
                obj=context.active_object;self.edit_object_uuid=obj.isb.object_uuid
                self.original_faces=refine_target(draft,obj)
            else:self.original_faces=draft.max_faces
            self.face_width=next((r['rect'][2]*card['scale'] for r in card['rows'] if r['key']==key),1)
            return {'RUNNING_MODAL'}
        if event.type=='LEFTMOUSE' and event.value=='RELEASE' and self.pressed:
            pressed=self.pressed;self.pressed=None
            for (window,_),card in _cards.items():
                if window==self.key:card['press']=''
            if not self.dragging and target and pressed==(target[0].as_pointer(),target[3]):
                try:
                    if target[3]=='refine_faces':
                        self.number_edit=True;self.number_replace=True
                        context.scene.isb_generation.refine_face_input=str(self.original_faces)
                    else:
                        with context.temp_override(area=target[0],region=target[1]):activate(context,target[3])
                        target[0].tag_redraw()
                except Exception as exc:
                    self.report({'WARNING'},str(exc))
            self.dragging=False
            if context.area:context.area.tag_redraw()
            return {'RUNNING_MODAL'}
        return {'PASS_THROUGH'}


def close():
    global _handler,_epoch
    _epoch+=1
    if bpy.app.timers.is_registered(_animate):bpy.app.timers.unregister(_animate)
    if _handler is not None:bpy.types.SpaceView3D.draw_handler_remove(_handler,'UI');_handler=None
    _cards.clear();_windows.clear();_pending.clear()
    from . import settings_page
    settings_page.clear()


from . import sidebar_sections,settings_page
CLASSES=sidebar_sections.CLASSES+settings_page.CLASSES+(ISB_OT_generation_number,ISB_OT_generation_events)
