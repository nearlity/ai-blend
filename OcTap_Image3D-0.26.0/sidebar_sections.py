"""Shared sidebar sections. Actions use the existing operators and RNA state."""
import bpy
from bpy.props import EnumProperty, FloatProperty, StringProperty


def unified(context):
    from . import generation_canvas
    return not bpy.app.background and not generation_canvas._failed


def draw_remove(layout,context):
    parts=__package__.split('.')
    if len(parts)==3 and parts[0]=='bl_ext':
        for index,repo in enumerate(context.preferences.extensions.repos):
            if repo.module==parts[1]:
                row=layout.row();row.operator_context='INVOKE_DEFAULT'
                row.operator('isb.remove_addon',text='卸载插件',icon='X')
                return


class ISB_OT_remove_addon(bpy.types.Operator):
    bl_idname='isb.remove_addon'
    bl_label='卸载插件'
    bl_description='卸载插件，保留 AI 模型和任务数据'
    bl_options={'INTERNAL'}
    @classmethod
    def poll(cls,context):
        from .settings_page import busy
        return not busy()
    def invoke(self,context,event):
        return context.window_manager.invoke_confirm(self,event,title='卸载 OcTap Image3D？',
            message='AI 模型和任务数据将保留。',confirm_text='卸载插件')
    def execute(self,context):
        parts=__package__.split('.')
        if len(parts)!=3 or parts[0]!='bl_ext':return {'CANCELLED'}
        repo=next((r for r in context.preferences.extensions.repos if r.module==parts[1]),None)
        if repo is None:return {'CANCELLED'}
        directory=repo.directory;package=parts[2]
        # Finish this operator before Blender unregisters the owning extension.
        def uninstall():
            bpy.ops.extensions.package_uninstall('EXEC_DEFAULT',repo_directory=directory,pkg_id=package)
            return None
        bpy.app.timers.register(uninstall,first_interval=.1)
        return {'FINISHED'}


class Rows:
    def __init__(self, rows, width, y):
        self.rows, self.w, self.y = rows, width-24, y

    def add(self, key, text, height=27, **kw):
        self.rows.append(dict(kind='button' if key else 'label', key=key, text=text,
                              rect=(12,self.y,self.w,height), **kw))
        self.y += height+6

    def header(self,key,text,expanded):
        self.rows.append(dict(kind='section',key=key,text=text,rect=(12,self.y,self.w,24),expanded=expanded))
        self.y+=30

    def switch(self,key,text,selected,enabled=True):
        self.rows.append(dict(kind='switch',key=key,text=text,rect=(12,self.y,self.w,27),selected=selected,enabled=enabled))
        self.y+=33

    def group(self, items, height=27, **kw):
        cell=(self.w-8*(len(items)-1))/len(items)
        for i,(key,text,selected) in enumerate(items):
            self.rows.append(dict(kind='button',key=key,text=text,selected=selected,
                                  rect=(12+i*(cell+8),self.y,cell,height),**kw))
        self.y += height+8


def cutout(rows, width, y, context):
    from . import ai_jobs, cutout_controls, cutout_tool
    from .clipboard_ops import image_reference
    from .perspective_retry import available
    prefs=ai_jobs.preferences();settings=cutout_controls.settings(context)
    ref=image_reference(context);obj=context.active_object
    editable=bool(obj and obj.type=='MESH' and obj.isb.managed)
    r=Rows(rows,width,y)
    draft=context.scene.isb_generation
    r.header('toggle:show_cutout_images','IMAGE',draft.show_cutout_images)
    if draft.show_cutout_images:
        if ref:
            r.rows.append(dict(kind='image',key='',text='参考图',rect=(12,r.y,r.w,110),image=ref.data))
            r.y+=116
        r.group([('cut:import','添加图片',False),('cut:paste','粘贴图片',False)])
        r.group([('paste_mode:REFERENCE','参考图',prefs.paste_mode=='REFERENCE'),
                 ('paste_mode:PLANE','图片平面',prefs.paste_mode=='PLANE')],24)
    active=cutout_tool.tool_active(context)
    r.add('cut:start','退出剪出' if active else '剪出 / 调整 · Shift+E',38,primary=True,
          enabled=context.mode=='OBJECT')
    r.add('','自动成形 · F 厚度 · P 透视',20)
    r.add('cut:view','正对图片 · W',enabled=active and cutout_tool.target(context) is not None)
    r.header('toggle:show_cutout_settings','SETTINGS',draft.show_cutout_settings)
    if draft.show_cutout_settings:
        r.add('','深度质量',16)
        r.group([('depth:'+key,label,prefs.ai_depth_quality==key) for key,label,_ in cutout_controls.DEPTH_PRESETS])
        r.add('popup:cutout','选区与轮廓设置')
        r.add('value:edge_length','边长   %.3f'%prefs.edge_length)
        r.group([('cut:perspective','P 透视',settings.perspective),('cut:closure','L 补面',settings.closure)])
        r.group([('cut:upscale2','高清 2×',False),('cut:upscale4','高清 4×',False)],
                enabled=ref is not None and prefs.ai_depth_quality!='FREE')
        r.add('cut:terrain','地形',enabled=ref is not None and prefs.ai_depth_quality!='FREE')
        if ref and ref.get('isb_original_image'):r.add('cut:restore','恢复原图')
        if available(context):r.add('cut:retry','补算深度后重试')
    return r.y


def common(rows,width,y,context):
    from . import ai_jobs, asset_ops
    from .panel import STATES,TITLES
    from .adapters.materials import shape_material_controls,shape_material
    draft=context.scene.isb_generation;obj=context.active_object
    r=Rows(rows,width,y+8)
    appearance=[job for job in ai_jobs.JOBS if job.get('operation')=='asset_appearance' and job['status'] not in ai_jobs.TERMINAL]
    from .generation_draft import ACTIVE
    for job in [j for j in appearance if j.get('generation_intent_id') not in ACTIVE][:1]:
        r.add('','Paint' if job['params'].get('method')=='PAINT' else '处理贴图',22)
        r.add('',job.get('detail',STATES[job['status']])[:30],22)
        if job['status']=='READY_TO_IMPORT':
            r.add('appearanceapply:'+job['job_id'],'应用贴图',primary=True)
        if job['status']!='CANCELLING':r.add('jobcancel:'+job['job_id'],'取消任务')
    if obj and obj.type=='MESH' and obj.isb.managed:
        generated=obj.isb.geometry_type=='GENERATED'
        if not generated:r.add('','当前物体 · '+obj.name,23)
        if obj.isb.geometry_type!='GENERATED':r.add('popup:object','形状 / 厚度 · F')
        preserve,normal,bsdf=shape_material_controls(shape_material(obj))
        if generated:
            # Enhance/repaint are direct actions in the ENHANCE section.
            r.add('popup:material','材质设置')
        elif preserve is not None:
            r.add('toggle:show_material',('▾ ' if draft.show_material else '▸ ')+'MATERIAL')
            if draft.show_material:
                enabled=not obj.library and not obj.override_library
                if obj.get('isb_generated_version')==2:
                    r.group([('appearance:COLOR','重投颜色',False),('appearance:PAINT','Paint',False)],enabled=enabled and not appearance)
                r.group([('material:ORIGINAL','原色',obj.isb.shape_preserve_color>=.999),
                         ('material:LIT','受光',obj.isb.shape_preserve_color<.999)],enabled=enabled)
                r.add('popup:color','颜色',swatch=tuple(obj.isb.shape_color_tint),enabled=enabled)
                for key,label in [('shape_preserve_color','保留原色'),('shape_normal_strength','法线'),
                                  ('shape_roughness','粗糙度'),('shape_metallic','金属度')]:
                    if key=='shape_normal_strength' and normal is None:continue
                    if key in {'shape_roughness','shape_metallic'} and bsdf is None:continue
                    value=getattr(obj.isb,key)
                    r.add('value:'+key,label+'   %.3f'%value,factor=value,enabled=enabled)
                r.group([('display:MATERIAL','材质预览',context.space_data.shading.type=='MATERIAL'),
                         ('display:SOLID','白模',context.space_data.shading.type=='SOLID')])
                if obj.isb.geometry_type=='BODY':r.add('cut:refine','精细贴图',enabled=enabled)
                r.group([('popup:material','贴图 / 高级',False),('material:RESET','重置',False)],enabled=enabled)
    jobs=[job for job in ai_jobs.JOBS if asset_ops.recoverable(job)]
    if jobs:
        r.add('toggle:show_history',('▾ ' if draft.show_history else '▸ ')+'历史结果 · 最近 %d 条'%min(5,len(jobs)))
        if draft.show_history:
            for job in jobs[-5:]:
                r.add('',job['job_id'][:8],17)
                r.group([('history:'+job['job_id'],'导入结果',False),('instance:'+job['job_id'],'新建实例',False)])
    pending=[j for j in ai_jobs.JOBS if not j.get('hidden') and not j.get('speculative') and j['status'] not in ai_jobs.TERMINAL
             and j.get('operation')!='asset_appearance'
             and not (draft.sidebar_mode=='GENERATE' and j['job_id']==draft.job_id)]
    for job in pending[:1]:
        r.add('',TITLES.get(job['operation'],job['operation'])+' · '+STATES[job['status']],22)
        if job['status']!='CANCELLING':r.add('jobcancel:'+job['job_id'],'取消任务')
    return r.y+8


def activate(context,key):
    from . import ai_jobs,cutout_controls,cutout_tool
    draft=context.scene.isb_generation;prefs=ai_jobs.preferences()
    prefix,_,value=key.partition(':')
    if prefix=='mode':draft.sidebar_mode=value
    elif prefix=='toggle':setattr(draft,value,not getattr(draft,value))
    elif prefix=='paste_mode':prefs.paste_mode=value
    elif prefix=='depth':cutout_controls.apply_quality(prefs,next(p for p in cutout_controls.DEPTH_PRESETS if p[0]==value))
    elif prefix=='popup':bpy.ops.isb.sidebar_details('INVOKE_DEFAULT',section=value)
    elif prefix=='value':bpy.ops.isb.sidebar_value('INVOKE_DEFAULT',field=value)
    elif prefix=='material':bpy.ops.isb.shape_material_mode(mode=value)
    elif prefix=='display':bpy.ops.isb.generated_display(mode=value)
    elif prefix=='appearance':bpy.ops.isb.asset_appearance('INVOKE_DEFAULT' if value=='PAINT' else 'EXEC_DEFAULT',mode=value)
    elif key=='texture:generate':bpy.ops.isb.generate_texture('EXEC_DEFAULT')
    elif key=='refine:detail':bpy.ops.isb.refine_detail('EXEC_DEFAULT')
    elif prefix=='appearanceapply':bpy.ops.isb.apply_appearance(job_id=value)
    elif prefix in {'history','instance'}:bpy.ops.isb.import_generated('INVOKE_DEFAULT',job_id=value,new_instance=prefix=='instance')
    elif prefix=='retry':bpy.ops.isb.retry_generated(job_id=value)
    elif prefix=='jobcancel':bpy.ops.isb.cancel_job(job_id=value)
    elif prefix=='tools':
        op={'install':bpy.ops.isb.ai_install_wizard,'settings':bpy.ops.isb.open_settings,
            'check':bpy.ops.isb.self_check,'diagnostic':bpy.ops.isb.export_diagnostic,'clean':bpy.ops.isb.clean_plugin_data}[value]
        op('INVOKE_DEFAULT')
    elif prefix=='cut':
        region=next(r for r in context.area.regions if r.type=='WINDOW')
        with context.temp_override(region=region):
            if value=='start':
                if cutout_tool.tool_active(context):bpy.ops.wm.tool_set_by_id(name='builtin.select_box')
                else:cutout_tool.activate_tool(context)
            elif value=='import':bpy.ops.isb.sidebar_import('INVOKE_DEFAULT')
            elif value=='paste':bpy.ops.isb.paste_image('EXEC_DEFAULT')
            elif value=='view':bpy.ops.isb.cutout_view('EXEC_DEFAULT')
            elif value in {'perspective','closure'}:
                state=cutout_controls.settings(context);setattr(state,value,not getattr(state,value))
            elif value=='restore':bpy.ops.isb.restore_reference()
            elif value=='retry':bpy.ops.isb.retry_perspective_depth()
            elif value=='refine':bpy.ops.isb.refine_body_texture()
            else:
                from .clipboard_ops import image_reference
                ref=image_reference(context)
                if ref is None:return True
                if value=='terrain':bpy.ops.isb.terrain('INVOKE_DEFAULT',reference_name=ref.name)
                elif value.startswith('upscale'):
                    bpy.ops.isb.reference_ai('INVOKE_DEFAULT',reference_name=ref.name,operation='upscale',upscale_scale=int(value[-1]),path_uv='[]')
    else:return False
    return True


class ISB_OT_sidebar_value(bpy.types.Operator):
    bl_idname='isb.sidebar_value'
    bl_label='调整数值'
    bl_options={'UNDO','INTERNAL'}
    field:StringProperty()
    value:FloatProperty(name='数值',min=0,max=1,precision=3)

    def invoke(self,context,event):
        from . import ai_jobs
        self._obj=context.active_object
        target=ai_jobs.preferences() if self.field=='edge_length' else self._obj.isb
        self.value=getattr(target,self.field)
        return context.window_manager.invoke_props_dialog(self,width=240)

    def draw(self,context):
        labels={'edge_length':'边长','shape_preserve_color':'保留原色','shape_normal_strength':'法线',
                'shape_roughness':'粗糙度','shape_metallic':'金属度'}
        self.layout.prop(self,'value',text=labels[self.field],slider=True)

    def execute(self,context):
        from . import ai_jobs
        if self.field=='edge_length':target=ai_jobs.preferences()
        elif getattr(self,'_obj',None) and self._obj==context.active_object and not self._obj.library and not self._obj.override_library:target=self._obj.isb
        else:return {'CANCELLED'}
        setattr(target,self.field,self.value)
        return {'FINISHED'}


class ISB_OT_sidebar_details(bpy.types.Operator):
    bl_idname='isb.sidebar_details'
    bl_label='OcTap Image3D'
    section:EnumProperty(items=[(x,x,'') for x in ('generation','cutout','object','material','color','jobs')])

    def invoke(self,context,event):
        return context.window_manager.invoke_popup(self,width=320)

    def execute(self,context):return {'FINISHED'}

    def draw(self,context):
        from . import panel,ai_jobs,cutout_controls,appearance_ui,perspective_ops
        layout=self.layout;obj=context.active_object
        if self.section=='generation':
            draft=context.scene.isb_generation
            layout.label(text='生成 · 高级')
            layout.prop(draft,'shape_strength',slider=True);layout.prop(draft,'remove_background')
            if draft.engine=='TRIPOSR':layout.prop(draft,'align_pose')
        elif self.section=='cutout':
            state=cutout_controls.settings(context);prefs=ai_jobs.preferences()
            layout.label(text='自动成形')
            layout.prop(state,'drawing_mode')
            for field in ('fine_outline','alpha_threshold'):layout.prop(prefs,field)
        elif self.section=='jobs':panel.ISB_PT_ai.draw(self,context)
        elif obj and obj.type=='MESH' and obj.isb.managed:
            if self.section=='color':layout.prop(obj.isb,'shape_color_tint',text='颜色')
            elif self.section=='material':panel.draw_shape_material(layout,obj)
            elif self.section=='object':
                cls={'SHAPE':panel.ISB_PT_shape,'BODY':panel.ISB_PT_body,'PERSPECTIVE':perspective_ops.ISB_PT_perspective}.get(obj.isb.geometry_type,panel.ISB_PT_legacy)
                cls.draw(self,context)


class ISB_OT_sidebar_import(bpy.types.Operator):
    bl_idname='isb.sidebar_import'
    bl_label='添加剪出图片'
    bl_options={'UNDO','INTERNAL'}
    filepath:StringProperty(subtype='FILE_PATH',options={'SKIP_SAVE'})
    filter_glob:StringProperty(default='*.png;*.jpg;*.jpeg',options={'HIDDEN'})
    def invoke(self,context,event):
        context.window_manager.fileselect_add(self)
        return {'RUNNING_MODAL'}
    def execute(self,context):
        from .clipboard_ops import paste_payload
        try:
            region=next(r for r in context.area.regions if r.type=='WINDOW')
            with context.temp_override(region=region):paste_payload(context,dict(kind='file',path=self.filepath))
        except Exception as exc:
            self.report({'ERROR'},str(exc));return {'CANCELLED'}
        return {'FINISHED'}


def drop_target(context,event):
    from . import generation_canvas,generation_draft
    if not context.area or context.area.type!='VIEW_3D':return ''
    if not context.region or context.region.type!='UI':return ''
    if context.region.active_panel_category!=generation_canvas.CATEGORY:return ''
    from .settings_page import active
    if active(context):return ''
    draft=context.scene.isb_generation
    if draft.sidebar_mode!='GENERATE' or draft.intent_id in generation_draft.ACTIVE:return ''
    hit=generation_canvas.hit(context,event)
    if hit and hit[3].partition(':')[0] in {'image','paste','remove'}:return hit[3].partition(':')[2]
    return ''


class ISB_OT_drop_slot(bpy.types.Operator):
    bl_idname='isb.drop_slot'
    bl_label='放入 Image3D 图片槽'
    bl_options={'UNDO','INTERNAL'}
    filepath:StringProperty(subtype='FILE_PATH',options={'SKIP_SAVE'})
    view:StringProperty(options={'SKIP_SAVE'})
    def invoke(self,context,event):
        self.view=drop_target(context,event)
        if not self.view:return {'CANCELLED'}
        return self.execute(context)
    def execute(self,context):
        from . import generation_draft
        draft=context.scene.isb_generation
        if self.view not in {'front','left','right','back'} or draft.intent_id in generation_draft.ACTIVE:return {'CANCELLED'}
        try:generation_draft.select_image(context.scene,self.view,bpy.path.abspath(self.filepath))
        except Exception as exc:
            self.report({'ERROR'},str(exc));return {'CANCELLED'}
        context.area.tag_redraw()
        return {'FINISHED'}


class ISB_FH_sidebar_image(bpy.types.FileHandler):
    bl_idname='ISB_FH_sidebar_image'
    bl_label='Image3D image slot'
    bl_import_operator='isb.drop_slot'
    bl_file_extensions='.png;.jpg;.jpeg'
    @classmethod
    def poll_drop(cls,context):
        # The unified card is the sole Image3D drop target.
        return False


CLASSES=(ISB_OT_remove_addon,ISB_OT_sidebar_value,ISB_OT_sidebar_details,ISB_OT_sidebar_import,ISB_OT_drop_slot,ISB_FH_sidebar_image)
