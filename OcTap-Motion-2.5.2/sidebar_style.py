"""Complete scoped sidebar, using existing Motion operators and RNA settings."""
import math
import bpy
import blf
import gpu
from bpy.props import BoolProperty, EnumProperty, StringProperty
from . import sidebar_widgets as paint, sidebar_layout as widgets
from .sidebar_text import Editor, lines

CATEGORY='OcTap Motion'
_handler=None
_windows=set();_pending=set();_cards={};_editing={};_popup={};_scrolls={};_searches={}
_epoch=0;_failed=False;_pointer={}


def specification(state,width,context=None):
    width=max(180,width)
    rows=[dict(key='',text='OcTap  Motion',rect=(42,8,width-54,28),kind='title'),
          dict(key='',rect=(12,44,width-24,30),kind='navigation')]
    choices=[('VIDEO','生成'),('LIBRARY','动作库'),('BINDING','绑定'),('SETTINGS','设置')]
    current='SETTINGS' if state.sidebar_settings else state.source_mode
    cell=(width-28)/4
    for i,(key,text) in enumerate(choices):
        rows.append(dict(key='source_mode:'+key,text=text,rect=(14+i*cell,46,cell,26),kind='button',selected=current==key))
    height=82
    if context:
        layout=widgets.Layout(context=context)
        if current=='SETTINGS':
            from . import preferences
            preferences.draw_settings(layout,context,preferences.settings(context))
        else:
            from .ui import draw_main_content
            draw_main_content(layout,context)
        widgets.arrange(layout,12,height+6,width-24,rows)
        height+=widgets.height(layout)+18
        for index,row in enumerate(rows):
            if 'key' not in row:
                kind=row['kind']
                if kind in {'text','property','choice','slider','media'}:
                    row['key']=f"field:{row['data'].as_pointer()}:{row['prop']}:{row.get('value','')}"
                    if kind=='slider':row['key']+=':slider'
                elif kind in {'operator','menu'}:row['key']=f"control:{index}:{row.get('operator',row.get('menu',''))}"
                else:row['key']=''
                row['enabled']=widgets.enabled(row)
    return rows,height


def _card_geometry(region,ui_scale):
    # Blender's category tabs scale with the interface, independently of panel zoom.
    view=region.view2d
    zoom=(view.view_to_region(0,0,clip=False)[1]-view.view_to_region(0,-100,clip=False)[1])/100
    zoom=max(.01,zoom)
    left=3*ui_scale
    usable=max(1.,region.width-left-32*ui_scale)
    scale=min(ui_scale*zoom,usable/180)
    return left,scale,usable/scale,scale/(ui_scale*zoom)


def reserve(layout,context):
    global _handler,_failed
    if bpy.app.background or _failed or context.region.type!='UI':return False
    try:
        if _handler is None:_handler=bpy.types.SpaceView3D.draw_handler_add(draw,(),'UI','POST_PIXEL')
        _,_,width,ratio=_card_geometry(context.region,context.preferences.system.ui_scale)
        _,height=specification(context.scene.octap_motion,width,context)
        col=layout.column(align=True)
        for _ in range(math.ceil(height*ratio/20)):col.label(text='')
        key=context.window.as_pointer()
        if key not in _windows and key not in _pending:
            _pending.add(key);window=context.window;area=context.area;epoch=_epoch
            def start():
                _pending.discard(key)
                if epoch!=_epoch:return
                try:
                    if area in list(window.screen.areas):
                        with bpy.context.temp_override(window=window,area=area):bpy.ops.octap_motion.sidebar_events('INVOKE_DEFAULT')
                except ReferenceError:pass
            bpy.app.timers.register(start,first_interval=.01)
        return True
    except Exception:
        _failed=True
        import traceback;traceback.print_exc()
        return False


def rectangle(card,row):
    x,y,w,h=row['rect'];s=card['scale']
    return card['left']+x*s,card['top']-(y+h)*s,w*s,h*s


def text_layout(card,row):
    x,y,w,h=rectangle(card,row);s=card['scale']
    offset=18*s if widgets.label(row) else 0
    return x+7*s,y+5*s,w-(30 if row.get('suffix') else 14)*s,h-10*s-offset


def end_edit(window,restore=False):
    active=_editing.pop(window,None)
    if active:
        _scrolls[active['key']]=active['editor'].scroll
    if active and restore:
        try:setattr(active['data'],active['prop'],active.get('original_value',active['editor'].original))
        except (ReferenceError,AttributeError):pass


def paint_text(card,row,rect):
    s=card['scale'];x,y,w,h=rect;active=_editing.get(bpy.context.window.as_pointer())
    selected=bool(active and active['key']==row['key'])
    paint.rounded(rect,paint.ORANGE if selected else paint.CONTROL,radius=8*s)
    paint.rounded((x+s,y+s,w-2*s,h-2*s),paint.CONTROL,radius=7*s)
    label=widgets.label(row)
    if label:paint.label(label,(x+7*s,y+h-20*s,w-14*s,18*s),10*s,paint.MUTED)
    if row.get('suffix'):paint.label(row['suffix'],(x+w-18*s,y,12*s,h),12*s,paint.MUTED,True)
    tx,ty,tw,th=text_layout(card,row);blf.size(0,12*s)
    measure=lambda value:blf.dimensions(0,value)[0]
    editor=active['editor'] if selected else None
    text=widgets.mask_text(row,editor.text) if editor else widgets.display(row)
    multiline=row.get('multiline',False);line_height=16*s
    if not multiline:
        text=text.replace('\n',' ');offset=0
        if editor:
            offset=editor.offset
            while offset<editor.cursor and measure(text[offset:editor.cursor])>tw-2*s:offset+=1
            if editor.cursor<offset:offset=editor.cursor
            editor.offset=offset
        wrapped=[(offset,len(text),text[offset:])];first=0
    else:
        wrapped=lines(text,max(10,tw),measure);first=editor.scroll if editor else _scrolls.get(row['key'],0)
        visible=max(1,int(th/line_height))
        first=min(max(0,first),max(0,len(wrapped)-visible))
        if editor and editor.ensure_visible:
            cursor_line=next((i for i,(a,b,_) in enumerate(wrapped) if a<=editor.cursor<=b),len(wrapped)-1)
            first=max(0,min(first,cursor_line))
            if cursor_line>=first+visible:first=cursor_line-visible+1
            editor.scroll=first
            editor.ensure_visible=False
    visible=max(1,int(th/line_height)) if multiline else 1
    for i,(a,b,value) in enumerate(wrapped[first:first+visible]):
        yy=ty+th-(i+1)*line_height if multiline else ty+(th-line_height)/2
        if editor:
            lo,hi=editor.selection;lo=max(a,lo);hi=min(b,hi)
            if hi>lo:
                left=min(tw,measure(text[a:lo]));right=min(tw,measure(text[a:hi]))
                if right>left:paint.rounded((tx+left,yy,right-left,line_height),(.34,.19,.08,1),radius=0)
        paint.label(value,(tx,yy,tw,line_height),12*s,paint.TEXT if row.get('enabled',True) else paint.MUTED)
        if editor and a<=editor.cursor<=b:
            xx=min(tw,measure(text[a:editor.cursor]));paint.rounded((tx+xx,yy+2*s,s,line_height-3*s),paint.ORANGE,radius=0)
    if multiline and len(wrapped)>visible:
        track_h=max(10,th);thumb_h=max(12*s,track_h*visible/len(wrapped))
        thumb_y=ty+track_h-thumb_h-(track_h-thumb_h)*first/max(1,len(wrapped)-visible)
        paint.rounded((x+w-5*s,ty,2*s,track_h),(.2,.22,.24,1),radius=s)
        paint.rounded((x+w-5*s,thumb_y,2*s,thumb_h),paint.ORANGE,radius=s)
    if not text:paint.label(row.get('placeholder','输入…'),(tx,ty,tw,th),11*s,paint.MUTED)


def draw():
    global _failed
    context=bpy.context;region=context.region
    if region.type!='UI' or region.active_panel_category!=CATEGORY or not hasattr(context.scene,'octap_motion') or _failed:return
    try:
        left,scale,width,_=_card_geometry(region,context.preferences.system.ui_scale)
        rows,height=specification(context.scene.octap_motion,width,context)
        top=region.view2d.view_to_region(0,0,clip=False)[1]-6*scale
        key=(context.window.as_pointer(),context.area.as_pointer());old=_cards.get(key,{})
        card=dict(rows=rows,scale=scale,top=top,left=left,region=region,hover=old.get('hover',''),press=old.get('press',''))
        _cards[key]=card;gpu.state.blend_set('ALPHA')
        paint.rounded((left,top-height*scale,width*scale,height*scale),paint.EDGE,radius=18*scale)
        paint.rounded((left+scale,top-(height-1)*scale,(width-2)*scale,(height-2)*scale),paint.CARD,radius=17*scale)
        swatch_tooltip = None
        for row in rows:
            rect=rectangle(card,row);kind=row['kind'];enabled=row.get('enabled',True)
            x,y,w,h=rect;label=row.get('text','')
            if y>region.height or y+h<0:continue
            if kind=='title':
                from pathlib import Path
                from . import preview_images
                logo=str(Path(__file__).parent/'motion-logo.png')
                preview_images._paths[-24]=logo
                preview_images.paint(-24,(left+12*scale,y+3*scale,22*scale,22*scale))
                paint.label(label,rect,14*scale)
            elif kind=='navigation':paint.rounded(rect,paint.CONTROL,radius=15*scale)
            elif row['key'].startswith('source_mode:'):
                paint.navigation(rect,label,scale,row['selected'],card['hover']==row['key'])
            elif row['key']=='settings':
                # Keep the full hit area; the header icon has no button plate.
                color=paint.ORANGE if card['hover']==row['key'] or card['press']==row['key'] else paint.TEXT
                size=17*scale
                paint.icon(row['icon'],(x+(w-size)/2,y+(h-size)/2,size,size),color,scale*.7)
            elif kind=='section':
                paint.rounded(rect,paint.EDGE,radius=12*scale)
                paint.rounded((x+scale,y+scale,w-2*scale,h-2*scale),paint.PANEL,radius=11*scale)
            elif kind=='separator':paint.rounded((x,y+h/2,w,scale),(.22,.24,.26,1),radius=0)
            elif kind=='label':
                if not label and row.get('icon') not in (None,'NONE'):
                    paint.icon(row['icon'],(x,y+(h-13*scale)/2,13*scale,13*scale),paint.MUTED,scale)
                else:paint.label(label,rect,(12 if row.get('numeric_label') or row.get('icon')=='PACKAGE' else 11)*scale,paint.ORANGE if row.get('icon')=='ERROR' else paint.TEXT if row.get('numeric_label') or row.get('icon')=='PACKAGE' else paint.MUTED,
                                 any(getattr(p,'alignment','')=='CENTER' for p in widgets.ancestors(row)))
            elif kind=='progress':
                factor=max(0,min(1,float(row.get('factor',0))))
                paint.rounded(rect,(.20,.22,.24,1),radius=5*scale)
                if factor>0:paint.rounded((x,y,w*factor,h),(.78,.30,.06,1),paint.ORANGE,radius=5*scale)
                paint.label(label or f'{round(factor*100)}%',rect,11*scale,paint.TEXT,True)
            elif kind=='slider':
                meta=row['data'].bl_rna.properties[row['prop']]
                low,high=row['low'],row['high']
                factor=max(0,min(1,(getattr(row['data'],row['prop'])-low)/max(.0001,high-low)))
                start=x+7*scale;span=max(1,w-14*scale);cy=y+h/2
                paint.rounded((start,cy-2*scale,span,4*scale),paint.TRACK,radius=2*scale)
                color=paint.ORANGE if enabled else paint.MUTED
                if factor:paint.rounded((start,cy-2*scale,span*factor,4*scale),color,radius=2*scale)
                paint.rounded((start+span*factor-6*scale,cy-6*scale,12*scale,12*scale),color,radius=6*scale)
            elif kind=='media':
                from . import media_input
                media_input.paint_preview(card,row,rect)
            elif kind=='text' or (kind=='property' and row['data'].bl_rna.properties[row['prop']].type in {'FLOAT','INT'} and not row['data'].bl_rna.properties[row['prop']].is_array):paint_text(card,row,rect)
            elif kind=='image':
                from .preview_images import paint as paint_image
                paint_image(row['icon_value'],rect)
            elif 'swatch' in row:
                hover = card['hover'] == row['key']
                paint.button(rect, '', scale, selected=row.get('depress', False), enabled=enabled,
                             hover=hover, pressed=card['press'] == row['key'])
                size = max(0., min(14*scale, w-4*scale, h-6*scale))
                paint.rounded((x+(w-size)/2, y+(h-size)/2, size, size), row['swatch'], radius=2*scale)
                if hover and enabled:
                    bubble_width = 58*scale
                    bubble_x = max(left, min(x+(w-bubble_width)/2, left+width*scale-bubble_width))
                    swatch_tooltip = row['tooltip'], (bubble_x, y+h+3*scale, bubble_width, 20*scale)
            else:
                selected=row.get('selected',False);primary=False;dropdown=False;icon_name=row.get('icon')
                if kind=='choice':
                    selected=getattr(row['data'],row['prop'])==row['value'];label=widgets.label(row)
                    if row.get('plain_number') or row.get('plain_text'):
                        color=(paint.TEXT if selected else paint.MUTED) if row.get('plain_text') else paint.ORANGE if selected else paint.TEXT
                        paint.label(label,rect,12*scale,color,bool(row.get('plain_number')))
                        continue
                elif kind=='property':
                    meta=row['data'].bl_rna.properties[row['prop']];label=widgets.label(row)
                    if meta.type=='BOOLEAN':
                        selected=bool(getattr(row['data'],row['prop']))
                        painter=paint.disclosure if row.get('emboss') is False and row.get('icon','').startswith('TRIA_') else paint.check_control
                        if row['prop'] in {'include_blockout','recognize_shots','editable_motion','auto_execute','show_reference'}:painter=paint.switch_control
                        painter(rect,label,scale,selected=selected,enabled=enabled,
                                hover=card['hover']==row['key'],pressed=card['press']==row['key'])
                        continue
                    else:
                        value=widgets.display(row)
                        if row['prop']=='render_output_path':
                            paint.directory_field(rect,value,scale,hover=card['hover']==row['key'])
                            continue
                        if meta.subtype in {'FILE_PATH','DIR_PATH'} and value:
                            from pathlib import Path
                            path=Path(value)
                            if row['prop']=='install_root':
                                value=(path.anchor+'…/'+ '/'.join(path.parts[-2:]) if len(path.parts)>3 else str(path)).replace('\\','/')
                            else:value=path.name or value
                        label=(label+'   ' if label else '')+value
                        dropdown=meta.type in {'ENUM','POINTER'}
                elif kind in {'operator','menu'}:
                    label=widgets.label(row)
                    selected=bool(row.get('depress',False))
                    if row.get('operator')=='octap_motion.sparse_action' and row['props'].action in {'SCENE_EDIT','SCENE_RAW'}:
                        paint.switch_control(rect,label,scale,selected=selected,enabled=enabled,
                                             hover=card['hover']==row['key'],pressed=card['press']==row['key'])
                        continue
                    if not label:icon_name=row.get('icon')
                    primary=kind=='operator' and (getattr(row['props'],'action','') in {'GENERATE','CANCEL_JOB','APPLY','BUILD'} or row['operator']=='octap_motion.offline_install' or
                        (row['operator']=='octap_motion.shots' and row['parent'].scale_y>1))
                if 'media_remove' in row:
                    if card['hover'] not in {row['key'],row['media_remove']['key']} and card['press']!=row['key']:continue
                    # A small contrast plate stays readable over bright video frames.
                    paint.rounded(rect,(.04,.05,.055,.85),radius=5*scale)
                    color=paint.ORANGE if card['hover']==row['key'] else paint.TEXT
                    size=10*scale;paint.icon('X',(x+(w-size)/2,y+(h-size)/2,size,size),color,scale)
                    continue
                borderless=row.get('emboss') is False or (kind=='menu' and any(getattr(p,'emboss','')=='NONE' for p in widgets.ancestors(row)))
                if kind in {'operator','menu'} and not label and borderless:
                    color=(paint.ORANGE if kind=='operator' and card['hover']==row['key'] else paint.TEXT) if enabled else paint.MUTED
                    size=(7 if kind=='menu' else 14)*scale
                    paint.icon(icon_name,(x+(w-size)/2,y+(h-size)/2,size,size),color,scale)
                else:
                    paint.button(rect,label,scale,selected=selected,primary=primary,enabled=enabled,
                                 hover=card['hover']==row['key'],pressed=card['press']==row['key'],dropdown=dropdown,icon_name=icon_name)
        if swatch_tooltip:
            name, rect = swatch_tooltip
            paint.rounded(rect, paint.PANEL, radius=5*scale)
            paint.label(name, rect, 11*scale, paint.TEXT, True)
    except Exception:
        _failed=True;_cards.clear();context.area.tag_redraw()
        import traceback;traceback.print_exc()
    finally:gpu.state.blend_set('NONE')


def hit(context,event):
    for area in context.window.screen.areas:
        if area.type!='VIEW_3D':continue
        card=_cards.get((context.window.as_pointer(),area.as_pointer()))
        if not card:continue
        region=next((r for r in area.regions if r.type=='UI'),None)
        if not region or region.active_panel_category!=CATEGORY:continue
        px,py=event.mouse_x-region.x,event.mouse_y-region.y
        if not 0<=px<region.width or not 0<=py<region.height:continue
        x=(px-card['left'])/card['scale'];y=(card['top']-py)/card['scale']
        for row in reversed(card['rows']):
            rx,ry,w,h=row['rect']
            if row['key'] and row.get('enabled',True) and rx<=x<=rx+w and ry<=y<=ry+h:return area,region,card,row


def caret(card,row,event):
    tx,ty,tw,th=text_layout(card,row);s=card['scale'];region=card['region']
    editor=_editing[bpy.context.window.as_pointer()]['editor']
    text=widgets.mask_text(row,editor.text)
    blf.size(0,12*s);measure=lambda text:blf.dimensions(0,text)[0]
    if editor.multiline:
        wrapped=lines(text,tw,measure)
        line=max(0,min(len(wrapped)-1,editor.scroll+int((ty+th-(event.mouse_y-region.y))/(16*s))))
        start,end,_=wrapped[line]
    else:start,end=editor.offset,len(text)
    px=event.mouse_x-region.x-tx
    return min(range(start,end+1),key=lambda i:abs(measure(text[start:i])-px))


def move_slider(card,row,event):
    x,_,w,_=rectangle(card,row);scale=card['scale']
    factor=max(0,min(1,(event.mouse_x-card['region'].x-x-7*scale)/max(1,w-14*scale)))
    meta=row['data'].bl_rna.properties[row['prop']]
    value=row['low']+factor*(row['high']-row['low'])
    if meta.subtype=='ANGLE':value=math.radians(round(math.degrees(value),1))
    elif meta.type=='INT':value=round(value)
    else:value=round(value,meta.precision)
    setattr(row['data'],row['prop'],value)


def activate(context,row):
    key=row['key'];kind=row['kind'];state=context.scene.octap_motion
    end_edit(context.window.as_pointer())
    if key=='settings':state.source_mode='SETTINGS';state.sidebar_settings=False;return
    if kind=='media':bpy.ops.octap_motion.media_input('INVOKE_DEFAULT');return
    if key.startswith(('source_mode:','generation_mode:')):
        field,value=key.split(':',1);setattr(state,field,value)
        if field=='source_mode':state.sidebar_settings=False
        return
    if kind=='choice':setattr(row['data'],row['prop'],row['value']);return
    if kind=='menu':bpy.ops.wm.call_menu(name=row['menu']);return
    if kind=='operator':
        identifier=row['operator'];props=vars(row['props'])
        if identifier=='octap_motion.action' and props.get('action')=='OPEN_SETTINGS':state.source_mode='SETTINGS';state.sidebar_settings=False;return
        module,op=identifier.split('.')
        mode=next((p.operator_context for p in widgets.ancestors(row) if p.operator_context),'INVOKE_DEFAULT')
        getattr(getattr(bpy.ops,module),op)(mode,**props);return
    if kind=='property':
        meta=row['data'].bl_rna.properties[row['prop']]
        if meta.type=='BOOLEAN':setattr(row['data'],row['prop'],not getattr(row['data'],row['prop']));return
        _popup[context.window.as_pointer()]=row
        if meta.type=='ENUM':
            items=[(item.identifier,item.name) for item in meta.enum_items]
            if row['prop']=='video_gpu':
                from .compute_devices import items as device_items
                items=[(key,name) for key,name,_ in device_items()]
            target_key=str(context.window.as_pointer())
            def choices(menu,ctx):
                selected=getattr(row['data'],row['prop'])
                for value,name in items:
                    if not value:menu.layout.separator();continue
                    op=menu.layout.operator('octap_motion.sidebar_enum',text=name,
                        icon='CHECKMARK' if value==selected else 'NONE')
                    op.target_key=target_key;op.value=value
            context.window_manager.popup_menu(choices,title=widgets.label(row) or meta.name)
        elif meta.subtype=='DIR_PATH':
            bpy.ops.octap_motion.sidebar_directory('INVOKE_DEFAULT')
        elif meta.subtype=='FILE_PATH':
            bpy.ops.octap_motion.sidebar_path('INVOKE_DEFAULT')
        elif 'search_data' in row or meta.type=='POINTER':
            bpy.ops.octap_motion.sidebar_search('INVOKE_DEFAULT')
        else:bpy.ops.octap_motion.sidebar_property('INVOKE_DEFAULT')


class OM_OT_SidebarEnum(bpy.types.Operator):
    bl_idname='octap_motion.sidebar_enum';bl_label='选择选项';bl_options={'INTERNAL','UNDO'}
    bl_description='直接使用所选参数'
    target_key:StringProperty(options={'HIDDEN','SKIP_SAVE'})
    value:StringProperty(options={'HIDDEN','SKIP_SAVE'})

    def execute(self,context):
        try:
            row=_popup[int(self.target_key)]
            setattr(row['data'],row['prop'],self.value)
        except (ReferenceError,AttributeError,ValueError,TypeError,KeyError) as exc:
            self.report({'ERROR'},str(exc));return {'CANCELLED'}
        return {'FINISHED'}


class OM_OT_SidebarPath(bpy.types.Operator):
    bl_idname='octap_motion.sidebar_path';bl_label='选择';bl_options={'INTERNAL','UNDO'}
    filepath:StringProperty(subtype='FILE_PATH')
    filter_glob:StringProperty(default='*',options={'HIDDEN'})
    target_key:StringProperty(options={'HIDDEN','SKIP_SAVE'})

    def invoke(self,context,event):
        self.target_key=str(context.window.as_pointer())
        row=_popup.get(int(self.target_key))
        if not row:return {'CANCELLED'}
        self.filepath=bpy.path.abspath(getattr(row['data'],row['prop']))
        if row['prop'] in {'video_path', 'render_reference_override'}:
            from .media_input import IMAGES, VIDEOS
            formats = VIDEOS if row['prop'] == 'render_reference_override' else VIDEOS | IMAGES
            self.filter_glob = ';'.join('*' + ext for ext in sorted(formats))
        else:
            self.filter_glob = '*'
        context.window_manager.fileselect_add(self)
        return {'RUNNING_MODAL'}

    def execute(self,context):
        try:
            row=_popup[int(self.target_key)]
            setattr(row['data'],row['prop'],self.filepath)
        except (ReferenceError,AttributeError,ValueError,KeyError) as exc:
            self.report({'ERROR'},str(exc));return {'CANCELLED'}
        return {'FINISHED'}


class OM_OT_SidebarDirectory(bpy.types.Operator):
    bl_idname='octap_motion.sidebar_directory';bl_label='选择文件夹';bl_options={'INTERNAL','UNDO'}
    directory:StringProperty(subtype='DIR_PATH')
    filter_folder:BoolProperty(default=True,options={'HIDDEN'})
    target_key:StringProperty(options={'HIDDEN','SKIP_SAVE'})

    def invoke(self,context,event):
        self.target_key=str(context.window.as_pointer())
        row=_popup.get(int(self.target_key))
        if not row:return {'CANCELLED'}
        self.directory=bpy.path.abspath(getattr(row['data'],row['prop']))
        context.window_manager.fileselect_add(self)
        return {'RUNNING_MODAL'}

    def execute(self,context):
        try:
            row=_popup[int(self.target_key)]
            setattr(row['data'],row['prop'],self.directory)
        except (ReferenceError,AttributeError,ValueError,KeyError) as exc:
            self.report({'ERROR'},str(exc));return {'CANCELLED'}
        return {'FINISHED'}


def search_choices(row,context):
    """Reuse each RNA property's declared poll when choosing scene data."""
    data,prop=row['data'],row['prop']
    if 'search_data' in row:
        return [(item.name,item.name) for item in getattr(row['search_data'],row['search_prop'])]
    meta=data.bl_rna.properties[prop]
    if prop=='cast_target' or (prop=='target' and data.bl_rna.identifier=='OM_CastSlot'):
        from .previs_cast import scene_rigs
        return [(rig.name,rig) for rig in scene_rigs(context.scene)]
    if meta.fixed_type.identifier=='Object':values=bpy.data.objects
    elif meta.fixed_type.identifier=='Action':values=bpy.data.actions
    else:raise ValueError('此字段暂不支持快速选择')
    definition=getattr(type(data),'__annotations__',{}).get(prop)
    poll=getattr(definition,'keywords',{}).get('poll')
    return [(item.name,item) for item in values
            if (not poll or poll(data,item)) and
               (not (isinstance(data,bpy.types.Scene) and prop=='camera') or item.type=='CAMERA')]


class OM_OT_SidebarSearch(bpy.types.Operator):
    bl_idname='octap_motion.sidebar_search';bl_label='选择';bl_options={'INTERNAL','UNDO'}
    bl_property='choice'
    search_key:StringProperty(options={'HIDDEN','SKIP_SAVE'})
    choice:EnumProperty(items=lambda self,context:_searches.get(self.search_key,{}).get('items',[]))

    def invoke(self,context,event):
        row=_popup.get(context.window.as_pointer())
        if not row:return {'CANCELLED'}
        values=search_choices(row,context)
        # Hold dynamic enum strings for the lifetime of the popup.
        self.search_key=str(context.window.as_pointer())
        _searches[self.search_key]=dict(row=row,values=values,
            items=[('CLEAR','清除选择','')]+[(str(i),name,'') for i,(name,_) in enumerate(values)])
        current=getattr(row['data'],row['prop'])
        self.choice=next((str(i) for i,(_,value) in enumerate(values) if value==current),'CLEAR')
        context.window_manager.invoke_search_popup(self)
        return {'RUNNING_MODAL'}

    def execute(self,context):
        try:
            session=_searches[self.search_key];row=session['row']
            value=session['values'][int(self.choice)][1] if self.choice!='CLEAR' else ('' if 'search_data' in row else None)
            setattr(row['data'],row['prop'],value)
        except (ReferenceError,AttributeError,ValueError,IndexError,KeyError) as exc:
            self.report({'ERROR'},str(exc));return {'CANCELLED'}
        return {'FINISHED'}


class OM_OT_SidebarProperty(bpy.types.Operator):
    bl_idname='octap_motion.sidebar_property';bl_label='设置';bl_options={'INTERNAL','UNDO'}
    def invoke(self,context,event):
        self.row=_popup.get(context.window.as_pointer())
        if not self.row:return {'CANCELLED'}
        return context.window_manager.invoke_popup(self,width=280)
    def draw(self,context):
        row=self.row
        try:
            self.layout.activate_init=True
            if 'search_data' in row:self.layout.prop_search(row['data'],row['prop'],row['search_data'],row['search_prop'])
            elif row.get('multiline') and hasattr(self.layout,'textbox'):
                self.layout.textbox(row['data'],row['prop'],initial_visible_lines=8)
            else:self.layout.prop(row['data'],row['prop'],text=widgets.label(row))
        except ReferenceError:self.layout.label(text='目标已改变，请重新选择')
    def execute(self,context):return {'FINISHED'}


class OM_OT_SidebarEvents(bpy.types.Operator):
    bl_idname='octap_motion.sidebar_events';bl_label='Motion 界面';bl_options={'INTERNAL'}
    def invoke(self,context,event):
        self.key=context.window.as_pointer();self.epoch=_epoch;self.pressed=None;self.dragging=False
        if self.key in _windows:return {'CANCELLED'}
        _windows.add(self.key);context.window_manager.modal_handler_add(self);return {'RUNNING_MODAL'}

    def keyboard(self,context,event,active):
        if event.value!='PRESS':return False
        editor=active['editor'];key=event.type;select=event.shift;ctrl=event.ctrl or event.oskey
        if key=='ESC':end_edit(self.key,True);self.dragging=False;return True
        if active.get('slider'):return False
        if key in {'RET','NUMPAD_ENTER'}:
            if editor.multiline and event.shift:editor.insert('\n')
            else:end_edit(self.key);return True
        elif key=='TAB':end_edit(self.key);return True
        elif ctrl and key=='A':editor.anchor=0;editor.cursor=len(editor.text)
        elif ctrl and key in {'C','X'}:
            a,b=editor.selection;context.window_manager.clipboard=editor.text[a:b]
            if key=='X':editor.delete()
        elif ctrl and key=='V':editor.insert(context.window_manager.clipboard)
        elif ctrl and key in {'Z','Y'}:editor.history(redo=key=='Y' or event.shift)
        elif key in {'BACK_SPACE','DEL'}:editor.delete(key=='BACK_SPACE')
        elif key in {'LEFT_ARROW','RIGHT_ARROW'}:
            direction=-1 if key=='LEFT_ARROW' else 1;a,b=editor.selection
            position=(a if direction<0 else b) if a!=b and not select else editor.cursor+direction
            editor.move(editor.word(direction) if ctrl else position,select)
        elif key in {'HOME','END'}:
            if ctrl:position=0 if key=='HOME' else len(editor.text)
            else:
                before=editor.text.rfind('\n',0,editor.cursor)+1;after=editor.text.find('\n',editor.cursor)
                position=before if key=='HOME' else (len(editor.text) if after<0 else after)
            editor.move(position,select)
        elif key in {'UP_ARROW','DOWN_ARROW'}:
            card=next((c for (w,_),c in _cards.items() if w==self.key and any(r['key']==active['key'] for r in c['rows'])),None)
            if card:
                row=next(r for r in card['rows'] if r['key']==active['key']);tw=text_layout(card,row)[2]
                blf.size(0,12*card['scale']);wrapped=lines(editor.text,tw,lambda t:blf.dimensions(0,t)[0])
                index=next((i for i,(a,b,_) in enumerate(wrapped) if a<=editor.cursor<=b),len(wrapped)-1)
                column=editor.cursor-wrapped[index][0];other=max(0,min(len(wrapped)-1,index+(-1 if key=='UP_ARROW' else 1)))
                editor.move(min(wrapped[other][1],wrapped[other][0]+column),select)
        elif event.unicode and not ctrl and not event.alt:editor.insert(event.unicode)
        else:return False
        meta=active['data'].bl_rna.properties[active['prop']]
        try:
            if meta.type in {'FLOAT','INT'}:
                value=float(editor.text)
                if not math.isfinite(value):return True
                if meta.subtype=='ANGLE':value=math.radians(value)
                setattr(active['data'],active['prop'],int(value) if meta.type=='INT' else value)
            else:setattr(active['data'],active['prop'],editor.text)
        except (ValueError,OverflowError):pass
        return True

    def modal(self,context,event):
        if self.epoch!=_epoch:return {'CANCELLED'}
        _pointer[self.key]=(event.mouse_x,event.mouse_y)
        if self.pressed and event.type=='ESC' and event.value=='PRESS':
            self.pressed=None
            for card in _cards.values():card['press']=''
            if context.area:context.area.tag_redraw()
            return {'RUNNING_MODAL'}
        active=_editing.get(self.key)
        if active:
            area=next((a for a in context.window.screen.areas if a.as_pointer()==active['area']),None)
            region=next((r for r in area.regions if r.type=='UI'),None) if area else None
            card=_cards.get((self.key,active['area']),{})
            editable=any(r['key']==active['key'] and r.get('enabled',True) for r in card.get('rows',[]))
            if not region or region.active_panel_category!=CATEGORY or active['scene']!=context.scene.as_pointer() or not editable:
                end_edit(self.key);active=None
        if active and self.keyboard(context,event,active):
            if area:area.tag_redraw()
            return {'RUNNING_MODAL'}
        if event.type=='E' and event.value=='PRESS' and not (event.ctrl or event.alt or event.shift):
            hit_row=hit(context,event)
            if hit_row and hit_row[3].get('operator')=='octap_motion.choose_binding_subject':
                with context.temp_override(area=hit_row[0],region=hit_row[1]):
                    bpy.ops.octap_motion.pick_binding_subject('INVOKE_DEFAULT')
                return {'RUNNING_MODAL'}
        if event.type not in {'MOUSEMOVE','LEFTMOUSE','RIGHTMOUSE','WHEELUPMOUSE','WHEELDOWNMOUSE'}:return {'PASS_THROUGH'}
        target=hit(context,event)
        if event.type=='RIGHTMOUSE':
            editable=target and (target[3]['kind']=='text' or
                (target[3]['kind']=='property' and target[3]['data'].bl_rna.properties[target[3]['prop']].subtype in {'FILE_PATH','DIR_PATH'}))
            if event.value=='PRESS' and editable:
                end_edit(self.key);_popup[self.key]=target[3]
                with context.temp_override(area=target[0],region=target[1]):bpy.ops.octap_motion.sidebar_property('INVOKE_DEFAULT')
                return {'RUNNING_MODAL'}
            return {'PASS_THROUGH'}
        if event.type in {'WHEELUPMOUSE','WHEELDOWNMOUSE'}:
            if target and target[3].get('multiline'):
                row=target[3];delta=-1 if event.type=='WHEELUPMOUSE' else 1
                if active and active['key']==row['key']:
                    active['editor'].scroll=max(0,active['editor'].scroll+delta);active['editor'].ensure_visible=False
                else:_scrolls[row['key']]=max(0,_scrolls.get(row['key'],0)+delta)
                target[0].tag_redraw();return {'RUNNING_MODAL'}
            return {'PASS_THROUGH'}
        for (window,_),card in _cards.items():
            if window!=self.key:continue
            hover=target[3]['key'] if target and target[2] is card else ''
            if card['hover']!=hover:
                card['hover']=hover
                try:card['region'].tag_redraw()
                except ReferenceError:pass
        if event.type=='MOUSEMOVE' and self.dragging and active:
            card=_cards.get((self.key,active['area']))
            row=next((r for r in card['rows'] if r['key']==active['key']),None) if card else None
            if row:
                if active.get('slider'):
                    move_slider(card,row,event);area.tag_redraw();return {'RUNNING_MODAL'}
                meta=active['data'].bl_rna.properties[active['prop']]
                if meta.type in {'FLOAT','INT'}:
                    dx=event.mouse_x-active.get('mouse_x',event.mouse_x)
                    if abs(dx)>4:
                        step=.01 if meta.type=='FLOAT' else 1.
                        if meta.subtype=='ANGLE':step=math.radians(.25)
                        value=active['original_value']+dx*step*(.1 if event.shift else 1)
                        setattr(active['data'],active['prop'],int(value) if meta.type=='INT' else value)
                        active['editor'].text=widgets.display(row)
                        active['editor'].move(len(active['editor'].text))
                        area.tag_redraw()
                    return {'RUNNING_MODAL'}
                tx,ty,tw,th=text_layout(card,row);my=event.mouse_y-card['region'].y
                if active['editor'].multiline and (my<ty or my>ty+th):
                    active['editor'].scroll=max(0,active['editor'].scroll+(1 if my<ty else -1))
                active['editor'].move(caret(card,row,event),True)
                area.tag_redraw();return {'RUNNING_MODAL'}
        if event.type=='LEFTMOUSE' and event.value=='PRESS':
            if target and target[3]['kind']=='slider':
                area,region,card,row=target;end_edit(self.key)
                _editing[self.key]=dict(key=row['key'],data=row['data'],prop=row['prop'],area=area.as_pointer(),scene=context.scene.as_pointer(),
                                       original_value=getattr(row['data'],row['prop']),slider=True,editor=Editor(widgets.display(row)))
                self.dragging=True;move_slider(card,row,event);area.tag_redraw();return {'RUNNING_MODAL'}
            if target and (target[3]['kind']=='text' or (target[3]['kind']=='property' and target[3]['data'].bl_rna.properties[target[3]['prop']].type in {'FLOAT','INT'} and not target[3]['data'].bl_rna.properties[target[3]['prop']].is_array)):
                area,region,card,row=target
                if not active or active['key']!=row['key']:
                    end_edit(self.key)
                    active=dict(key=row['key'],data=row['data'],prop=row['prop'],area=area.as_pointer(),scene=context.scene.as_pointer(),
                                original_value=getattr(row['data'],row['prop']),mouse_x=event.mouse_x,
                                editor=Editor(widgets.edit_value(row),row.get('multiline',False)))
                    _editing[self.key]=active
                active['editor'].move(caret(card,row,event),event.shift);self.dragging=True
                if row['data'].bl_rna.properties[row['prop']].type in {'FLOAT','INT'}:
                    active['editor'].anchor=0;active['editor'].cursor=len(active['editor'].text)
                area.tag_redraw();return {'RUNNING_MODAL'}
            end_edit(self.key)
            if target:
                self.pressed=(target[0].as_pointer(),target[3]['key']);target[2]['press']=target[3]['key']
                target[0].tag_redraw();return {'RUNNING_MODAL'}
        if event.type=='LEFTMOUSE' and event.value=='RELEASE':
            if self.dragging:
                self.dragging=False
                if active and active.get('slider'):end_edit(self.key)
                return {'RUNNING_MODAL'}
            if self.pressed:
                pressed=self.pressed;self.pressed=None
                for card in _cards.values():card['press']=''
                if target and pressed==(target[0].as_pointer(),target[3]['key']):
                    try:
                        with context.temp_override(area=target[0],region=target[1]):activate(context,target[3])
                    except (RuntimeError,ValueError,TypeError,ReferenceError) as exc:self.report({'ERROR'},str(exc))
                    target[0].tag_redraw()
                return {'RUNNING_MODAL'}
        return {'PASS_THROUGH'}


@bpy.app.handlers.persistent
def reset_widgets(_unused=None):
    """Discard input handlers and widget targets belonging to the previous RNA state."""
    global _epoch,_failed
    _epoch+=1
    _windows.clear();_pending.clear();_cards.clear();_editing.clear();_popup.clear();_scrolls.clear();_searches.clear();_pointer.clear();_failed=False


def close():
    global _handler
    reset_widgets()
    if _handler is not None:bpy.types.SpaceView3D.draw_handler_remove(_handler,'UI');_handler=None


CLASSES=(OM_OT_SidebarProperty,OM_OT_SidebarEnum,OM_OT_SidebarPath,OM_OT_SidebarDirectory,OM_OT_SidebarSearch,OM_OT_SidebarEvents)
