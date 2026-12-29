"""One image-slot target for drops and image clipboard operations."""
import os
import time
import uuid
from pathlib import Path
import bpy
from bpy.props import StringProperty, EnumProperty


def pointer(context):
    # OS drag-and-drop may not deliver mouse-move events to the modal handler.
    if os.name == 'nt':
        import ctypes
        from ctypes import wintypes
        user=ctypes.WinDLL('user32',use_last_error=True)
        user.GetActiveWindow.restype=wintypes.HWND
        user.ScreenToClient.argtypes=[wintypes.HWND,ctypes.POINTER(wintypes.POINT)]
        user.GetClientRect.argtypes=[wintypes.HWND,ctypes.POINTER(wintypes.RECT)]
        hwnd=user.GetActiveWindow();point=wintypes.POINT();rect=wintypes.RECT()
        if hwnd and user.GetCursorPos(ctypes.byref(point)) and user.ScreenToClient(hwnd,ctypes.byref(point)) and user.GetClientRect(hwnd,ctypes.byref(rect)):
            return point.x,rect.bottom-point.y-1
    from . import card
    return card._state.get('mouse')


def widget_slot(widget):
    # Single-image engines use a button when empty and a thumbnail when filled.
    # Slot identity belongs to the control, independently of its visual style.
    if widget.get('slot') in {'image_path','view_1','view_2','view_3','CUTOUT'}:
        return widget['slot']
    if widget.get('kind')!='vslot': return None
    tip=widget.get('tip','')
    return 'view_'+tip[-1] if tip in ('view1','view2','view3') else 'image_path'


def at_pointer(context, xy=None):
    from . import card
    if not card._visible(context): return None
    xy=pointer(context) if xy is None else xy
    if xy is None: return None
    scale=context.preferences.system.ui_scale or 1.
    for region in context.area.regions:
        if region.type!='WINDOW': continue
        mx,my=(xy[0]-region.x)/scale,(xy[1]-region.y)/scale
        widgets,frame=card._state.get('regions',{}).get(region.as_pointer(),((),None))
        if frame is None: continue
        if not (frame[0]<=mx<=frame[0]+frame[2] and frame[1]<=my<=frame[1]+frame[3]): continue
        for widget in widgets:
            slot=widget_slot(widget)
            x,y,w,h=widget['rect']
            if slot and x<=mx<=x+w and y<=my<=y+h: return slot
    return None


def assign(context,slot,paths):
    if not paths: return {'CANCELLED'}
    if slot=='CUTOUT':
        from . import card
        from ..clipboard_ops import paste_payload
        win,area,region=card.hot_view(context)
        with context.temp_override(window=win,area=area,region=region):
            paste_payload(context,dict(kind='file',path=paths[0]))
    else:
        st=context.scene.isb_gen250
        setattr(st,slot,paths[0])
        if slot=='image_path':
            for n,path in enumerate(paths[1:4],1):setattr(st,'view_%d'%n,path)
        st.status=''
    if context.area:context.area.tag_redraw()
    return {'FINISHED'}


def paste(context,slot,payload):
    if slot=='CUTOUT':
        from ..clipboard_ops import paste_payload
        paste_payload(context,payload)
        return
    if payload['kind']=='file': path=payload['path']
    else:
        from ..runtime import data_paths
        from ..adapters.clipboard import validate_png
        data=validate_png(payload['data'])
        path=str(data_paths.subdirectory('inputs')/('clipboard-'+uuid.uuid4().hex+'.png'))
        Path(path).write_bytes(data)
    assign(context,slot,[path])


def copy(context,slot):
    from ..adapters import clipboard
    source=None
    if slot=='CUTOUT':
        from ..clipboard_ops import image_reference
        ref=image_reference(context)
        if ref:source=ref.data
    path=getattr(context.scene.isb_gen250,slot,'') if slot!='CUTOUT' else ''
    if not source and not path: raise ValueError('当前图片槽为空')
    image=source.copy() if source else bpy.data.images.load(path,check_existing=False)
    try:
        import numpy as np
        image.colorspace_settings.name='Non-Color'
        width,height=image.size
        clipboard._dimensions(width,height)
        pixels=np.empty(width*height*4,dtype=np.float32)
        image.pixels.foreach_get(pixels)
        rgba=np.rint(np.clip(pixels,0,1)*255).astype(np.uint8).tobytes()
        clipboard.write_rgba(width,height,rgba)
    finally:bpy.data.images.remove(image)


class ISB250_OT_clear_image(bpy.types.Operator):
    bl_idname='isb_gen250.clear_image'
    bl_label='移除主图'
    bl_description='清空主图选择，保留原始文件和其他视角'
    bl_options={'INTERNAL','UNDO'}
    def execute(self,context):
        context.scene.isb_gen250.image_path=''
        context.scene.isb_gen250.status=''
        from . import _redraw
        _redraw()
        return {'FINISHED'}


class ISB250_OT_clear_cutout_image(bpy.types.Operator):
    bl_idname='isb_gen250.clear_cutout_image'
    bl_label='移除参考图'
    bl_description='移除当前参考图对象，保留原始图片文件和已生成模型，可撤销'
    bl_options={'INTERNAL','UNDO'}

    @classmethod
    def poll(cls,context):
        from ..clipboard_ops import image_reference
        from .host_ui import cutout_busy
        return context.mode=='OBJECT' and image_reference(context) is not None and not cutout_busy()

    def execute(self,context):
        from ..clipboard_ops import image_reference
        from .. import cutout_tool
        ref=image_reference(context)
        if ref is None:return {'CANCELLED'}
        if cutout_tool.tool_active(context):
            bpy.ops.isb.toggle_cutout()
        # Children may be edited/generated meshes: keep their world placement.
        for child in ref.children:
            matrix=child.matrix_world.copy()
            child.parent=None
            child.matrix_world=matrix
        bpy.data.objects.remove(ref,do_unlink=True)
        from . import _redraw
        _redraw()
        return {'FINISHED'}


class ISB250_OT_slot_clipboard(bpy.types.Operator):
    bl_idname='isb_gen250.slot_clipboard'
    bl_label='图片剪贴板'
    bl_options={'INTERNAL','UNDO'}
    slot:StringProperty(default='image_path')
    action:EnumProperty(items=[('COPY','复制图片',''),('PASTE','粘贴图片','')])
    def execute(self,context):
        try:
            if self.action=='COPY':copy(context,self.slot)
            else:
                from ..adapters.clipboard import read_image
                payload=read_image()
                if not payload:raise ValueError('剪贴板中没有图片')
                paste(context,self.slot,payload)
        except Exception as exc:
            self.report({'ERROR'},str(exc));return {'CANCELLED'}
        return {'FINISHED'}


def menu(context,widget):
    slot=widget_slot(widget)
    if not slot:return
    has_image=bool(widget.get('path') or widget.get('image_data'))
    def draw(self,_context):
        row=self.layout.row();row.enabled=has_image
        op=row.operator('isb_gen250.slot_clipboard',text='复制图片');op.slot=slot;op.action='COPY'
        op=self.layout.operator('isb_gen250.slot_clipboard',text='粘贴图片');op.slot=slot;op.action='PASTE'
    context.window_manager.popup_menu(draw,title='图片')


CLASSES=(ISB250_OT_clear_image,ISB250_OT_clear_cutout_image,ISB250_OT_slot_clipboard)
