"""Small native preview assets; no viewport handlers or global theme changes."""
from pathlib import Path
import bpy.utils.previews

_previews=None


def icon(name):
    global _previews
    if _previews is None:_previews=bpy.utils.previews.new()
    if name not in _previews:
        _previews.load(name,str(Path(__file__).parent/'icons'/(name+'.png')),'IMAGE')
    return _previews[name].icon_id


def close():
    global _previews
    if _previews is not None:bpy.utils.previews.remove(_previews);_previews=None


def material_preview(context,*,window=None,area=None):
    """Only the initiating window's 3D area; keep rendered views unchanged."""
    try:
        window=window or context.window
        if not window or window not in list(context.window_manager.windows):return
        areas=list(window.screen.areas)
        area=area if area and area in areas and area.type=='VIEW_3D' else next(
            (candidate for candidate in areas if candidate.type=='VIEW_3D'),None)
        if area and area.spaces.active.shading.type in {'SOLID','WIREFRAME'}:
            area.spaces.active.shading.type='MATERIAL'
            area.tag_redraw()
    except ReferenceError:
        # A closed editor must not turn an already imported result into a failure.
        return


def frame_result(context,obj,*,window=None,area=None):
    """Frame this imported result only in the initiating editor."""
    from mathutils import Vector
    try:
        if obj is None or obj.type!='MESH':return
        window=window or context.window
        if not window or window not in list(context.window_manager.windows):return
        if not area or area not in list(window.screen.areas) or area.type!='VIEW_3D':return
        context.view_layer.update()
        points=[obj.matrix_world@Vector(p) for p in obj.bound_box]
        center=sum(points,Vector())/8
        diameter=max((p-center).length for p in points)*2
        if diameter<=0:return
        view=area.spaces.active.region_3d
        if view.view_perspective=='CAMERA':return
        available=max(1,area.width-sum(r.width for r in area.regions if r.type in {'UI','TOOLS'}))
        view.view_location=center
        view.view_distance=diameter*1.35*max(1.,area.height/available)
        area.tag_redraw()
    except ReferenceError:
        return


def white_preview(context,*,window=None,area=None):
    """Show newly generated geometry in white in the initiating editor only."""
    try:
        window=window or context.window
        if not window or window not in list(context.window_manager.windows):return
        if not area or area not in list(window.screen.areas) or area.type!='VIEW_3D':return
        shading=area.spaces.active.shading
        shading.type='SOLID';shading.color_type='SINGLE';shading.single_color=(.8,.8,.8)
        area.tag_redraw()
    except ReferenceError:
        return
