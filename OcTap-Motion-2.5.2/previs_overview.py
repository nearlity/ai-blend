"""A separate edit overview, built from evaluated geometry at each camera cut."""
import bpy
from bpy.props import EnumProperty, IntProperty
from mathutils import Vector, Quaternion
import math
from uuid import uuid4

TOKEN='octap_shot_overview'
SOURCE='octap_overview_source'
RETURN='octap_overview_frame'


def markers(scene):
    return sorted((m for m in scene.timeline_markers if m.camera),key=lambda m:m.frame)


def clear(gallery):
    token=gallery[TOKEN]
    bpy.data.scenes.remove(gallery)
    for obj in list(bpy.data.objects):
        if obj.get(TOKEN)==token and not obj.users:
            data=obj.data
            bpy.data.objects.remove(obj)
            if isinstance(data,bpy.types.Mesh) and not data.users:bpy.data.meshes.remove(data)
            elif isinstance(data,bpy.types.Camera) and not data.users:bpy.data.cameras.remove(data)


def _snapshot(scene,gallery,marker,index,graph,cursor):
    copied=[]
    floors=[]
    bounds=[]
    for obj in scene.objects:
        if obj.type=='CAMERA' and obj==marker.camera:
            data=obj.data.copy()
        elif obj.type=='MESH' and not obj.hide_render and not obj.hide_viewport:
            evaluated=obj.evaluated_get(graph)
            data=bpy.data.meshes.new_from_object(evaluated,depsgraph=graph)
        else:continue
        copy=bpy.data.objects.new(obj.name+' · 总览',data)
        gallery.collection.objects.link(copy)
        copy.matrix_world=obj.evaluated_get(graph).matrix_world.copy()
        copy.hide_render=True
        copy[TOKEN]=gallery[TOKEN];copy['octap_shot_index']=index
        copied.append(copy)
        if obj.type=='MESH' and (obj.get('octap_blockout_kind','').lower() in {'floor','ground'} or obj.name.startswith('地面')):
            floors.append(copy)
        elif obj.type=='MESH':
            bounds.extend(copy.matrix_world@Vector(c) for c in evaluated.bound_box)
        else:bounds.append(copy.matrix_world.translation.copy())
    left=min((p.x for p in bounds),default=0.)
    right=max((p.x for p in bounds),default=0.)
    front=min((p.y for p in bounds),default=0.)
    back=max((p.y for p in bounds),default=0.)
    bottom=min((p.z for p in bounds),default=0.)
    span=max(right-left,back-front,1.6)
    pad=max(.45,span*.12)
    # An infinite-looking floor can hide the whole row. Crop only its gallery proxy.
    for floor in floors:
        pts=[floor.matrix_world@Vector(c) for c in floor.bound_box]
        z=min((p.z for p in pts),default=bottom)
        mesh=floor.data
        mesh.clear_geometry()
        mesh.from_pydata([(left-pad,front-pad,z),(right+pad,front-pad,z),
                          (right+pad,back+pad,z),(left-pad,back+pad,z)],[],[(0,1,2,3)])
        mesh.update()
        floor.matrix_world=type(floor.matrix_world).Identity(4)
    offset=Vector((cursor-left+pad,-(front+back)/2,-bottom))
    for copy in copied:
        mat=copy.matrix_world.copy()
        mat.translation+=offset
        copy.matrix_world=mat
        if copy.type=='CAMERA':copy.data.display_size=.4
    width=right-left+2*pad
    return cursor+width*.5,cursor+width+1.65


def open_gallery(context):
    source=context.scene
    cuts=markers(source)
    if not cuts:raise ValueError('当前场景没有绑定相机的镜头标记')
    frame,sub=source.frame_current,source.frame_subframe
    gallery=bpy.data.scenes.new('OcTap · 镜头并排')
    gallery[TOKEN]=uuid4().hex
    gallery[SOURCE]=source
    saved=source.get('octap_overview_resume')
    gallery[RETURN]=list(saved) if saved is not None else [frame,sub]
    if saved is not None:del source['octap_overview_resume']
    gallery.frame_start, gallery.frame_end = source.frame_start,source.frame_end
    gallery.render.fps, gallery.render.fps_base=source.render.fps,source.render.fps_base
    try:
        graph=context.evaluated_depsgraph_get()
        cursor=0.;centers=[];edges=[]
        for i,cut in enumerate(cuts):
            end=cuts[i+1].frame if i+1<len(cuts) else source.frame_end+1
            source.frame_set((cut.frame+end-1)//2)
            first_edge=cursor
            center,cursor=_snapshot(source,gallery,cut,i,graph,cursor)
            centers.append(center)
            edges.extend((first_edge,2*center-first_edge))
            gallery.timeline_markers.new(cut.name,frame=cut.frame)
    except Exception:
        clear(gallery)
        raise
    finally:source.frame_set(frame,subframe=sub)
    gallery['octap_overview_centers']=centers
    gallery['octap_overview_edges']=edges
    area3d=next((a for a in context.screen.areas if a.type=='VIEW_3D'),None)
    if area3d and not bpy.app.background:
        space=area3d.spaces.active;view=space.region_3d
        source['octap_overview_view']=[*view.view_location,view.view_distance,*view.view_rotation]
        source['octap_overview_sidebar']=space.show_region_ui
        source['octap_overview_overlays']=space.overlay.show_overlays
    for a in context.screen.areas:
        if a.type=='DOPESHEET_EDITOR' and a.spaces.active.mode=='TIMELINE':
            gallery['octap_markers_'+str(a.as_pointer())]=a.spaces.active.show_markers
            a.spaces.active.show_markers=True
    context.window.scene=gallery
    gallery.frame_set(frame,subframe=sub)
    if bpy.app.background:return gallery
    for area in context.screen.areas:
        if area.type=='VIEW_3D':
            space=area.spaces.active
            region=next((reg for reg in area.regions if reg.type=='WINDOW'),None)
            if region:
                space.show_region_ui=False;space.overlay.show_overlays=True
                space.region_3d.view_perspective='PERSP'
                space.region_3d.view_rotation=Quaternion((1,0,0),math.radians(67))
                frame_row(context,area,region,current_index(gallery))
                if not bpy.app.background:
                    with context.temp_override(area=area,region=region):
                        bpy.ops.octap_motion.overview_controls('INVOKE_DEFAULT')
                break
    return gallery


def current_index(gallery):
    return max(0,sum(c.frame<=gallery.frame_current for c in markers(gallery[SOURCE]))-1)


def frame_row(context,area,region,index):
    from .previs_overview_ui import sidebar_width
    from bpy_extras.view3d_utils import location_3d_to_region_2d
    gallery=context.window.scene
    centers=list(gallery['octap_overview_centers'])
    first=min(max(index-2,0),max(0,len(centers)-6))
    last=min(first+5,len(centers)-1)
    edges=gallery.get('octap_overview_edges')
    left,right=(edges[first*2]-.45,edges[last*2+1]+.45) if edges else (centers[first]-3.,centers[last]+3.)
    view=area.spaces.active.region_3d
    pos=Vector(((left+right)*.5,0,1.2))
    view.view_location=pos
    view.view_distance=max(6.,right-left)
    view.update()
    start=location_3d_to_region_2d(region,view,pos)
    end=location_3d_to_region_2d(region,view,pos+Vector((1,0,0)))
    if start is None or end is None:return
    free=region.width-sidebar_width(region.width,context.preferences.system.ui_scale)-32
    density=abs(end.x-start.x)
    if density<.01 or free<10:return
    # The near edge of a bay projects wider than its centre in perspective.
    view.view_distance*=1.12*density*(right-left)/free
    view.update()
    start=location_3d_to_region_2d(region,view,pos)
    end=location_3d_to_region_2d(region,view,pos+Vector((1,0,0)))
    if start and end and end.x-start.x>.01:
        view.view_location.x+=(region.width-free)*.5/(end.x-start.x)
        view.update()


def select_cut(context,index):
    gallery=context.window.scene
    gallery.frame_set(markers(gallery[SOURCE])[index].frame)
    area=next((a for a in context.screen.areas if a.type=='VIEW_3D'),None)
    if area:
        region=next((r for r in area.regions if r.type=='WINDOW'),None)
        if region:frame_row(context,area,region,index)


def leave(context,index=-1):
    gallery=context.scene;source=gallery.get(SOURCE)
    if not source:raise ValueError('找不到原镜头工程')
    frame,sub=gallery[RETURN]
    if index>=0:
        source['octap_overview_resume']=[frame,sub]
        frame,sub=markers(source)[index].frame,0.
    for a in context.screen.areas:
        key='octap_markers_'+str(a.as_pointer())
        if a.type=='DOPESHEET_EDITOR' and key in gallery:a.spaces.active.show_markers=gallery[key]
    context.window.scene=source
    source.frame_set(int(frame),subframe=sub)
    for a in context.screen.areas:
        if a.type=='VIEW_3D' and 'octap_overview_view' in source:
            state=source['octap_overview_view'];view=a.spaces.active.region_3d
            view.view_location=state[:3];view.view_distance=state[3];view.view_rotation=state[4:8]
            a.spaces.active.show_region_ui=source.get('octap_overview_sidebar',True)
            a.spaces.active.overlay.show_overlays=source.get('octap_overview_overlays',True)
            view.view_perspective='CAMERA' if index>=0 else 'PERSP'
            break
    clear(gallery)
    if index>=0:
        active=next((o for o in source.objects if o.type=='ARMATURE' and not o.hide_viewport and o.get('octap_previs_actor')),None)
        if active:
            for o in context.selected_objects:o.select_set(False)
            active.select_set(True);context.view_layer.objects.active=active


class OM_OT_ShotOverview(bpy.types.Operator):
    bl_idname='octap_motion.shot_overview'
    bl_label='镜头并排'
    action:EnumProperty(items=[('OPEN','打开',''),('BACK','返回',''),('ENTER','进入','')])
    index:IntProperty(default=-1)
    def execute(self,context):
        try:
            if self.action=='OPEN':open_gallery(context)
            elif self.action=='BACK':leave(context)
            else:
                index=self.index
                if index<0:
                    obj=context.active_object
                    index=obj.get('octap_shot_index',current_index(context.scene)) if obj else current_index(context.scene)
                leave(context,index)
        except (ValueError,RuntimeError) as error:
            self.report({'ERROR'},str(error));return {'CANCELLED'}
        return {'FINISHED'}


def draw(layout,context):
    scene=context.scene
    layout.operator('octap_motion.shot_overview',text='返回之前的帧',icon='BACK').action='BACK'
    layout.operator('octap_motion.shot_overview',text='进入选中镜头',icon='VIEW_CAMERA').action='ENTER'
    cuts=markers(scene[SOURCE])
    for i,cut in enumerate(cuts):
        end=cuts[i+1].frame-1 if i+1<len(cuts) else scene.frame_end
        op=layout.operator('octap_motion.shot_overview',text=f'{cut.name}   {cut.frame}–{end}')
        op.action='ENTER';op.index=i
