"""Independent numbered starter rigs and reversible per-person assignments."""
import colorsys
import uuid
import bpy
from mathutils import Vector

OWNER='octap_people_owner'
BOT='octap_people_bot'
_changing=set()
_handler=None
_DATA_POOLS=('objects','collections','actions','meshes','armatures','materials','images')


def _remove_created(pools):
    for obj in set(bpy.data.objects)-pools['objects']:bpy.data.objects.remove(obj,do_unlink=True)
    for name in _DATA_POOLS[1:]:
        pool=getattr(bpy.data,name)
        for block in set(pool)-pools[name]:
            if name=='collections':pool.remove(block);continue
            if name=='actions':block.use_fake_user=False
            if block.users==0:pool.remove(block)


def _group_collection(context):
    """Each analyzed clip owns a collection and a separate default placement."""
    from pathlib import Path
    from .storage import read_json
    scene=context.scene;manifest=scene.octap_motion_people.manifest
    if not manifest:return None
    group=next((c for c in scene.collection.children if c.get('octap_people_manifest')==manifest),None)
    if group:return group
    source=read_json(manifest,{}).get('source','视频')
    origin=scene.cursor.location.copy()
    previous=[o for o in scene.objects if o.type=='MESH' and o.get(OWNER) and not o.hide_render]
    if previous:
        low,high=_bounds(previous)
        origin.y=max(origin.y,high.y+max(1.,high.z-low.z)*1.25)
    group=bpy.data.collections.new('OcTap · '+Path(source).stem[:32])
    scene.collection.children.link(group)
    group['octap_people_manifest']=manifest;group['octap_people_origin']=list(origin)
    return group


def ensure(context,identities):
    """Fill only missing mappings; rollback a failed bulk import as one operation."""
    from . import default_characters,characters
    editable(context)
    rows=[p for p in context.scene.octap_motion_people.people if p.identity in identities]
    if {p.identity for p in rows}!=set(identities):raise ValueError('人物分析与结果不匹配，请重新分析')
    for row in rows:
        if row.target:
            if not target_allowed(row,row.target):raise ValueError('请选择未分配的场景角色')
            if context.view_layer.objects.get(row.target.name)!=row.target:
                raise ValueError('请先在当前视图层启用角色集合')
        else:default_characters.resolve(row.character_kind)
    pools={name:set(getattr(bpy.data,name)) for name in _DATA_POOLS}
    selected=list(context.selected_objects);active=context.view_layer.objects.active
    original_target=context.scene.octap_motion.target
    missing=[(row,row.owner_id) for row in rows if not row.target]
    created=[]
    try:
        for row,_owner in missing:created.append(create(context,row,row.character_kind))
    except Exception:
        for row,owner in missing:row.target=None;row.bound_target=None;row.owner_id=owner
        _remove_created(pools)
        context.scene.octap_motion.target=original_target
        characters._select(context,selected,active)
        raise
    return created


def frame_group(context):
    window=context.window
    if not window:return
    area=context.area if context.area and context.area.type=='VIEW_3D' else next((a for a in window.screen.areas if a.type=='VIEW_3D'),None)
    if area is None:return
    region=next((r for r in area.regions if r.type=='WINDOW'),None)
    if region is None:return
    rigs=[p.target for p in context.scene.octap_motion_people.people if p.target]
    for obj in context.selected_objects:obj.select_set(False)
    for rig in rigs:
        if rig.visible_get(view_layer=context.view_layer):rig.select_set(True)
    with context.temp_override(window=window,area=area,region=region):
        bpy.ops.view3d.view_selected(use_all_regions=False)


def color(identity):
    try:index=max(0,int(identity)-1)
    except ValueError:index=sum(map(ord,identity))
    palette=((.12,.57,.95,1),(.96,.34,.16,1),(.21,.76,.42,1),(.69,.34,.94,1),(.96,.69,.13,1),(.12,.75,.76,1))
    return palette[index] if index<len(palette) else (*colorsys.hsv_to_rgb(index*.618034%1,.65,.9),1)


def target_allowed(row,target):
    scene=row.id_data
    return bool(target and target.type=='ARMATURE' and scene.objects.get(target.name)==target
                and not any(other!=row and other.target==target for other in scene.octap_motion_people.people))


def editable(context):
    from . import people_preview,motion
    if context.scene.octap_motion.busy:raise ValueError('任务处理中，请稍后替换角色')
    if people_preview.active(context.scene) or motion.preview_active(context):
        raise ValueError('请先应用或取消预览')


def _visibility(rig,owner,hidden):
    if not rig or not owner or rig.get(OWNER)!=owner:return
    for obj in (rig,*rig.children_recursive):
        if obj.get(OWNER)==owner:
            if bpy.context.view_layer.objects.get(obj.name)==obj:obj.hide_set(hidden)
            obj.hide_render=hidden


def target_changed(row,context):
    """Pointer picker and 'use current' share the same guarded transition."""
    key=row.as_pointer()
    if key in _changing:return
    _changing.add(key)
    old=row.bound_target;new=row.target;s=row.id_data.octap_motion
    try:
        if new==old:return
        editable(context)
        if new and not target_allowed(row,new):raise ValueError('请选择未分配的场景角色')
        if new and context.view_layer.objects.get(new.name)!=new:raise ValueError('请先在当前视图层启用角色集合')
        _visibility(old,row.owner_id,True)
        _visibility(new,row.owner_id,False)
        row.bound_target=new
        s.status='角色已替换，可重新预览动作' if row.id_data.octap_motion_people.result else '对应角色已更新'
        s.status_error=False
    except (ValueError,RuntimeError,ReferenceError) as exc:
        row.target=old;s.status=str(exc);s.status_error=True
    finally:_changing.discard(key)


def assign_current(context,row):
    from .target_sync import resolve_target
    editable(context)
    target=resolve_target(context)
    if not target_allowed(row,target):raise ValueError('请选择未分配的场景角色')
    row.target=target
    if row.target!=target:raise ValueError(context.scene.octap_motion.status)


def _bounds(objects):
    points=[obj.matrix_world@Vector(p) for obj in objects if obj.type=='MESH' for p in obj.bound_box]
    if not points:raise ValueError('默认角色缺少模型')
    return Vector(tuple(min(p[i] for p in points) for i in range(3))),Vector(tuple(max(p[i] for p in points) for i in range(3)))


def _select(context,rig):
    for obj in context.selected_objects:obj.select_set(False)
    rig.select_set(True);context.view_layer.objects.active=rig
    context.scene.octap_motion.target=rig


def create(context,row,kind):
    """Create a separate FBX instance; a repeated choice reuses this person's rig."""
    from . import default_characters,motion
    editable(context)
    if context.object and context.object.mode!='OBJECT':raise ValueError('请先切换到物体模式')
    if kind not in default_characters.CHARACTERS:raise ValueError('未知默认角色')
    if not row.owner_id:row.owner_id=uuid.uuid4().hex
    owned=next((o for o in context.scene.objects if o.type=='ARMATURE' and o.get(OWNER)==row.owner_id and o.get(BOT)==kind),None)
    if owned:
        if context.view_layer.objects.get(owned.name)!=owned:raise ValueError('请先在当前视图层启用角色集合')
        row.target=owned
        if row.target!=owned:raise ValueError(context.scene.octap_motion.status)
        _visibility(owned,row.owner_id,False);_select(context,owned)
        row.character_kind=kind
        return owned
    record=default_characters.resolve(kind)
    pools={name:set(getattr(bpy.data,name)) for name in _DATA_POOLS}
    selected=list(context.selected_objects);active=context.view_layer.objects.active
    old_target=row.target
    try:
        result=default_characters.import_record(context,record)
        rig=result['armature'];objects=result['objects']
        if not rig or rig.type!='ARMATURE':raise ValueError('默认角色缺少骨架')
        # Starter objects and their materials are independent from existing scene rigs.
        collection=bpy.data.collections.new(f'OcTap · 人物 {row.identity} · {record["title"]}')
        group=_group_collection(context)
        (group or context.scene.collection).children.link(collection);collection[OWNER]=row.owner_id
        for obj in objects:
            obj[OWNER]=row.owner_id;collection.objects.link(obj)
            for previous in list(obj.users_collection):
                if previous!=collection:previous.objects.unlink(obj)
        rig[BOT]=kind;rig['octap_person_id']=row.identity
        rig['octap_default_character_sha256']=record['sha256']
        rig.name=f'人物 {row.identity} · {record["title"]}'
        tint=color(row.identity);materials={}
        meshes=[o for o in objects if o.type=='MESH']
        body=max(meshes,key=lambda obj:len(obj.data.vertices),default=None)
        for obj in meshes:
            factor=1. if obj==body or 'surface' in obj.name.lower() else .22
            rgba=tuple(c*factor for c in tint[:3])+(1.,);obj.color=rgba
            for slot in obj.material_slots:
                original=slot.material;key=(original.as_pointer() if original else 0,factor)
                material=materials.get(key)
                if material is None:
                    material=original.copy() if original else bpy.data.materials.new('OcTap Person')
                    material.name=f'人物 {row.identity} · {original.name if original else "颜色"}'
                    material.diffuse_color=rgba
                    if material.use_nodes:
                        for node in material.node_tree.nodes:
                            if node.type=='BSDF_PRINCIPLED':
                                socket=node.inputs.get('Base Color')
                                for link in list(socket.links):material.node_tree.links.remove(link)
                                socket.default_value=rgba
                    materials[key]=material
                slot.material=material
            if not obj.material_slots:
                material=bpy.data.materials.new(f'人物 {row.identity} · 颜色');material.diffuse_color=rgba
                obj.data.materials.append(material)
        context.view_layer.update()
        low,high=_bounds(objects)
        if old_target:
            shift=old_target.matrix_world.translation-rig.matrix_world.translation
        else:
            people=list(context.scene.octap_motion_people.people);index=people.index(row)
            spacing=max(high.x-low.x,high.z-low.z,1.)*1.15
            location=Vector(group['octap_people_origin']) if group else context.scene.cursor.location.copy()
            location.x+=(index-(len(people)-1)/2)*spacing
            shift=location-Vector(((low.x+high.x)/2,(low.y+high.y)/2,low.z))
        for obj in objects:
            if obj.parent not in objects:obj.matrix_world.translation+=shift
        context.view_layer.update()
        row.target=rig
        if row.target!=rig:raise ValueError(context.scene.octap_motion.status)
        _select(context,rig)
        row.character_kind=kind
        return rig
    except Exception:
        row.target=old_target
        _remove_created(pools)
        from .characters import _select as restore_selection
        restore_selection(context,[o for o in selected if context.scene.objects.get(o.name)==o],active)
        raise


def draw_badges():
    """Screen-facing numbers follow the current mapped head at any viewport size."""
    from bpy_extras.view3d_utils import location_3d_to_region_2d
    from . import characters,sidebar_widgets as paint
    import gpu
    context=bpy.context;scene=context.scene;region=context.region
    group=getattr(scene,'octap_motion_people',None)
    if not group or group.mode!='PEOPLE' or not context.space_data.overlay.show_overlays:return
    scale=context.preferences.system.ui_scale
    gpu.state.blend_set('ALPHA')
    try:
        for row in group.people:
            target=row.target
            if not target or scene.objects.get(target.name)!=target or not target.visible_get(view_layer=context.view_layer):continue
            head=target.pose.bones.get(characters.auto_mapping(target).get('head',''))
            point=target.matrix_world@(head.tail if head else Vector((0,0,0)))
            screen=location_3d_to_region_2d(region,context.region_data,point)
            if screen is None:continue
            x,y=screen.x,screen.y+22*scale;size=max(24,12+8*len(row.identity))*scale
            if not 0<x<region.width or not 0<y<region.height:continue
            rect=(x-size/2,y-12*scale,size,24*scale)
            paint.rounded(rect,color(row.identity),radius=12*scale)
            paint.label(row.identity,rect,13*scale,(1,1,1,1),True)
    except (ReferenceError,RuntimeError):pass
    finally:gpu.state.blend_set('NONE')


def register():
    global _handler
    if not bpy.app.background and _handler is None:
        _handler=bpy.types.SpaceView3D.draw_handler_add(draw_badges,(),'WINDOW','POST_PIXEL')


def unregister():
    global _handler
    if _handler is not None:bpy.types.SpaceView3D.draw_handler_remove(_handler,'WINDOW');_handler=None
    _changing.clear()
