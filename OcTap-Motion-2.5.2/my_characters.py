"""Local character assets shared by previs, animation, and the Motion agent."""
from pathlib import Path
import os
import re
import subprocess
import tempfile
import uuid

import bpy
from mathutils import Vector
from bpy.props import BoolProperty, EnumProperty, StringProperty
from . import characters, motion, previs_cast, storage


def _folder():
    return storage.data_root() / 'my-characters'


def _index():
    path = _folder() / 'catalog.json'
    if not path.exists():
        return {'default': '', 'items': {}}
    data = storage.read_json(path)
    if not isinstance(data,dict) or not isinstance(data.get('items'),dict):
        raise ValueError('我的角色目录无法读取，请检查本机资源')
    if not isinstance(data.get('default',''),str):
        raise ValueError('默认角色记录异常')
    for key,item in data['items'].items():
        _asset_path(key)
        if not isinstance(item,dict) or not all(isinstance(item.get(field),str) and item[field]
                                              for field in ('title','collection','sha256')):
            raise ValueError('本机角色记录不完整，请检查角色目录')
    return data


def _asset_path(key):
    if not isinstance(key,str) or not re.fullmatch('[0-9a-f]{32}',key):
        raise ValueError('无效的角色标识')
    return _folder() / (key+'.blend')


def default_info():
    catalog = _index()
    key = catalog.get('default')
    if not key:
        return None
    if key not in catalog['items']:
        raise ValueError('默认角色已失效，请重新指定')
    return catalog['items'][key]


def pending(settings):
    """An explicit choice, including built-in, wins over a machine preference."""
    return (not settings.is_property_set('cast_source') and not settings.cast_target
            and not settings.previs_result and not settings.original_scene
            and bool(default_info()))


def _activate(context,rig,*,lead=True):
    from . import operators
    previs_cast.character_source(context.scene,rig)
    characters._select(context,[rig])
    state=context.scene.octap_motion
    state.target=rig
    operators.refresh_mapping(context,fill_missing=True)
    settings=context.scene.octap_motion_shots
    settings.cast_source='SCENE'
    settings.cast_target=rig
    settings.cast_lead_only=lead
    state.status='已选角色 · '+rig.name
    return rig


def _guard(context):
    state=context.scene.octap_motion
    if context.mode!='OBJECT':
        raise ValueError('请先切换到物体模式')
    if state.busy or state.preview_active or motion.preview_active(context) or any(
        context.scene.get(key) for key in ('octap_agent_animation_preview','octap_previs_transaction',
        'octap_blockout_transaction','octap_previs_replacement','octap_agent_prop_preview')):
        raise ValueError('请先完成任务、应用或取消预览')


def _mesh_input(context,objects,auto_bind):
    meshes=[o for o in objects if o.type=='MESH' and o.data.vertices and not o.get('octap_reference_widget')]
    if not meshes:
        raise ValueError('未找到角色网格')
    if not auto_bind:
        characters._select(context,meshes)
        state=context.scene.octap_motion
        state.target=None
        state.source_mode='BINDING'
        state.status='请先定位关节'
        return None
    if any(characters.binding_rig(o) for o in meshes):
        raise ValueError('请单独选择一组未绑定网格')
    characters._select(context,meshes)
    guides=characters.create_guides(context)
    context.view_layer.update()
    rig=characters.build_rig(context,guides,register_profile=False)
    context.view_layer.update()
    rig.name=meshes[0].name+' · 绑定'
    return rig


def _prepare(context,rig,imported=False):
    """Never write animation to a foreign control rig or overwrite an existing Action."""
    from . import rig_adapter
    _,parts,names=previs_cast.character_source(context.scene,rig)
    proxy=rig_adapter.is_arp(rig) or rig.library or rig.data.library
    if not proxy:
        try:
            motion.assert_fk_target(rig,names)
        except ValueError:
            if characters.rig_kind(rig)=='RIGIFY_META':
                raise
            proxy=True
    if proxy:
        made=previs_cast.make(context,rig,context.scene)
        target=made['armature']
        target.name=rig.name+' · 动作副本'
        target.location=rig.matrix_world.translation
        context.view_layer.update()
        motion.assert_fk_target(target,previs_cast.mapping(target))
        # Keep the original and its display state recoverable; only newly imported
        # objects are hidden. Scene originals are never moved into a different collection.
        if imported:
            for obj in [rig,*parts]:
                obj.hide_set(True)
                obj.hide_render=True
        else:
            # A linked or animated scene original can be shared by other
            # shots. Place the working copy beside it and leave it intact.
            bounds=[(obj.matrix_world @ Vector(v)).x for obj in parts for v in obj.bound_box]
            target.location.x+=max(.1,(max(bounds)-min(bounds))*1.15)
            context.view_layer.update()
        return target
    return rig


def _read_file(context,path):
    if not path.is_file() or path.suffix.lower() not in {'.blend','.fbx','.glb','.gltf'}:
        raise ValueError('请选择 Blender、FBX 或 GLB / glTF 角色文件')
    if path.suffix.lower()!='.blend':
        return motion.import_character(context,path,image_search=False)['objects']
    if bpy.data.filepath and path==Path(bpy.data.filepath).resolve():
        raise ValueError('当前工程请用「使用选中角色」')
    # Append only. Never open the supplied file over the current scene.
    with bpy.data.libraries.load(str(path),link=False) as (src,dst):
        dst.objects=list(src.objects)
    objects=[o for o in dst.objects if o and o.type in {'ARMATURE','MESH'}]
    shapes={b.custom_shape for o in objects if o.type=='ARMATURE' for b in o.pose.bones if b.custom_shape}
    objects=[o for o in objects if o not in shapes and not o.get('octap_reference_widget')]
    for ob in objects:
        context.scene.collection.objects.link(ob)
        ob.hide_viewport=False
    context.view_layer.update()
    for ob in objects:
        ob.hide_set(False)
    return objects


def use(context,*,filepath='',object_name='',auto_bind=True):
    from . import character_assets
    _guard(context)
    old=list(context.selected_objects)
    active=context.view_layer.objects.active
    scene=context.scene
    state=scene.octap_motion
    settings=scene.octap_motion_shots
    previous=(state.target,settings.cast_source,settings.cast_target,settings.cast_lead_only)
    unset=not settings.is_property_set('cast_source')
    before={k:set(getattr(bpy.data,k)) for k in ('objects','collections','actions')}
    visibility={}
    try:
        if filepath:
            path=Path(bpy.path.abspath(filepath)).expanduser().resolve()
            objects=_read_file(context,path)
            candidates=[ob for ob in objects if ob.type=='ARMATURE' and previs_cast.source_parts(scene,ob)]
            if object_name:
                candidates=[ob for ob in candidates if ob.name==object_name]
                if not candidates:raise ValueError('文件中未找到指定角色')
            if len(candidates)>1:
                if not len(previs_cast.scene_rigs(scene)):
                    raise ValueError('缺少可识别的人形绑定')
                settings.cast_source='SCENE'
                settings.cast_target=None
                state.status='已导入多个角色，请选择场景角色'
                return None
            rig=candidates[0] if candidates else None
            if not rig and any(o.type=='ARMATURE' for o in objects):
                raise ValueError('骨架缺少蒙皮网格，请检查绑定')
        else:
            obj=scene.objects.get(object_name) if object_name else active
            if not obj or obj.type not in {'ARMATURE','MESH'}:
                raise ValueError('请点选角色骨架或人形网格')
            rig=characters.binding_rig(obj)
            objects=[obj] if object_name or obj not in old else old
        for ob in objects:
            if ob in before['objects'] and ob.name in context.view_layer.objects:
                visibility[ob]=(ob.hide_get(),ob.hide_render)
        if rig:
            if 'octap_previs_actor' in rig and not filepath:
                raise ValueError('预演人物请先保存到我的角色')
            for ob in [rig,*previs_cast.source_parts(scene,rig)]:
                if ob in before['objects'] and ob.name in context.view_layer.objects:
                    visibility[ob]=(ob.hide_get(),ob.hide_render)
            rig=_prepare(context,rig,bool(filepath))
            if filepath and rig.name.partition('.')[0].lower() in {'armature','rig','skeleton'}:
                rig.name=path.stem
        else:
            rig=_mesh_input(context,objects,auto_bind)
            if not rig:return None
        return _activate(context,rig)
    except Exception:
        state.target,settings.cast_source,settings.cast_target,settings.cast_lead_only=previous
        if unset:settings.property_unset('cast_source')
        character_assets.cleanup_imported({k:list(set(getattr(bpy.data,k))-ids) for k,ids in before.items()})
        for ob,(hide,render) in visibility.items():
            ob.hide_set(hide)
            ob.hide_render=render
        characters._select(context,old,active)
        raise


def _pack(context,rig,path):
    """Save a self-contained FK template without the user's animation or job."""
    made=previs_cast.make(context,rig,context.scene)
    collection=bpy.data.collections.new('OcTap Character')
    try:
        for obj in made['objects']:
            collection.objects.link(obj)
        proxy=made['armature']
        proxy.name=rig.name+' · 默认'
        for key in ('octap_rigify_template','octap_source_for_proxy'):
            if key in proxy:del proxy[key]
        for ob in made['objects']:
            for key in ('octap_source_object','octap_source','octap_source_for_proxy'):
                if key in ob:del ob[key]
        with tempfile.TemporaryDirectory(dir=path.parent,prefix='pack-') as tmp:
            root=Path(tmp)
            bpy.data.libraries.write(str(root/'input.blend'),{collection},path_remap='ABSOLUTE',compress=True)
            env=dict(os.environ)
            for k in ('BLENDER_USER_RESOURCES','BLENDER_USER_CONFIG','BLENDER_USER_SCRIPTS','BLENDER_USER_EXTENSIONS',
                      'BLENDER_USER_DATAFILES','TMP','TEMP'):
                (root/k).mkdir()
                env[k]=str(root/k)
            cmd=[bpy.app.binary_path,'-b','--factory-startup','--disable-autoexec','--offline-mode','-t','2',
                 '--python-exit-code','1','--python',str(Path(__file__).with_name('previs_pack_character.py')),
                 '--',str(root/'input.blend'),str(root/'packed.blend'),collection.name]
            result=subprocess.run(cmd,cwd=root,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                                  creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
            if result.returncode or not (root/'packed.blend').is_file():
                raise ValueError('无法保存角色，请检查外部贴图和依赖')
            (root/'packed.blend').replace(path)
        return collection.name
    finally:
        bpy.data.collections.remove(collection)
        for obj in reversed(made['objects']):
            data=obj.data
            bpy.data.objects.remove(obj,do_unlink=True)
            if data and not data.users:
                if isinstance(data,bpy.types.Mesh):bpy.data.meshes.remove(data)
                elif isinstance(data,bpy.types.Armature):bpy.data.armatures.remove(data)


def save_default(context,rig):
    _guard(context)
    if rig is None:raise ValueError('请先选择角色')
    previs_cast.character_source(context.scene,rig)
    catalog=_index()
    key=uuid.uuid4().hex
    path=_asset_path(key)
    path.parent.mkdir(parents=True,exist_ok=True)
    selected=list(context.selected_objects)
    active=context.view_layer.objects.active
    try:
        collection=_pack(context,rig,path)
        item=dict(id=key,title=rig.name,sha256=storage.file_hash(path),collection=collection)
        catalog['items'][key]=item
        catalog['default']=key
        storage.atomic_json(_folder()/'catalog.json',catalog)
    finally:
        characters._select(context,selected,active)
    return item


def restore_builtin(context):
    _guard(context)
    catalog=_index()
    catalog['default']=''
    storage.atomic_json(_folder()/'catalog.json',catalog)
    settings=context.scene.octap_motion_shots
    settings.cast_source='BUILTIN'
    settings.cast_target=None
    settings.cast_lead_only=False
    context.scene.octap_motion.status='已恢复内置角色'


def load(context,key=''):
    from . import character_assets
    _guard(context)
    catalog=_index()
    key=key or catalog.get('default')
    item=catalog['items'].get(key)
    if not item:raise ValueError('请先在我的角色中设为默认')
    path=_asset_path(key)
    if not path.is_file() or storage.file_hash(path)!=item['sha256']:
        raise ValueError('本机角色文件缺失或已变更，请重新导入')
    for obj in context.scene.objects:
        if obj.type=='ARMATURE' and obj.get('octap_local_character')==key and obj.visible_get() and not obj.get('octap_previs_actor'):
            return _activate(context,obj)
    result=character_assets.append_character(context,path,collection_name=item['collection'])
    try:
        rig=result['armature']
        rig.name=item['title']
        rig['octap_local_character']=key
        return _activate(context,rig)
    except Exception:
        character_assets.cleanup_imported(result)
        raise


def lead_identity(shots):
    # Prefer the recurring main performer, excluding fragments and crowd fillers.
    scores={}
    for shot in shots:
        for actor in shot.get('actors',()):
            if any(actor.get(k) for k in ('occluded_passer','exposure_outline','schematic')):
                continue
            key=str(actor.get('display_color_id') or actor.get('color_id') or actor['id'])
            if key=='0':continue
            scores[key]=scores.get(key,0)+max(1,shot.get('end',1)-shot.get('first',0))
    return max(scores,key=scores.get,default='')


def ensure_cast(context):
    settings=context.scene.octap_motion_shots
    if pending(settings):
        load(context)
    if settings.cast_source=='SCENE':
        if settings.cast_target:
            previs_cast.character_source(context.scene,settings.cast_target)
        elif not any(row.target for row in settings.cast_overrides):
            raise ValueError('请先选择自定义角色')
    return settings.cast_target if settings.cast_source=='SCENE' else None


def inventory(context):
    catalog=_index()
    return dict(default_id=catalog.get('default',''),
                local=[dict(id=k,title=item['title'],available=_asset_path(k).is_file())
                       for k,item in catalog['items'].items()],
                scene=[rig.name for rig in previs_cast.scene_rigs(context.scene)
                       if 'octap_previs_actor' not in rig],
                selected=context.scene.octap_motion.target.name if context.scene.octap_motion.target else '')


def route(context,action,*,filepath='',object_name='',asset_id='',auto_bind=True,cast=False):
    from .licensing import require_authorized
    require_authorized()
    settings=context.scene.octap_motion_shots
    if action=='IMPORT':
        if not filepath:raise ValueError('请选择角色文件')
        rig=use(context,filepath=filepath,object_name=object_name,auto_bind=auto_bind)
    elif action=='SELECT':
        rig=use(context,object_name=object_name,auto_bind=auto_bind)
    elif action=='DEFAULT':
        rig=load(context,asset_id)
    elif action=='SAVE':
        rig=settings.cast_target if cast else context.scene.octap_motion.target
        if not rig:raise ValueError('请先选择要保存的角色')
        item=save_default(context,rig)
        if 'octap_previs_actor' not in rig:
            settings.cast_source='SCENE'
            settings.cast_target=rig
            settings.cast_lead_only=True
        context.scene.octap_motion.status='已设为默认 · '+item['title']
    elif action=='RESET':
        restore_builtin(context)
        rig=None
    else:
        raise ValueError('未知角色操作')
    return dict(character=rig.name if rig else '',status=context.scene.octap_motion.status)


class OM_OT_MyCharacter(bpy.types.Operator):
    bl_idname='octap_motion.my_character'
    bl_label='我的角色'
    bl_options={'UNDO'}
    action:EnumProperty(items=[('IMPORT','导入角色','从本地文件新建角色，保留原文件'),
        ('SELECT','使用选中角色','选骨架或一组网格，未绑定时创建自动绑定副本'),
        ('DEFAULT','使用保存的角色','从本机角色目录加载'),
        ('SAVE','设为默认','将可编辑角色副本保存到本机，新工程使用此角色'),
        ('RESET','恢复内置','取消本机默认，保留已保存的角色')])
    filepath:StringProperty(subtype='FILE_PATH',options={'SKIP_SAVE'})
    filter_glob:StringProperty(default='*.blend;*.fbx;*.glb;*.gltf',options={'HIDDEN'})
    auto_bind:BoolProperty(name='自动绑定无骨架人形',default=True,description='取消勾选可先手动定位关节')
    cast:BoolProperty(options={'HIDDEN','SKIP_SAVE'})
    asset_id:StringProperty(options={'HIDDEN','SKIP_SAVE'})
    @classmethod
    def description(cls,context,properties):
        prop=bpy.ops.octap_motion.my_character.get_rna_type().properties['action']
        item=prop.enum_items.get(properties.action)
        return item.description if item else cls.bl_label
    def invoke(self,context,event):
        if self.action=='IMPORT':
            context.window_manager.fileselect_add(self)
            return {'RUNNING_MODAL'}
        return self.execute(context)
    def draw(self,context):
        self.layout.prop(self,'auto_bind')
    def execute(self,context):
        try:
            result=route(context,self.action,filepath=self.filepath,auto_bind=self.auto_bind,
                         cast=self.cast,asset_id=self.asset_id)
            self.report({'INFO'},result['status'])
            return {'FINISHED'}
        except Exception as error:
            self.report({'ERROR'},str(error))
            return {'CANCELLED'}


def button(row,action,title,icon='NONE',cast=False):
    op=row.operator('octap_motion.my_character',text=title,icon=icon)
    op.action=action
    op.cast=cast
    return op


class OM_MT_MyCharacters(bpy.types.Menu):
    bl_idname='OM_MT_MyCharacters'
    bl_label='我的角色'
    def draw(self,context):
        catalog=_index()
        for key,item in reversed(list(catalog['items'].items())):
            op=button(self.layout,'DEFAULT',item['title'],'CHECKMARK' if key==catalog.get('default') else 'ARMATURE_DATA')
            op.asset_id=key
        if catalog.get('default'):
            self.layout.separator()
            button(self.layout,'RESET','恢复内置角色','LOOP_BACK')


def draw(layout,context,*,cast=False,show_import=True):
    settings=context.scene.octap_motion_shots
    box=layout.column(align=True)
    box.enabled=not context.scene.octap_motion.busy
    if show_import:
        row=box.row(align=True)
        button(row,'IMPORT','导入角色','IMPORT')
        button(row,'SELECT','使用选中角色','RESTRICT_SELECT_OFF')
    try:
        data=_index()
        item=default_info()
    except (ValueError,OSError) as error:
        box.label(text=str(error),icon='ERROR')
        return
    target=settings.cast_target if cast else context.scene.octap_motion.target
    if target or data['items']:
        row=box.row(align=True)
        if target:button(row,'SAVE','设为默认','SOLO_ON',cast)
        if data['items']:row.menu('OM_MT_MyCharacters',text='我的角色',icon='DOWNARROW_HLT')
    if item:
        button(box,'DEFAULT','默认 · '+item['title'],'ARMATURE_DATA')


def register():
    for cls in (OM_OT_MyCharacter,OM_MT_MyCharacters):
        bpy.utils.register_class(cls)


def unregister():
    for cls in (OM_MT_MyCharacters,OM_OT_MyCharacter):
        bpy.utils.unregister_class(cls)
