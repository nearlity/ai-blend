"""Select, preserve and retarget the user's characters without editing their source rigs."""
import uuid
from pathlib import Path
import bpy
from bpy.props import EnumProperty, IntProperty, PointerProperty, StringProperty
from mathutils import Vector, Matrix
from . import base_bodies, characters, resource_browser, library_actions
from .previs_geometry import PARENTS
from .previs_person import character
from .previs_cast_fit import normalize_for_previs, align_custom_feet
from .storage import file_hash

RIGIFY=('DEF-spine','DEF-thigh.L','DEF-thigh.R','DEF-spine.001','DEF-shin.L','DEF-shin.R','DEF-spine.002','DEF-foot.L','DEF-foot.R','DEF-spine.003','DEF-toe.L','DEF-toe.R','DEF-spine.004','DEF-shoulder.L','DEF-shoulder.R','DEF-spine.006','DEF-upper_arm.L','DEF-upper_arm.R','DEF-forearm.L','DEF-forearm.R','DEF-hand.L','DEF-hand.R','DEF-f_middle.01.L','DEF-f_middle.01.R')


def mapping(rig):
    out=characters.auto_mapping(rig,fill_missing=True)
    for name,alias in zip(base_bodies.NAMES,RIGIFY):
        if name in rig.data.bones:out[name]=name
        elif alias in rig.data.bones:out[name]=alias
    return out


def humanoid_mapping(rig):
    names=mapping(rig)
    characters.validate_mapping(rig,{k:v for k,v in names.items() if k in characters.ALIASES})
    return names


def _humanoid(rig):
    try:
        humanoid_mapping(rig)
    except ValueError:
        return False
    return True


def scene_rigs(scene):
    """Offer one selectable armature for each character with a body in this scene."""
    rigs={obj for obj in scene.objects if obj.type=='ARMATURE' and obj.data.bones}
    shapes={bone.custom_shape for rig in rigs for bone in rig.pose.bones if bone.custom_shape}
    bound={obj.find_armature() for obj in scene.objects if obj.type=='MESH'
           and obj not in shapes and not obj.get('octap_reference_widget')}
    return sorted((rig for rig in rigs & bound if _humanoid(rig)),key=lambda rig:rig.name.casefold())


def _poll(self,obj):
    scene=self.id_data
    return bool(obj.type=='ARMATURE' and obj.data.bones and scene.objects.get(obj.name)==obj
                and source_parts(scene,obj) and _humanoid(obj))


class OM_CastSlot(bpy.types.PropertyGroup):
    identity:IntProperty(name='人物编号',default=1,min=1,max=30,soft_max=30)
    target:PointerProperty(name='场景角色',type=bpy.types.Object,poll=_poll)
    picker_id:StringProperty(options={'HIDDEN'})


@bpy.app.handlers.persistent
def repair_legacy_slots(_scene=None):
    for scene in bpy.data.scenes:
        if scene.library:
            continue
        settings=scene.octap_motion_shots
        slots=settings.cast_overrides
        for owner,field in [(settings,'cast_target'),*((row,'target') for row in slots)]:
            previous=getattr(owner,field)
            if previous and previous.type=='MESH':
                if previous.get('octap_reference_widget'):
                    setattr(owner,field,None)
                    continue
                rig=character(previous)
                if rig and previous in source_parts(settings.original_scene or scene,rig):
                    setattr(owner,field,rig)
        # Older Blender files may have the number in ID-property storage.
        # Blender 5 stores the registered RNA property separately.
        identities=[row.get('identity',row.identity) for row in slots]
        used=set(identities)
        available=iter(i for i in range(1,31) if i not in used)
        for row,identity in zip(slots,identities):
            if not 1<=identity<=30:
                row.identity=next(available,30)
                if row.get('identity',row.identity)!=row.identity:
                    row['identity']=row.identity


def choice(settings,identity,matched_identity=None):
    # A per-track assignment takes precedence over the independently matched performer.
    for candidate in (identity, matched_identity):
        if candidate is not None:
            targets={row.target for row in settings.cast_overrides
                     if str(row.identity)==str(candidate) and row.target}
            if len(targets)>1:raise ValueError(f'人物 {candidate} 已指定多个角色，请保留一个')
            if targets:return next(iter(targets))
    if getattr(settings,'cast_lead_only',False) and settings.lead_identity:
        performer=str(matched_identity or identity)
        if performer!=settings.lead_identity:return None
    return settings.cast_target if settings.cast_source=='SCENE' else None


def copy_settings(source,target):
    target.cast_source=source.cast_source
    target.cast_target=source.cast_target
    target.cast_lead_only=source.cast_lead_only
    target.lead_identity=source.lead_identity
    for old in source.cast_overrides:
        row=target.cast_overrides.add();row.identity=old.identity;row.target=old.target


def signature(settings):
    def name(obj):
        return obj.name_full if obj else ''
    selected=name(settings.cast_target) if settings.cast_source=='SCENE' else ''
    if selected and getattr(settings,'cast_lead_only',False):selected='lead:'+selected
    return [selected,
            [[row.identity,name(row.target)] for row in settings.cast_overrides if row.target]]


def source_parts(scene,rig):
    shapes={bone.custom_shape for bone in rig.pose.bones if bone.custom_shape}
    return [o for o in scene.objects if o.type=='MESH' and o not in shapes
            and not o.get('octap_reference_widget') and o.find_armature()==rig]


def character_source(scene,source):
    rig=character(source)
    if rig is None:raise ValueError('所选角色尚无骨架，请先在绑定页完成五点绑定')
    from . import previs_rigify
    if previs_rigify.metarig(rig):
        raise ValueError('请选择已生成的 Rigify 控制骨架。先在元骨架上点击 Generate Rig，再把模型绑定到生成的 rig。')
    parts=source_parts(scene,rig)
    if not parts:raise ValueError('所选骨架缺少已蒙皮网格')
    names=humanoid_mapping(rig)
    return rig,parts,names


def make(context,source,source_scene,*,pose_chain=False):
    from . import rig_adapter
    rig,parts,names=character_source(source_scene,source)
    arp=rig_adapter.is_arp(rig)
    canonical=base_bodies.NAMES
    rename={v:k for k,v in names.items() if k in canonical}
    # Rebuild a deformation-only FK skeleton. Copy rest geometry in scene units
    # and retain every weighted finger/twist group, UV layer and material slot.
    world=rig.matrix_world.copy()
    origin=world.translation.copy()
    body_space=Matrix.Translation(-origin)
    rmat=body_space@world
    references=rig_adapter.reference_for_copy(rig,names,rmat)
    mats={b.name:rmat@b.matrix_local for b in rig.data.bones}
    target=bpy.data.objects.new(rig.name+' · 预演',bpy.data.armatures.new(rig.name+' · FK'))
    context.scene.collection.objects.link(target)
    for obj in context.selected_objects:obj.select_set(False)
    target.select_set(True);context.view_layer.objects.active=target
    bpy.ops.object.mode_set(mode='EDIT')
    eb=target.data.edit_bones
    try:
        for i,name in enumerate(canonical):
            b=eb.new(name);source_b=rig.data.bones.get(names.get(name,''))
            if source_b:
                b.head=rmat@source_b.head_local;b.tail=rmat@source_b.tail_local
                b.align_roll(mats[source_b.name].col[2].xyz)
            else:
                p=eb[canonical[PARENTS[i]]]
                b.head=p.tail;b.tail=b.head+(p.tail-p.head).normalized()*.04
                b.use_deform=False
            if i:b.parent=eb[canonical[PARENTS[i]]]
        if pose_chain:
            # FBX tails may be display-only nubs. A two-bone IK chain must
            # terminate at the wrist, not at the importer-selected tail.
            for side in ('left_', 'right_'):
                for parent,child in (('upper_arm','forearm'),('forearm','hand')):
                    a,b=eb[side+parent],eb[side+child]
                    if (b.head-a.head).length>1e-4 and (b.head-a.tail).length>1e-5:
                        axis=a.z_axis.copy()
                        a.tail=b.head
                        a.align_roll(axis)
        weighted={g.name for obj in parts for g in obj.vertex_groups}
        needed={b.name for b in rig.data.bones if b.name in weighted and b.name not in rename}
        for source_b in rig.data.bones:
            if source_b.name not in needed:continue
            b=eb.new(source_b.name)
            if b.name!=source_b.name:raise ValueError('角色骨骼名称与内部映射冲突')
            b.head=rmat@source_b.head_local;b.tail=rmat@source_b.tail_local
            b.align_roll(mats[source_b.name].col[2].xyz)
        for n in needed:
            parent=rig.data.bones[n].parent
            while parent and parent.name not in rename and parent.name not in needed:parent=parent.parent
            eb[n].parent=eb.get(rename.get(parent.name,parent.name)) if parent else eb['hips']
        if arp:
            target['octap_arp_segments']=rig_adapter.attach_segments(eb,needed)
    finally:bpy.ops.object.mode_set(mode='OBJECT')
    meshes=[]
    for obj in parts:
        mesh=obj.copy();mesh.data=obj.data.copy();mesh.animation_data_clear()
        mesh.parent=target;mesh.parent_type='OBJECT';mesh.matrix_parent_inverse=Matrix.Identity(4)
        mesh.matrix_basis=Matrix.Identity(4)
        mesh.data.transform(body_space@obj.matrix_world,shape_keys=True)
        keys=mesh.data.shape_keys
        if keys and keys.animation_data:
            # A copied corrective shape must follow the new FK pose. Blender
            # copies driver variables with their original ID pointers.
            for curve in keys.animation_data.drivers:
                for variable in curve.driver.variables:
                    for channel in variable.targets:
                        if channel.id==rig:
                            channel.id=target
                            if channel.bone_target in rename:
                                channel.bone_target=rename[channel.bone_target]
                            if 'pose.bones[' in channel.data_path:
                                for old,new in rename.items():
                                    channel.data_path=channel.data_path.replace(
                                        'pose.bones["'+bpy.utils.escape_identifier(old)+'"]',
                                        'pose.bones["'+new+'"]')
                        elif channel.id==obj:
                            channel.id=mesh
        mesh.constraints.clear()
        for mod in list(mesh.modifiers):
            if mod.type=='ARMATURE':mesh.modifiers.remove(mod)
        for g in mesh.vertex_groups:
            if g.name in rename:g.name=rename[g.name]
        mod=mesh.modifiers.new('预演蒙皮','ARMATURE');mod.object=target
        context.scene.collection.objects.link(mesh);meshes.append(mesh)
        mesh.hide_render=False;mesh.hide_viewport=False
    # A saved block preset keeps its rigid parts when recoloured or resized.
    if arp or rig.get('octap_adapted_arp'):
        target['octap_adapted_arp']=True
    if rig.get('octap_weight_method'):
        target['octap_weight_method']=rig['octap_weight_method']
    if rig.get('octap_generated') or rig.get('octap_binding_copy'):
        target['octap_binding_copy']=True
    rig_adapter.preserve_reference(target,references)
    if rig.get('octap_block_preset') in {'REFERENCE', 'CLASSIC'}:
        target['octap_cast_rigid_torso'] = 'hips'
    elif rig.get('octap_cast_rigid_torso'):
        target['octap_cast_rigid_torso'] = rig['octap_cast_rigid_torso']
    elif any(obj.get('octap_weight_method') == 'rigid_segments' for obj in parts):
        target['octap_cast_rigid_torso'] = 'chest'
    target['octap_custom_character']=rig.name_full
    from . import previs_rigify
    if previs_rigify.generated(rig):
        target['octap_rigify_template']=rig
    target['octap_previs_character_family']='CUSTOM'
    from .previs_widgets import standard_character, attach
    if standard_character(rig):
        target['octap_standard_cast_controls']=True
        attach(target)
    elif target.get('octap_adapted_arp') or target.get('octap_binding_copy'):
        attach(target)
    return dict(armature=target,objects=[target,*meshes],actions=[])


def _library_choices(self,context):
    global _menu
    _menu=resource_browser.character_choices(library_actions.root(context)) if context else []
    return _menu


def load_cast_character(context,asset,picker_id,*,root=None):
    settings=context.scene.octap_motion_shots
    if picker_id:
        slot=next((row for row in settings.cast_overrides if row.picker_id==picker_id),None)
        if slot is None:raise ValueError('指定人物已移除，请重新选择人物')
        label=f'人物 {slot.identity}'
    elif settings.cast_source=='SCENE':
        slot=None
        label='默认角色'
    else:
        raise ValueError('请先选择自定义角色')
    result=resource_browser.load_character(context,asset,root=root,
                        validate=lambda rig:character_source(context.scene,rig))
    rig=result['armature']
    if slot is None:settings.cast_target=rig
    else:slot.target=rig
    context.scene.octap_motion.status=f"已为{label}选择 {result['character']['title']}"
    return result


class OM_OT_Cast(bpy.types.Operator):
    bl_idname='octap_motion.cast_character'
    bl_label='角色选择'
    action:EnumProperty(items=[(n,t,'') for n,t in [('ADD','逐人指定'),('REMOVE','移除'),('PICK','按名称选择'),('SAVE','保存角色到资产库'),('BIND','前往绑定'),('BROWSE','打开或收起角色目录')]])
    index:IntProperty(default=-1)
    picker_id:StringProperty(options={'HIDDEN','SKIP_SAVE'})
    asset:EnumProperty(name='资产库角色',items=_library_choices)
    title:StringProperty(name='角色名称')
    def invoke(self,context,event):
        if self.action in {'SAVE','PICK'}:
            if self.action=='SAVE':
                rig=character(context.scene.octap_motion_shots.cast_target or context.active_object)
                self.title=rig.name if rig else ''
            return context.window_manager.invoke_props_dialog(self)
        return self.execute(context)
    def draw(self,context):
        self.layout.prop(self,'asset' if self.action=='PICK' else 'title')
    def execute(self,context):
        from . import library_portability as port
        settings=context.scene.octap_motion_shots
        try:
            if self.action=='ADD':
                used={r.identity for r in settings.cast_overrides}
                number=next((i for i in range(1,31) if i not in used),None)
                if number is None:raise ValueError('已指定 30 位人物')
                settings.cast_overrides.add().identity=number
            elif self.action=='REMOVE':settings.cast_overrides.remove(self.index)
            elif self.action=='BROWSE':
                from . import library_sidebar
                picker_id=''
                if self.index>=0:
                    slot=settings.cast_overrides[self.index]
                    if not slot.picker_id:slot.picker_id=uuid.uuid4().hex
                    picker_id=slot.picker_id
                library_sidebar.toggle_cast_picker(context,picker_id)
            elif self.action=='BIND':
                from .binding_tools import choose_binding_subject
                choose_binding_subject(context,settings.cast_target)
                context.scene.octap_motion.source_mode='BINDING'
            elif self.action=='PICK':
                load_cast_character(context,self.asset,self.picker_id)
            else:
                rig,parts,_=character_source(context.scene,settings.cast_target or context.active_object)
                root=library_actions.root(context);port.initialize_library(root)
                identity=uuid.uuid4().hex
                import tempfile, subprocess, os
                from .storage import data_root
                with tempfile.TemporaryDirectory(prefix='cast-',dir=data_root()) as tmp:
                    temp=Path(tmp)
                    collection=bpy.data.collections.new(self.title.strip() or rig.name)
                    try:
                        collection.objects.link(rig)
                        for obj in parts:collection.objects.link(obj)
                        from . import asset_library,character_assets
                        collection.asset_mark()
                        collection.asset_data.catalog_id=asset_library.ensure_resource_catalog(character_assets.CATALOG_KEY,root,display_path='角色')
                        for tag in (character_assets.CHARACTER_TAG,identity):
                            collection.asset_data.tags.new(tag)
                        name=collection.name
                        bpy.data.libraries.write(str(temp/'input.blend'),{collection},path_remap='ABSOLUTE',compress=True)
                    finally:bpy.data.collections.remove(collection)
                    env=dict(os.environ)
                    for key in ('BLENDER_USER_CONFIG','BLENDER_USER_SCRIPTS','BLENDER_USER_EXTENSIONS','BLENDER_USER_DATAFILES','TMP','TEMP'):
                        directory=temp/key;directory.mkdir();env[key]=str(directory)
                    command=[bpy.app.binary_path,'-b','--factory-startup','--disable-autoexec','--offline-mode','-t','2','--python-exit-code','1','--python',str(Path(__file__).with_name('previs_pack_character.py')),'--',str(temp/'input.blend'),str(temp/'asset.blend'),name]
                    result=subprocess.run(command,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                                          creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
                    if result.returncode:raise ValueError('角色保存失败，请检查纹理和外部依赖')
                    folder=asset_library.native_root(root)/character_assets.CATALOG_KEY
                    folder.mkdir(parents=True,exist_ok=True)
                    path=folder/(identity+'.blend')
                    import shutil
                    try:
                        shutil.copyfile(temp/'asset.blend',path)
                        port.register_character(root,identity,path,title=name,source='scene',native_collection=name)
                    except Exception:
                        if path.exists():path.unlink()
                        raise
                    character_assets.clear_cache(root)
            return {'FINISHED'}
        except (ValueError,RuntimeError,OSError) as error:
            self.report({'ERROR'},str(error));return {'CANCELLED'}


def draw(layout,context):
    from . import library_sidebar
    settings=context.scene.octap_motion_shots
    picker_id=library_sidebar.cast_picker_target(context)
    from . import my_characters
    try:pending=my_characters.pending(settings)
    except ValueError:pending=False
    if pending:
        my_characters.draw(layout,context,cast=True)
        my_characters.button(layout,'RESET','恢复内置角色','LOOP_BACK')
    else:layout.prop(settings,'cast_source',expand=True)
    if settings.cast_source=='SCENE':
        picking=picker_id==''
        layout.prop(settings,'cast_target')
        my_characters.draw(layout,context,cast=True)
        if settings.cast_target:layout.prop(settings,'cast_lead_only')
        row=layout.row(align=True)
        row.operator('octap_motion.cast_character',text='收起角色目录' if picking else '从资产库选择',depress=picking).action='BROWSE'
        if settings.cast_target and not character(settings.cast_target):
            row.operator('octap_motion.cast_character',text='前往绑定').action='BIND'
        elif settings.cast_target:
            row.operator('octap_motion.cast_character',text='保存到资产库').action='SAVE'
    elif not pending:layout.prop(settings,'standard_model' if settings.motion_mode=='STANDARD' else 'block_model')
    for i,slot in enumerate(settings.cast_overrides):
        row=layout.row(align=True);row.prop(slot,'identity',text='人物');row.prop(slot,'target',text='')
        opened=bool(slot.picker_id and picker_id==slot.picker_id)
        op=row.operator('octap_motion.cast_character',text='收起' if opened else '角色库',depress=opened);op.action='BROWSE';op.index=i
        op=row.operator('octap_motion.cast_character',text='',icon='X');op.action='REMOVE';op.index=i
    if picker_id is not None:
        slot=next((row for row in settings.cast_overrides if picker_id and row.picker_id==picker_id),None)
        if slot or (picker_id=='' and settings.cast_source=='SCENE'):
            label=f'人物 {slot.identity}' if slot else '默认角色'
            layout.label(text=f'为{label}选择 · 双击库角色')
            op=layout.operator('octap_motion.cast_character',text='按名称选择角色')
            op.action='PICK';op.picker_id=picker_id
    add=layout.row();add.enabled=len(settings.cast_overrides)<30
    add.operator('octap_motion.cast_character',text='新增指定角色',icon='ADD').action='ADD'
