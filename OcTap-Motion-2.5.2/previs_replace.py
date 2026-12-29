"""Replace characters from current baked poses in a reversible scene copy."""
import json, uuid
import numpy as np
import bpy
from bpy.props import EnumProperty,PointerProperty,StringProperty
from .base_bodies import NAMES,MODEL_TO_BODY
from .previs_geometry import PARENTS

TRANSACTION='octap_previs_replacement'
OWNER='octap_replacement_owner'
POOLS=('objects','collections','meshes','armatures','materials','actions','cameras','lights','shape_keys','worlds',
       'images','textures','node_groups')
MODELS=(('BASE_1','基础 1',''),('BASE_2','基础 2',''),('X_BOT','X Bot',''),('Y_BOT','Y Bot',''))
_items=[]
_assets=[]


def _cleanup(predicate):
    # Collections own objects, objects own meshes/actions; release those links first.
    for _ in range(8):
        removed=0
        for n in ('collections',*POOLS):
            pool=getattr(bpy.data,n)
            for item in list(pool):
                if not predicate(n,item):continue
                # Imported FBX actions and full scene copies may retain a fake
                # user. Only transaction-owned data can reach this branch.
                if item.use_fake_user:item.use_fake_user=False
                if not item.users:pool.remove(item);removed+=1
        if not removed:break


def actors(scene,identity=None):
    return [o for o in scene.objects if o.type=='ARMATURE' and 'octap_previs_actor' in o and
            (identity is None or str(o.get('octap_previs_identity',o['octap_previs_actor']))==identity)]


def identities(self,context):
    global _items
    ids=sorted({str(o.get('octap_previs_identity',o['octap_previs_actor'])) for o in actors(context.scene)}) if context else []
    _items=[(i,('人物 '+i) if not i.startswith('unknown:') else '未确定 · '+i.split(' · ')[-1],'替换该人物的全部镜头') for i in ids]
    return _items or [('','暂无人物','')]


def local_assets(self,context):
    from . import my_characters
    global _assets
    try:
        catalog=my_characters._index()
        saved=catalog['items']
        default=saved.get(catalog.get('default'))
        _assets=[('DEFAULT','本机默认 · '+default['title'],'',0)] if default else [('NONE','请选择角色','',0)]
        for key,item in saved.items():
            # Persistent enum values must not change when the list order changes.
            _assets.append((key,item['title'],'我的角色 · '+key[:8],1+int(key[:7],16)))
    except (OSError,TypeError,KeyError,ValueError):
        _assets=[]
    return _assets if len(_assets)>1 else [('NONE','请先保存本机角色','',0)]


class OM_Replacement(bpy.types.PropertyGroup):
    identity:EnumProperty(name='人物',items=identities)
    model:EnumProperty(name='换成',items=MODELS+(('LOCAL','我的角色','使用本机保存的角色'),),default='Y_BOT')
    asset_id:EnumProperty(name='我的角色',items=local_assets)
    original:PointerProperty(type=bpy.types.Scene,options={'HIDDEN'})


def _sample_evaluated(scene, rig, frames, names=NAMES, *, keep_parent=False):
    """Sample animated parents and constrained FK rigs in evaluated world space."""
    graph = bpy.context.evaluated_depsgraph_get()
    orient = np.array([rig.data.bones[n].matrix_local.to_3x3() for n in names])
    rotations, roots, floors, visibility = [], [], [], []
    original = (scene.frame_current, scene.frame_subframe)
    try:
        for frame in frames:
            scene.frame_set(int(frame), subframe=float(frame % 1))
            posed = rig.evaluated_get(graph)
            space = posed.matrix_world
            if keep_parent and posed.parent:
                space = posed.parent.matrix_world.inverted_safe() @ space
            if keep_parent and not (rig.hide_viewport and rig.hide_render) and (
                    space.determinant() < 0 or any(abs(x-1.) > .001 for x in space.to_scale())):
                raise ValueError('人物物体带有缩放，请先应用缩放或使用预演原始角色')
            mats = [space @ posed.pose.bones[n].matrix for n in names]
            rotations.append(np.array([m.to_quaternion().to_matrix() for m in mats]) @ orient.transpose(0,2,1) @ MODEL_TO_BODY)
            roots.append(tuple(mats[0].translation))
            floors.append(min(mats[j].translation.z for j in (7,8,10,11)))
            visibility.append((rig.hide_viewport, rig.hide_render))
    finally:
        scene.frame_set(original[0], subframe=original[1])
    return np.array(rotations), np.array(roots), np.array(floors), visibility


def _sample(scene,rig,frames):
    from mathutils import Matrix,Quaternion,Vector
    from .compat import action_curves
    from . import previs_rigify
    if previs_rigify.generated(rig):
        mapping=previs_rigify.mapping(rig)
        for side in ('left','right'):
            mapping[side+'_palm']=mapping.get(side+'_middle_1',mapping[side+'_hand'])
        return _sample_evaluated(scene,rig,frames,[mapping[name] for name in NAMES])
    ad=rig.animation_data
    if all(n in rig.data.bones for n in NAMES) and (rig.parent or rig.constraints or (ad and (ad.drivers or ad.nla_tracks)) or any(b.constraints for b in rig.pose.bones)):
        return _sample_evaluated(scene,rig,frames)
    if not ad or not ad.action:
        raise ValueError('仅支持当前预演的 FK 动作副本')
    if any(n not in rig.data.bones for n in NAMES):raise ValueError('预演骨骼不完整')
    if any(b.rotation_mode!='QUATERNION' or b.bone.inherit_scale!='FULL' or not b.bone.use_inherit_rotation for b in rig.pose.bones):raise ValueError('仅支持标准四元数 FK 动作')
    curves={(c.data_path,c.array_index):c for c in action_curves(ad.action,ad.action_slot) if not c.mute}
    if any(path in {'location','rotation_euler','rotation_quaternion','rotation_axis_angle','scale'} for path,_ in curves):raise ValueError('请先将人物物体动画烘焙到骨骼')
    orient=np.array([b.matrix_local.to_3x3() for b in [rig.data.bones[n] for n in NAMES]])
    rotations=[];roots=[];visible=[];feet=[]
    static=(rig.hide_viewport,rig.hide_render)
    last=(np.repeat(np.eye(3)[None],24,axis=0),np.zeros(3),0.)
    def channels(bone,prop,frame):
        path=bone.path_from_id(prop)
        return [curves[(path,i)].evaluate(frame) if (path,i) in curves else v for i,v in enumerate(getattr(bone,prop))]
    for frame in frames:
        hidden=tuple(bool(curves[(name,0)].evaluate(frame)>=.5) if (name,0) in curves else static[i] for i,name in enumerate(('hide_viewport','hide_render')))
        visible.append(hidden)
        if all(hidden):
            # Other shots do not need evaluation, and may have stale hidden depsgraphs.
            rotations.append(last[0]);roots.append(last[1]);feet.append(last[2]);continue
        # Evaluate FK with Blender's own rest/inheritance conversion. This avoids
        # hidden-scene depsgraph state in 4.5 and never changes the source pose.
        pose=[]
        for j,name in enumerate(NAMES):
            bone=rig.data.bones[name];pb=rig.pose.bones[name]
            basis=Matrix.LocRotScale(Vector(channels(pb,'location',frame)),Quaternion(channels(pb,'rotation_quaternion',frame)).normalized(),Vector(channels(pb,'scale',frame)))
            kwargs={'parent_matrix':pose[PARENTS[j]],'parent_matrix_local':bone.parent.matrix_local} if j else {}
            pose.append(bone.convert_local_to_pose(basis,bone.matrix_local,**kwargs))
        mats=[rig.matrix_basis@m for m in pose]
        if any(abs(float(x)-1)>1e-4 for m in mats for x in m.to_scale()):raise ValueError('人物存在缩放动画，请先烘焙为标准预演骨架')
        last=(np.array([m.to_3x3() for m in mats])@orient.transpose(0,2,1)@MODEL_TO_BODY,np.array(mats[0].translation[:]),min(mats[j].translation.z for j in (7,8,10,11)))
        rotations.append(last[0]);roots.append(last[1]);feet.append(last[2])
    return np.array(rotations),np.array(roots),np.array(feet),visible


def _visible(objects,frames,visible):
    from .previs_scene import _visibility
    # Store exact visibility transitions; do not resurrect cut-away characters.
    for obj in objects:
        previous=None
        for frame,hidden in zip(frames,visible):
            if hidden!=previous:
                obj.hide_viewport,obj.hide_render=hidden
                obj.keyframe_insert('hide_viewport',frame=int(frame));obj.keyframe_insert('hide_render',frame=int(frame));previous=hidden
        for frame in [frames[0]-1,frames[-1]+1]:
            obj.hide_viewport=obj.hide_render=True;obj.keyframe_insert('hide_viewport',frame=int(frame));obj.keyframe_insert('hide_render',frame=int(frame))
        from .compat import action_curves
        for c in action_curves(obj.animation_data.action):
            if c.data_path in {'hide_viewport','hide_render'}:
                for k in c.keyframe_points:k.interpolation='CONSTANT'


def _builtin(context,src,identity,model,frames,r,roots,source_floor):
    from . import previs_characters
    family='BOTS' if model in {'X_BOT','Y_BOT'} else 'BASE'
    kind='BASE_2' if model in {'BASE_2','X_BOT'} else 'BASE_1'
    color=identity if identity.isdigit() else '0'
    made=previs_characters.create(context,family,kind,color,preset=model,display_color_id=src.get('octap_display_color_id'));rig=made['armature']
    rig.name=src.name+' · '+dict((a,b) for a,b,_ in MODELS)[model]
    rest=np.array([rig.data.bones[n].head_local[:] for n in NAMES])@MODEL_TO_BODY
    positions=np.zeros((len(frames),24,3));positions[:,0]=roots
    for j in range(1,24):positions[:,j]=positions[:,PARENTS[j]]+np.einsum('tij,j->ti',r[:,PARENTS[j]],rest[j]-rest[PARENTS[j]])
    adjusted=roots.copy()
    anchor=src.get('octap_previs_detail_anchor')
    if anchor in (12,20,21):
        # Preserve the edited nape or reaching wrist in world space
        # when a differently proportioned body is outside the crop.
        from . import previs_rigify
        anatomy=previs_rigify.mapping(src) if previs_rigify.generated(src) else {}
        source_rest=rest.copy()
        for i,n in enumerate(NAMES):
            b=src.data.bones.get(anatomy.get(n,n))
            if b:source_rest[i]=np.array(b.head_local)@MODEL_TO_BODY
        j=int(anchor)
        while j:
            parent=PARENTS[j]
            delta=(source_rest[j]-source_rest[parent])-(rest[j]-rest[parent])
            adjusted+=np.einsum('tij,j->ti',r[:,parent],delta)
            j=parent
        rig['octap_previs_detail_anchor']=anchor
        rig['octap_previs_detail_role']=src['octap_previs_detail_role']
    else:
        adjusted[:,2]+=source_floor-positions[:,[7,8,10,11],2].min(1)
    return made,family,adjusted


def begin(context,identity,model='DEFAULT',*,asset_id=''):
    from . import previs_deck_contact,previs_door_hand,previs_scene,previs_project,previs_replace_local as local
    old=context.scene
    identity=str(identity)
    profile=previs_project.profile(old)
    use_local=model in {'DEFAULT','LOCAL'}
    if not use_local:
        if model not in dict((a,b) for a,b,_ in MODELS):raise ValueError('请选择内置角色或我的角色')
        if profile!='STANDARD':raise ValueError('简化白模请使用「我的角色」换角')
    if context.mode!='OBJECT':raise ValueError('请切换到物体模式')
    if old.octap_motion.busy:raise ValueError('请等待当前任务完成')
    if old.octap_motion.preview_active or any(old.get(k) for k in (TRANSACTION,'octap_previs_transaction','octap_blockout_transaction','octap_agent_animation_preview','octap_agent_prop_preview')):raise ValueError('请先应用或取消当前预览')
    if not use_local:previs_project.restore(old)
    selected=actors(old,identity)
    if not selected:raise ValueError('请选择预演人物')
    if old.frame_end-old.frame_start>10000:raise ValueError('请先分段处理超过一万帧的工程')
    asset=None
    local.validate(old,selected)
    if use_local:
        asset=local.resolve(model,asset_id)
    frame,subframe=old.frame_current,old.frame_subframe
    active=context.view_layer.objects.active;selection=[o.name for o in context.selected_objects]
    original_visibility=[(o,o.hide_viewport,o.hide_render) for o in selected]
    frames=np.arange(old.frame_start,old.frame_end+1)
    samples={}
    if not asset:
        try:
            for rig in selected:samples[rig.name]=_sample(old,rig,frames)
        finally:
            old.frame_set(frame,subframe=subframe)
            for o,viewport,render in original_visibility:o.hide_viewport=viewport;o.hide_render=render
            context.view_layer.update()
    before={n:set(getattr(bpy.data,n)) for n in POOLS};token=uuid.uuid4().hex;scene=None
    temporary='octap_replace_pair_'+token
    try:
        for i,rig in enumerate(selected):rig[temporary]=i
        bpy.ops.scene.new(type='FULL_COPY');scene=context.scene
        if scene==old:raise ValueError('无法创建换角副本')
        scene.name=old.name+' · 换角预览'
        for rig in selected:del rig[temporary]
        scene.octap_motion_replacement.original=old
        scene[TRANSACTION]=json.dumps(dict(owner=token,original=old.name,identity=identity,model=model,asset_id=asset[0]['id'] if asset else '',frame=frame,subframe=subframe,active=active.name if active else '',selection=selection))
        # FULL_COPY preserves custom identifiers; use identities and original pointers' names mapping.
        copied=actors(scene,identity)
        if len(copied)!=len(selected):raise ValueError('人物副本不完整')
        if asset:
            from . import character_assets
            template=character_assets.append_character(context,asset[1],collection_name=asset[0]['collection'])
        for dst in copied:
            if any(o in before['objects'] or scene not in o.users_scene for o in [dst,*dst.children_recursive]):
                raise ValueError('人物副本仍引用原场景，请先解除外部链接')
            src=selected[int(dst[temporary])];del dst[temporary]
            exposed=frames
            if asset:
                visible=local.exposure(dst,frames)
                if visible is not None:
                    exposed=frames[~np.all(visible,axis=1)]
                    if not len(exposed):raise ValueError('人物在当前时间范围内没有可见帧')
                r,roots,source_floor,observed=_sample_evaluated(
                    scene,dst,exposed,local._names(dst),keep_parent=True)
                if visible is None:visible=observed
                made=local.create(context,asset[0],template,dst)
                rig=made['armature']
                rig.name=src.name+' · '+asset[0]['title']
                r,adjusted=local.retarget(dst,rig,r,roots,source_floor)
                if dst.parent:rig.parent=dst.parent
                family='CUSTOM'
            else:
                r,roots,source_floor,visible=samples[src.name]
                made,family,adjusted=_builtin(context,src,identity,model,frames,r,roots,source_floor)
                rig=made['armature']
            for key in ('octap_previs_shot_id','octap_previs_owner'):
                if key in src:
                    for obj in made['objects']:obj[key]=src[key]
            for key in ('octap_previs_actor_segment','octap_display_color_id','octap_previs_schematic',
                        'octap_stage_role','octap_stage_support'):
                if key in src:rig[key]=src[key]
            rig['octap_previs_actor']=src['octap_previs_actor'];rig['octap_previs_identity']=identity
            rig['octap_previs_character_family']=family;rig['octap_replacement_model']=model
            rig[previs_project.PROFILE]=profile
            rig['octap_replacement_source']=src.name
            anchor=src.get('octap_previs_detail_anchor')
            rig['octap_previs_character_model']='CUSTOM' if asset else model
            hand=src.get('octap_previs_door_hand')
            if hand:
                r=previs_door_hand.adapt(rig,r,adjusted,exposed,json.loads(hand),scene.render.fps/scene.render.fps_base)
                rig['octap_previs_door_hand']=hand
            if not asset and not anchor and not src.get('octap_previs_schematic') and not src.get('octap_previs_deck_contact'):
                r=previs_deck_contact.adapt_stance(made,r,adjusted,frames,scene.render.fps/scene.render.fps_base,
                                                   visible=~np.all(visible,axis=1))
            previs_scene.bake(context,rig,r,adjusted,exposed);_visible(made['objects'],frames,visible)
            if asset:
                from .previs_keyframe_reduce import GENERATED_ACTION, action_signature
                rig[GENERATED_ACTION]=action_signature(rig)
            from . import previs_lighting
            previs_lighting.replace_actor(scene, dst, made['objects'])
            for o in [*dst.children_recursive,dst]:bpy.data.objects.remove(o,do_unlink=True)
        if asset:character_assets.cleanup_imported(template)
        scene.frame_set(frame,subframe=subframe)
        previs_project.restore(scene)
        local.refresh_cameras(scene)
        from . import media_input
        media_input.request_preview(scene.octap_motion)
        target=next((o for o in actors(scene,identity) if not o.hide_viewport),next(iter(actors(scene,identity))))
        for o in context.selected_objects:o.select_set(False)
        target.select_set(True);context.view_layer.objects.active=target;scene.octap_motion.target=target
        return scene
    except Exception:
        if scene is not None and scene is not old:context.window.scene=old;bpy.data.scenes.remove(scene);scene=None
        _cleanup(lambda n,item:item not in before[n])
        for obj in context.view_layer.objects:obj.select_set(obj.name in selection)
        context.view_layer.objects.active=active
        raise
    finally:
        for rig in selected:
            if temporary in rig:del rig[temporary]
        if scene is not None and scene.name in bpy.data.scenes:
            for n in POOLS:
                for item in set(getattr(bpy.data,n))-before[n]:item[OWNER]=token


def finish(context,keep):
    scene=context.scene;raw=scene.get(TRANSACTION)
    if not raw:raise ValueError('没有换角预览')
    saved=json.loads(raw)
    old=scene.octap_motion_replacement.original or bpy.data.scenes.get(saved['original'])
    if keep:
        del scene[TRANSACTION];scene.name=scene.name.replace(' · 换角预览',' · 已换角');return
    if old is None:raise ValueError('原场景已移除，请保留当前结果')
    context.window.scene=old;bpy.data.scenes.remove(scene)
    _cleanup(lambda n,item:item.get(OWNER)==saved['owner'])
    old.frame_set(saved['frame'],subframe=saved['subframe'])
    for o in context.view_layer.objects:o.select_set(o.name in saved['selection'])
    context.view_layer.objects.active=context.view_layer.objects.get(saved['active'])


class OM_OT_ReplaceCharacter(bpy.types.Operator):
    bl_idname='octap_motion.replace_character';bl_label='替换预演角色'
    action:StringProperty(default='PREVIEW')
    choice:StringProperty(options={'HIDDEN','SKIP_SAVE'})
    def execute(self,context):
        try:
            if self.action in {'IDENTITY','ASSET'}:
                # Blender exposes no dynamic RNA enum_items to the drawn sidebar.
                # Use the same explicit list for the label and the popup.
                action=self.action
                attr='identity' if action=='IDENTITY' else 'asset_id'
                s=context.scene.octap_motion_replacement
                items=identities(s,context) if action=='IDENTITY' else local_assets(s,context)
                if self.choice:
                    if self.choice not in {row[0] for row in items}:raise ValueError('此选项已失效，请重新选择')
                    setattr(s,attr,self.choice)
                    if context.area:context.area.tag_redraw()
                else:
                    selected=getattr(s,attr)
                    def menu(popup,ctx):
                        for key,title,*_ in items:
                            if key in {'','NONE'}:continue
                            op=popup.layout.operator('octap_motion.replace_character',text=title,
                                                      icon='CHECKMARK' if key==selected else 'NONE')
                            op.action=action;op.choice=key
                    context.window_manager.popup_menu(menu,title='选择人物' if action=='IDENTITY' else '我的角色')
            elif self.action=='PREVIEW':
                from . import licensing
                licensing.require_authorized()
                from . import previs_project
                s=context.scene.octap_motion_replacement
                model='LOCAL' if previs_project.profile(context.scene)=='SIMPLIFIED' else s.model
                asset_id=s.asset_id if model=='LOCAL' else ''
                begin(context,s.identity,'DEFAULT' if asset_id=='DEFAULT' else model,asset_id=asset_id)
            elif self.action in {'APPLY','CANCEL'}:finish(context,self.action=='APPLY')
            else:raise ValueError('换角操作无效')
            return {'FINISHED'}
        except Exception as e:self.report({'ERROR'},str(e));return {'CANCELLED'}


def draw(layout,context):
    from . import previs_project
    simple=previs_project.profile(context.scene)=='SIMPLIFIED'
    if simple and not context.scene.get(TRANSACTION) and len(local_assets(None,context))<2:return
    s=context.scene.octap_motion_replacement;box=layout.box()
    box.label(text='替换角色 · 全部镜头')
    if context.scene.get(TRANSACTION):
        row=box.row(align=True);row.operator('octap_motion.replace_character',text='应用换角').action='APPLY';row.operator('octap_motion.replace_character',text='取消').action='CANCEL'
    else:
        labels={key:name for key,name,_ in identities(s,context)}
        name=labels.get(s.identity,'请选择人物')
        box.operator('octap_motion.replace_character',text=name,icon='DOWNARROW_HLT').action='IDENTITY'
        if not simple:box.prop(s,'model')
        ready=bool(s.identity and s.identity in labels)
        if simple or s.model=='LOCAL':
            assets={key:name for key,name,*_ in local_assets(s,context)}
            selector=box.row();selector.enabled=len(assets)>1
            name=assets.get(s.asset_id,'请选择角色')
            selector.operator('octap_motion.replace_character',text=name,icon='DOWNARROW_HLT').action='ASSET'
            ready=ready and s.asset_id!='NONE' and s.asset_id in assets
        row=box.row();row.enabled=ready and not context.scene.octap_motion.busy
        row.operator('octap_motion.replace_character',text='预览换角').action='PREVIEW'


def register():
    bpy.utils.register_class(OM_Replacement);bpy.utils.register_class(OM_OT_ReplaceCharacter)
    bpy.types.Scene.octap_motion_replacement=PointerProperty(type=OM_Replacement)


def unregister():
    del bpy.types.Scene.octap_motion_replacement
    bpy.utils.unregister_class(OM_OT_ReplaceCharacter);bpy.utils.unregister_class(OM_Replacement)
