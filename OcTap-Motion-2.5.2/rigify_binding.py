"""Bind selected mesh copies to an already fitted, generated Rigify character."""
import json
import bpy

from . import characters,previs_rigify


def bind(context,rig,meshes):
    if not previs_rigify.generated(rig):
        raise ValueError('请选择 Basic Human 或 Human 生成的 Rigify 控制骨架')
    if not meshes:
        raise ValueError('请同时选择待绑定的网格和 Rigify 控制骨架')
    if any(obj.type!='MESH' or not len(obj.data.vertices) or obj.find_armature() for obj in meshes):
        raise ValueError('请选择尚未绑定的角色网格')
    previous=context.view_layer.objects.active
    selected=list(context.selected_objects)
    original=rig.get('octap_source_visibility')
    record=json.loads(original) if original else dict(view_layer=context.view_layer.name,sources=[])
    existing={o for o in characters.binding_copies(context.scene,rig) if o.get('octap_source_object') in meshes}
    if existing:
        raise ValueError('选中的网格已有绑定副本，可在绑定页切回结果')
    if original and record['view_layer']!=context.view_layer.name:
        raise ValueError('请在角色原绑定所在的视图层追加网格')
    rows=[dict(name=o.name,hide_viewport=o.hide_viewport,hide_render=o.hide_render,
               hide_layer=o.hide_get(view_layer=context.view_layer)) for o in meshes]
    created=[]
    try:
        for obj in meshes:
            clone=obj.copy()
            clone.data=obj.data.copy()
            created.append(clone)
            clone.animation_data_clear()
            clone.parent=None
            clone.name=obj.name+' · Rigify 绑定'
            context.collection.objects.link(clone)
            clone.matrix_world=obj.matrix_world.copy()
            clone.hide_viewport=clone.hide_render=False
            clone.hide_set(False)
            for modifier in list(clone.modifiers):
                if modifier.type=='ARMATURE' and modifier.object is None:
                    clone.modifiers.remove(modifier)
            characters.bind_mesh_weights(context,clone,rig)
            if clone.find_armature()!=rig:
                raise ValueError('未能建立 Rigify 蒙皮，请检查网格和骨架位置')
            clone['octap_source']=obj.name
            clone['octap_source_object']=obj
        for obj in meshes:
            obj.hide_set(True)
            obj.hide_render=True
        record['sources'].extend(rows)
        rig['octap_source_visibility']=json.dumps(record,ensure_ascii=False)
        characters._select(context,[rig],rig)
        context.scene.octap_motion.target=rig
        return created
    except Exception:
        for clone in reversed(created):
            mesh=clone.data
            bpy.data.objects.remove(clone,do_unlink=True)
            if mesh.users==0:
                bpy.data.meshes.remove(mesh)
        characters._restore_visibility(context.scene,dict(view_layer=context.view_layer.name,sources=rows))
        if original:rig['octap_source_visibility']=original
        elif 'octap_source_visibility' in rig:del rig['octap_source_visibility']
        characters._select(context,selected,previous)
        raise


class OCTAP_OT_bind_rigify(bpy.types.Operator):
    bl_idname='octap_motion.bind_rigify'
    bl_label='绑定到 Rigify'
    bl_description='给所选网格创建蒙皮副本，使用已拟合的人形 Rigify 控制骨架'
    bl_options={'REGISTER','UNDO'}

    def execute(self,context):
        from . import licensing
        try:
            licensing.require_authorized()
            rigs=[o for o in context.selected_objects if previs_rigify.generated(o)]
            if len(rigs)!=1:raise ValueError('请选中一个已生成的 Rigify 人形控制骨架')
            meshes=[o for o in context.selected_objects if o.type=='MESH']
            bound=bind(context,rigs[0],meshes)
            message=f'Rigify 已绑定 {len(bound)} 个网格，可测试变形或保存到角色库'
            context.scene.octap_motion.status=message
            self.report({'INFO'},message)
            return {'FINISHED'}
        except (ValueError,RuntimeError) as error:
            self.report({'WARNING'},str(error))
            return {'CANCELLED'}


def draw(layout,context):
    rig=context.active_object
    if previs_rigify.metarig(rig):
        try:available=bpy.ops.pose.rigify_generate.poll()
        except (AttributeError,RuntimeError):available=False
        if available:
            layout.operator('pose.rigify_generate',text='生成 Rigify 控制骨架',icon='ARMATURE_DATA')
        else:
            layout.label(text='启用 Rigify，在物体模式选中已拟合的元骨架')
        return
    if any(previs_rigify.generated(o) for o in context.selected_objects):
        if any(o.type=='MESH' for o in context.selected_objects):
            layout.operator('octap_motion.bind_rigify',icon='ARMATURE_DATA')
        elif rig and not any(o.type=='MESH' and o.find_armature()==rig for o in context.scene.objects):
            layout.label(text='同时选中待绑定网格即可绑定到 Rigify')
