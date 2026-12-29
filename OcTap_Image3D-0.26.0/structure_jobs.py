"""Explicit CPU shape revisions on the existing cancellable worker queue."""
import json
from pathlib import Path
import uuid
import bpy
import numpy as np
from . import appearance_jobs, ai_jobs, asset_ops, texture_history
from .runtime import mesh_asset, shape_refinement
from .adapters import materials as surface
from .adapters.meshes import mesh_signature


def enqueue(obj,options):
    options=shape_refinement.settings(options)
    if obj is None or obj.type!='MESH' or obj.modifiers:
        raise ValueError('请选择没有修改器的完整生成物体')
    if any(surface._surface_graph(slot.material) is None for slot in obj.material_slots):
        raise ValueError('材质接线已修改，请保留当前结果')
    if any(node.type=='TEX_IMAGE' and node.get('isb_asset_channel') in {'roughness','metallic','alpha'}
           for slot in obj.material_slots for node in slot.material.node_tree.nodes):
        raise ValueError('含手动贴图，请先保留当前物体副本')
    from .runtime.data_paths import resolve_saved
    from .runtime.native_mesh import mesh_from_object
    info=mesh_asset.read_asset(resolve_saved(obj['isb_asset_manifest']))
    if obj.data.uv_layers.keys()!=list(info['working']['uv_sets']):
        raise ValueError('UV 已编辑，请保留当前结果')
    actual=mesh_from_object(obj)
    for key in ('vertices','faces','material_indices'):
        if not np.array_equal(actual[key],info['working'][key]):
            raise ValueError('网格已编辑，请保留当前结果')
    for name,uv in actual['uv_sets'].items():
        if not np.array_equal(uv,info['working']['uv_sets'][name]):raise ValueError('UV 已编辑，请保留当前结果')
    bake=info['provenance'].get('bake_report',{})
    settings=dict(options,face_budget=len(info['working']['faces']),
        resolution=int(bake.get('resolution',2048)),texture=bool(bake))
    job=appearance_jobs.enqueue(obj,settings,operation='asset_structure')
    job['detail']='修正主体形状';ai_jobs.save_record(job)
    return job


def validate(job,path,payload):
    appearance_jobs.target(job)
    before=mesh_asset.read_asset(Path(job['directory'])/'input/manifest.json')
    after=mesh_asset.read_asset(path)
    if payload.get('kind')!='asset_structure' or payload.get('backend')!='onnx' or payload.get('provider')!='CPUExecutionProvider':
        raise ValueError('形状结果后端错误')
    if after['asset_id']!=before['asset_id'] or after['parent_revision_id']!=before['revision_id']:
        raise ValueError('形状结果来源错误')
    if not after['provenance'].get('structure'):raise ValueError('缺少形状修正记录')
    job['result']=dict(payload,manifest_absolute_path=str(path));job['result_validated']=True


def apply(job):
    if job is None or job['status']!='READY_TO_IMPORT' or not job.get('result_validated'):
        raise ValueError('没有可应用的形状结果')
    obj=appearance_jobs.target(job)
    if obj.mode!='OBJECT':raise ValueError('请切换物体模式')
    path=Path(job['result']['manifest_absolute_path'])
    old=obj.data;transaction=texture_history.checkpoint(obj)
    if len(obj.get(texture_history.KEY,{}))>60:raise ValueError('版本数量已满，请另存工程')
    controls=[]
    for slot in obj.material_slots:
        if surface._surface_graph(slot.material) is None:raise ValueError('材质接线已修改')
        controls.append({k:surface.surface_material_value(slot.material,k) for k in ('tint','roughness','metallic','normal','preserve')})
    selected,active=list(bpy.context.selected_objects),bpy.context.view_layer.objects.active
    temporary=None;owned_mesh=None;owned_materials=[];owned_images=[];committed=False
    try:
        temporary=asset_ops.import_revision(bpy.context,path,import_intent=str(uuid.uuid4()))
        owned_mesh=temporary.data;owned_materials=list(owned_mesh.materials)
        owned_images=list({node.image for material in owned_materials for node in material.node_tree.nodes
                           if node.type=='TEX_IMAGE' and node.image})
        from .adapters.asset_materials import replace_channel
        info=mesh_asset.read_asset(path)
        # Copy the user's graph; replace only generated channels on owned copies.
        for i,description in enumerate(info['materials']):
            if i>=len(obj.material_slots):
                # Newly constructed inner walls already have an owned material.
                continue
            material=obj.material_slots[i].material.copy();owned_materials.append(material)
            for channel,entry in description.get('textures',{}).items():
                replace_channel(material,channel,entry,info['resources'],path.parent,owned_images)
            nodes,links=material.node_tree.nodes,material.node_tree.links
            if 'normal' not in description.get('textures',{}):
                for link in list(nodes[surface.BSDF_NODE].inputs['Normal'].links):links.remove(link)
            if 'base_color' not in description.get('textures',{}):
                texture=nodes[surface.COLOR_TEXTURE_NODE]
                destinations=[link.to_socket for link in texture.outputs['Color'].links]
                nodes.remove(texture)
                if description.get('vertex_color'):
                    texture=nodes.new('ShaderNodeVertexColor');texture.layer_name='ISB Generated Color'
                else:
                    texture=nodes.new('ShaderNodeRGB');texture.outputs[0].default_value=description.get('base_color',(1,1,1,1))
                texture.name=surface.COLOR_TEXTURE_NODE
                for destination in destinations:links.new(texture.outputs['Color'],destination)
            temporary.data.materials[i]=material
            if i<len(controls):surface._set_surface_values(material,controls[i])
        appearance_jobs.target(job)
        texture_history.capture(obj,'形状修正前')
        obj.data=temporary.data
        for slot in obj.material_slots:slot.link='DATA'
        for key in ('isb_asset_manifest','isb_asset_digests'):obj[key]=temporary[key]
        receipt=json.loads(temporary['isb_import_receipt'])
        receipt.update(object_uuid=obj.isb.object_uuid,import_intent=json.loads(obj['isb_import_receipt'])['import_intent'])
        obj['isb_import_receipt']=json.dumps(receipt,sort_keys=True)
        obj.isb.mesh_signature=mesh_signature(obj.data)
        bpy.context.view_layer.update()
        from .normal_binding import track
        track(obj)
        texture_history.capture(obj,'形状已修正' if job['params']['kind']!='OFF' else '原始形状')
        changed=info['provenance']['structure'].get('applied',False)
        detail='已恢复原始' if job['params']['kind']=='OFF' else '形状已更新' if changed else '保持原始形状'
        ai_jobs.change(job,'SUCCEEDED',detail)
        committed=True
        return obj
    except Exception:
        obj.data=old;texture_history.rollback(obj,transaction);raise
    finally:
        if temporary is not None:bpy.data.objects.remove(temporary,do_unlink=True)
        if not committed and owned_mesh is not None and not owned_mesh.users:bpy.data.meshes.remove(owned_mesh)
        for material in owned_materials:
            if not material.users:bpy.data.materials.remove(material)
        for image in set(owned_images):
            if not image.users:bpy.data.images.remove(image)
        for other in list(bpy.context.selected_objects):other.select_set(False)
        for other in selected:other.select_set(True)
        bpy.context.view_layer.objects.active=active


class ISB_OT_refine_structure(bpy.types.Operator):
    bl_idname='isb.refine_structure'
    bl_label='修正形状'
    kind:bpy.props.EnumProperty(name='形状',items=[('AUTO','自动',''),('SPHERE','球体',''),
        ('CYLINDER','柱体',''),('ROUND','罐体',''),('OFF','恢复原始','')],default='AUTO')
    strength:bpy.props.FloatProperty(name='强度',default=1.,min=0.,max=1.)
    def invoke(self,context,event):
        if self.kind=='OFF':return self.execute(context)
        self.kind=context.scene.isb_generation.shape_kind
        return context.window_manager.invoke_props_dialog(self,width=280)
    def draw(self,context):self.layout.prop(self,'kind');self.layout.prop(self,'strength',slider=True)
    def execute(self,context):
        try:enqueue(context.active_object,dict(kind=self.kind,strength=self.strength))
        except (ValueError,OSError,KeyError,TypeError) as exc:
            self.report({'ERROR'},str(exc));return {'CANCELLED'}
        return {'FINISHED'}


class ISB_OT_apply_structure(bpy.types.Operator):
    bl_idname='isb.apply_structure'
    bl_label='应用形状'
    bl_options={'REGISTER','UNDO'}
    job_id:bpy.props.StringProperty(options={'SKIP_SAVE'})
    def execute(self,context):
        try:apply(ai_jobs.find_job(self.job_id))
        except (ValueError,OSError,KeyError,TypeError) as exc:
            self.report({'ERROR'},str(exc));return {'CANCELLED'}
        return {'FINISHED'}


def draw(layout,obj):
    header,body=layout.panel('isb_structure',default_closed=True);header.label(text='形状修正')
    if body:
        row=body.row(align=True)
        row.operator('isb.refine_structure',text='修正形状',icon='MESH_UVSPHERE')
        row.operator('isb.refine_structure',text='恢复原始',icon='LOOP_BACK').kind='OFF'
        active=[j for j in ai_jobs.JOBS if j.get('operation')=='asset_structure' and
                j.get('identity',{}).get('object_uuid')==obj.isb.object_uuid]
        if active:
            job=active[-1];body.label(text=job.get('detail',''))
            if job['status']=='READY_TO_IMPORT':body.operator('isb.apply_structure',icon='CHECKMARK').job_id=job['job_id']
            elif job['status'] not in ai_jobs.TERMINAL:body.operator('isb.cancel_job',text='取消',icon='CANCEL').job_id=job['job_id']


CLASSES=(ISB_OT_refine_structure,ISB_OT_apply_structure)
