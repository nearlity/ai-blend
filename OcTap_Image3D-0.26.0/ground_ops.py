"""Undoable alignment of the actual depth surface to a horizontal ground plane."""
import json

import bpy
import numpy as np
from mathutils import Matrix, Vector

from .error_reporting import report_error


def align_ground(context,obj):
    if (obj is None or obj.type!='MESH' or not obj.isb.managed or obj.isb.geometry_type!='SHAPE'
            or not obj.get('isb_has_depth')):
        raise ValueError('请选择深度平面或地形')
    if obj.library or obj.override_library or obj.data.library:
        raise ValueError('请先将对象转为本地')
    from .geometry.body_depth import fit_ground
    evaluated=obj.evaluated_get(context.evaluated_depsgraph_get())
    mesh=evaluated.to_mesh()
    try:
        coordinates=np.empty(len(mesh.vertices)*3,np.float32)
        mesh.vertices.foreach_get('co',coordinates)
        points=coordinates.reshape(-1,3)
        if len(points)<12:raise ValueError('没有足够的地面点')
        if mesh.uv_layers.active:
            indices=np.empty(len(mesh.loops),np.int32)
            mesh.loops.foreach_get('vertex_index',indices)
            loop_uv=np.empty(len(mesh.loops)*2,np.float32)
            mesh.uv_layers.active.data.foreach_get('uv',loop_uv)
            uv=np.zeros((len(points),2),np.float32)
            uv[indices]=loop_uv.reshape(-1,2)
            lower=uv[:,1]<=np.quantile(uv[:,1],.65)
            points=points[lower]
        # Flat depth surfaces are the supported target; do not fit a back cap.
        from .nodes_builder import shape_modifiers,get_shape_input
        modifiers=shape_modifiers(obj)
        if len(modifiers)!=1 or get_shape_input(modifiers[0],'mode')!=0:
            raise ValueError('请先切为深度平面，再对齐地面')
        fit=fit_ground(points)
    finally:
        evaluated.to_mesh_clear()
    normal=Vector(fit['normal'])
    center=Vector(fit['center'])
    world=obj.matrix_world.copy()
    normal_world=(world.to_3x3().inverted().transposed()@normal).normalized()
    # Orient upward so a nearly horizontal ground is never flipped over.
    if normal_world.z<0:normal_world.negate()
    rotation=normal_world.rotation_difference(Vector((0,0,1))).to_matrix().to_4x4()
    pivot=world@center
    metadata=json.dumps({key:np.asarray(value).tolist() for key,value in fit.items()
        if key in {'normal','center','inlier_ratio','confidence'}})
    old_metadata=obj.get('isb_ground_fit')
    try:
        obj.matrix_world=Matrix.Translation(pivot)@rotation@Matrix.Translation(-pivot)@world
        obj['isb_ground_fit']=metadata
    except Exception:
        obj.matrix_world=world
        if old_metadata is not None:obj['isb_ground_fit']=old_metadata
        elif 'isb_ground_fit' in obj:del obj['isb_ground_fit']
        raise
    return fit


class ISB_OT_align_ground(bpy.types.Operator):
    bl_idname='isb.align_ground'
    bl_label='对齐地面'
    bl_description='识别图片下部的地面并旋转至水平'
    bl_options={'UNDO'}

    @classmethod
    def poll(cls,context):
        obj=context.active_object
        return bool(context.mode=='OBJECT' and obj and obj.type=='MESH'
            and obj.isb.geometry_type=='SHAPE' and obj.get('isb_has_depth'))

    def execute(self,context):
        try:align_ground(context,context.active_object)
        except Exception as exc:
            report_error(self,exc)
            return {'CANCELLED'}
        return {'FINISHED'}


CLASSES=(ISB_OT_align_ground,)
