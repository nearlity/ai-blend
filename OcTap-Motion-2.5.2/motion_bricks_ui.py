"""User entry point for a cancellable MotionBricks transition."""
import bpy
from bpy_extras.io_utils import ImportHelper
from pathlib import Path

from . import agent_animation, previs_person


class OM_OT_MotionBricks(bpy.types.Operator):
    bl_idname = 'octap_motion.motion_bricks'
    bl_label = 'MotionBricks 动作补间'
    bl_description = '在所选 FK 人物的动作副本中，从起止姿态生成过渡'
    bl_options = {'REGISTER', 'UNDO'}

    actor: bpy.props.StringProperty(options={'HIDDEN'})
    first: bpy.props.IntProperty(name='起点', min=1, default=1)
    last: bpy.props.IntProperty(name='终点', min=1, default=31)
    fixed: bpy.props.StringProperty(name='保留姿态帧', description='可选，用逗号分隔区间内的帧号')

    @classmethod
    def poll(cls, context):
        rig = previs_person.character(context.active_object)
        return bool(rig and 'octap_previs_actor' in rig and rig.animation_data and rig.animation_data.action
                    and not context.scene.octap_motion.busy and not context.scene.get(agent_animation.TRANSACTION))

    def invoke(self, context, event):
        self.actor = previs_person.character(context.active_object).name
        scene = context.scene
        if scene.use_preview_range:
            self.first, self.last = scene.frame_preview_start, scene.frame_preview_end
        else:
            self.first = scene.frame_current
            self.last = min(scene.frame_end, self.first+round(scene.render.fps/scene.render.fps_base))
        return context.window_manager.invoke_props_dialog(self)

    def draw(self, context):
        self.layout.label(text=self.actor,icon='ARMATURE_DATA')
        row = self.layout.row(align=True)
        row.prop(self,'first')
        row.prop(self,'last')
        self.layout.prop(self,'fixed')

    def execute(self, context):
        from . import licensing, motion_bricks_edit
        try:
            licensing.require_authorized()
            rig = previs_person.character(context.active_object)
            if not rig or (self.actor and rig.name!=self.actor):
                raise ValueError('所选人物已变化，请重新打开动作补间')
            try:
                locks = [int(x.strip()) for x in self.fixed.replace('，',',').split(',') if x.strip()]
            except ValueError:
                raise ValueError('保留姿态帧须为逗号分隔的整数') from None
            motion_bricks_edit.preview(context,rig.name,self.first,self.last,locks)
            return {'FINISHED'}
        except Exception as exc:
            self.report({'ERROR'},str(exc))
            return {'CANCELLED'}


class OM_OT_ImportMotionBricks(bpy.types.Operator,ImportHelper):
    bl_idname = 'octap_motion.import_motion_bricks'
    bl_label = '导入 MotionBricks 模型'
    filename_ext = '.onnx'
    filter_glob: bpy.props.StringProperty(default='*.onnx',options={'HIDDEN'})

    def execute(self, context):
        from . import motionbricks_client
        try:
            motionbricks_client.install_model(self.filepath)
            self.report({'INFO'},'MotionBricks 离线模型已校验并导入')
            return {'FINISHED'}
        except Exception as exc:
            self.report({'ERROR'},str(exc))
            return {'CANCELLED'}


def draw(layout, context):
    if OM_OT_MotionBricks.poll(context):
        from . import motionbricks_client
        status = motionbricks_client.status()
        if status['ready']:
            layout.operator('octap_motion.motion_bricks',icon='ACTION')
        elif Path(status['python']).is_file():
            layout.operator('octap_motion.import_motion_bricks',icon='IMPORT')
        else:
            layout.label(text='MotionBricks 需要视频 AI 环境',icon='INFO')


def register():
    bpy.utils.register_class(OM_OT_ImportMotionBricks)
    bpy.utils.register_class(OM_OT_MotionBricks)


def unregister():
    bpy.utils.unregister_class(OM_OT_MotionBricks)
    bpy.utils.unregister_class(OM_OT_ImportMotionBricks)
