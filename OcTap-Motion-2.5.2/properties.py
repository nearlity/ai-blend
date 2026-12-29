import bpy
from pathlib import Path
from bpy.app.handlers import persistent
from .storage import data_root,read_json
from bpy.props import (BoolProperty, StringProperty, IntProperty, FloatProperty,
                       EnumProperty, PointerProperty, CollectionProperty)


# User accepted 0.2.5 B; B2 remains optional because it adds wrist-peak failures.
CLASSIC_PRESET = {'leg_source': 'classic', 'classic_pelvis': 'off',
                  'classic_pelvis_mode': 'full', 'classic_pelvis_smoothing': True,
                  'leg_smoothing': 'one_euro', 'smooth': 0., 'foot_lock': True}
SMPLX_PRESET = dict(CLASSIC_PRESET, leg_source='smplx', leg_smoothing='off', classic_pelvis='off')
_PRESET_WRITES = set()
_PRESET_MANUAL = set()


@persistent
def clear_leg_style_cache(_unused):
    # Transient UI intent must not be serialized into an existing scene.
    _PRESET_WRITES.clear()
    _PRESET_MANUAL.clear()


def leg_option_changed(self, context):
    if self.as_pointer() not in _PRESET_WRITES:
        _PRESET_MANUAL.add(self.as_pointer())


def leg_style_get(self):
    if self.as_pointer() in _PRESET_MANUAL:
        return 2
    for value, preset in ((0, SMPLX_PRESET), (1, CLASSIC_PRESET)):
        keys = ('leg_source', 'leg_smoothing', 'smooth', 'foot_lock', 'classic_pelvis')
        if preset['classic_pelvis'] == 'on':
            keys += ('classic_pelvis_mode', 'classic_pelvis_smoothing')
        if all(getattr(self, key) == preset[key] for key in keys):
            return value
    return 2


def leg_style_set(self, value):
    if value == 2:
        _PRESET_MANUAL.add(self.as_pointer())
        return
    preset = SMPLX_PRESET if value == 0 else CLASSIC_PRESET
    pointer = self.as_pointer()
    _PRESET_WRITES.add(pointer)
    try:
        for key, item in preset.items():
            setattr(self, key, item)
        _PRESET_MANUAL.discard(pointer)
    finally:
        _PRESET_WRITES.discard(pointer)


def armature_only(self, obj):
    return obj.type == 'ARMATURE'


def render_reference_changed(self,context):
    from .render_reference import bind_replacement
    bind_replacement(self,context)


def render_output_path_get(self):
    from .export import render_directory
    return str(render_directory(self))


def render_output_path_set(self, value):
    self.output_path=value


def target_armature_only(self, obj):
    from .target_sync import poll_target
    return poll_target(self, obj)


def target_changed(self,context):
    from .target_sync import target_changed as changed
    changed(self, context)


def workspace_changed(self,context):
    if self.source_mode=='BINDING' and context and context.scene and context.view_layer:
        from .binding_tools import binding_subject,focus_subject
        focus_subject(context,binding_subject(context))


def source_changed(self,context):
    from .scene_actions import source_changed as changed
    changed(self,context)


def video_path_changed(self,context):
    from .video_info import request
    request(self,context)
    from .media_input import request_preview
    request_preview(self)


def video_interval_changed(self,context):
    from .video_info import interval_changed
    interval_changed(self,context)


def status_changed(self,context):
    from .ui_state import status_changed as changed
    changed(self,context)


def library_status_changed(self,context):
    from .ui_state import library_status_changed as changed
    changed(self,context)


def library_filters_changed(self,context):
    from .ui_state import library_filters_changed as changed
    changed(self,context)


def library_asset_kind_changed(self, context):
    if self.library_asset_kind == 'motion' and self.library_category == 'POSE':
        # The category callback refreshes once; retain every other source filter.
        self.library_category = 'ALL'
        return
    library_filters_changed(self, context)


def library_selection_changed(self,context):
    from .ui_state import library_selection_changed as changed
    changed(self,context)


class OM_LibraryItem(bpy.types.PropertyGroup):
    asset_id: StringProperty()
    title: StringProperty()
    path: StringProperty(subtype='FILE_PATH')
    favorite: BoolProperty()
    available: BoolProperty(default=True)
    detail: StringProperty()
    tags: StringProperty(name='标签',description='多个标签用逗号分隔')
    thumbnail: StringProperty(subtype='FILE_PATH')
    source_kind: StringProperty()
    asset_kind: StringProperty(default='motion')
    duration_seconds: FloatProperty(default=0,min=0)
    frame_count: IntProperty(default=0,min=0)
    has_fingers: BoolProperty(default=False)
    finger_state: StringProperty(default='UNKNOWN')
    category: StringProperty()
    category_inferred: BoolProperty(default=False)


class OM_MappingItem(bpy.types.PropertyGroup):
    canonical: StringProperty()
    bone: StringProperty()


class OM_Settings(bpy.types.PropertyGroup):
    tab: EnumProperty(items=[('CHARACTER','角色',''),('LIBRARY','动作',''),('VIDEO','视频',''),('OUTPUT','输出','')], default='CHARACTER')
    target: PointerProperty(type=bpy.types.Object, poll=target_armature_only,update=target_changed)
    source: PointerProperty(type=bpy.types.Object, poll=armature_only,update=source_changed)
    source_action: PointerProperty(type=bpy.types.Action)
    source_action_slot: StringProperty(options={'HIDDEN'})
    mappings: CollectionProperty(type=OM_MappingItem)
    mapping_index: IntProperty()
    library: CollectionProperty(type=OM_LibraryItem)
    library_index: IntProperty(update=library_selection_changed)
    library_selected_asset: StringProperty(options={'HIDDEN', 'SKIP_SAVE'})
    query: StringProperty(name='搜索',update=library_filters_changed)
    favorites_only: BoolProperty(name='仅收藏',update=library_filters_changed)
    library_asset_kind: EnumProperty(name='类型', items=[('motion','动作',''),
        ('pose','姿势',''),('ALL','全部','')], default='motion', update=library_asset_kind_changed)
    library_category: EnumProperty(name='分类',items=[('ALL','全部',''),('MIXAMO','Mixamo',''),
        ('FILE','其他导入',''),('VIDEO','视频',''),('POSE','姿势',''),('CUSTOM','我的',''),('TEXT','文字','')],default='ALL',update=library_filters_changed)
    library_sort: EnumProperty(name='排序',items=[('RECENT','最近',''),('NAME','名称','')],
        default='RECENT',update=library_filters_changed)
    library_rows: IntProperty(name='行数',default=8,min=3,max=30,update=library_filters_changed)
    library_page: IntProperty(name='页',default=0,min=0,update=library_selection_changed)
    library_total: IntProperty(default=0,options={'HIDDEN','SKIP_SAVE'})
    library_pages: IntProperty(default=1,options={'HIDDEN','SKIP_SAVE'})
    library_filter_expanded: BoolProperty(name='筛选',default=False)
    library_search_expanded: BoolProperty(name='高级查找',default=False)
    action_save_expanded: BoolProperty(name='保存到资产库',default=False)
    character_actions_expanded: BoolProperty(name='已应用动作',default=False)
    recent_actions_expanded: BoolProperty(name='最近使用',default=False)
    library_genre: EnumProperty(name='Mixamo分类',items=[('ALL','全部Mixamo分类','')]+[
        (a,b,'') for a,b in [('Combat','Combat · 格斗'),('Adventure','Adventure · 冒险'),
        ('Sport','Sport · 体育'),('Dance','Dance · 舞蹈'),('Fantasy','Fantasy · 奇幻'),
        ('Superhero','Superhero · 超级英雄'),('Skinning Test','Skinning Test · 蒙皮测试'),('Unclassified','未分类')]],
        default='ALL',update=library_filters_changed)
    library_motion_category: EnumProperty(name='动作分类',items=[('ALL','全部动作','')]+[
        (a,b,'') for a,b in [('Idle','待机'),('Walk','走路'),('Run','跑步'),('Jump','跳跃'),
        ('Dance','舞蹈'),('Fight','格斗'),('Sit','坐下'),('Death','倒地'),('Climb','攀爬'),
        ('Sword','持剑'),('Gun','持枪'),('Crouch','蹲伏'),('Turn','转身'),('Unclassified','未分类')]],
        default='ALL',update=library_filters_changed)
    library_movement: EnumProperty(name='位移',items=[('ALL','全部',''),('IN_PLACE','原地',''),('TRAVEL','位移','')],default='ALL',update=library_filters_changed)
    library_loop: EnumProperty(name='循环',items=[('ALL','全部',''),('YES','循环',''),('NO','非循环','')],default='ALL',update=library_filters_changed)
    library_duration_min: FloatProperty(name='最短秒',default=0,min=0,update=library_filters_changed)
    library_duration_max: FloatProperty(name='最长秒',default=0,min=0,update=library_filters_changed)
    library_auto_preview: BoolProperty(name='选中即预览',default=False,
        description='切换动作库选中项时预览到当前角色；可随时取消')
    library_mode: EnumProperty(items=[('LOCAL','本地',''),('ONLINE','Mixamo','')], default='LOCAL')
    binding_rig_mode: EnumProperty(name='绑定方式', items=[
        ('STANDARD','基础骨架','使用原有的 FK 和局部旋转工作流'),
        ('RIGIFY','Rigify IK','按角色比例生成可拖动的手脚控制器')], default='STANDARD')
    # Explicit values preserve saved tabs when Binding is inserted before Video.
    source_mode: EnumProperty(items=[('VIDEO','生成','从文字、视频或照片生成动作',2),
        ('LIBRARY','动作库','选择已保存动作',0),('BINDING','绑定','绑定角色与骨骼对应',3),
        ('SETTINGS','设置','授权、资源与插件设置',1)], default='VIDEO',update=workspace_changed)
    generation_mode: EnumProperty(items=[('TEXT','文字',''),('MEDIA','视频 / 照片','')], default='MEDIA')
    download_folder: StringProperty(name='下载目录',subtype='DIR_PATH',
        default=(read_json(data_root()/'settings.json',{}) or {}).get('download_folder',str(Path.home()/'Downloads')))
    video_path: StringProperty(name='视频 / 照片',subtype='FILE_PATH',update=video_path_changed)
    video_duration: FloatProperty(default=0,min=0,options={'HIDDEN','SKIP_SAVE'})
    video_info_status: StringProperty(default='',options={'HIDDEN','SKIP_SAVE'})
    video_reference: StringProperty(name='Mixamo 参考',subtype='FILE_PATH',description='可选：用于视频计算的 Mixamo FBX；留空使用已导入参考')
    start_seconds: FloatProperty(name='开始',default=0,min=0,update=video_interval_changed)
    end_seconds: FloatProperty(name='结束',default=0,min=0,description='0 表示到结尾',update=video_interval_changed)
    detect_hands: BoolProperty(name='识别手指',default=False,description='生成时识别手指；改变后需重新生成动作')
    arms_stabilize: BoolProperty(name='手臂稳定',default=True,
        description='生成时减少低速手臂抖动，保留快速挥动；改变后需重新生成动作')
    leg_style: EnumProperty(name='腿部风格', items=[
        ('SMPLX','SMPL-X（0.2.4）','身体模型旋转',0),
        ('CLASSIC','经典（0.1.1）','经典腿形与腿根平滑',1),
        ('CUSTOM','自定义','保留当前设置',2)], get=leg_style_get, set=leg_style_set)
    leg_source: EnumProperty(name='腿部解算',items=[
        ('classic','经典','生成时按观测位置恢复腿形；建议腿根平滑选经典 0.2'),
        ('smplx','SMPL-X','生成时沿用身体模型的关节旋转')],default='classic',update=leg_option_changed)
    classic_pelvis: EnumProperty(name='经典髋',items=[('off','关闭','保留身体模型髋朝向'),
        ('on','开启','使用经典髋朝向')],default='off',update=leg_option_changed)
    classic_pelvis_mode: EnumProperty(name='髋朝向',items=[('full','完整','位置解算完整旋转'),
        ('swing','摆向','保留身体模型竖轴扭转')],default='full',update=leg_option_changed)
    classic_pelvis_smoothing: BoolProperty(name='平滑髋',default=True,
        description='生成时平滑经典髋朝向；仅经典髋开启时生效',update=leg_option_changed)
    leg_smoothing: EnumProperty(name='腿根平滑',items=[
        ('one_euro','经典 0.2','仅平滑腿部和根位移'),
        ('zero_phase','零相位（实验）','双向平滑腿部和根位移'),
        ('off','关闭','保留转换结果')],default='one_euro',update=leg_option_changed)
    depth_stabilize: BoolProperty(name='纵深稳定',default=False,
        description='生成时稳定固定机位视频的角色前后位移；改变后需重新生成动作')
    in_place: BoolProperty(name='原地动作',default=False,
        description='去除角色水平位移；点击更新预览后生效')
    mirror: BoolProperty(name='镜像',default=False,
        description='左右镜像动作；点击更新预览后生效')
    arm_space: FloatProperty(name='手臂间距',default=0,min=-.35,max=.7,subtype='ANGLE')
    head_turn: FloatProperty(name='转头',default=0,min=-1.05,max=1.05,subtype='ANGLE')
    body_lean: FloatProperty(name='身体倾斜',default=0,min=-.35,max=.35,subtype='ANGLE')
    trim_start: FloatProperty(name='开始',default=0,min=0,max=100)
    trim_end: FloatProperty(name='结束',default=100,min=0,max=100)
    speed: FloatProperty(name='速度倍率',default=1,min=0.1,max=4,
        description='1 为原速，2 为两倍速；点击更新预览后生效')
    smooth: FloatProperty(name='全身平滑',default=0,min=0,max=1,update=leg_option_changed,
        description='0 为关闭，数值越大越平滑；可能减弱快速动作，点击更新预览后生效')
    foot_lock: BoolProperty(name='锁定支撑脚',default=True,update=leg_option_changed,
        description='减少支撑时的脚滑，保留膝形预算；点击更新预览后生效')
    grounding: BoolProperty(name='接地修正',default=False,
        description='实验：按地面高度修正角色根高度，并在膝角预算内尝试贴地；点击更新预览后生效')
    ground: FloatProperty(name='地面高度',default=0,subtype='DISTANCE',
        description='目标地面在世界坐标中的高度；点击更新预览后生效')
    heading: FloatProperty(name='朝向',default=0,subtype='ANGLE',
        description='旋转动作的水平朝向；点击更新预览后生效')
    action_name: StringProperty(name='动作名称',default='OcTap Motion')
    asset_tags: StringProperty(name='标签',description='多个标签用逗号分隔')
    status: StringProperty(default='',update=status_changed)
    status_error: BoolProperty(default=False,options={'HIDDEN','SKIP_SAVE'})
    library_status: StringProperty(default='',update=library_status_changed)
    video_job_id: StringProperty()
    last_generated_asset: StringProperty()
    generated_motion_path: StringProperty(subtype='DIR_PATH',options={'HIDDEN'})
    generated_metadata_json: StringProperty(default='',options={'HIDDEN'})
    job_id: StringProperty()
    job_kind: StringProperty()
    job_state: StringProperty(default='idle')
    bake_job_id: StringProperty()
    bake_ready: BoolProperty(default=False)
    progress: FloatProperty(min=0,max=1,default=0)
    job_elapsed: IntProperty(default=0, options={'SKIP_SAVE'})
    job_progress_known: BoolProperty(default=False, options={'SKIP_SAVE'})
    sidebar_settings: BoolProperty(default=False, options={'SKIP_SAVE'})
    busy: BoolProperty(default=False)
    watch_job_id: StringProperty()
    watch_active: BoolProperty(default=False)
    watch_status: StringProperty(default='下载监听未开启')
    watch_event_revision: IntProperty(default=0,min=0)
    preview_active: BoolProperty(default=False)
    advanced: BoolProperty(name='更多调整',default=False)
    setup_expanded: BoolProperty(name='环境与模型',default=False,options={'HIDDEN'})
    output_expanded: BoolProperty(name='输出',default=False)
    export_expanded: BoolProperty(name='导出',default=False)
    binding_expanded: BoolProperty(name='绑定与骨骼对应',default=False)
    editable_motion: BoolProperty(name='精简关键帧', default=True,
        description='生成时精简重复的曲线键，尽量保留转折与接触。关闭时保留密集键，两种结果都能编辑')
    pose_sampling: EnumProperty(name='姿态采样',items=[
        ('DEDUP','自动去重','复用重复的同一人观测，保留连续动作时间'),
        ('ADAPTIVE','自适应（试验）','平稳段减少二维采样，快速动作与遮挡加密'),
        ('FULL','完整','逐时点测量二维姿态')], default='DEDUP')
    video_advanced: BoolProperty(name='生成细节',default=False)
    runtime_info: StringProperty(default='尚未检查')
    output_path: StringProperty(name='输出目录',subtype='DIR_PATH')
    render_output_path: StringProperty(name='保存目录',description='选择渲染文件的保存位置',
            subtype='DIR_PATH',get=render_output_path_get,set=render_output_path_set,options={'SKIP_SAVE'})
    output_name: StringProperty(name='文件名',default='octap_motion')
    render_mode: EnumProperty(name='格式',items=[('IMAGE','PNG 图片',''),('VIDEO','MP4 视频',''),('SEQUENCE','PNG 序列','')],default='VIDEO')
    render_template: EnumProperty(name='场景模板',items=[
        ('SCENE','现有场景','使用当前摄像机、灯光与渲染设置'),
        ('TENNIS_STUDIO','网球棚拍','柔和棚光与灰底。整场预演沿用各镜机位，单角色输出自动取景')],default='TENNIS_STUDIO')
    render_appearance: EnumProperty(name='外观',items=[
        ('MATERIAL','材质','使用角色材质和贴图，棚拍环境照明'),
        ('CLAY','白模','统一白模效果，不修改角色材质')],default='MATERIAL')
    preserve_audio: BoolProperty(name='保留原片声音',default=False,description='使用原片中与渲染帧对应的声音')
    reference_compare: BoolProperty(name='原片对照',default=False,description='在导出的视频中同步显示原片与渲染画面')
    render_reference_override: StringProperty(name='重新选择原片',subtype='FILE_PATH',
            update=render_reference_changed,
            description='为此工程的对照输出关联同一剪辑，保留原有帧和时间偏移')
    render_reference_original: StringProperty(options={'HIDDEN'})
    reference_layout: EnumProperty(name='对照布局', items=[
        ('HORIZONTAL','左右分屏','左侧原片，右侧预演'),
        ('VERTICAL','上下分屏','上方原片，下方预演')], default='HORIZONTAL')
    review_video: BoolProperty(name='四格骨架审阅',default=False,description='并排核对原片、投影骨架、二维关键点和渲染画面')
    review_data_path: StringProperty(subtype='DIR_PATH',options={'HIDDEN'})
    reference_video_path: StringProperty(name='参考视频',subtype='FILE_PATH')
    last_video_reference_json: StringProperty(default='',options={'HIDDEN'})
    reference_start_seconds: FloatProperty(default=0,min=0)
    reference_speed: FloatProperty(default=1,min=0.1,max=4)
    reference_start_frame: FloatProperty(default=1)
    preview_reference_json: StringProperty(default='',options={'HIDDEN'})
    preview_recipe_json: StringProperty(default='',options={'HIDDEN'})
    scene_action_expanded: BoolProperty(name='场景动作',default=False)
    export_format: EnumProperty(name='动作格式',items=[('FBX','FBX',''),('GLB','GLB','')],default='FBX')
    export_fbx_skeleton: EnumProperty(name='骨架',items=[
        ('EXCHANGE','交换骨架','仅导出蒙皮所需的形变骨和根'),
        ('FULL','完整骨架','保留源骨骼层级并烘焙动作')],default='EXCHANGE')
    export_fbx_density: EnumProperty(name='关键帧',items=[
        ('FRAMES','逐帧','每个整数帧保留动作'),
        ('SPARSE','精简','回导检查手脚和根的位置，超差自动改为逐帧')],default='FRAMES')
    export_convert_ik: BoolProperty(name='导出时将内置角色转为 IK',
        description='在导出副本中转换内置 FK 角色。Blender 工程保留可编辑控制器，FBX/GLB 烘焙当前表演',default=False)


_CLASSES=(OM_LibraryItem,OM_MappingItem,OM_Settings)


def register():
    for cls in _CLASSES: bpy.utils.register_class(cls)
    bpy.types.Scene.octap_motion=PointerProperty(type=OM_Settings)
    if clear_leg_style_cache not in bpy.app.handlers.load_post:
        bpy.app.handlers.load_post.append(clear_leg_style_cache)


def unregister():
    if clear_leg_style_cache in bpy.app.handlers.load_post:
        bpy.app.handlers.load_post.remove(clear_leg_style_cache)
    clear_leg_style_cache(None)
    if hasattr(bpy.types.Scene,'octap_motion'): del bpy.types.Scene.octap_motion
    for cls in reversed(_CLASSES): bpy.utils.unregister_class(cls)
