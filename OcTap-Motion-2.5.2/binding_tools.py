"""Grouped mapping and reversible five-marker placement for existing rigging.

The geometry helpers are independent of Blender.  This module changes mapping
and guide input only; all skinning and deformation still use ``characters``.
"""
import json
import math
import re


GROUPS = {
    'HEAD': ('头颈', ('neck', 'head')),
    'TORSO': ('躯干', ('hips', 'spine', 'chest', 'upper_chest')),
    'LEFT_ARM': ('左臂', ('left_shoulder', 'left_upper_arm', 'left_forearm', 'left_hand')),
    'RIGHT_ARM': ('右臂', ('right_shoulder', 'right_upper_arm', 'right_forearm', 'right_hand')),
    'LEFT_HAND': ('左手', tuple(f'left_{finger}_{i}' for finger in ('thumb', 'index', 'middle', 'ring', 'pinky') for i in range(1, 4))),
    'RIGHT_HAND': ('右手', tuple(f'right_{finger}_{i}' for finger in ('thumb', 'index', 'middle', 'ring', 'pinky') for i in range(1, 4))),
    'LEFT_LEG': ('左腿', ('left_thigh', 'left_shin', 'left_foot', 'left_toe')),
    'RIGHT_LEG': ('右腿', ('right_thigh', 'right_shin', 'right_foot', 'right_toe')),
}
MARKERS = ('chin', 'left_wrist', 'left_elbow', 'left_knee', 'crotch')
MARKER_LABELS = ('下巴', '手腕（任意侧）', '手肘（任意侧）', '膝盖（任意侧）', '裆部')
SLOT_LABELS = {
    'neck': '颈', 'head': '头', 'hips': '骨盆', 'spine': '腰', 'chest': '胸',
    'upper_chest': '上胸', 'shoulder': '肩', 'upper_arm': '上臂', 'forearm': '前臂',
    'hand': '手腕', 'thigh': '大腿', 'shin': '小腿', 'foot': '脚踝', 'toe': '脚趾',
    'thumb': '拇指', 'index': '食指', 'middle': '中指', 'ring': '无名指', 'pinky': '小指',
}


def slot_label(canonical):
    name = canonical.removeprefix('left_').removeprefix('right_')
    if name[-1:].isdigit() and '_' in name:
        finger, index = name.rsplit('_', 1)
        return SLOT_LABELS.get(finger, finger) + ' ' + index
    return SLOT_LABELS.get(name, name)


def group_status(mapping, bone_names=None):
    """Return coverage for all 52 slots, counting invalid/duplicate bones missing."""
    bones = set(bone_names) if bone_names is not None else None
    counts = {}
    for name in mapping.values():
        if name:
            counts[name] = counts.get(name, 0) + 1
    result = {}
    for group, (title, keys) in GROUPS.items():
        valid = [key for key in keys if mapping.get(key) and counts[mapping[key]] == 1
                 and (bones is None or mapping[key] in bones)]
        result[group] = {'title': title, 'present': len(valid), 'total': len(keys),
                         'missing': [key for key in keys if key not in valid]}
    return result


def mirrored_bone_name(name, available):
    """Resolve common case-preserving left/right names without fuzzy matching."""
    available = set(available)
    patterns = ((r'Left', 'Right'), (r'Right', 'Left'),
                (r'left', 'right'), (r'right', 'left'),
                (r'LEFT', 'RIGHT'), (r'RIGHT', 'LEFT'),
                (r'(?<=[._\-])L(?=$|[._\-])', 'R'),
                (r'(?<=[._\-])R(?=$|[._\-])', 'L'),
                (r'(?<=[._\-])l(?=$|[._\-])', 'r'),
                (r'(?<=[._\-])r(?=$|[._\-])', 'l'))
    for pattern, replacement in patterns:
        candidate = re.sub(pattern, replacement, name)
        if candidate != name and candidate in available:
            return candidate
    return None


def surface_midpoint(front, back):
    return tuple((float(a) + float(b)) * .5 for a, b in zip(front, back))


def five_point_layout(points, low, high):
    """Infer the existing 26 guides from five world-space anatomical markers.

    Assumes an upright, roughly symmetric human facing -Y, anatomical left +X.
    Observed elbow, wrist and knee positions are retained exactly. The remaining
    points are initial estimates that can be moved before existing rig creation.
    """
    if isinstance(points, dict):
        points = [points[key] for key in MARKERS]
    if len(points) != 5 or any(len(p) != 3 for p in points):
        raise ValueError('需要下巴、左腕、左肘、左膝和裆部五个标记')
    points = [tuple(float(v) for v in p) for p in points]
    low, high = tuple(map(float, low)), tuple(map(float, high))
    if not all(math.isfinite(v) for p in points + [low, high] for v in p):
        raise ValueError('标记坐标无效')
    h = high[2] - low[2]
    if h <= 1e-5 or high[0] - low[0] <= 1e-5:
        raise ValueError('请让模型头朝 +Z、正面朝 -Y')
    chin, wrist, elbow, knee, crotch = points
    cx = crotch[0]
    if chin[2] <= crotch[2] + .1 * h or knee[2] >= crotch[2] - .05 * h:
        raise ValueError('请检查下巴、裆部和膝盖的上下位置')
    if min(abs(p[0]-cx) for p in (wrist,elbow,knee)) < .015*h:
        raise ValueError('手腕、手肘和膝盖不能贴近身体中线')
    wrist,elbow,knee = [(cx+abs(p[0]-cx),p[1],p[2]) for p in (wrist,elbow,knee)]
    if abs(chin[0] - cx) > .15 * h:
        raise ValueError('下巴和裆部应接近身体中线')
    for point in points:
        if any(point[i] < low[i] - .1 * h or point[i] > high[i] + .1 * h for i in range(3)):
            raise ValueError('标记超出模型范围')

    def interpolate(a, b, t):
        return tuple(x + (y - x) * t for x, y in zip(a, b))

    neck = (cx, chin[1], chin[2] - .035 * h)
    layout = {'hips': crotch, 'spine': interpolate(crotch, neck, .35),
              'chest': interpolate(crotch, neck, .73), 'neck': neck,
              'head': (cx, chin[1], min(chin[2] + .025 * h, high[2] - .04 * h)),
              'head_top': (cx, chin[1], high[2] - .015 * h)}
    shoulder_z = chin[2] - .095 * h
    shoulder_x = max(.055 * h, min(abs(elbow[0] - cx) * .38, .13 * h))
    left = {
        'shoulder': (cx + shoulder_x * .75, chin[1], shoulder_z),
        'upper_arm': (cx + shoulder_x * 1.1, chin[1], shoulder_z),
        'forearm': elbow, 'hand': wrist,
        'hand_tip': tuple(wrist[i] + (wrist[i] - elbow[i]) * .22 for i in range(3)),
        'thigh': (cx + max(.045 * h, min(abs(knee[0] - cx), .11 * h)), crotch[1], crotch[2] - .01 * h),
        'shin': knee,
        'foot': (knee[0], crotch[1], low[2] + .065 * h),
        'toe': (knee[0], crotch[1] - .09 * h, low[2] + .035 * h),
        'toe_tip': (knee[0], crotch[1] - .14 * h, low[2] + .035 * h),
    }
    for name, point in left.items():
        layout['left_' + name] = point
        layout['right_' + name] = (2 * cx - point[0], point[1], point[2])
    return layout


try:
    import bpy
    from bpy.props import BoolProperty, EnumProperty, IntProperty, PointerProperty, StringProperty
    from mathutils import Quaternion, Vector
except ImportError:
    bpy = None


def current_mapping(context):
    return {item.canonical: item.bone for item in context.scene.octap_motion.mappings}


def _source_display_owners(context):
    owners = {}
    for rig in context.view_layer.objects:
        if rig.type == 'ARMATURE' and rig.get('octap_viewing_source'):
            for child in rig.children:
                original = child.get('octap_source_object')
                if original:
                    owners[original.name] = rig
    return owners


def binding_subject(context):
    from .characters import binding_rig
    active = context.view_layer.objects.active
    target = context.scene.octap_motion.target
    if active and active.select_get():
        if active.get('octap_guides') or (active.parent and active.parent.get('octap_guides')):
            return active if active.get('octap_guides') else active.parent
        rig = binding_rig(active)
        if rig:
            return rig
        if active.type == 'MESH':
            return _source_display_owners(context).get(active.name, active)
    return binding_rig(target)


def choose_binding_subject(context, obj):
    from .characters import _select, binding_rig
    if obj is None or obj.name not in context.view_layer.objects or not obj.visible_get(view_layer=context.view_layer):
        raise ValueError('请选择当前视图层中可见的角色')
    rig = binding_rig(obj) or (_source_display_owners(context).get(obj.name) if obj.type == 'MESH' else None)
    state = context.scene.octap_motion
    if rig:
        if state.target != rig:
            state.target = rig
        _select(context, [obj])
        state.status = '已选择骨架，可检查骨骼对应'
    elif obj.type == 'MESH' and len(obj.data.vertices):
        if state.target is not None:
            state.target = None
        _select(context, [obj])
        state.status = '已选未绑定网格，可定位关节'
    else:
        raise ValueError('请选择角色网格或含骨骼的骨架')
    if state.source_mode=='BINDING':
        focus_subject(context,rig or obj)


def library_binding_issue(context, subject):
    """Use the same FK eligibility as the actual motion adapter."""
    from .characters import auto_mapping, validate_mapping
    from .motion import assert_fk_target
    if not subject or subject.type != 'ARMATURE':
        return '请先为网格生成绑定'
    if subject.get('octap_viewing_source'):
        return '请先切回绑定结果'
    state = context.scene.octap_motion
    mapping = current_mapping(context) if subject == state.target and state.mappings else auto_mapping(subject)
    try:
        assert_fk_target(subject, validate_mapping(subject, mapping))
    except ValueError as exc:
        return '请完善身体骨骼映射' if str(exc).startswith('请补充骨骼对应') else str(exc)
    return ''


def scene_character_choices(context):
    from .characters import binding_rig
    owners = _source_display_owners(context)
    entries = {}
    for obj in context.visible_objects:
        rig = binding_rig(obj)
        if rig:
            if rig in entries and obj != rig:
                continue
            suffix = '骨架'
            if context.scene.octap_motion.source_mode == 'LIBRARY':
                suffix = '需检查绑定' if library_binding_issue(context, rig) else '可用'
            entries[rig] = (obj.name, rig.name + ' · ' + suffix, '')
        elif obj.type == 'MESH' and len(obj.data.vertices):
            suffix = ' · 源模型' if obj.name in owners else ' · 待绑定'
            entries[obj] = (obj.name, obj.name + suffix, '')
    return sorted(entries.values(), key=lambda item: item[1].casefold())


def bone_selected(target, bone):
    # Blender 5 moved Object/Pose selection from Bone to PoseBone.
    pose_bone = target.pose.bones.get(bone.name) if target and bone else None
    if pose_bone is not None and hasattr(pose_bone, 'select'):
        return bool(pose_bone.select)
    return bool(bone and getattr(bone, 'select', False))


def commit_mapping(context):
    from .characters import validate_mapping
    state = context.scene.octap_motion
    mapping = validate_mapping(state.target, current_mapping(context), require_core=False)
    state.target['octap_mapping'] = json.dumps(mapping, ensure_ascii=False)
    return mapping


def assign_slot(context, canonical, bone_name, *, replace_existing=False):
    from .characters import validate_mapping
    state = context.scene.octap_motion
    target = state.target
    if canonical not in {key for _, keys in GROUPS.values() for key in keys}:
        raise ValueError('未知的人形槽位')
    if not target or bone_name not in target.data.bones:
        raise ValueError('请点选目标角色的骨骼')
    mapping = current_mapping(context)
    conflicts = [key for key, value in mapping.items() if value == bone_name and key != canonical]
    if conflicts and not replace_existing:
        raise ValueError('骨骼已用于' + slot_label(conflicts[0]) + '，请确认改配')
    for key in conflicts:
        mapping[key] = ''
    mapping[canonical] = bone_name
    valid = validate_mapping(target, mapping, require_core=False)
    for row in state.mappings:
        if row.canonical in conflicts:
            row.bone = ''
    item = next((row for row in state.mappings if row.canonical == canonical), None)
    if item is None:
        item = state.mappings.add()
        item.canonical = canonical
    item.bone = bone_name
    target['octap_mapping'] = json.dumps(valid, ensure_ascii=False)
    return bone_name


def recognize_group(context, group):
    from .characters import auto_mapping
    state = context.scene.octap_motion
    target = state.target
    if not target:
        raise ValueError('先选择目标角色')
    saved = target.get('octap_mapping')
    try:
        if 'octap_mapping' in target:
            del target['octap_mapping']
        found = auto_mapping(target)
    finally:
        if saved is not None:
            target['octap_mapping'] = saved
    keys = GROUPS[group][1]
    for row in state.mappings:
        if row.canonical in keys:
            row.bone = found.get(row.canonical, '')
    commit_mapping(context)
    return sum(bool(found.get(key)) for key in keys)


def mirror_group(context, group):
    state = context.scene.octap_motion
    if not group.startswith(('LEFT_', 'RIGHT_')):
        return 0
    source, destination = ('left_', 'right_') if group.startswith('LEFT_') else ('right_', 'left_')
    mapping = current_mapping(context)
    rows = {row.canonical: row for row in state.mappings}
    count = 0
    for key in GROUPS[group][1]:
        other = destination + key[len(source):]
        candidate = mirrored_bone_name(mapping.get(key, ''), state.target.data.bones.keys())
        if candidate and other in rows:
            rows[other].bone = candidate
            count += 1
    commit_mapping(context)
    return count


def marked_layout(points, low, high, sources):
    from . import characters
    layout = five_point_layout(points, low, high)
    parts = characters._segmented_mannequin(sources[0]) if len(sources) == 1 else {}
    if parts:
        for side in ('left', 'right'):
            key = side + '_upper_arm'
            indices, lower, upper, center = parts[key]
            # Place the pivot on the shoulder-end cap of the upper arm, not in the chest.
            mesh = sources[0]
            vertices = [mesh.matrix_world @ mesh.data.vertices[i].co for i in indices]
            cap = [v for v in vertices if v.z >= upper.z - .14 * (upper.z - lower.z)]
            pivot = sum(cap, Vector()) / len(cap)
            layout[key] = tuple(pivot)
            shoulder = layout[side + '_shoulder']
            layout[side + '_shoulder'] = (shoulder[0], pivot.y, pivot.z)
    return layout


def create_marked_guides(context, points, sources=None):
    from . import characters
    sources = list(sources or characters._sources(context))
    low, high = characters._bbox(sources)
    points = [points[key] for key in MARKERS] if isinstance(points, dict) else list(points)
    layout = marked_layout(points, low, high, sources)
    characters._select(context, sources)
    guides = characters.create_guides(context)
    for obj in guides.children:
        name = obj.get('octap_joint')
        if name in layout:
            obj.location = layout[name]
    guides['octap_five_markers'] = json.dumps(dict(zip(MARKERS, map(list, points))), ensure_ascii=False)
    guides['instruction'] = '五点已推算；可微调关节点，再生成绑定副本'
    # build_rig consumes matrix_world, whose evaluated cache is stale until the
    # newly placed guide transforms have reached the dependency graph.
    context.view_layer.update()
    return guides


def build_and_test(context):
    from .licensing import require_authorized
    require_authorized()
    """Use existing binding and weight solver, then preview its deformation test."""
    from . import characters, motion
    state = context.scene.octap_motion
    if state.binding_rig_mode=='RIGIFY':
        from .binding_rigify_fit import build_from_guides
        if state.preview_active:
            raise ValueError('请先应用或取消当前预览，再生成绑定')
        target=build_from_guides(context)
        state.target=target
        focus_subject(context,target)
        state.status='Rigify IK 已就绪 · 可移动手脚控制器'
        return target, {'meshes':len(characters.binding_copies(context.scene,target))}
    target = characters.build_rig(context)
    focus_subject(context,target)
    state.target = target
    action = characters.test_pose(context, target)
    motion.begin_preview(context, target, action)
    state.preview_active = True
    state.preview_recipe_json = ''
    # Match the ordinary TEST_POSE transaction: a previous video reference must
    # not accompany the new diagnostic Action, and cancel must restore it.
    from .operators import _reference_from_asset
    _reference_from_asset(context, {})
    children = [obj for obj in context.scene.objects if obj.type == 'MESH' and obj.find_armature() == target]
    coverage = min((characters._weight_coverage(obj, target) for obj in children), default=0.)
    repaired = int(target.get('octap_weight_repaired_vertices', 0))
    state.status = f'测试变形 · 权重覆盖 {coverage:.0%}' + (f' · 补权 {repaired} 点' if repaired else '')
    context.scene['_octap_preview_revision'] = int(context.scene.get('_octap_preview_revision', 0)) + 1
    return target, {'coverage': coverage, 'repaired_vertices': repaired, 'meshes': len(children)}


def raycast_surface_midpoint(context, meshes, origin, direction):
    """Pick the nearest object's front/back surface midpoint in world space."""
    origin, direction = Vector(origin), Vector(direction).normalized()
    depsgraph = context.evaluated_depsgraph_get()
    nearest = None
    for source in meshes:
        obj = source.evaluated_get(depsgraph)
        matrix = obj.matrix_world
        inverse = matrix.inverted_safe()
        corners = [matrix @ Vector(corner) for corner in obj.bound_box]
        ts = [(point - origin).dot(direction) for point in corners]
        extent = max((max(ts) - min(ts)), 1.)
        front_origin = origin + direction * (min(ts) - extent)
        back_origin = origin + direction * (max(ts) + extent)
        local_direction = (inverse.to_3x3() @ direction).normalized()
        front = obj.ray_cast(inverse @ front_origin, local_direction)
        back = obj.ray_cast(inverse @ back_origin, -local_direction)
        if not front[0] or not back[0]:
            continue
        front_world, back_world = matrix @ front[1], matrix @ back[1]
        distance = (front_world - origin).dot(direction)
        if nearest is None or distance < nearest[0]:
            nearest = (distance, Vector(surface_midpoint(front_world, back_world)))
    return nearest[1] if nearest else None


def focus_subject(context, subject):
    from . import characters
    import json
    if not context.screen or not subject:
        return
    if subject.get('octap_guides'):
        meshes = [context.scene.objects.get(n) for n in json.loads(subject['source_names'])]
    elif subject.type=='ARMATURE':
        meshes = [o for o in context.scene.objects if o.type=='MESH' and o.find_armature()==subject]
    else:
        meshes = [subject] if subject.type=='MESH' else []
    meshes = [o for o in meshes if o is not None]
    if not meshes or not any(a.type=='VIEW_3D' for a in context.screen.areas):
        return
    area,region=_view_window(context)
    low,high=characters._bbox(meshes)
    rv=area.spaces.active.region_3d
    rv.view_perspective='PERSP'
    rv.view_location=(low+high)/2
    rv.view_distance=max(.01,(high-low).length*1.45*
                         max(1.,region.height/max(region.width,1)))
    area.tag_redraw()


def _view_window(context):
    area = context.area if context.area and context.area.type == 'VIEW_3D' else next(
        (area for area in context.screen.areas if area.type == 'VIEW_3D'), None)
    if area is None:
        raise ValueError('请在三维视图中使用点选')
    region = next((region for region in area.regions if region.type == 'WINDOW'), None)
    if region is None:
        raise ValueError('三维视图不可用')
    return area, region


def draw_group_buttons(layout, context):
    from .characters import CORE
    state = context.scene.octap_motion
    target = state.target
    statuses = group_status(current_mapping(context), target.data.bones.keys() if target else ())

    def button(row, group):
        status = statuses[group]
        cell = row.row(align=True)
        essential_missing = any(key in CORE for key in status['missing'])
        cell.alert = essential_missing
        optional = '（可选）' if group.endswith('_HAND') and not status['present'] else ''
        op = cell.operator('octap_motion.mapping_group',
                           text=f"{status['title']}{optional}" if optional else f"{status['title']} {status['present']}/{status['total']}",
                           icon='ERROR' if essential_missing else ('BONE_DATA' if optional else 'CHECKMARK'))
        op.group = group

    # Frontal human layout: anatomical left appears on the right of the image.
    row = layout.row(align=True); row.label(text=''); button(row, 'HEAD'); row.label(text='')
    row = layout.row(align=True); button(row, 'RIGHT_ARM'); button(row, 'TORSO'); button(row, 'LEFT_ARM')
    row = layout.row(align=True); button(row, 'RIGHT_HAND'); row.label(text=''); button(row, 'LEFT_HAND')
    row = layout.row(align=True); button(row, 'RIGHT_LEG'); row.label(text=''); button(row, 'LEFT_LEG')


if bpy is not None:
    _character_choices = []


    class OM_OT_LinkBindingSource(bpy.types.Operator):
        bl_idname = 'octap_motion.link_binding_source'
        bl_label = '指定源网格'
        bl_options = {'REGISTER', 'UNDO'}
        copy_name: StringProperty(options={'HIDDEN', 'SKIP_SAVE'})
        source_name: StringProperty(name='原始网格', options={'SKIP_SAVE'})

        def invoke(self, context, event):
            self.source_name = ''
            return context.window_manager.invoke_props_dialog(self)

        def draw(self, context):
            self.layout.label(text='绑定副本：' + self.copy_name)
            self.layout.prop_search(self, 'source_name', context.scene, 'objects', text='原始网格')

        def execute(self, context):
            from .characters import confirm_binding_source
            obj = context.scene.objects.get(self.copy_name)
            rig = binding_subject(context)
            try:
                if not rig or rig.type != 'ARMATURE' or not obj:
                    raise ValueError('请重新选中绑定角色')
                confirm_binding_source(context, rig, obj, context.scene.objects.get(self.source_name))
            except ValueError as exc:
                self.report({'WARNING'}, str(exc))
                return {'CANCELLED'}
            return {'FINISHED'}


    class OM_OT_ChooseBindingSubject(bpy.types.Operator):
        bl_idname = 'octap_motion.choose_binding_subject'
        bl_label = '选择场景角色'
        bl_description = '选择角色骨架或待绑定网格；鼠标停在角色框时，按 E 可到视图中拾取'
        bl_property = 'character'
        character: EnumProperty(items=lambda self, context: _character_choices)

        def invoke(self, context, event):
            _character_choices[:] = scene_character_choices(context)
            if not _character_choices:
                self.report({'INFO'}, '场景中没有可见的角色网格或骨架')
                return {'CANCELLED'}
            context.window_manager.invoke_search_popup(self)
            return {'RUNNING_MODAL'}

        def execute(self, context):
            try:
                choose_binding_subject(context, context.scene.objects.get(self.character))
            except ValueError as exc:
                self.report({'WARNING'}, str(exc))
                return {'CANCELLED'}
            return {'FINISHED'}


    class OM_OT_PickBindingSubject(bpy.types.Operator):
        bl_idname = 'octap_motion.pick_binding_subject'
        bl_label = '在视图中选角色'
        bl_description = '将鼠标停在角色栏，按 E 后点选网格或骨架'

        def invoke(self, context, event):
            if context.mode != 'OBJECT':
                self.report({'INFO'}, '请切换到物体模式点选角色')
                return {'CANCELLED'}
            self.area, self.region = _view_window(context)
            self.active = context.view_layer.objects.active
            self.selected = list(context.selected_objects)
            self.area.header_text_set('点击角色网格或骨架 · Esc 取消')
            context.window.cursor_modal_set('EYEDROPPER')
            context.window_manager.modal_handler_add(self)
            return {'RUNNING_MODAL'}

        def modal(self, context, event):
            if event.type in {'ESC', 'RIGHTMOUSE'}:
                self.area.header_text_set(None)
                context.window.cursor_modal_restore()
                return {'CANCELLED'}
            if event.type != 'LEFTMOUSE' or event.value != 'PRESS':
                return {'RUNNING_MODAL'}
            x, y = event.mouse_x - self.region.x, event.mouse_y - self.region.y
            if not (0 <= x < self.region.width and 0 <= y < self.region.height):
                return {'RUNNING_MODAL'}
            with context.temp_override(area=self.area, region=self.region):
                bpy.ops.view3d.select('EXEC_DEFAULT', location=(x, y), extend=False, deselect_all=True)
            picked = context.view_layer.objects.active
            try:
                choose_binding_subject(context, picked if picked and picked.select_get() else None)
            except ValueError as exc:
                from .characters import _select
                _select(context, self.selected, self.active)
                self.area.header_text_set(str(exc) + ' · Esc 取消')
                return {'RUNNING_MODAL'}
            self.area.header_text_set(None)
            context.window.cursor_modal_restore()
            return {'FINISHED'}


    class OM_BindingView(bpy.types.PropertyGroup):
        group: StringProperty(default='HEAD')
        missing_only: BoolProperty(name='只看缺失', default=False)
        rows: IntProperty(name='行数', default=8, min=4, max=20)
        index: IntProperty(default=0, min=0)
        fingers_expanded: BoolProperty(name='手指对应', default=False)


    class OM_UL_GroupMapping(bpy.types.UIList):
        def filter_items(self, context, data, propname):
            view = context.window_manager.octap_binding_view
            keys = GROUPS.get(view.group, GROUPS['HEAD'])[1]
            target = context.scene.octap_motion.target
            rows = getattr(data, propname)
            flags = [self.bitflag_filter_item if row.canonical in keys and (
                not view.missing_only or not row.bone or not target or row.bone not in target.data.bones)
                     else 0 for row in rows]
            return flags, []

        def draw_item(self, context, layout, data, item, icon, active_data, active_propname, index):
            target = context.scene.octap_motion.target
            row = layout.row(align=True)
            row.alert = not item.bone or not target or item.bone not in target.data.bones
            split = row.split(factor=.22, align=True)
            split.label(text=slot_label(item.canonical))
            controls = split.row(align=True)
            if target:
                controls.prop_search(item, 'bone', target.data, 'bones', text='')
            controls.operator('octap_motion.pick_bone', text='点选', icon='EYEDROPPER').canonical = item.canonical


    class OM_OT_MappingGroup(bpy.types.Operator):
        bl_idname = 'octap_motion.mapping_group'
        bl_label = '骨骼对应'
        bl_options = {'REGISTER', 'UNDO'}
        group: EnumProperty(items=[(key, title, '') for key, (title, _) in GROUPS.items()])

        @classmethod
        def poll(cls, context):
            return bool(getattr(context.scene, 'octap_motion', None) and context.scene.octap_motion.target)

        def invoke(self, context, event):
            state = context.scene.octap_motion
            self._target_name = state.target.name
            self._original = current_mapping(context)
            self._saved = state.target.get('octap_mapping')
            view = context.window_manager.octap_binding_view
            view.group, view.missing_only, view.fingers_expanded = self.group, False, False
            return context.window_manager.invoke_props_dialog(self, width=560)

        def draw(self, context):
            view = context.window_manager.octap_binding_view
            state = context.scene.octap_motion
            layout = self.layout
            layout.label(text=GROUPS[self.group][0])
            row = layout.row(align=True)
            row.operator('octap_motion.mapping_group_action', text='自动识别本组').action = 'RECOGNIZE'
            mirror = row.row(align=True); mirror.enabled = self.group.startswith(('LEFT_', 'RIGHT_'))
            mirror.operator('octap_motion.mapping_group_action', text='左右镜像').action = 'MIRROR'
            row.prop(view, 'missing_only')
            if self.group.endswith('_HAND'):
                layout.prop(view, 'fingers_expanded', icon='TRIA_DOWN' if view.fingers_expanded else 'TRIA_RIGHT', emboss=False)
                if not view.fingers_expanded:
                    return
            layout.template_list('OM_UL_GroupMapping', '', state, 'mappings', view, 'index', rows=view.rows)
            layout.prop(view, 'rows')

        def execute(self, context):
            try:
                commit_mapping(context)
            except ValueError as exc:
                self.report({'ERROR'}, str(exc)); return {'CANCELLED'}
            return {'FINISHED'}

        def cancel(self, context):
            state = context.scene.octap_motion
            if state.target and state.target.name == getattr(self, '_target_name', ''):
                for row in state.mappings:
                    row.bone = self._original.get(row.canonical, '')
                if self._saved is None:
                    if 'octap_mapping' in state.target:
                        del state.target['octap_mapping']
                else:
                    state.target['octap_mapping'] = self._saved


    class OM_OT_MappingGroupAction(bpy.types.Operator):
        bl_idname = 'octap_motion.mapping_group_action'
        bl_label = '更新本组对应'
        bl_options = {'REGISTER', 'UNDO'}
        action: EnumProperty(items=[('RECOGNIZE', '识别', ''), ('MIRROR', '镜像', '')])

        def execute(self, context):
            try:
                group = context.window_manager.octap_binding_view.group
                count = recognize_group(context, group) if self.action == 'RECOGNIZE' else mirror_group(context, group)
                context.scene.octap_motion.status = f'已更新 {count} 个对应'
                if context.area:
                    context.area.tag_redraw()
                return {'FINISHED'}
            except (ValueError, KeyError) as exc:
                self.report({'ERROR'}, str(exc)); return {'CANCELLED'}


    class OM_OT_PickBone(bpy.types.Operator):
        bl_idname = 'octap_motion.pick_bone'
        bl_label = '在视图中点选骨骼'
        bl_options = {'REGISTER', 'UNDO'}
        canonical: StringProperty()
        replace_existing: BoolProperty(default=False, options={'HIDDEN', 'SKIP_SAVE'})

        def execute(self, context):
            """Also expose the same active-bone commit for scripted workflows."""
            try:
                target = context.scene.octap_motion.target
                bone = target.data.bones.active if target else None
                if context.view_layer.objects.active != target or not bone_selected(target, bone):
                    raise ValueError('请先点选目标角色的骨骼')
                assign_slot(context, self.canonical, bone.name, replace_existing=self.replace_existing)
                context.scene.octap_motion.status = slot_label(self.canonical) + ' → ' + bone.name
                return {'FINISHED'}
            except ValueError as exc:
                self.report({'ERROR'}, str(exc)); return {'CANCELLED'}

        def invoke(self, context, event):
            try:
                self._area, self._region = _view_window(context)
                self._target = context.scene.octap_motion.target
                if not self._target:
                    raise ValueError('先选择目标角色')
                self._selected = list(context.selected_objects)
                self._active = context.view_layer.objects.active
                self._mode = self._active.mode if self._active else 'OBJECT'
                self._in_front = self._target.show_in_front
                self._confirm_bone = None
                from .characters import _select
                _select(context, [self._target])
                self._target.show_in_front = True
                bpy.ops.object.mode_set(mode='POSE')
                self._area.header_text_set('点选 ' + slot_label(self.canonical) + ' 骨骼 · Esc 取消')
                context.window_manager.modal_handler_add(self)
                return {'RUNNING_MODAL'}
            except (ValueError, RuntimeError) as exc:
                self.report({'ERROR'}, str(exc)); return {'CANCELLED'}

        def _finish(self, context):
            from .characters import _select
            self._area.header_text_set(None)
            self._target.show_in_front = self._in_front
            selected = [obj for obj in self._selected if obj.name in context.scene.objects]
            active = self._active if self._active and self._active.name in context.scene.objects else None
            _select(context, selected, active)
            if active and self._mode != 'OBJECT':
                try:
                    bpy.ops.object.mode_set(mode=self._mode)
                except RuntimeError:
                    pass
            self._area.tag_redraw()

        def modal(self, context, event):
            if event.type in {'ESC', 'RIGHTMOUSE'}:
                self._finish(context); return {'CANCELLED'}
            if event.type in {'RET', 'NUMPAD_ENTER'} and event.value == 'PRESS' and self._confirm_bone:
                bone = self._target.data.bones.active
                if bone and bone.name == self._confirm_bone and bone_selected(self._target, bone):
                    self.replace_existing = True
                    if self.execute(context) == {'FINISHED'}:
                        self._finish(context)
                        return {'FINISHED'}
                return {'RUNNING_MODAL'}
            if event.type == 'LEFTMOUSE' and event.value == 'PRESS':
                x, y = event.mouse_x - self._region.x, event.mouse_y - self._region.y
                if not (0 <= x < self._region.width and 0 <= y < self._region.height):
                    return {'RUNNING_MODAL'}
                try:
                    with context.temp_override(area=self._area, region=self._region):
                        bpy.ops.view3d.select('EXEC_DEFAULT', location=(x, y), extend=False, deselect_all=True)
                    bone = self._target.data.bones.active
                    if not bone_selected(self._target, bone):
                        raise ValueError('未选中骨骼，请再点一次')
                    previous = next((row.canonical for row in context.scene.octap_motion.mappings
                                     if row.bone == bone.name and row.canonical != self.canonical), None)
                    if previous and self._confirm_bone != bone.name:
                        self._confirm_bone = bone.name
                        message = f'{bone.name} 已用于{slot_label(previous)}，按 Enter 改配为{slot_label(self.canonical)}'
                        self._area.header_text_set(message + ' · Esc 取消')
                        context.scene.octap_motion.status = message
                        return {'RUNNING_MODAL'}
                    self.replace_existing = bool(previous)
                    if self.execute(context) != {'FINISHED'}:
                        return {'RUNNING_MODAL'}
                    self._finish(context); return {'FINISHED'}
                except (ValueError, RuntimeError) as exc:
                    self._area.header_text_set(str(exc) + ' · Esc 取消')
                return {'RUNNING_MODAL'}
            return {'PASS_THROUGH'}


    class OM_OT_MarkJoints(bpy.types.Operator):
        bl_idname = 'octap_motion.mark_joints'
        bl_label = '点选五个关节'
        bl_options = {'REGISTER', 'UNDO'}

        def invoke(self, context, event):
            try:
                from .characters import _bbox, _sources
                self._sources = list(_sources(context))
                self._area, self._region = _view_window(context)
                view = self._area.spaces.active.region_3d
                self._view = (view.view_rotation.copy(), view.view_perspective, view.view_location.copy(), view.view_distance)
                low, high = _bbox(self._sources)
                self._center_x = (low.x + high.x) * .5
                # Blender front view looks along +Y, with +Z up.
                view.view_rotation = Quaternion((math.sqrt(.5), math.sqrt(.5), 0, 0))
                view.view_perspective = 'ORTHO'
                view.view_location = (low + high) * .5
                view.view_distance = max(high.z - low.z, high.x - low.x) * 1.5
                self._points = []
                self._draw_handle = bpy.types.SpaceView3D.draw_handler_add(self._draw_points, (), 'WINDOW', 'POST_VIEW')
                self._prompt()
                context.window_manager.modal_handler_add(self)
                return {'RUNNING_MODAL'}
            except (ValueError, RuntimeError) as exc:
                self.report({'ERROR'}, str(exc)); return {'CANCELLED'}

        def _prompt(self):
            self._area.header_text_set(f'{len(self._points)+1}/5 点击{MARKER_LABELS[len(self._points)]} · Backspace 上一步 · Esc 取消')
            self._area.tag_redraw()

        def _draw_points(self):
            import gpu
            from gpu_extras.batch import batch_for_shader
            if not self._points or bpy.context.area != self._area:
                return
            points = [tuple(point) for point in self._points]
            for index, point in enumerate(self._points):
                if 1 <= index <= 3:
                    points.append((2*self._center_x - point.x, point.y, point.z))
            shader = gpu.shader.from_builtin('UNIFORM_COLOR')
            batch = batch_for_shader(shader, 'POINTS', {'pos': points})
            gpu.state.depth_test_set('NONE')
            gpu.state.point_size_set(10.)
            shader.bind(); shader.uniform_float('color', (.15, .85, 1., 1.)); batch.draw(shader)
            gpu.state.point_size_set(1.)

        def _finish(self, cancelled=False):
            if getattr(self, '_draw_handle', None) is not None:
                bpy.types.SpaceView3D.draw_handler_remove(self._draw_handle, 'WINDOW')
                self._draw_handle = None
            self._area.header_text_set(None)
            if cancelled:
                view = self._area.spaces.active.region_3d
                view.view_rotation, view.view_perspective, view.view_location, view.view_distance = self._view
            self._area.tag_redraw()

        def modal(self, context, event):
            if event.type in {'ESC', 'RIGHTMOUSE'}:
                self._finish(cancelled=True); return {'CANCELLED'}
            if event.type == 'BACK_SPACE' and event.value == 'PRESS':
                if self._points:
                    self._points.pop()
                self._prompt(); return {'RUNNING_MODAL'}
            if event.type == 'LEFTMOUSE' and event.value == 'PRESS':
                from bpy_extras import view3d_utils
                x, y = event.mouse_x - self._region.x, event.mouse_y - self._region.y
                if not (0 <= x < self._region.width and 0 <= y < self._region.height):
                    return {'RUNNING_MODAL'}
                region3d = self._area.spaces.active.region_3d
                ray_origin = view3d_utils.region_2d_to_origin_3d(self._region, region3d, (x, y))
                ray_direction = view3d_utils.region_2d_to_vector_3d(self._region, region3d, (x, y))
                point = raycast_surface_midpoint(context, self._sources, ray_origin, ray_direction)
                if point is None:
                    self._area.header_text_set('未点到网格，请再点一次 · Esc 取消'); return {'RUNNING_MODAL'}
                self._points.append(point)
                if len(self._points) < 5:
                    self._prompt(); return {'RUNNING_MODAL'}
                try:
                    create_marked_guides(context, self._points, self._sources)
                    context.scene.octap_motion.status = '五点已放置，可微调后生成绑定'
                    self._finish(); return {'FINISHED'}
                except (ValueError, RuntimeError) as exc:
                    self._points.pop()
                    self._area.header_text_set(str(exc) + ' · Backspace 重选 · Esc 取消')
                    return {'RUNNING_MODAL'}
            if event.type in {'MIDDLEMOUSE', 'WHEELUPMOUSE', 'WHEELDOWNMOUSE'}:
                return {'PASS_THROUGH'}
            return {'RUNNING_MODAL'}


    from .guide_editor import OM_OT_GuideEditor

    from .rigify_binding import OCTAP_OT_bind_rigify
    _CLASSES = (OCTAP_OT_bind_rigify, OM_BindingView, OM_OT_LinkBindingSource, OM_OT_ChooseBindingSubject, OM_OT_PickBindingSubject, OM_UL_GroupMapping, OM_OT_MappingGroup,
                OM_OT_MappingGroupAction, OM_OT_PickBone, OM_OT_GuideEditor)


def register():
    for cls in _CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.WindowManager.octap_binding_view = PointerProperty(type=OM_BindingView)


def unregister():
    if hasattr(bpy.types.WindowManager, 'octap_binding_view'):
        del bpy.types.WindowManager.octap_binding_view
    for cls in reversed(_CLASSES):
        bpy.utils.unregister_class(cls)
