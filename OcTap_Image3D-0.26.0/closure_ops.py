"""Reversible, per-object shell completion using existing geometry and pixels."""
from collections import Counter
import hashlib
import json
import math

import bpy
from bpy.props import EnumProperty

from . import nodes_builder
from .cutout_controls import _ToolControl
from .error_reporting import report_error


STATE = 'isb_closure_state'
OLD_MATERIAL = 'isb_closure_old_material'
HIDDEN_MATERIAL = 'isb_closure_hidden_material'
NEW_MATERIAL = 'isb_closure_material'
NEW_IMAGE = 'isb_closure_sample_image'
NODE_GROUP = 'isb_closure_node_group'
MAX_VERTICES = 65536
MAX_FACES = 131072
GEOMETRY_INPUTS = {'thickness', 'inflate', 'depth_strength', 'depth_offset',
                   'depth_split', 'depth_floor', 'depth_limit',
                   'mirror_direction', 'mirror_offset', 'surface_tilt'}


def active(obj):
    """Constant-time HUD query; no mesh evaluation or state deserialization."""
    return bool(obj is not None and obj.get(STATE))


def texture_mode(obj):
    """Read the applied mode, preserving old active L records without migration."""
    if obj is None:
        return 'TILE'
    choice = obj.get('isb_closure_texture_mode')
    if active(obj):
        try:
            state = json.loads(obj[STATE])
            applied = state.get('side', {}).get('texture_mode')
            if applied in {'EDGE', 'TILE'}:
                return applied
        except (TypeError, ValueError, AttributeError):
            pass
        # Old L records never opted into automatic texture filling.
        return choice if choice in {'EDGE', 'TILE'} else 'EDGE'
    return choice if choice in {'EDGE', 'TILE'} else 'TILE'


def _same(first, second):
    if isinstance(first, (list, tuple)) and isinstance(second, (list, tuple)):
        return len(first) == len(second) and all(_same(a, b) for a, b in zip(first, second))
    if isinstance(first, (int, float)) and isinstance(second, (int, float)):
        return math.isclose(first, second, rel_tol=1e-6, abs_tol=1e-9)
    return first == second


def _value(value):
    if value is None or isinstance(value, (str, bool, int, float)):
        return value
    if isinstance(value, bpy.types.ID):
        return (value.bl_rna.identifier, value.name_full,
                value.library.filepath if value.library else '')
    try:
        return list(value)
    except TypeError:
        return str(value)


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     allow_nan=False).encode()).hexdigest()


def _material_signature(material):
    """Detect edits to the temporary side material before restoring its slot."""
    if material is None or not material.use_nodes or material.node_tree is None:
        return None
    tree, nodes = material.node_tree, []
    for node in sorted(tree.nodes, key=lambda item: item.name):
        fields = {key: _value(getattr(node, key)) for key in
                  ('operation', 'mute', 'blend_type', 'uv_map', 'interpolation',
                   'extension', 'vector_type', 'image', 'projection',
                   'projection_blend', 'convert_from', 'convert_to') if hasattr(node, key)}
        image = getattr(node, 'image', None)
        if image is not None and image.get('isb_closure_sample'):
            from .closure_textures import sample_signature
            fields['closure_sample_content'] = sample_signature(image)
        sockets = [(direction, index, _value(socket.default_value))
                   for direction, collection in (('in', node.inputs), ('out', node.outputs))
                   for index, socket in enumerate(collection)
                   if hasattr(socket, 'default_value') and (direction == 'out' or not socket.is_linked)]
        nodes.append((node.name, node.bl_idname, fields, sockets))
    links = sorted((link.from_node.name, link.from_socket.identifier,
                    link.to_node.name, link.to_socket.identifier) for link in tree.links)
    settings = {key: _value(getattr(material, key)) for key in
                ('use_backface_culling', 'surface_render_method', 'diffuse_color',
                 'metallic', 'roughness', 'specular_intensity', 'use_transparent_shadow')
                if hasattr(material, key)}
    return _digest((nodes, links, settings))


def _modifier_signature(modifier):
    values = {}
    for prop in modifier.bl_rna.properties:
        if prop.is_readonly or prop.type == 'COLLECTION' or prop.identifier in {'name', 'show_expanded'}:
            continue
        values[prop.identifier] = _value(getattr(modifier, prop.identifier))
    return _digest(values)


def _closed(mesh):
    """Check edge incidence without evaluating modifiers or filling any loop."""
    if (not 0 < len(mesh.vertices) <= MAX_VERTICES or not 0 < len(mesh.polygons) <= MAX_FACES
            or len(mesh.loops) > 4 * MAX_FACES):
        raise ValueError('补面网格超过预算或没有有效面')
    edges, direction = Counter(), Counter()
    used = set()
    for polygon in mesh.polygons:
        vertices = tuple(polygon.vertices)
        if len(vertices) < 3 or len(set(vertices)) != len(vertices):
            raise ValueError('网格包含退化面，不能安全补面')
        used.update(vertices)
        for a, b in zip(vertices, vertices[1:] + vertices[:1]):
            key = (min(a, b), max(a, b))
            edges[key] += 1
            direction[key] += 1 if a < b else -1
    if len(used) != len(mesh.vertices) or len(edges) != len(mesh.edges):
        raise ValueError('网格含松散顶点或边，不能安全补面')
    if any(count > 2 or (count == 2 and direction[edge]) for edge, count in edges.items()):
        raise ValueError('网格含非流形边或反向面，请先修复副本')
    boundary = Counter(vertex for edge, count in edges.items() if count == 1 for vertex in edge)
    if any(count != 2 for count in boundary.values()):
        raise ValueError('开放边界相接或分叉，不能安全补面')
    return not boundary


def _size(obj):
    points = [vertex.co for vertex in obj.data.vertices]
    size = max(max(point[i] for point in points) - min(point[i] for point in points) for i in range(3))
    if not math.isfinite(size) or size <= 1e-8:
        raise ValueError('对象尺寸无效，不能确定补面厚度')
    return size


def _validate(context, obj):
    if obj is None or obj.type != 'MESH' or not obj.isb.managed:
        raise ValueError('请选择本插件生成的网格对象')
    if context.mode != 'OBJECT' or obj.mode != 'OBJECT':
        raise ValueError('请先回到物体模式')
    if obj.library or obj.override_library or obj.data.library:
        raise ValueError('请先将对象转为本地副本')


def _side_material(obj, state):
    """Override only this object's side slot; retain the shared raw mesh."""
    from .adapters.materials import create_body_material, shape_material_value
    if len(obj.material_slots) < 2 or obj.isb.source_image is None:
        raise ValueError('原图或侧面材质槽缺失，无法复用纹理补面')
    slot = obj.material_slots[1]
    if slot.material is not None and (slot.link == 'OBJECT' or not slot.material.get('isb_owned_material')):
        # An explicit object override (including an edited L material retained
        # on disable) belongs to the user. Complete geometry without hiding it.
        state['side_preserved'] = '已保留手动侧面材质'
        return
    state['side'] = {'index': 1, 'link': slot.link, 'had_material': slot.material is not None}
    if slot.material is not None:
        obj[OLD_MATERIAL] = slot.material
    if slot.link == 'DATA':
        # DATA-linked slots can retain a separate, invisible OBJECT material.
        # Read and restore that link briefly, before installing our override.
        try:
            slot.link = 'OBJECT'
            state['side']['had_hidden'] = slot.material is not None
            if slot.material is not None:
                obj[HIDDEN_MATERIAL] = slot.material
        finally:
            slot.link = 'DATA'
    material = _new_side_material(obj, allow_fallback=True)
    obj[NEW_MATERIAL] = material
    state['side']['texture_mode'] = material.get('isb_side_texture', 'EDGE')
    if material.get('isb_side_texture_fallback'):
        state['side']['fallback_reason'] = material['isb_side_texture_fallback']
    state['side']['signature'] = _material_signature(material)
    slot.link = 'OBJECT'
    slot.material = material


def _new_side_material(obj, *, allow_fallback=False):
    from .adapters.materials import (create_body_material, shape_material_value,
                                    shape_material, copy_surface_controls)
    material = create_body_material(obj.isb.source_image, (0., 0., 1., 1.),
                                    preserve=shape_material_value(obj, 'preserve'))
    material.name = 'ISB 补面边缘纹理'
    material['isb_side_texture'] = 'EDGE'
    if obj.get('isb_closure_texture_mode', 'TILE') == 'TILE':
        try:
            from .closure_textures import attach
            obj[NEW_IMAGE] = attach(obj, material)
            material.name = 'ISB 补面取样平铺'
        except Exception as exc:
            if material.users == 0:
                bpy.data.materials.remove(material)
            if not allow_fallback or not isinstance(exc, ValueError):
                raise
            # attach() may have changed links before failing. Rebuild a clean
            # material instead of returning a partially prepared node tree.
            material = create_body_material(obj.isb.source_image, (0., 0., 1., 1.),
                                            preserve=shape_material_value(obj, 'preserve'))
            material.name = 'ISB 补面边缘纹理'
            material['isb_side_texture'] = 'EDGE'
            material['isb_side_texture_fallback'] = str(exc)
    try:
        copy_surface_controls(shape_material(obj), material)
        return material
    except Exception:
        if material.users == 0:
            bpy.data.materials.remove(material)
        raise


def _native_changes(modifier, state, desired):
    changes = {key: {'old': _value(getattr(modifier, key)), 'applied': value}
               for key, value in desired.items() if not _same(getattr(modifier, key), value)}
    state['changes'] = changes
    for key, change in changes.items():
        setattr(modifier, key, change['applied'])


def _enable(obj):
    kind = obj.isb.geometry_type
    state = {'version': 1, 'kind': kind, 'changes': {}}
    if obj.data.shape_keys:
        raise ValueError('对象含形态键，请在无形态键副本上补面')
    closed = _closed(obj.data)
    try:
        if kind == 'BODY':
            if obj.modifiers or not closed:
                raise ValueError('体块含额外修改器或网格已开裂，不能当作已闭合体块')
            state['checked'] = True
        elif kind == 'SHAPE':
            modifiers = nodes_builder.shape_modifiers(obj)
            if len(modifiers) != 1 or len(obj.modifiers) != 1 or not closed:
                raise ValueError('形状闭壳模板或修改器已改变，请使用完整原始副本')
            modifier = modifiers[0]
            mesh_schema = nodes_builder.mesh_schema(obj.data)
            node_schema = nodes_builder.modifier_schema(modifier)
            if mesh_schema is None or (node_schema == 1) != (mesh_schema == 1):
                raise ValueError('形状网格属性与节点版本不匹配，未更改对象')
            state['modifier'] = modifier.name
            obj[NODE_GROUP] = modifier.node_group
            inputs = nodes_builder.input_identifiers(modifier)
            before = {key: nodes_builder.get_shape_input(modifier, key) for key in inputs}
            if before['mode'] == 2 and (before['inflate'] <= 0. or not any(
                    item.value > 0. for item in obj.data.attributes['isb_balloon'].data)):
                # A nonzero depth-strength knob does not prove that a depth
                # field exists. Conservatively require a real contour core;
                # depth-only symmetric shells need separate geometry checks.
                raise ValueError('该对称形状缺少可确认的轮廓厚度，暂不支持安全补面')
            desired = {}
            if before['mode'] == 0:
                desired['mode'] = 1
            if before['mode'] != 2 and before['thickness'] <= 0.:
                desired['thickness'] = .06 * _size(obj) if nodes_builder.modifier_schema(modifier) == 1 else .06
            if 'depth_split' in before and before['depth_split'] > 0.:
                desired['depth_split'] = 0.
            state['changes'] = {key: {'old': before[key], 'applied': value}
                                for key, value in desired.items() if not _same(before[key], value)}
            nodes_builder.set_shape_inputs(modifier, **desired)
            state['observed'] = {key: nodes_builder.get_shape_input(modifier, key) for key in inputs}
            if before['mode'] != 2:
                _side_material(obj, state)
        elif kind == 'PERSPECTIVE':
            from .perspective_ops import thickness_modifier
            modifier = thickness_modifier(obj)
            if len(obj.modifiers) != 1:
                raise ValueError('单面透视含额外修改器，请先在副本中处理')
            state['modifier'] = modifier.name
            desired = {'use_rim': True, 'use_rim_only': False, 'show_viewport': True, 'show_render': True,
                       'material_offset': 1, 'material_offset_rim': 1}
            if abs(modifier.thickness) <= 1e-9:
                desired.update(thickness=.06 * _size(obj), offset=-1.)
            _native_changes(modifier, state, desired)
            _side_material(obj, state)
        elif kind == 'PLANE':
            # A single existing image face is the only generic surface whose
            # topology is unambiguous here. Generated/edited models need a
            # separate repair workflow; Solidify must not double closed parts.
            if obj.modifiers or len(obj.data.polygons) != 1 or closed:
                raise ValueError('只支持无修改器的单面图片平面；复杂网格请在副本中修复')
            modifier = obj.modifiers.new('ISB Closure', 'SOLIDIFY')
            state.update(modifier=modifier.name, created=True)
            modifier.thickness = .06 * _size(obj)
            modifier.offset = -1.
            modifier.use_rim = True
            modifier.use_rim_only = False
            modifier.material_offset = modifier.material_offset_rim = 0
            state['modifier_signature'] = _modifier_signature(modifier)
        else:
            raise ValueError('当前对象暂不支持安全补面；请使用形状、地形、单面透视或图片平面')
        obj[STATE] = json.dumps(state, ensure_ascii=False, allow_nan=False)
        obj.update_tag(refresh={'OBJECT', 'DATA'})
        if state.get('checked'):
            return 'L 补面已检查：体块本身闭合，未重复加壳'
        message = 'L 补面已开启：复用现有纹理，保留真实孔洞'
        side = state.get('side', {})
        if state.get('side_preserved'):
            message += '；' + state['side_preserved']
        elif side.get('fallback_reason'):
            message += '；自动填充不可用，已用边缘延展：' + side['fallback_reason']
        elif side.get('texture_mode') == 'TILE':
            message += '；已自动填充侧壁拉伸区（材质预览查看）'
        return message
    except Exception:
        _disable(obj, state, force=True)
        raise


def _disable(obj, state, *, force=False):
    kept = []
    if (not force and state.get('side') and 'texture_mode' not in state['side']
            and 'isb_closure_texture_mode' not in obj):
        # Persist the historical default only when the user actually closes
        # old L. Loading a file and panel/HUD reads never mutate that file.
        obj['isb_closure_texture_mode'] = 'EDGE'
    modifier = obj.modifiers.get(state.get('modifier', ''))
    if state.get('kind') == 'SHAPE':
        group = obj.get(NODE_GROUP)
        if modifier is not None and modifier.type == 'NODES' and modifier.node_group == group and nodes_builder.is_shape_group(group):
            identifiers = nodes_builder.input_identifiers(modifier)
            current = {key: nodes_builder.get_shape_input(modifier, key) for key in identifiers}
            edited_geometry = any(key in current and not _same(current[key], value)
                                  for key, value in state.get('observed', {}).items() if key in GEOMETRY_INPUTS)
            restore = {}
            for key, change in state['changes'].items():
                if force or (key in current and _same(current[key], change['applied'])
                             and not (key == 'mode' and change['old'] == 0 and edited_geometry)):
                    restore[key] = change['old']
                else:
                    kept.append(key)
            if restore:
                nodes_builder.set_shape_inputs(modifier, **restore)
        elif state.get('changes'):
            kept.append('已修改的形状节点')
    elif state.get('created'):
        if modifier is not None and modifier.type == 'SOLIDIFY':
            if force or _modifier_signature(modifier) == state.get('modifier_signature'):
                obj.modifiers.remove(modifier)
            else:
                kept.append('已修改的补面修改器')
        elif not force:
            kept.append('已重命名或移除的补面修改器')
    elif state.get('changes'):
        if modifier is not None and modifier.type == 'SOLIDIFY':
            for key, change in state['changes'].items():
                if force or _same(getattr(modifier, key), change['applied']):
                    setattr(modifier, key, change['old'])
                else:
                    kept.append(key)
        elif not force:
            kept.append('已修改的厚度修改器')
    side, material = state.get('side'), obj.get(NEW_MATERIAL)
    material_unchanged = material is not None and _material_signature(material) == (side or {}).get('signature')
    if side and side['index'] < len(obj.material_slots):
        slot = obj.material_slots[side['index']]
        if force or (slot.link == 'OBJECT' and slot.material == material and material_unchanged):
            old = obj.get(OLD_MATERIAL)
            if old is not None or not side['had_material'] or side['link'] == 'DATA':
                # Do not write through a DATA slot into a shared mesh. Its
                # original material may itself have been edited in the interim.
                slot.link = 'OBJECT'
                slot.material = old if side['link'] == 'OBJECT' else obj.get(HIDDEN_MATERIAL)
                slot.link = side['link']
                if side.get('had_hidden') and obj.get(HIDDEN_MATERIAL) is None:
                    kept.append('原隐藏侧面材质已被移除')
            else:
                kept.append('原侧面材质已被移除')
        else:
            kept.append('已修改的侧面材质')
    image = obj.get(NEW_IMAGE)
    for key in (STATE, OLD_MATERIAL, HIDDEN_MATERIAL, NEW_MATERIAL, NEW_IMAGE, NODE_GROUP):
        if key in obj:
            del obj[key]
    if material is not None and material.users == 0 and (force or material_unchanged):
        bpy.data.materials.remove(material)
    elif material is not None and material.users == 0:
        # User edits must survive a later save even if their slot was replaced.
        material.use_fake_user = True
    if image is not None:
        from .closure_textures import retire_sample
        retire_sample(image, force=force)
    obj.update_tag(refresh={'OBJECT', 'DATA'})
    return ('L 补面已关闭；保留用户后续修改：' + '、'.join(kept)) if kept else 'L 补面已关闭，已恢复原设置'


def toggle(context, obj):
    """Toggle an existing managed object's shell, with native Undo at the caller."""
    _validate(context, obj)
    if active(obj):
        try:
            state = json.loads(obj[STATE])
        except (TypeError, ValueError) as exc:
            raise ValueError('补面恢复记录无效，请使用撤销或检查对象自定义属性') from exc
        if not isinstance(state, dict) or state.get('version') != 1:
            raise ValueError('补面恢复记录版本不匹配，未更改对象')
        return _disable(obj, state)
    return _enable(obj)


def status(obj):
    """Cheap HUD applicability; detailed validation remains in the operator."""
    if obj is None or obj.type != 'MESH' or not getattr(obj.isb, 'managed', False):
        return None
    if obj.library or obj.override_library or obj.data.library or obj.isb.geometry_type == 'GENERATED':
        return None
    return active(obj)


def apply_generated(context, obj, enabled):
    """Apply the captured next-stroke setting inside the creation transaction."""
    if enabled and not active(obj):
        import time
        started = time.perf_counter()
        _validate(context, obj)
        _enable(obj)
        obj['isb_closure_seconds'] = time.perf_counter() - started
    return obj


class ISB_OT_cutout_closure(_ToolControl, bpy.types.Operator):
    bl_idname = 'isb.cutout_closure'
    bl_label = '补齐背面与侧壁'
    bl_description = 'L 开关：下一笔生成时补齐背面与侧壁，保留真实孔洞'

    def execute(self, context):
        from .cutout_controls import settings, redraw
        state = settings(context)
        state.closure = not state.closure
        redraw(context)
        return {'FINISHED'}


class ISB_OT_closure_texture(bpy.types.Operator):
    bl_idname = 'isb.closure_texture'
    bl_label = '补面侧壁纹理'
    bl_description = '选择边缘延展或可见区域取样平铺；补色是推测，不恢复未知背面'
    bl_options = {'REGISTER', 'UNDO'}
    mode: EnumProperty(items=[('EDGE', '边缘延展', ''), ('TILE', '自动填充', '')], default='TILE')

    @classmethod
    def poll(cls, context):
        obj = context.active_object
        return bool(context.mode == 'OBJECT' and obj and obj.type == 'MESH' and obj.isb.managed
                    and obj.isb.geometry_type in {'SHAPE', 'PERSPECTIVE'})

    def execute(self, context):
        obj = context.active_object
        previous = obj.get('isb_closure_texture_mode', 'TILE')
        had_mode = 'isb_closure_texture_mode' in obj
        old_image = obj.get(NEW_IMAGE)
        old = obj.get(NEW_MATERIAL)
        original_state = obj.get(STATE)
        material = image = slot = None
        committed = False
        try:
            _validate(context, obj)
            state = json.loads(obj[STATE]) if active(obj) else None
            if state:
                side = state.get('side', {})
                index = side.get('index')
                if type(index) is not int or not 0 <= index < len(obj.material_slots):
                    raise ValueError('侧面材质槽已改变，请保留当前材质')
                slot = obj.material_slots[index]
                if (old is None or slot.link != 'OBJECT' or slot.material != old
                        or _material_signature(old) != side.get('signature')):
                    raise ValueError('侧面材质或取样图已修改，请关闭补面后再切换纹理方式')
            obj['isb_closure_texture_mode'] = self.mode
            if state:
                if NEW_IMAGE in obj:
                    del obj[NEW_IMAGE]
                material = _new_side_material(obj)
                image = obj.get(NEW_IMAGE)
                state['side']['signature'] = _material_signature(material)
                state['side']['texture_mode'] = self.mode
                state['side'].pop('fallback_reason', None)
                encoded = json.dumps(state, ensure_ascii=False)
                slot.material = material
                obj[NEW_MATERIAL] = material
                obj[STATE] = encoded
                committed = True
        except Exception as exc:
            # Preparation and commit failures restore the actual slot and IDs.
            # No write is made through a DATA-linked/shared mesh slot.
            if material is not None and slot is not None and slot.link == 'OBJECT' and slot.material == material:
                slot.material = old
            if old is not None:
                obj[NEW_MATERIAL] = old
            elif NEW_MATERIAL in obj:
                del obj[NEW_MATERIAL]
            if original_state is not None:
                obj[STATE] = original_state
            if had_mode:
                obj['isb_closure_texture_mode'] = previous
            elif 'isb_closure_texture_mode' in obj:
                del obj['isb_closure_texture_mode']
            if old_image is not None:
                obj[NEW_IMAGE] = old_image
            elif NEW_IMAGE in obj:
                del obj[NEW_IMAGE]
            if material is not None and material.users == 0:
                bpy.data.materials.remove(material)
            if image is not None:
                from .closure_textures import retire_sample
                retire_sample(image, force=True)
            report_error(self, exc)
            return {'CANCELLED'}
        if committed:
            if old.users == 0:
                bpy.data.materials.remove(old)
            if old_image is not None:
                from .closure_textures import retire_sample
                retire_sample(old_image)
        return {'FINISHED'}


CLASSES = (ISB_OT_cutout_closure, ISB_OT_closure_texture)
