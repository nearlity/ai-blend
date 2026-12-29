"""Read actual actor and set motion without rendering or modifying their actions."""
from mathutils import Vector
from bpy_extras.object_utils import world_to_camera_view

from . import agent_frame_review, agent_seat


def actor_source(rig, meshes):
    return dict(type='plugin_rig', family=rig.get('octap_previs_character_family', ''),
                model=rig.get('octap_previs_character_model', ''),
                preset=rig.get('octap_block_preset', ''), bound_meshes=len(meshes))


def screen_geometry(scene, shot_id):
    return [dict(name=obj.name, kind=obj.get('octap_agent_part_kind', ''),
                 preview_id=obj.get('octap_screen_parts_owner', '')) for obj in scene.objects
            if obj.get('octap_screen_parts_owner') and str(obj.get('octap_previs_shot_id')) == str(shot_id)
            and not obj.hide_render]


def _anchor(scene, shot_id, ident):
    owners = agent_seat._active_owners(scene)
    found = [obj for obj in scene.objects if obj.type == 'MESH' and ident in
             (obj.get('octap_previs_seat_id'), obj.get('octap_blockout_id'))
             and str(obj.get('octap_previs_shot_id', obj.get('octap_blockout_shot', ''))) == shot_id
             and ('octap_blockout_owner' not in obj or obj['octap_blockout_owner'] in owners)]
    if len(found) != 1:
        raise ValueError('请选择当前镜头内具有唯一编号的实体座椅或场景白模')
    return found[0]


def measure(context, data, shot, actor, joint, anchor_id, frames, top=False):
    scene = context.scene
    shot_id = str(shot['id'])
    if (not isinstance(frames, list) or not 2 <= len(frames) <= 96
            or any(type(f) != int or not shot['first'] < f <= shot['end'] for f in frames)
            or frames != sorted(set(frames))):
        raise ValueError('请给出本镜头内按时间递增的 2 至 96 个不同帧')
    if not all(isinstance(s, str) and 0 < len(s) <= 256 for s in (actor, joint, anchor_id)) or type(top) is not bool:
        raise ValueError('请指定人物、关节和场景锚点')
    rig = scene.objects.get(actor)
    meshes = agent_frame_review._owners(scene).get(rig, [])
    if not meshes or str(rig.get('octap_previs_shot_id')) != shot_id:
        raise ValueError('请选择本镜头内已有蒙皮的插件角色及其骨骼')
    from .agent_rig import joints
    physical=joints(rig).get(joint,joint)
    if physical not in rig.pose.bones:
        raise ValueError('当前人物没有可测量的关节：'+joint)
    anchor = _anchor(scene, shot_id, anchor_id)
    local = Vector((0, 0, 0))
    if top:
        # Use a material point of the stationary mesh, not a screen bounding box
        # whose extremum would change as the moving camera goes around the seat.
        if not len(anchor.data.vertices):
            raise ValueError('锚点网格为空')
        zs = [v.co.z for v in anchor.data.vertices]
        limit = max(zs) - max(1e-6, .02 * (max(zs) - min(zs)))
        verts = [v.co for v in anchor.data.vertices if v.co.z >= limit]
        local = sum(verts, Vector()) / len(verts)
    sw, sh = int(data['width']), int(data['height'])
    gx, gy, gw, gh = agent_frame_review._source_gate(sw, sh, scene.render)
    old_frame, sub, camera = scene.frame_current, scene.frame_subframe, scene.camera
    rows = []
    try:
        for f in frames:
            scene.frame_set(f)
            graph = context.evaluated_depsgraph_get()
            if scene.camera is None:
                raise ValueError('所选帧缺少活动相机')
            cam = scene.camera.evaluated_get(graph)
            if cam.data.type not in {'ORTHO', 'PERSP'}:
                raise ValueError('轨迹测量仅支持透视和正交相机')
            arm = rig.evaluated_get(graph)
            world = arm.matrix_world @ arm.pose.bones[physical].head
            fixed = anchor.evaluated_get(graph).matrix_world @ local
            def pixel(point):
                q = world_to_camera_view(scene, cam, point)
                return [round(sw * (gx + gw * q.x), 3), round(sh * (gy + gh * (1 - q.y)), 3)] if cam.data.clip_start <= q.z <= cam.data.clip_end else None
            p, a = pixel(world), pixel(fixed)
            rows.append(dict(frame=f, joint_px=p, anchor_px=a, joint_world=list(world), anchor_world=list(fixed),
                             rig_render_enabled=not rig.hide_render, mesh_render_enabled=any(not m.hide_render for m in meshes),
                             relative_px=[round(x-y, 3) for x, y in zip(p,a)] if p and a else None))
    finally:
        scene.frame_set(old_frame, subframe=sub)
        scene.camera = camera
    return dict(actor=actor, joint=joint, source_bone=physical, source=actor_source(rig,meshes), anchor=anchor.name,
                anchor_id=anchor_id, anchor_point='local_top' if top else 'origin', source_size=[sw,sh], frames=rows,
                coordinates='Source pixels from top left. relative_px = projected joint minus anchor. Occlusion and actual visibility require same-frame image review.')
