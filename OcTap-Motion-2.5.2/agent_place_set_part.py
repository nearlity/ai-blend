"""Place a catalog mesh at observed plate positions and reuse its physical identity."""
import hashlib
import json
import math
import tempfile
from contextlib import contextmanager
from pathlib import Path

from . import blockout_spec, set_parts


def _label(value, field, limit=100):
    if not isinstance(value, str) or not value.strip() or len(value) > limit:
        raise ValueError(f'请填写有效的 {field}')
    return value.strip()


def _id(*values):
    return hashlib.sha256(json.dumps(values, ensure_ascii=False).encode()).hexdigest()[:28]


@contextmanager
def _exposures(context):
    from .agent_animation import capture_placements, restore_placements
    scene = context.scene
    frame, sub, camera = scene.frame_current, scene.frame_subframe, scene.camera
    placements = capture_placements(scene)
    try:
        yield
    finally:
        scene.frame_set(frame, subframe=sub)
        scene.camera = camera
        restore_placements(placements)
        context.view_layer.update()


def _observations(context, data, views, place, asset, name, part, size):
    import numpy as np
    from mathutils import Vector
    from .agent_frame_review import _source_gate
    from .agent_screen_pose import Projection
    from . import agent_previs_review, previs_reference_view, runtime

    scene = context.scene
    render = scene.render
    if render.use_border or abs(render.pixel_aspect_x / render.pixel_aspect_y - 1.) > .0001:
        raise ValueError('请使用完整的方形像素画幅标记原片')
    gx, gy, gw, gh = _source_gate(data['width'], data['height'], render)
    shots = {str(s['id']): s for s in data['shots']}
    continuity = data.get('scene_continuity') or {}
    places = {str(sid): p for p, group in (continuity.get('places') or {}).items() for sid in group}
    places.update({str(v['shot']): v['place'] for v in continuity.get('views', []) if v.get('place')})
    source = Path(data['source'])
    if not source.is_file():
        raise ValueError('请先重新关联当前预演的原片')
    if not isinstance(views, list) or not 1 <= len(views) <= 24:
        raise ValueError('每次请提交 1 至 24 个原片机位')
    if scene.unit_settings.scale_length != 1.:
        raise ValueError('原生库零件和相机深度需要工程采用米制比例 1')
    geometry = set_parts.geometry(part, size, 0)
    if not geometry:
        raise ValueError('该库零件不能按当前尺寸生成')
    vertices = np.asarray(geometry[0])
    rows, used = [], set()
    with _exposures(context):
        for view in views:
            sid = _label(view.get('shot_id'), 'shot_id')
            shot = shots.get(sid)
            if not shot or sid in used or (places.get(sid) and places[sid] != place):
                raise ValueError('请使用同一场地中的不同镜号')
            used.add(sid)
            start, end = scene.frame_start + shot['first'], scene.frame_start + shot['end']
            frame = view.get('frame')
            if type(frame) is not int or not start <= frame < end or not scene.frame_start <= frame <= scene.frame_end:
                raise ValueError('原片证据帧须在对应镜头的工程帧区间内')
            xy = blockout_spec.vector(view.get('bottom_xy'), 2, '原片底部锚点', 1)
            box = blockout_spec.vector(view.get('source_box'), 4, '原片可见框', 1)
            if not (0 <= box[0] < box[2] <= 1 and 0 <= box[1] < box[3] <= 1
                    and box[0] <= xy[0] <= box[2] and box[1] <= xy[1] <= box[3]):
                raise ValueError('原片可见框或框内底部锚点无效')
            uv = [(xy[0]-gx)/gw, (xy[1]-gy)/gh]
            if not all(0 <= v <= 1 for v in uv):
                raise ValueError('锚点在当前输出画幅以外')
            depth, heading = blockout_spec.vector([view.get('depth'), view.get('yaw_degrees')], 2, '相机深度和世界朝向')
            evidence = _label(view.get('evidence'), '原片可见依据', 512)
            scene.frame_set(frame)
            camera = scene.camera
            if camera is None or camera.data.type not in ('PERSP', 'ORTHO'):
                raise ValueError('此帧需要原工程的透视或正交机位')
            bound = next((m.camera for m in scene.timeline_markers if m.frame == start and m.camera), None)
            if bound and camera != bound:
                raise ValueError('证据帧的活动机位与镜头不符')
            real_camera = camera.evaluated_get(context.evaluated_depsgraph_get())
            projection = Projection(scene, real_camera)
            if not projection.near < depth < projection.far:
                raise ValueError('底部锚点超出当前相机前后裁剪面')
            bottom = projection.unproject(uv, depth)
            center = bottom + Vector((0., 0., size[2]/2))
            yaw = math.radians(heading)
            rot = np.array([[math.cos(yaw), -math.sin(yaw), 0.],
                            [math.sin(yaw), math.cos(yaw), 0.], [0., 0., 1.]])
            view_matrix = np.asarray(projection.view)
            cam = (vertices @ rot.T + center) @ view_matrix[:3,:3].T + view_matrix[:3,3]
            if (-cam[:,2] <= projection.near).any() or (-cam[:,2] >= projection.far).all():
                raise ValueError('零件越过当前机位裁剪面，请重新量取深度')
            factor = projection.unit / -cam[:,2] if projection.unit else 1.
            px = gx + gw*(cam[:,0]*factor-projection.left)/projection.span_x
            py = gy + gh*(projection.top-cam[:,1]*factor)/projection.span_y
            bounds = [float(px.min()), float(py.min()), float(px.max()), float(py.max())]
            width = min(box[2], bounds[2])-max(box[0], bounds[0])
            height = min(box[3], bounds[3])-max(box[1], bounds[1])
            if min(width, height) <= 0:
                raise ValueError('投影与原片标记无可见交集，请核对深度、方向和底部锚点')
            absolute_source = frame - scene.frame_start + 1
            sample = dict(shot_id=sid, frame=frame, source_frame=absolute_source, camera=camera.name,
                          bottom_xy=xy, depth=depth, yaw_degrees=heading, source_box=box, evidence=evidence,
                          projected_box=bounds, source_box_coverage=width*height/((box[2]-box[0])*(box[3]-box[1])))
            rows.append(dict(id=_id(asset, sid), name=name, kind='BOX', size=size,
                             location=list(center), rotation=[0., 0., yaw], frames=[start, end], shot_id=sid,
                             set_asset=asset, set_place=place, set_part=dict(id=part, quarter_turn=0),
                             set_part_observation=sample))
    ffmpeg = previs_reference_view._ffmpeg(runtime.runtime_python())
    if not ffmpeg:
        raise ValueError('未找到原片解码器')
    with tempfile.TemporaryDirectory(prefix='octap-set-') as folder:
        frames = agent_previs_review.decode_reference_frames(
            source, [r['set_part_observation']['source_frame'] for r in rows], ffmpeg, Path(folder))
        for row in rows:
            sample = row['set_part_observation']
            sample['source_frame_sha256'] = hashlib.sha256(frames[sample['source_frame']].read_bytes()).hexdigest()
            sample['source_sha256'] = data.get('source_sha256', '')
    return sorted(rows, key=lambda r: r['frames'][0])


def _extend(context, obj, prior, additions):
    from . import agent_scene_mesh, previs_scene
    from .compat import action_curves

    root = obj
    while root.parent:
        root = root.parent
    if any(child != obj and child.type != 'EMPTY' for child in root.children_recursive):
        raise ValueError('该实物与其他物件共用父级，请先确认独立的机位配准对象')
    # An extra cut layer returns to identity after its own interval. Only the
    # original placement controllers hold their last pose across hidden cuts.
    basis = [r for r in prior if not r.get('set_part_added_view')]
    def change(local, original):
        scene = context.scene
        spec = json.loads(scene['octap_blockout_spec'])
        with _exposures(context):
            for row in additions:
                row['set_part_added_view'] = True
                if not previs_scene._retake_room_surface(scene, row, basis, [local]):
                    raise ValueError('现有资产的机位父级或底稿无法配准，已保留原物件')
                # A single-view asset can already have a hidden guard at the
                # last exposure immediately before its first original cut.
                last = row['frames'][1] - 1
                for field in ('hide_viewport', 'hide_render'):
                    setattr(local, field, False)
                    local.keyframe_insert(data_path=field, frame=last)
                ad = local.animation_data
                for curve in action_curves(ad.action, ad.action_slot):
                    if curve.data_path in ('hide_viewport', 'hide_render'):
                        for point in curve.keyframe_points:
                            if point.co.x == last:
                                point.interpolation = 'CONSTANT'
            spec['objects'].extend(additions)
            scene['octap_blockout_spec'] = json.dumps(spec, ensure_ascii=False)
    return agent_scene_mesh.restore_preview(context, [dict(name=obj.name)], change,
                                           dict(added_views=[r['shot_id'] for r in additions]))


def preview(context, data, args):
    from . import blockout_scene
    scene = context.scene
    part = _label(args.get('part_id'), 'part_id')
    place = _label(args.get('place_id'), 'place_id')
    instance = _label(args.get('instance_id'), 'instance_id')
    entry = set_parts.catalog().get(part)
    if not entry:
        raise ValueError('请用 motion_find_set_parts 选择内置库零件')
    key = 'library-' + _id(place, instance)
    spec = json.loads(scene.get('octap_blockout_spec', '{}'))
    keys = (key, instance, place + '/agent/' + instance)
    def matches(value):
        return value in keys or str(value).startswith(place + '/model/' + instance + '/')
    prior = [r for r in spec.get('objects', []) if matches(r.get('set_asset')) and r.get('set_place') == place]
    objects = [o for o in scene.objects if o.type == 'MESH' and matches(o.get('octap_set_asset'))
               and o.get('octap_scene_place') == place]
    if objects and (len(objects) != 1 or not prior):
        raise ValueError('现有场地编号缺少唯一可编辑底稿，请检查已登记的同一实物')
    if prior and (not objects or any(r.get('set_part', {}).get('id') != part for r in prior)
                  or objects[0].get('octap_scene_part_kind') != part):
        raise ValueError('场地实物编号冲突：已有不同库零件或原物件已移除')
    if prior:
        key = prior[0]['set_asset']
    scale, = blockout_spec.vector([args.get('scale', 1.)], 1, '整体尺寸倍率')
    size = [v*scale for v in entry['dimensions']]
    if scale <= 0 or min(size) <= .001 or max(size) > 10000:
        raise ValueError('库零件尺寸无效')
    if prior:
        if 'scale' in args and any(abs(a-b) > .0001 for a,b in zip(prior[0]['size'], size)):
            raise ValueError('同一实物沿用已有尺寸，请通过原物件修改大小')
        size = prior[0]['size']
    name = prior[0]['name'] if prior else _label(args.get('name', entry['title']), 'name')
    rows = _observations(context, data, args.get('views'), place, key, name, part, size)
    for row in rows:
        row['set_part_instance_id'] = instance
    known = {str(r['shot_id']) for r in prior}
    additions = [r for r in rows if r['shot_id'] not in known]
    continuation = dict(tool='motion_place_set_part', part_id=part, place_id=place, instance_id=instance)
    result = dict(set_asset=key, part_id=part, instance_id=instance, place_id=place,
                  views=sorted(known | {r['shot_id'] for r in additions}),
                  observations=[r['set_part_observation'] for r in [*prior, *additions] if r.get('set_part_observation')],
                  register_next_view=continuation)
    if not additions:
        if objects[0].parent is None and len(known) == 1:
            result['register_scene_landmarks'] = dict(tool='motion_register_scene_views',
                                                     shot_id=next(iter(known)), fixtures=[objects[0].name])
        return dict(result, status='existing', object_names=[objects[0].name])
    if scene.octap_motion.busy or any(scene.get(k) for k in
        ('octap_blockout_transaction', 'octap_agent_scene_restore', 'octap_previs_transaction',
         'octap_agent_camera_preview', 'octap_agent_animation_preview', 'octap_previs_replacement')):
        raise ValueError('请先完成当前任务或编辑预览')
    blockout_spec.validate(dict(schema=blockout_spec.SCHEMA, objects=spec.get('objects', []) + additions))
    if prior:
        added = _extend(context, objects[0], prior, additions)
        return dict(result, **added, status='preview', object_names=list(added['objects'].values()))
    with _exposures(context):
        added = blockout_scene.preview(context, dict(schema=blockout_spec.SCHEMA, objects=additions),
                                       replace=False, only_new=True)
    new = [o for o in scene.objects if o.get(blockout_scene.OWNER) == added['preview_id'] and o.type == 'MESH']
    if len(new) != 1 or new[0].get('octap_scene_part_kind') != part:
        blockout_scene.finish(context, False, added['preview_id'])
        raise ValueError('该零件没有生成唯一的原生库网格，预览已撤销')
    return dict(result, **added, status='preview', kind='blockout', object_names=[new[0].name])
