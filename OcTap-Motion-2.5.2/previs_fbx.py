"""Bake a complete cut timeline in a private Blender snapshot for FBX interchange."""
from contextlib import contextmanager
import json
import os
import re
from pathlib import Path
import sys
import tempfile
import traceback

import bpy
from mathutils import Matrix, Vector
from mathutils.kdtree import KDTree

if __package__:
    from .compat import action_curves
    from . import previs_exchange_rig
else:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from compat import action_curves
    import previs_exchange_rig


def _sample(scene, members, *, exchange=False, sparse=False):
    visibility = {obj: [] for obj in members}
    cameras = []
    converted, fallbacks, witnesses = {}, {}, {}
    rigs = {obj: [mesh for mesh in members if mesh.type == 'MESH' and mesh.find_armature() == obj]
            for obj in members if obj.type == 'ARMATURE'}
    duration = scene.frame_end - scene.frame_start
    check_frames = {scene.frame_start + round(duration * i / 8) for i in range(9)}
    check_frames.update(marker.frame for marker in scene.timeline_markers)
    for frame in range(scene.frame_start, scene.frame_end + 1):
        scene.frame_set(frame)
        for obj, changes in visibility.items():
            visible = not obj.hide_render
            if not changes or changes[-1][1] != visible:
                changes.append((frame, visible))
        cam = scene.camera
        if cam:
            cameras.append((frame, cam.matrix_world.copy(), cam.data.lens,
                            cam.data.sensor_width, cam.data.sensor_height,
                            cam.data.sensor_fit, cam.data.type, cam.data.shift_x,
                            cam.data.shift_y, cam.data.clip_start, cam.data.clip_end))
        if not exchange and not sparse:
            continue
        graph = bpy.context.evaluated_depsgraph_get()
        active = [rig for rig, meshes in rigs.items() if not rig.hide_render or
                  any(not mesh.hide_render for mesh in meshes)]
        if sparse:
            for rig in active:
                sample = witnesses.setdefault(rig, {})
                sample[frame] = _pose_points(rig.evaluated_get(graph))
        if exchange:
            for rig in active:
                if rig not in converted and rig not in fallbacks:
                    try:
                        converted[rig] = previs_exchange_rig.make(scene, rig, rigs[rig])
                    except (ValueError, RuntimeError) as exc:
                        fallbacks[rig] = str(exc)
            graph = bpy.context.evaluated_depsgraph_get()
            for rig in active:
                if rig in converted:
                    converted[rig].sample(frame, graph)
            bpy.context.view_layer.update()
            graph = bpy.context.evaluated_depsgraph_get()
            for rig in active:
                if rig in converted:
                    converted[rig].verify(graph,frame,frame in check_frames)
    return visibility, cameras, converted, fallbacks, witnesses


def _pose_points(rig):
    points = {}
    for bone in rig.pose.bones:
        name = bone.name.casefold()
        foot = any(term in name for term in ('foot', 'ankle', 'toe', '脚', '踝'))
        hand = any(term in name for term in ('hand', 'wrist', '手', '腕'))
        lower_leg = any(term in name for term in ('shin', 'calf', 'lower_leg'))
        lower_arm = any(term in name for term in ('forearm', 'lower_arm'))
        root = name in {'root', 'motion_root', 'octap root', 'hips', 'def-spine'}
        if bone.bone.use_deform and (foot or hand or lower_leg or lower_arm) or root:
            offset = Vector((0, bone.bone.length if lower_leg or lower_arm else 0, 0))
            points[bone.name] = (rig.matrix_world @ bone.matrix @ offset, .004 if foot or lower_leg else .008, offset)
    if not points:
        points[''] = (rig.matrix_world.translation.copy(), .008, None)
    return points


@contextmanager
def _reimport(scene, filepath, objects):
    # Temporarily free exact names for receipt comparisons in a scratch scene.
    renamed = [(obj, obj.name) for obj in objects]
    for obj, name in renamed:
        obj.name = 'OcTap FBX 自检 · ' + name
    stores = (bpy.data.scenes, bpy.data.objects, bpy.data.collections, bpy.data.meshes,
              bpy.data.armatures, bpy.data.cameras, bpy.data.lights, bpy.data.actions,
              bpy.data.materials, bpy.data.images)
    saved = {item for store in stores for item in store}
    try:
        yield import_scene(bpy.context, filepath), dict(renamed)
    finally:
        bpy.context.window.scene = scene
        bpy.data.batch_remove(ids=[item for store in stores for item in store if item not in saved])
        for obj, name in renamed:
            obj.name = name


def _surface_distance(first, second):
    def directed(a,b):
        tree=KDTree(len(b))
        for i,point in enumerate(b):tree.insert(point,i)
        tree.balance()
        return max((tree.find(p)[2] for p in a),default=0.)
    return max(directed(first,second),directed(second,first)) if len(first) and len(second) else float('inf')


def _check_exchange(scene, filepath, exchanges):
    objects={mesh for x in exchanges.values() for mesh in x.copies.values()}
    frames={frame for x in exchanges.values() for frame in x.witness}
    peaks={rig:0. for rig in exchanges}
    with _reimport(scene,filepath,objects) as (checked,names):
        for frame in sorted(frames):
            checked.frame_set(frame)
            graph=bpy.context.evaluated_depsgraph_get()
            for rig,x in exchanges.items():
                for mesh,source in x.witness.get(frame,{}).items():
                    actual=checked.objects.get(names[mesh])
                    if actual is None or actual.type!='MESH':
                        peaks[rig]=float('inf')
                        continue
                    positions=previs_exchange_rig._surface(actual,graph)
                    peaks[rig]=max(peaks[rig],_surface_distance(source,positions))
    return peaks


def _read_density(rig, fps):
    ad = rig.animation_data
    times, points, curves = {}, 0, 0
    if ad and ad.action:
        for curve in action_curves(ad.action,ad.action_slot):
            name = curve.data_path.rsplit('.',1)[0]
            points += len(curve.keyframe_points)
            curves += 1
            times.setdefault(name,set()).update(float(k.co.x) for k in curve.keyframe_points)
    merged = set().union(*times.values())
    duration = (max(merged)-min(merged)+1.) / fps if merged else 0.
    return dict(points=points, curves=curves, keyed_times=len(merged),
                controller_times={path:len(ts) for path,ts in times.items()},
                duration_seconds=duration)


def _check_sparse(scene, filepath, witnesses):
    with _reimport(scene,filepath,witnesses) as (checked,names):
        pending = {name: witnesses[obj] for obj, name in names.items()}
        peaks = dict(foot_m=0., other_m=0., sampled_points=0, missing_points=0,
                     imported_keys={}, supported_foot_samples=0, foot_drift_delta_m=0.)
        last_foot = {}
        for name in pending:
            rig = checked.objects.get(name)
            if rig and rig.type=='ARMATURE':
                peaks['imported_keys'][name]=_read_density(rig, checked.render.fps/checked.render.fps_base)
        for frame in range(scene.frame_start, scene.frame_end + 1):
            checked.frame_set(frame)
            graph = bpy.context.evaluated_depsgraph_get()
            for name, frames in pending.items():
                if frame not in frames:
                    continue
                rig = checked.objects.get(name)
                if rig is None or rig.type != 'ARMATURE':
                    return peaks, f'回导缺少骨架 {name}'
                rig = rig.evaluated_get(graph)
                for bone, (point, limit, offset) in frames[frame].items():
                    if bone and bone not in rig.pose.bones:
                        peaks['missing_points'] += 1
                        continue  # An exchange rig intentionally removed unweighted bones.
                    actual = (rig.matrix_world @ rig.pose.bones[bone].matrix @ offset
                              if bone else rig.matrix_world.translation)
                    distance = (actual - point).length
                    column = 'foot_m' if limit == .004 else 'other_m'
                    peaks[column] = max(peaks[column], distance)
                    peaks['sampled_points'] += 1
                    if column == 'foot_m':
                        previous = last_foot.get((name, bone))
                        if previous and previous[0] == frame-1 and (point-previous[1]).length <= .002:
                            drift = ((actual-previous[2])-(point-previous[1])).length
                            peaks['supported_foot_samples'] += 1
                            peaks['foot_drift_delta_m'] = max(peaks['foot_drift_delta_m'], drift)
                        last_foot[name, bone] = (frame, point, actual.copy())
        if pending and not peaks['sampled_points']:
            return peaks, '回导缺少可比对的手脚或根骨'
        if peaks['foot_drift_delta_m'] > .004:
            return peaks, '精简回导低速脚点相邻位移超差'
        if peaks['foot_m'] > .004 or peaks['other_m'] > .008:
            return peaks, '精简回导手脚或根位置超差'
        return peaks, ''


def _camera(scene, samples):
    if not samples:
        return None
    if len(samples) != scene.frame_end - scene.frame_start + 1:
        raise ValueError('部分帧没有摄影机')
    if any(row[6] != 'PERSP' for row in samples):
        raise ValueError('整段预演 FBX 当前支持透视摄影机')
    data = bpy.data.cameras.new('OcTap 预演摄影机')
    cam = bpy.data.objects.new(data.name, data)
    scene.collection.objects.link(cam)
    cam.rotation_mode = 'QUATERNION'
    previous = None
    aspect = (scene.render.resolution_x * scene.render.pixel_aspect_x /
              (scene.render.resolution_y * scene.render.pixel_aspect_y))
    data.sensor_fit = 'HORIZONTAL'
    data.clip_start = min(row[9] for row in samples)
    data.clip_end = max(row[10] for row in samples)
    shifts=set()
    for frame, matrix, lens, width, height, fit, _, sx, sy, _, _ in samples:
        rotation = matrix.to_quaternion()
        if previous is not None:
            rotation.make_compatible(previous)
        previous = rotation.copy()
        cam.location = matrix.translation
        cam.rotation_quaternion = rotation
        vertical = fit == 'VERTICAL' or (fit == 'AUTO' and aspect < 1)
        sensor = (height if fit=='VERTICAL' else width)
        data.lens = lens * data.sensor_width / (sensor * aspect if vertical else sensor)
        shifts.add((round(sx/aspect if vertical else sx,7),round(sy/aspect if vertical else sy,7)))
        cam.keyframe_insert('location', frame=frame)
        cam.keyframe_insert('rotation_quaternion', frame=frame)
        data.keyframe_insert('lens', frame=frame)
    if len(shifts)>1:
        raise ValueError('镜头包含变化的传感器移轴，请导出完整 Blender 工程以保留构图')
    data.shift_x,data.shift_y=shifts.pop()
    return cam


def _enable_for_export(obj):
    animation = obj.animation_data
    if animation:
        actions = [(animation.action, animation.action_slot)]
        actions.extend((strip.action, strip.action_slot) for track in animation.nla_tracks
                       for strip in track.strips if strip.type == 'CLIP')
        for action, slot in actions:
            if action:
                for curve in action_curves(action, slot):
                    if curve.data_path in {'hide_render', 'hide_viewport'}:
                        curve.mute = True
        for curve in animation.drivers:
            if curve.data_path in {'hide_render', 'hide_viewport'}:
                curve.mute = True
    obj.hide_render = obj.hide_viewport = obj.hide_select = False
    obj.hide_set(False)


def _visibility_parent(scene, obj, changes):
    """Blender FBX import ignores keyed Visibility. Carry shot cuts in ordinary transforms."""
    gate = bpy.data.objects.new('出入画 · ' + obj.name, None)
    scene.collection.objects.link(gate)
    gate.parent = obj.parent
    gate.parent_type = obj.parent_type
    gate.parent_bone = obj.parent_bone
    gate.matrix_parent_inverse = obj.matrix_parent_inverse.copy()
    obj.parent = gate
    obj.parent_type = 'OBJECT'
    obj.matrix_parent_inverse = Matrix.Identity(4)
    for frame, visible in [(scene.frame_start - 1, True), *changes]:
        # Zero extent is invisible without placing the actor far away or breaking frame-all.
        # Bind matrices are exported at the neutral sentinel before the first cut.
        gate.scale = (1, 1, 1) if visible else (0, 0, 0)
        gate.keyframe_insert('scale', frame=frame)
    animation = gate.animation_data
    for curve in action_curves(animation.action, animation.action_slot):
        for key in curve.keyframe_points:
            key.interpolation = 'CONSTANT'
    return gate


def _materials(obj):
    # FBX geometry has per-polygon material indices. Realize per-object overrides even
    # for linked mesh instances whose source datablock is shared between performers.
    materials = [slot.material for slot in obj.material_slots]
    if any(slot.link == 'OBJECT' for slot in obj.material_slots):
        obj.data = obj.data.copy()
        for slot, material in zip(obj.material_slots, materials):
            slot.link = 'DATA'
            slot.material = material
    for material in materials:
        if material and not material.use_nodes:
            color = tuple(material.diffuse_color)
            material.use_nodes = True
            shader = next(n for n in material.node_tree.nodes if n.type == 'BSDF_PRINCIPLED')
            shader.inputs['Base Color'].default_value = color
            shader.inputs['Roughness'].default_value = material.roughness
            shader.inputs['Metallic'].default_value = material.metallic
            shader.inputs['Specular IOR Level'].default_value = 0.0


def export(scene, output, *, skeleton='EXCHANGE', density='FRAMES', character=None):
    bpy.context.window.scene = scene
    layer = bpy.context.view_layer
    widgets = {bone.custom_shape for obj in scene.objects if obj.type == 'ARMATURE'
               for bone in obj.pose.bones if bone.custom_shape}
    members = [obj for obj in layer.objects if obj.type in {'MESH', 'ARMATURE', 'LIGHT', 'EMPTY'}
               and obj not in widgets and any(not c.hide_render for c in obj.users_collection)]
    if character is not None:
        members = [obj for obj in members if obj == character or
                   (obj.type == 'MESH' and (obj.parent == character or obj.find_armature() == character))]
    visibility, camera_samples, exchanged, fallbacks, witnesses = _sample(
        scene, members, exchange=skeleton == 'EXCHANGE', sparse=True)
    exchange_reports = {}
    for original_rig, exchange in list(exchanged.items()):
        name = original_rig.name
        if exchange.fallback or not exchange.witness:
            fallbacks[original_rig] = exchange.fallback or '没有可验证的可见蒙皮'
            exchange.discard()
            del exchanged[original_rig]
            continue
        for obj, replacement in {original_rig: exchange.target, **exchange.copies}.items():
            original_name = obj.name
            obj.name = original_name + ' · 导出原件'
            replacement.name = original_name
            visibility[replacement] = visibility.pop(obj)
        if original_rig in witnesses:
            witnesses[exchange.target] = witnesses.pop(original_rig)
        exchange_reports[original_rig]=dict(actor=name, bones=len(exchange.target.data.bones),
                                            max_mesh_m=exchange.peak)
    exported = {obj for obj, changes in visibility.items() if any(on for _, on in changes)}
    if not any(obj.type == 'MESH' for obj in exported):
        raise ValueError('预演帧范围内没有可见模型')
    # Include parent transforms even when a hidden empty/armature is itself not rendered.
    for obj in list(exported):
        parent = obj.parent
        while parent and parent not in exported:
            exported.add(parent)
            parent = parent.parent
    original = set(exported)
    actor_count = sum(obj.type == 'ARMATURE' for obj in original)
    gates = {}
    def prepare(obj):
        _enable_for_export(obj)
        if obj.type == 'MESH':
            _materials(obj)
        changes = visibility.get(obj, [])
        if len(changes) > 1 and visibility.get(obj.parent) != changes:
            gates[obj]=_visibility_parent(scene,obj,changes)
            exported.add(gates[obj])
    for obj in original:
        prepare(obj)
    cam = _camera(scene, camera_samples) if character is None else None
    if cam:
        exported.add(cam)
    # The legacy Blender importer reparents skinned meshes while traversing its
    # top-level FBX nodes. Group all skeletons together so this cannot skip the
    # sibling skeleton after a mesh is moved out of that list.
    render=scene.render
    root = bpy.data.objects.new(
        f'OcTap 预演 [{scene.frame_start},{scene.frame_end},{render.resolution_x},'
        f'{render.resolution_y},{render.pixel_aspect_x:g},{render.pixel_aspect_y:g},'
        f'{render.fps},{render.fps_base:.8g}]', None)
    scene.collection.objects.link(root)
    for obj in exported:
        if obj.parent is None:
            obj.parent = root
    exported.add(root)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError('输出名称已存在，请换一个名称')
    with tempfile.TemporaryDirectory(dir=output.parent) as folder:
        staged = Path(folder)/output.name
        def write(factor):
            scene.frame_set(scene.frame_start - 1)
            bpy.ops.object.select_all(action='DESELECT')
            for obj in exported:obj.select_set(True)
            status = bpy.ops.export_scene.fbx(filepath=str(staged), use_selection=True,
                add_leaf_bones=False, bake_anim=True, bake_anim_use_nla_strips=False,
                bake_anim_use_all_actions=False, bake_anim_step=1, bake_anim_simplify_factor=factor,
                path_mode='COPY', embed_textures=True)
            if 'FINISHED' not in status or not staged.is_file() or staged.stat().st_size == 0:
                raise RuntimeError('预演 FBX 导出失败')

        if exchanged:
            write(0)
            try:
                peaks=_check_exchange(scene,staged,exchanged)
            except (RuntimeError,ValueError) as exc:
                peaks=dict.fromkeys(exchanged,float('inf'))
                error=f'回导自检失败：{exc}'
            else:
                error='回导缺少已蒙皮网格'
            failed=False
            for rig,peak in peaks.items():
                if peak<=previs_exchange_rig.SKIN_TOLERANCE:
                    exchange_reports[rig]['max_roundtrip_m']=peak
                    continue
                failed=True
                fallbacks[rig]=f'回导蒙皮偏差 {peak * 1000:.2f} 毫米' if peak < float('inf') else error
                # Discarded exchange meshes must not enter any subsequent reimport.
                x=exchanged.pop(rig)
                for old,new in {rig:x.target,**x.copies}.items():
                    name=new.name
                    new.name=name+' · 交换回退'
                    old.name=name
                    if new not in exported:
                        continue
                    exported.remove(new)
                    gate=gates.pop(new,None)
                    if gate:
                        exported.remove(gate)
                        bpy.data.objects.remove(gate,do_unlink=True)
                    exported.add(old)
                    visibility[old]=visibility.pop(new)
                    prepare(old)
                    if old.parent is None:old.parent=root
                if x.target in witnesses:witnesses[rig]=witnesses.pop(x.target)
                x.discard()
                del exchange_reports[rig]
            if failed and density != 'SPARSE':write(0)
        elif density != 'SPARSE':
            write(0)

        def verify_final():
            try:
                errors, reason = _check_sparse(scene, staged, witnesses)
                if exchanged:
                    mesh = _check_exchange(scene, staged, exchanged)
                    errors['sampled_mesh_m'] = {exchange_reports[rig]['actor']:value for rig,value in mesh.items()}
                    if max(mesh.values(),default=0.) > .008 and not reason:
                        reason = '回导蒙皮抽查超过 8 毫米'
                return errors, reason
            except (RuntimeError, ValueError) as exc:
                return {}, str(exc)

        sparse_result = None
        attempts = []
        if density == 'SPARSE':
            # A global factor of 1 can overshoot on long, close-up takes.
            # Retest a finer export before falling back to dense interchange.
            for factor in (1., .05):
                write(factor)
                errors, reason = verify_final()
                for name, row in errors.get('imported_keys',{}).items():
                    counts = [n for n in row['controller_times'].values() if n>2]
                    if counts and sum(n>=scene.frame_end-scene.frame_start+1 for n in counts)*2>=len(counts):
                        reason = reason or f'{name} 回导后至少一半活动控制器仍逐帧有键'
                attempts.append(dict(factor=factor, reason=reason, peaks=errors))
                if not reason:
                    break
            sparse_result = dict(applied='FRAMES' if reason else 'SPARSE', peaks=errors,
                                 fallback=reason, attempts=attempts, passed=not bool(reason))
            if reason:
                write(0)
        if not sparse_result or not sparse_result['passed']:
            errors, reason = verify_final()
        final_check = dict(applied=sparse_result['applied'] if sparse_result else 'FRAMES',
                           passed=not bool(reason), reason=reason, peaks=errors)
        if os.name == 'nt':
            os.rename(staged, output)  # On Windows, fails atomically if the target now exists.
        else:
            os.link(staged, output)
    return dict(output=str(output), frames=scene.frame_end - scene.frame_start + 1,
                actors=actor_count, camera=cam.name if cam else '',
                skeleton=skeleton, density=density, exchange=list(exchange_reports.values()),
                skeleton_fallbacks=[dict(actor=rig.name, reason=reason) for rig, reason in fallbacks.items()],
                sparse_check=sparse_result, final_check=final_check)


def import_scene(context, filepath):
    """Import into a separate scene and restore settings the generic FBX importer ignores."""
    if not Path(filepath).is_file():raise FileNotFoundError('找不到 FBX 文件')
    previous=context.window.scene
    stores=(bpy.data.scenes,bpy.data.objects,bpy.data.collections,bpy.data.meshes,
            bpy.data.armatures,bpy.data.cameras,bpy.data.lights,bpy.data.actions,
            bpy.data.materials,bpy.data.images,bpy.data.textures)
    existing={item for store in stores for item in store}
    scene=bpy.data.scenes.new(Path(filepath).stem)
    try:
        context.window.scene=scene
        importer=bpy.ops.wm.fbx_import if bpy.app.version>=(5,0,0) else bpy.ops.import_scene.fbx
        status=importer(filepath=str(filepath),anim_offset=0)
        root=next((o for o in scene.objects if o.type=='EMPTY' and o.name.startswith('OcTap 预演 [')),None)
        if 'FINISHED' not in status or not root:
            raise ValueError('请选择由“导出整段预演 FBX”生成的文件')
        metadata=re.search(r'\[([^\]]+)\]',root.name)
        fields=metadata.group(1).split(',') if metadata else []
        if len(fields) not in (6,8):
            raise ValueError('预演 FBX 缺少完整的时间与画幅设置')
        first,last,width,height,aspect_x,aspect_y=fields[:6]
        if len(fields)==8:
            scene.render.fps=int(fields[6]);scene.render.fps_base=float(fields[7])
        scene.frame_start=int(first);scene.frame_end=int(last)
        scene.render.resolution_x=int(width);scene.render.resolution_y=int(height)
        scene.render.resolution_percentage=100
        scene.render.pixel_aspect_x=float(aspect_x);scene.render.pixel_aspect_y=float(aspect_y)
        cameras=[o for o in scene.objects if o.type=='CAMERA']
        if len(cameras)==1:scene.camera=cameras[0]
        if not any(o.type=='LIGHT' for o in scene.objects):
            scene.render.engine='BLENDER_WORKBENCH'
            scene.display.shading.color_type='MATERIAL'
        scene.frame_set(scene.frame_start)
        return scene
    except Exception:
        context.window.scene=previous
        bpy.data.batch_remove(ids=[item for store in stores for item in store if item not in existing])
        raise


def main():
    from version_guard import validate
    from storage import atomic_json
    path = Path(sys.argv[sys.argv.index('--') + 1])
    result = path.with_name('result.json')
    try:
        job = json.loads(path.read_text('utf8'))
        validate(job)
        scene=bpy.data.scenes[job['scene']]
        bpy.context.window.scene=scene
        character=job.get('character')
        rig=scene.objects[character] if character else None
        ik_result=None
        skeleton = job.get('skeleton', 'FULL')
        density = job.get('density', 'FRAMES')
        output = Path(job['output'])
        glb = rig is not None and output.suffix.lower()=='.glb'
        if glb or skeleton == 'GAME' or skeleton == 'FULL' and job.get('convert_ik'):
            from importlib import import_module
            package=Path(__file__).resolve().parent
            sys.path.insert(0,str(package.parent))
            api=import_module(package.name+'.export')
        if skeleton == 'FULL' and job.get('convert_ik'):
            ik_result=api.prepare_export_ik(bpy.context,[rig] if rig else
                                            [o for o in scene.objects if o.type=='ARMATURE'])
        if skeleton == 'GAME':
            game = import_module(package.name + '.game_export')
            info = game.export(scene, output, rig, **job['game'])
        elif glb:
            with tempfile.TemporaryDirectory(dir=output.parent) as folder:
                staged=Path(folder)/output.name
                api.export_character(bpy.context,rig,staged)
                if os.name=='nt':os.rename(staged,output)
                else:os.link(staged,output)
            info=dict(output=str(output))
        else:
            info=export(scene,output,skeleton=skeleton,density=density,character=rig)
        message='角色动画已导出' if rig else '整段预演 FBX 已导出'
        if skeleton == 'GAME':
            message = f"{info['engine']} FBX 已导出，回导检查通过"
        if info.get('skeleton_fallbacks'):
            message += f"，{len(info['skeleton_fallbacks'])} 位人物保留完整骨架"
        if info.get('sparse_check') and info['sparse_check']['fallback']:
            message += '，精简未通过，已改为逐帧'
        if info.get('final_check') and not info['final_check']['passed']:
            message += '，最终回导待复核'
        if ik_result:
            info['ik']=ik_result
            message+=f"，IK 转换 {len(ik_result['converted'])}，已有 {len(ik_result['existing'])}，保留 {len(ik_result['preserved'])}"
        atomic_json(result,dict(ok=True,state='complete',message=message,**info))
    except Exception as exc:
        traceback.print_exc()
        atomic_json(result, dict(ok=False, state='failed', message=str(exc)))
        raise


if __name__ == '__main__':
    main()
