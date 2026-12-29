"""Build a separate native Blender 5.3 background preview at the active shot's world position."""
import json
import math
import os
from pathlib import Path
import subprocess
import tempfile


def _cast_clearance(context, shot, camera, first, last, destination):
    """Record the edited cast's rendered depth in the shot coordinate system."""
    import numpy as np
    scene=context.scene
    rigs=[o for o in scene.objects if o.type=='ARMATURE' and 'octap_previs_actor' in o
          and str(o.get('octap_previs_shot_id'))==str(shot['id'])]
    meshes={o for rig in rigs for o in rig.children_recursive if o.type=='MESH'}
    saved=scene.frame_current,scene.frame_subframe
    views=[]
    try:
        scene.frame_set(first)
        with np.load(shot['camera'],allow_pickle=False) as track:
            transform=track['camera_to_world'][0]@np.linalg.inv(np.asarray(camera.matrix_world))
        for frame in range(first,last+1):
            scene.frame_set(frame)
            graph=context.evaluated_depsgraph_get()
            native=np.array(camera.evaluated_get(graph).matrix_world)
            depth=0.
            for mesh in meshes:
                obj=mesh.evaluated_get(graph)
                if obj.hide_render:
                    continue
                local=np.asarray(obj.bound_box)
                world=np.asarray(obj.matrix_world)
                corners=local@world[:3,:3].T+world[:3,3]
                depth=max(depth,float(np.max((native[:3,3]-corners)@native[:3,2])))
            if depth>0:
                views.append((transform@native,depth+.06))
        # Identical camera positions and orientations can share the furthest cast bound.
        compact={}
        for view,depth in views:
            key=np.round(view,5).tobytes()
            if key not in compact or depth>compact[key][1]:
                compact[key]=(view,depth)
        np.savez(destination,views=[v for v,_ in compact.values()],depths=[z for _,z in compact.values()])
    finally:
        scene.frame_set(saved[0],subframe=saved[1])


def build(context, manifest, shot, args):
    import bpy
    from mathutils import Matrix
    import numpy as np
    from . import runtime

    if bpy.app.version < (5,3,0):
        raise ValueError('原生高斯溅射需要 Blender 5.3 或更新版本')
    base = context.scene
    pending = ('octap_splat_origin','octap_previs_transaction','octap_previs_replacement',
               'octap_agent_animation_preview','octap_agent_camera_preview','octap_blockout_transaction',
               'octap_agent_cast_color_preview','octap_agent_actor_range_preview','octap_agent_screen_parts_preview')
    if any(base.get(key) for key in pending) or base.octap_motion.busy:
        raise ValueError('请在已完成的原预演场景中生成背景副本')
    first = base.frame_start + shot['first']
    last = base.frame_start + shot['end']-1
    marker = next((m for m in base.timeline_markers if m.frame==first and m.camera),None)
    if marker is None:
        raise ValueError('此镜头没有已绑定的相机')
    external = args.get('filepath')
    if not external and any(k in args for k in ('location','rotation','scale')):
        raise ValueError('仅导入已有高斯模型时可指定变换')
    if external:
        path = Path(bpy.path.abspath(external))
        if not path.is_file() or path.suffix.lower() not in ('.ply','.spz'):
            raise ValueError('请选择本地 PLY 或 SPZ 高斯模型')
    source = runtime.runtime_python()
    if not external and not source.is_file():
        raise ValueError('请先连接视频 AI 资源')
    with tempfile.TemporaryDirectory(prefix='octap-splats-') as scratch:
        observation={}
        if not external:
            path=Path(scratch)/'background.ply'
            clearance=Path(scratch)/'cast.npz'
            _cast_clearance(context,shot,marker.camera,first,last,clearance)
            result=subprocess.run([str(source),'-E','-s','-B','-X','utf8',str(Path(__file__).with_name('scene_splat_worker.py')),
                                   str(manifest),shot['id'],str(path),'--cast',str(clearance)],capture_output=True,timeout=240,
                                  creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
            if result.returncode:
                message=result.stderr.decode('utf8',errors='replace').splitlines()
                raise ValueError(message[-1] if message else '原片背景重建失败')
            observation=json.loads(result.stdout.decode('utf8').splitlines()[-1])
        variant=base.copy()
        variant.name=f"{base.name} · 镜头 {shot['id']} 高斯背景"
        existing=set(bpy.data.objects)
        try:
            context.window.scene=variant
            layer=context.view_layer
            layer.active_layer_collection=layer.layer_collection
            variant.frame_start=first
            variant.frame_end=last
            variant.frame_set(first)
            cam=marker.camera.evaluated_get(context.evaluated_depsgraph_get()).matrix_world.copy()
            # Hide generated proxy scenery on the copied view layer only; keep cameras and actors.
            def exclude_proxy(node):
                if node.collection.get('octap_blockout_owner'):
                    node.exclude=True
                else:
                    for child in node.children:
                        exclude_proxy(child)
            for node in layer.layer_collection.children:
                exclude_proxy(node)
            if path.suffix.lower()=='.ply':
                options={} if external else dict(forward_axis='Y',up_axis='Z')
                status=bpy.ops.wm.ply_import(filepath=str(path),**options)
            else:
                status=bpy.ops.wm.spz_import(filepath=str(path))
            objects=set(bpy.data.objects)-existing
            if status!={'FINISHED'} or len(objects)!=1:
                raise ValueError('未读到单一高斯点云')
            cloud=objects.pop()
            if (cloud.type!='POINTCLOUD' or cloud.data.type!='GAUSSIAN_SPLAT' or
                    not {'radiance:base','scale','rotation'}.issubset(cloud.data.attributes.keys())):
                raise ValueError('文件缺少高斯点云的辐射颜色和尺度属性')
            if not external:
                with np.load(shot['camera'],allow_pickle=False) as track:
                    cloud.matrix_world=cam@Matrix(track['camera_to_world'][0].tolist()).inverted()@cloud.matrix_world
            else:
                from mathutils import Euler,Vector
                loc=args.get('location',[0,0,0])
                rot=args.get('rotation',[0,0,0])
                scale=args.get('scale',1.)
                if (len(loc)!=3 or len(rot)!=3 or not all(math.isfinite(v) for v in [*loc,*rot,scale])
                        or not 0<scale<=10000):
                    raise ValueError('高斯背景变换无效')
                cloud.matrix_world=Matrix.LocRotScale(Vector(loc),Euler(rot),Vector([scale]*3))@cloud.matrix_world
            cloud.name='原片背景 · 镜头 '+shot['id']
            cloud['octap_splat_shot']=shot['id']
            variant['octap_splat_origin']=base.name
            variant['octap_splat_method']='native_file' if external else observation['method']
            variant.frame_set(min(last,max(first,base.frame_current)))
            return dict(scene=variant.name,original_scene=base.name,object=cloud.name,
                        points=len(cloud.data.points),first=first,last=last,**{'evidence':observation})
        except Exception:
            context.window.scene=base
            for obj in set(bpy.data.objects)-existing:
                data=obj.data
                bpy.data.objects.remove(obj,do_unlink=True)
                if data and data.users==0:
                    bpy.data.batch_remove([data])
            bpy.data.scenes.remove(variant)
            raise
