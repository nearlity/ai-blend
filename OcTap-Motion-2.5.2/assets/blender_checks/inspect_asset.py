"""Inspect a saved take in a separate Blender process. The file is never saved."""
import argparse
from pathlib import Path
import sys

import bpy


def selected_object(scene, name):
    matches = [ob for ob in scene.objects if ob.name == name or ob.name_full == name]
    if len(matches) == 1:
        return matches[0]
    for ob in matches:
        if ob.name_full == name:
            return ob
    if matches:
        raise ValueError("存在同名外链对象，请使用完整名称 " + ", ".join(ob.name_full for ob in matches))
    raise ValueError(f"场景 {scene.name} 中找不到对象 {name}")


def inspect(args):
    if not bpy.app.background or not bpy.data.filepath:
        raise ValueError("请在独立的 Blender 后台进程打开已保存的工程副本")
    scene = bpy.data.scenes[args.scene] if args.scene else bpy.context.scene
    bpy.context.window.scene = scene
    if args.frame is not None:
        if not scene.frame_start <= args.frame <= scene.frame_end:
            raise ValueError("帧号超出所选场景时间轴")
        scene.frame_set(args.frame)
    objects = [selected_object(scene, name) for name in args.names]
    if args.kind == "geometry":
        import qa_check
        objects = list(dict.fromkeys(objects))
        if any(ob.type != "MESH" for ob in objects):
            raise ValueError("布景检查需要所选场景中的网格")
        report = qa_check.run(objects=objects, profile="render")
    else:
        import rig_check
        rig, *meshes = objects
        if rig.type != "ARMATURE":
            raise ValueError("角色检查需要先指定骨架")
        if not meshes:
            meshes = [ob for ob in scene.objects
                      if ob.type == "MESH" and ob.find_armature() == rig]
        else:
            meshes = list(dict.fromkeys(meshes))
        if not meshes or any(ob.type != "MESH" or ob.find_armature() != rig for ob in meshes):
            raise ValueError("角色检查需要该骨架绑定的网格")
        report = rig_check.run(armature=rig, meshes=meshes,
                               profile="game", fix=False)
        objects = [rig, *meshes]
    return dict(scene=scene.name, frame=scene.frame_current, kind=args.kind,
                file=bpy.data.filepath, objects=[ob.name_full for ob in objects], report=report)


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import _bpyx

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=("geometry", "rig"))
    parser.add_argument("names", nargs="+")
    parser.add_argument("--scene")
    parser.add_argument("--frame", type=int)
    _bpyx.emit(inspect(parser.parse_args(_bpyx.argv())))
