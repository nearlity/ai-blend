"""Re-save one standalone Collection with its external textures packed."""
from pathlib import Path
import sys
import bpy


def pack(input_file, target, name):
    with bpy.data.libraries.load(str(input_file),link=False) as (source,dest):
        if name not in source.collections:raise ValueError('未找到待保存的角色集合')
        dest.collections=[name]
    collection=dest.collections[0]
    for image in bpy.data.images:
        if image.source in {'FILE','TILED'} and not image.packed_file and image.filepath:
            image.pack()
            if not image.packed_file:raise ValueError('角色纹理未成功打包：'+image.name)
    bpy.data.libraries.write(str(target),{collection},fake_user=True,compress=True,path_remap='RELATIVE_ALL')


if __name__=='__main__':
    source,target,name=sys.argv[sys.argv.index('--')+1:]
    pack(Path(source),Path(target),name)
