"""Optional side-wall patch texture, blended only inside the side material."""
import hashlib
import json

import bpy
import numpy as np

from .geometry.texture_tile import synthesize


def sample_signature(image):
    """Read a complete, bounded owned tile; dirty flags alone are not identity.

    Changed dimensions/metadata or an unreadable tile must fail preservation
    checks conservatively. Never read a large user replacement as a tile.
    """
    metadata = {'sample': bool(image.get('isb_closure_sample')),
                'size': list(image.size), 'colorspace': image.colorspace_settings.name}
    signature = hashlib.sha256(json.dumps(metadata, sort_keys=True).encode('utf8'))
    if not metadata['sample'] or len(metadata['size']) != 2 or not all(0 < n <= 256 for n in metadata['size']):
        return signature.hexdigest()
    try:
        count = int(metadata['size'][0] * metadata['size'][1] * 4)
        if len(image.pixels) != count:
            signature.update(b'invalid-pixel-count')
        else:
            pixels = np.empty(count, np.float32)
            image.pixels.foreach_get(pixels)
            signature.update(pixels.astype('<f4', copy=False).tobytes())
    except (ReferenceError, RuntimeError, ValueError):
        signature.update(b'unreadable-pixels')
    return signature.hexdigest()


def unchanged_sample(image):
    return bool(image is not None and image.get('isb_closure_sample')
                and image.get('isb_closure_sample_fingerprint') == sample_signature(image))


def retire_sample(image, *, force=False):
    """Only discard our unchanged generated pixels, never a painted orphan."""
    if image is None or image.users:
        return
    if image.get('isb_closure_sample') and (force or unchanged_sample(image)):
        bpy.data.images.remove(image)
    else:
        image.use_fake_user = True


def selection_rgba(image, path):
    """Bound texture candidates to the selected surface, including its alpha holes."""
    from .geometry.cutout import _inside
    points = np.asarray(path, dtype=float)
    if points.ndim != 2 or points.shape[1] != 2 or len(points)<3 or not np.isfinite(points).all():
        raise ValueError('补面取样缺少有效选区，请使用边缘延展')
    w,h = image.size
    low = np.maximum(0,np.floor(points.min(0)*(w,h)).astype(int))
    high = np.minimum((w,h),np.ceil(points.max(0)*(w,h)).astype(int))
    cw,ch = high-low
    if min(cw,ch)<4:
        raise ValueError('可见区域太小，无法取样平铺')
    factor = min(1.,192/max(cw,ch))
    sw,sh = max(4,round(cw*factor)),max(4,round(ch*factor))
    xs = np.minimum(cw-1,((np.arange(sw)+.5)*cw/sw).astype(int))+low[0]
    ys = np.minimum(ch-1,((np.arange(sh)+.5)*ch/sh).astype(int))+low[1]
    rgba = np.empty((sh,sw,4),np.float32)
    # RNA slicing converts every scanline through Python. One bounded float32
    # transfer preserves exactly the same sample indices without retaining a cache.
    pixels = None
    count = int(w)*int(h)*4
    getter = getattr(image.pixels, 'foreach_get', None)
    if count*4 <= 64*1024*1024 and callable(getter):
        try:
            pixels = np.empty(count,np.float32)
            getter(pixels)
        except (AttributeError, TypeError, ValueError, RuntimeError, MemoryError):
            pixels = None  # Some adapters expose an unsupported bulk-read method.
    if pixels is not None:
        rgba[:] = pixels.reshape(h,w,4)[ys[:,None],xs[None,:]]
    else:
        for index,y in enumerate(ys):
            start = int((y*w+low[0])*4)
            row = np.asarray(image.pixels[start:start+int(cw*4)],np.float32).reshape(cw,4)
            rgba[index] = row[xs-low[0]]
    xx,yy=np.meshgrid((xs+.5)/w,(ys+.5)/h)
    mask=_inside(np.column_stack((xx.ravel(),yy.ravel())),points).reshape(sh,sw)
    rgba[:,:,3]*=mask
    return rgba


def _side_projection(obj, nodes, links, image):
    """Sample evaluated local position on three planes at one uniform scale.

    Raw cutout templates have coincident front/back vertices. Automatic box
    projection can retain that flat template's projection on the extruded wall.
    Explicit planes use the evaluated position and geometric face normal.
    """
    coordinates = np.empty(len(obj.data.vertices)*3, np.float32)
    obj.data.vertices.foreach_get('co', coordinates)
    span = float(np.ptp(coordinates.reshape(-1, 3)[:, :2], axis=0).max())
    if not np.isfinite(span) or span <= 1e-8:
        raise ValueError('侧面纹理缺少有效图像尺寸')
    geometry = nodes.new('ShaderNodeNewGeometry')
    components = []
    for source, kind in [('Position', 'POINT'), ('True Normal', 'NORMAL')]:
        local = nodes.new('ShaderNodeVectorTransform')
        local.vector_type = kind
        local.convert_from, local.convert_to = 'WORLD', 'OBJECT'
        links.new(geometry.outputs[source], local.inputs['Vector'])
        vector = local.outputs['Vector']
        if kind == 'POINT':
            scale = nodes.new('ShaderNodeVectorMath'); scale.operation = 'SCALE'
            scale.name = 'ISB Side Texture Scale'
            coverage = .55 if obj.get('isb_terrain') or obj.get('isb_auto_strategy') == 'SURFACE' else .75
            scale.inputs['Scale'].default_value = coverage/span
            links.new(vector, scale.inputs[0]); vector = scale.outputs['Vector']
        separate = nodes.new('ShaderNodeSeparateXYZ')
        links.new(vector, separate.inputs[0]); components.append(separate.outputs)
    position, normal = components

    def math(operation, first, second=None):
        node = nodes.new('ShaderNodeMath'); node.operation = operation
        links.new(first, node.inputs[0])
        if second is not None:
            if isinstance(second, (int, float)):node.inputs[1].default_value = second
            else:links.new(second, node.inputs[1])
        return node.outputs[0]

    weights = [math('POWER', math('ABSOLUTE', normal[axis]), 4.) for axis in 'XYZ']
    total = math('MAXIMUM', math('ADD', math('ADD', weights[0], weights[1]), weights[2]), 1e-8)
    colors = []
    for axis, axes, weight in zip('XYZ', ('ZY', 'XZ', 'XY'), weights):
        uv = nodes.new('ShaderNodeCombineXYZ')
        links.new(position[axes[0]], uv.inputs['X']); links.new(position[axes[1]], uv.inputs['Y'])
        texture = nodes.new('ShaderNodeTexImage'); texture.image = image
        texture.name = 'ISB Side Tile '+axis; texture.extension = 'REPEAT'; texture.projection = 'FLAT'
        links.new(uv.outputs['Vector'], texture.inputs['Vector'])
        weighted = nodes.new('ShaderNodeVectorMath'); weighted.operation = 'SCALE'
        links.new(texture.outputs['Color'], weighted.inputs[0])
        links.new(math('DIVIDE', weight, total), weighted.inputs['Scale'])
        colors.append(weighted.outputs['Vector'])
    first = nodes.new('ShaderNodeVectorMath'); first.operation = 'ADD'
    links.new(colors[0], first.inputs[0]); links.new(colors[1], first.inputs[1])
    sample = nodes.new('ShaderNodeMixRGB'); sample.name = 'ISB Side Sample'; sample.blend_type = 'ADD'
    sample.inputs[0].default_value = 1.
    links.new(first.outputs['Vector'], sample.inputs[1]); links.new(colors[2], sample.inputs[2])
    return sample.outputs['Color']


def attach(obj, material):
    from .geometry.cutout import decode_path
    image = obj.isb.source_image
    rgba = selection_rgba(image,decode_path(obj.get('isb_path_uv','[]')))
    tile = synthesize(rgba[:, :, :3], rgba[:, :, 3])
    output = bpy.data.images.new('ISB 补面取样', width=tile.shape[1], height=tile.shape[0], alpha=True)
    output['isb_owned_image'] = True
    try:
        pixels = np.ones((*tile.shape[:2], 4), np.float32); pixels[:, :, :3] = tile
        output.pixels.foreach_set(pixels.ravel()); output.update(); output.pack()
        output['isb_closure_sample'] = True
        output['isb_closure_sample_fingerprint'] = sample_signature(output)
        nodes, links = material.node_tree.nodes, material.node_tree.links
        original = next(n for n in nodes if n.type == 'TEX_IMAGE' and n.image == image)
        destinations = [link.to_socket for link in original.outputs['Color'].links]
        sampled = _side_projection(obj, nodes, links, output)
        mixture = nodes.new('ShaderNodeMixRGB'); mixture.blend_type = 'MIX'
        mixture.inputs[0].default_value = 1.
        links.new(original.outputs['Color'], mixture.inputs[1]); links.new(sampled, mixture.inputs[2])
        for destination in destinations:
            links.new(mixture.outputs['Color'], destination)
        material['isb_side_texture'] = 'TILE'
        material['isb_side_texture_note'] = '可见区域取样推测补色，不恢复未知背面'
        return output
    except Exception:
        for node in material.node_tree.nodes:
            if node.type == 'TEX_IMAGE' and node.image == output:
                node.image = None
        if output.users == 0:
            bpy.data.images.remove(output)
        raise
