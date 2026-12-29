"""Owned asset channels, separate image colorspaces and named tangent UVs."""
import bpy

from . import materials as surface


def arrange(material):
    """Readable owned graph: maps on the left, surface and output on the right."""
    nodes=material.node_tree.nodes
    base=nodes.get(surface.COLOR_TEXTURE_NODE)
    if base:
        base.label='Base Color';base.location=(-800,400);base.width=240
    uv=nodes.get(surface.UV_NODE)
    if uv:uv.location=(-1040,400)
    tint=nodes.get(surface.TINT_NODE)
    if tint:tint.location=(-440,400);tint.width=190
    bsdf=nodes.get(surface.BSDF_NODE)
    if bsdf:bsdf.label='Principled Surface';bsdf.location=(-150,400);bsdf.width=240
    for channel,y in [('normal',-100),('roughness',-460),('metallic',-820)]:
        node=next((n for n in nodes if n.type=='TEX_IMAGE' and n.get('isb_asset_channel')==channel),None)
        if node is None:continue
        node.label=channel.title();node.location=(-800,y);node.width=240
        if node.inputs['Vector'].links:node.inputs['Vector'].links[0].from_node.location=(-1040,y)
        for link in node.outputs['Color'].links:
            link.to_node.location=(-440,y);link.to_node.width=190
    for node in nodes:
        if node.type=='EMISSION':node.location=(170,-480)
        elif node.type=='BSDF_TRANSPARENT':node.location=(170,-680)
        elif node.type=='OUTPUT_MATERIAL':node.location=(200 if material.get('isb_basic_asset_surface') else 920,400)
        elif node.type=='MIX_SHADER':node.location=(650,400) if node.label=='受光 / 原色' else (410,-340)
    preserve=nodes.get(surface.PRESERVE_NODE)
    if preserve:preserve.location=(410,610)


def replace_channel(material, channel, slot, resources, root, images):
    nodes, links = material.node_tree.nodes, material.node_tree.links
    image = bpy.data.images.load(str(root / resources[slot['resource']]['file']), check_existing=False)
    images.append(image); image['isb_owned_image'] = True
    image.colorspace_settings.name = 'sRGB' if channel == 'base_color' else 'Non-Color'
    if channel == 'normal' and slot.get('convention') == 'DirectX':
        import numpy as np
        pixels = np.empty(len(image.pixels), np.float32)
        image.pixels.foreach_get(pixels)
        pixels[1::4] = 1. - pixels[1::4]
        image.pixels.foreach_set(pixels); image.update()
        image['isb_source_convention'] = 'DirectX'
        image['isb_image_convention'] = 'OpenGL'
    image.pack()
    if channel == 'base_color':
        texture = nodes.get(surface.COLOR_TEXTURE_NODE)
        if texture.type != 'TEX_IMAGE':
            destinations = [link.to_socket for link in texture.outputs['Color'].links]
            nodes.remove(texture); texture = nodes.new('ShaderNodeTexImage'); texture.name = surface.COLOR_TEXTURE_NODE
            for socket in destinations: links.new(texture.outputs['Color'], socket)
        uv = nodes[surface.UV_NODE]
        if uv.uv_map != slot['uv_set'] and any(link.to_node != texture for link in uv.outputs['UV'].links):
            # A compact graph shares its UV reader with the normal map. Moving
            # the colour channel to a different UV set must not move normals.
            uv.name = 'ISB Shared UV'
            uv = nodes.new('ShaderNodeUVMap');uv.name=surface.UV_NODE
        uv.uv_map = slot['uv_set']
        links.new(uv.outputs['UV'], texture.inputs['Vector'])
        if not any(n.get('isb_asset_channel') == 'alpha' for n in nodes):
            links.new(texture.outputs['Alpha'], nodes[surface.BSDF_NODE].inputs['Alpha'])
            unlit = next((n for n in nodes if n.type == 'MIX_SHADER' and n.label == '原色（不受光）'),None)
            if unlit:links.new(texture.outputs['Alpha'], unlit.inputs[0])
    else:
        texture = next((n for n in nodes if n.type == 'TEX_IMAGE' and n.get('isb_asset_channel') == channel), None)
        if texture is None: texture = nodes.new('ShaderNodeTexImage')
        uv = next((n for n in nodes if n.type=='UVMAP' and n.uv_map==slot['uv_set']),None)
        if uv is None:uv = nodes.new('ShaderNodeUVMap'); uv.uv_map = slot['uv_set']
        links.new(uv.outputs['UV'], texture.inputs['Vector'])
        if channel == 'normal':
            normal = nodes.get(surface.NORMAL_NODE)
            if normal is None: normal = nodes.new('ShaderNodeNormalMap'); normal.name = surface.NORMAL_NODE
            normal.space = slot['space']; normal.uv_map = slot['uv_set']
            normal['isb_basis'] = slot.get('basis', '')
            normal['isb_convention'] = slot.get('convention', '')
            output = texture.outputs['Color']
            links.new(output, normal.inputs['Color']); links.new(normal.outputs['Normal'], nodes[surface.BSDF_NODE].inputs['Normal'])
        elif channel in {'roughness', 'metallic'}:
            control = surface.scalar_map_control(material, channel)
            gain = control.node if control else nodes.new('ShaderNodeMath')
            gain.operation = 'MULTIPLY'; gain.use_clamp = True; gain['isb_asset_channel'] = channel
            if control is None: gain.inputs[1].default_value = 1.
            links.new(texture.outputs['Color'], gain.inputs[0])
            links.new(gain.outputs[0], nodes[surface.BSDF_NODE].inputs[channel.title()])
        elif channel == 'alpha':
            links.new(texture.outputs['Color'], nodes[surface.BSDF_NODE].inputs['Alpha'])
            unlit = next((n for n in nodes if n.type == 'MIX_SHADER' and n.label == '原色（不受光）'),None)
            if unlit:links.new(texture.outputs['Color'], unlit.inputs[0])
        else: raise ValueError('手动通道无效')
    texture.image = image; texture['isb_asset_channel'] = channel
    texture.interpolation = slot.get('sampling', 'Linear')
    nodes.active = nodes.get(surface.COLOR_TEXTURE_NODE)


def build(description, resources, root, images):
    textures = description.get('textures', {})
    def load(slot, channel):
        image = bpy.data.images.load(str(root / resources[slot['resource']]['file']), check_existing=False)
        images.append(image)
        image['isb_owned_image'] = True
        image.colorspace_settings.name = 'sRGB' if channel == 'base_color' else 'Non-Color'
        image.pack()
        return image
    base = textures.get('base_color')
    image = load(base, 'base_color') if base else None
    if description.get('vertex_color') and not base:
        material = surface.create_vertex_material('ISB Generated Color', name='ISB Generated Surface')
    else:
        material = surface.create_shape_material(image, name='ISB Generated Surface',
            base_color=description.get('base_color', (1, 1, 1, 1))[:3], roughness=description.get('roughness', .5))
    try:
        material['isb_asset_material'] = 2
        nodes, links = material.node_tree.nodes, material.node_tree.links
        bsdf = nodes[surface.BSDF_NODE]
        bsdf.inputs['Metallic'].default_value = description.get('metallic', 0.)
        if not base:
            alpha = description.get('base_color', (1,1,1,1))[3]
            bsdf.inputs['Alpha'].default_value = alpha
            unlit = next(n for n in nodes if n.type == 'MIX_SHADER' and n.label == '原色（不受光）')
            unlit.inputs[0].default_value = alpha
        if base:
            nodes[surface.UV_NODE].uv_map = base['uv_set']
            nodes[surface.COLOR_TEXTURE_NODE]['isb_asset_channel'] = 'base_color'
            nodes[surface.TINT_NODE].inputs[2].default_value = description.get('base_color', (1,1,1,1))
        for channel, slot in textures.items():
            if channel == 'base_color': continue
            replace_channel(material, channel, slot, resources, root, images)
            if channel in {'roughness', 'metallic'}:
                surface.scalar_map_control(material, channel).default_value = description.get(channel, 1.)
            elif channel == 'normal':
                nodes[surface.NORMAL_NODE].inputs['Strength'].default_value = description.get('normal_strength', 1.)
        if base:
            nodes[surface.COLOR_TEXTURE_NODE].interpolation = base.get('sampling', 'Linear')
        nodes.active = nodes[surface.COLOR_TEXTURE_NODE]
        from .compact_material import compact
        compact(material)
        arrange(material)
        return material
    except Exception:
        bpy.data.materials.remove(material)
        raise
