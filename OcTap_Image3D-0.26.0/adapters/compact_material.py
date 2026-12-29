"""Basic generated materials; add the unlit branch only when it is requested."""
from . import materials as surface

FLAG='isb_basic_asset_surface'

class PreserveControl:
    """Expose the existing control API without adding a disconnected Value node."""
    def __init__(self,material):self.material=material
    @property
    def default_value(self):return 0.
    @default_value.setter
    def default_value(self,value):
        if surface.bounded_material_value(value)>0:
            expand(self.material,value)

def graph(material):
    if not material.get(FLAG):return None
    nodes=material.node_tree.nodes;bsdf=nodes.get(surface.BSDF_NODE)
    output=next((n for n in nodes if n.type=='OUTPUT_MATERIAL' and n.is_active_output),None)
    if not bsdf or not output or surface._linked_source(output.inputs['Surface'])!=bsdf.outputs['BSDF']:return None
    if any(bsdf.inputs[k].is_linked and surface.scalar_map_control(material,k.lower()) is None for k in ('Roughness','Metallic')):return None
    normal=surface._linked_source(bsdf.inputs['Normal'])
    if normal is not None and normal.node.name!=surface.NORMAL_NODE:return None
    source=surface._linked_source(bsdf.inputs['Base Color']);tint=nodes.get(surface.TINT_NODE)
    if tint:
        if (tint.type!='MIX_RGB' or not tint.get('isb_surface_control') or tint.blend_type!='MULTIPLY'
                or source!=tint.outputs['Color'] or tint.inputs[0].is_linked or tint.inputs[2].is_linked
                or abs(tint.inputs[0].default_value-1)>1e-6):return None
        source=surface._linked_source(tint.inputs[1])
    if not surface._known_color_source(material,source):return None
    normal_node=nodes.get(surface.NORMAL_NODE)
    return dict(preserve=PreserveControl(material),normal=normal_node.inputs['Strength'] if normal_node else None,
                bsdf=bsdf,emission=None,source=source,tint=tint)

def compact(material):
    """Only prune the recognized inactive branch of an owned generated asset."""
    if material.get('isb_asset_material')!=2:return False
    state=surface._surface_graph(material)
    if state is None or abs(state['preserve'].default_value)>1e-8:return False
    nodes,links=material.node_tree.nodes,material.node_tree.links
    output=next(n for n in nodes if n.type=='OUTPUT_MATERIAL' and n.is_active_output)
    if not material.get(FLAG):
        mix=surface._linked_source(output.inputs['Surface']).node
        unlit=surface._linked_source(mix.inputs[2]).node
        transparent=surface._linked_source(unlit.inputs[1]).node
        removable={mix,unlit,transparent,state['emission'],state['preserve'].node}
        # A custom consumer is not part of this conversion.
        if any(link.to_node not in removable|{output} for n in removable for s in n.outputs for link in s.links):return False
        links.new(state['bsdf'].outputs['BSDF'],output.inputs['Surface'])
        for node in removable:nodes.remove(node)
    tint=state['tint']
    if tint and all(abs(v-1)<1e-8 for v in tint.inputs[2].default_value) and len(tint.outputs['Color'].links)==1:
        links.new(state['source'],state['bsdf'].inputs['Base Color']);nodes.remove(tint)
    uvs={}
    for node in list(nodes):
        if node.type!='UVMAP':continue
        if node.uv_map not in uvs:uvs[node.uv_map]=node;continue
        canonical=uvs[node.uv_map]
        for link in list(node.outputs['UV'].links):links.new(canonical.outputs['UV'],link.to_socket)
        nodes.remove(node)
    material[FLAG]=True
    output.location=(200,300);state['bsdf'].location=(-80,300)
    return True

def expand(material,value):
    state=graph(material)
    if state is None:raise ValueError('材质接线已修改，保留用户材质')
    nodes,links=material.node_tree.nodes,material.node_tree.links
    output=next(n for n in nodes if n.type=='OUTPUT_MATERIAL' and n.is_active_output)
    color=surface._linked_source(state['bsdf'].inputs['Base Color'])
    emission=nodes.new('ShaderNodeEmission');links.new(color,emission.inputs['Color'])
    transparent=nodes.new('ShaderNodeBsdfTransparent')
    unlit=nodes.new('ShaderNodeMixShader');unlit.label='原色（不受光）'
    alpha=surface._linked_source(state['bsdf'].inputs['Alpha'])
    if alpha:links.new(alpha,unlit.inputs[0])
    else:unlit.inputs[0].default_value=state['bsdf'].inputs['Alpha'].default_value
    links.new(transparent.outputs[0],unlit.inputs[1]);links.new(emission.outputs[0],unlit.inputs[2])
    preserve=nodes.new('ShaderNodeValue');preserve.name=surface.PRESERVE_NODE
    preserve.outputs[0].default_value=surface.bounded_material_value(value)
    mix=nodes.new('ShaderNodeMixShader');mix.label='受光 / 原色'
    links.new(preserve.outputs[0],mix.inputs[0]);links.new(state['bsdf'].outputs['BSDF'],mix.inputs[1])
    links.new(unlit.outputs[0],mix.inputs[2]);links.new(mix.outputs[0],output.inputs['Surface'])
    del material[FLAG]
