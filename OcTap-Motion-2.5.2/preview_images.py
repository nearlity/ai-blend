"""Small real-source thumbnails shared by Blender and the branded sidebar."""
from pathlib import Path
import bpy
import bpy.utils.previews

_previews=None
_paths={}
_images={}
_logo_shader=None


def draw(layout,path,scale=4):
    global _previews
    if not path:return
    if _previews is None:_previews=bpy.utils.previews.new()
    if path not in _previews:
        if not Path(path).is_file():return
        _previews.load(path,path,'IMAGE')
    icon=_previews[path].icon_id
    _paths[icon]=path
    layout.template_icon(icon_value=icon,scale=scale)


def paint(icon,rect,*,image=None):
    import gpu
    from gpu_extras.batch import batch_for_shader
    img=image
    if img is None:
        path=_paths.get(icon)
        if not path:return
        img=_images.get(path)
        try:valid=img is not None and img.name in bpy.data.images
        except ReferenceError:valid=False
        if not valid:
            img=bpy.data.images.load(path,check_existing=True);_images[path]=img
    texture=gpu.texture.from_image(img)
    x,y,w,h=rect;ratio=img.size[0]/max(1,img.size[1])
    width=min(w,h*ratio);height=width/ratio
    x+=(w-width)/2;y+=(h-height)/2
    shader=gpu.shader.from_builtin('IMAGE')
    if icon==-24:
        # Display-only white matte removal; keep the supplied original image intact.
        global _logo_shader
        if _logo_shader is None:
            info=gpu.types.GPUShaderCreateInfo()
            info.push_constant('MAT4','ModelViewProjectionMatrix')
            info.vertex_in(0,'VEC2','pos');info.vertex_in(1,'VEC2','texCoord')
            interface=gpu.types.GPUStageInterfaceInfo('motion_logo_interface')
            interface.smooth('VEC2','uv')
            info.vertex_out(interface);info.sampler(0,'FLOAT_2D','image')
            info.fragment_out(0,'VEC4','fragColor')
            info.vertex_source('void main(){uv=texCoord;gl_Position=ModelViewProjectionMatrix*vec4(pos,0.0,1.0);}')
            info.fragment_source('void main(){vec4 c=texture(image,uv);float a=clamp(1.0-min(c.r,min(c.g,c.b)),0.0,1.0);vec3 rgb=(c.rgb-vec3(1.0-a))/max(a,0.001);vec3 tint=mix(vec3(0.94,0.57,0.17),vec3(1.0,0.78,0.27),uv.y);fragColor=vec4(tint,a*c.a);}')
            _logo_shader=gpu.shader.create_from_info(info)
        shader=_logo_shader
        shader.bind();shader.uniform_float('ModelViewProjectionMatrix',gpu.matrix.get_projection_matrix() @ gpu.matrix.get_model_view_matrix())
    batch=batch_for_shader(shader,'TRI_FAN',{'pos':[(x,y),(x+width,y),(x+width,y+height),(x,y+height)],
                                           'texCoord':[(0,0),(1,0),(1,1),(0,1)]})
    previous=gpu.state.blend_get()
    try:
        gpu.state.blend_set('ALPHA')
        shader.bind();shader.uniform_sampler('image',texture);batch.draw(shader)
    finally:gpu.state.blend_set(previous)


def clear():
    global _previews
    if _previews is not None:bpy.utils.previews.remove(_previews);_previews=None
    _paths.clear();_images.clear()
