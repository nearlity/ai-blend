"""Local sidebar drawing primitives; Blender's global theme is never changed."""
import math
import blf
import gpu
from gpu_extras.batch import batch_for_shader

ORANGE = (.95, .48, .13, 1.)
TEXT = (.88, .89, .90, 1.)
MUTED = (.49, .52, .55, 1.)
_image_shader=None


def rounded(rect, bottom, top=None, radius=6):
    x, y, w, h = rect
    radius = min(radius, w / 2, h / 2)
    points = [(x+w/2, y+h/2)]
    for cx, cy, start in ((x+w-radius,y+radius,-90), (x+w-radius,y+h-radius,0),
                          (x+radius,y+h-radius,90), (x+radius,y+radius,180)):
        points.extend((cx+radius*math.cos(math.radians(start+i*15)),
                       cy+radius*math.sin(math.radians(start+i*15))) for i in range(7))
    top = top or bottom
    colors = [tuple(bottom[j]+(top[j]-bottom[j])*min(1,max(0,(py-y)/h)) for j in range(4)) for _,py in points]
    shader = gpu.shader.from_builtin('SMOOTH_COLOR')
    batch = batch_for_shader(shader, 'TRIS', {'pos':points,'color':colors},
                            indices=[(0,i,i+1 if i<len(points)-1 else 1) for i in range(1,len(points))])
    shader.bind(); batch.draw(shader)


def label(text, rect, size, color=TEXT, center=False):
    x,y,w,h=rect
    blf.size(0,size)
    # Clip long statuses, paths and translated text within this card.
    while text and blf.dimensions(0,text)[0]>w:
        text=text[:-2]+'…' if len(text)>2 else ''
    width,height=blf.dimensions(0,text)
    blf.color(0,*color)
    blf.position(0,x+(w-width)/2 if center else x,y+(h-height)/2+1,0)
    blf.draw(0,text)


def button(rect, text, scale, *, selected=False, primary=False, hover=False, pressed=False, enabled=True):
    x,y,w,h=rect
    edge=ORANGE if selected or primary else (.27,.29,.31,1.)
    if not enabled:edge=(.20,.22,.24,1.)
    rounded((x,y-2*scale,w,h),(.035,.04,.045,1.),radius=6*scale)
    rounded(rect,edge,radius=6*scale)
    lo,hi=(.105,.115,.125,1.),(.20,.215,.23,1.)
    if selected:lo,hi=(.14,.085,.045,1.),(.28,.17,.08,1.)
    if hover and enabled:lo=tuple(min(1,c+.045) for c in lo[:3])+(1.,);hi=tuple(min(1,c+.045) for c in hi[:3])+(1.,)
    if pressed:lo,hi=hi,lo
    rounded((x+scale,y+scale,w-2*scale,h-2*scale),lo,hi,radius=5*scale)
    if primary and text=='Generate 3D':
        blf.size(0,12*scale);tw=blf.dimensions(0,text)[0]
        cube((x+(w-tw)/2-18*scale,y+(h-14*scale)/2,14*scale,14*scale),TEXT)
        label(text,(x+8*scale,y,w,h),12*scale,TEXT if enabled else MUTED,True)
    else:label(text,rect,12*scale,TEXT if enabled else MUTED,True)


def status(rect,text,scale):
    x,y,w,h=rect;blf.size(0,11*scale)
    lines=[];line=''
    for char in text:
        if line and blf.dimensions(0,line+char)[0]>w:
            lines.append(line);line=''
        line+=char
    if line:lines.append(line)
    for i,line in enumerate(lines[:3]):
        label(line,(x,y+h-(i+1)*18*scale,w,18*scale),11*scale)


def switch(rect,text,scale,*,selected=False,hover=False,enabled=True):
    x,y,w,h=rect
    if hover and enabled:rounded(rect,(.14,.15,.16,1.),radius=4*scale)
    label(text,(x+2*scale,y,w-48*scale,h),12*scale,TEXT if enabled else MUTED)
    sx,sy,sw,sh=x+w-36*scale,y+(h-18*scale)/2,34*scale,18*scale
    rounded((sx,sy,sw,sh),ORANGE if selected and enabled else (.26,.28,.30,1.),radius=9*scale)
    rounded((sx+(18 if selected else 2)*scale,sy+2*scale,14*scale,14*scale),
            TEXT if enabled else MUTED,radius=7*scale)


def cube(rect,color):
    x,y,w,h=rect
    points=[(x,y+h*.75),(x+w*.5,y+h),(x+w,y+h*.75),(x+w,y+h*.25),
            (x+w*.5,y),(x,y+h*.25),(x+w*.5,y+h*.5)]
    pairs=[(0,1),(1,2),(2,3),(3,4),(4,5),(5,0),(0,6),(2,6),(4,6)]
    shader=gpu.shader.from_builtin('UNIFORM_COLOR')
    batch=batch_for_shader(shader,'LINES',{'pos':points},indices=pairs)
    shader.bind();shader.uniform_float('color',color);batch.draw(shader)


def section(rect,text,scale,*,expanded,hover=False):
    x,y,w,h=rect
    if hover:rounded(rect,(.14,.15,.16,1.),radius=4*scale)
    label(text,(x+2*scale,y,w-22*scale,h),11*scale)
    label('▾' if expanded else '▸',(x+w-20*scale,y,18*scale,h),12*scale,MUTED,True)


def progress(rect,text,scale,fraction,clock,caption=''):
    x,y,w,h=rect
    rounded(rect,(.28,.30,.32,1.),radius=6*scale)
    rounded((x+scale,y+scale,w-2*scale,h-2*scale),(.105,.115,.125,1.),(.19,.20,.21,1.),radius=5*scale)
    if fraction is not None and fraction>0:
        rounded((x+2*scale,y+2*scale,(w-4*scale)*fraction,h-4*scale),(.60,.29,.06,1.),ORANGE,radius=4*scale)
    if caption:
        label(text,(x+6*scale,y+14*scale,w-12*scale,h-14*scale),11*scale,TEXT,True)
        label(caption,(x+6*scale,y+2*scale,w-12*scale,14*scale),9*scale,TEXT,True)
    else:
        if fraction is not None:text+='  %d%%'%round(100*fraction)
        label(text,(x+6*scale,y,w-12*scale,h),11*scale,TEXT,True)


def picture(image, rect):
    global _image_shader
    if image is None:return
    x,y,w,h=rect
    iw,ih=image.size
    if not iw or not ih:return
    ratio=min(w/iw,h/ih);dw,dh=iw*ratio,ih*ratio
    x+=(w-dw)/2;y+=(h-dh)/2
    if _image_shader is None:
        interface=gpu.types.GPUStageInterfaceInfo('isb_preview_interface')
        interface.smooth('VEC2','uv')
        info=gpu.types.GPUShaderCreateInfo()
        info.push_constant('MAT4','mvp')
        info.sampler(0,'FLOAT_2D','image')
        info.vertex_in(0,'VEC2','pos');info.vertex_in(1,'VEC2','texCoord')
        info.vertex_out(interface);info.fragment_out(0,'VEC4','fragColor')
        info.vertex_source('void main(){uv=texCoord;gl_Position=mvp*vec4(pos,0.0,1.0);}')
        info.fragment_source('''void main(){vec4 c=texture(image,uv);
            vec3 low=12.92*c.rgb;
            vec3 high=1.055*pow(max(c.rgb,vec3(0.0)),vec3(1.0/2.4))-0.055;
            fragColor=vec4(mix(high,low,lessThanEqual(c.rgb,vec3(0.0031308))),c.a);}''')
        _image_shader=gpu.shader.create_from_info(info)
    shader=_image_shader
    batch=batch_for_shader(shader,'TRI_FAN',{'pos':[(x,y),(x+dw,y),(x+dw,y+dh),(x,y+dh)],
        'texCoord':[(0,0),(1,0),(1,1),(0,1)]})
    shader.bind();shader.uniform_float('mvp',gpu.matrix.get_projection_matrix() @ gpu.matrix.get_model_view_matrix())
    shader.uniform_sampler('image',gpu.texture.from_image(image));batch.draw(shader)


def empty_slot(rect,scale):
    x,y,w,h=rect;color=(.42,.44,.46,1.)
    for t in range(0,int(w),max(1,int(9*scale))):
        for yy in (y,y+h-scale):rounded((x+t,yy,min(4*scale,w-t),scale),color,radius=0)
    for t in range(0,int(h),max(1,int(9*scale))):
        for xx in (x,x+w-scale):rounded((xx,y+t,scale,min(4*scale,h-t)),color,radius=0)
    label('+',rect,24*scale,MUTED,True)
