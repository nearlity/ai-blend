"""Local sidebar drawing primitives; Blender's global theme is never changed."""
import math
import blf
import gpu
from gpu_extras.batch import batch_for_shader

# OcTap Image3D 0.25.1 shared visual values, kept local to this add-on.
ORANGE = (239/255, 180/255, 62/255, 1.)
TEXT = (.910, .910, .925, 1.)
MUTED = (147/255, 150/255, 153/255, 1.)
CARD = (37/255, 39/255, 41/255, 1.)
PANEL = (.169, .180, .188, 1.)
EDGE = (.239, .251, .263, 1.)
CONTROL = (.208, .227, .243, 1.)
TRACK = (67/255, 73/255, 77/255, 1.)
PICKED = tuple(c*.24+b*.76/255 for c,b in zip(ORANGE[:3],(37,40,43)))+(1.,)


def rounded(rect, bottom, top=None, radius=6):
    x, y, w, h = rect
    if w<=0 or h<=0:return
    radius = max(0,min(radius, w / 2, h / 2))
    steps=max(6,min(20,math.ceil(radius)))
    def ring(pad):
        r=radius+pad
        points=[]
        for cx,cy,start in ((x+w-radius,y+radius,-90),(x+w-radius,y+h-radius,0),
                             (x+radius,y+h-radius,90),(x+radius,y+radius,180)):
            points.extend((cx+r*math.cos(math.radians(start+i*90/steps)),
                           cy+r*math.sin(math.radians(start+i*90/steps))) for i in range(steps+1))
        return points
    inner=ring(0);outer=ring(.65);count=len(inner)
    points=[(x+w/2,y+h/2)]+inner+outer
    top = top or bottom
    colors = [tuple(bottom[j]+(top[j]-bottom[j])*min(1,max(0,(py-y)/h)) for j in range(4)) for _,py in points]
    for i in range(1+count,len(colors)):colors[i]=colors[i][:3]+(0.,)
    triangles=[]
    for i in range(count):
        a,b=1+i,1+(i+1)%count
        triangles.extend(((0,a,b),(a,a+count,b+count),(a,b+count,b)))
    shader = gpu.shader.from_builtin('SMOOTH_COLOR')
    batch = batch_for_shader(shader, 'TRIS', {'pos':points,'color':colors},
                            indices=triangles)
    # BLF drawing can change blending between controls. Restore it for each
    # antialiased fill, otherwise transparent fringe pixels show as a hard rim.
    previous=gpu.state.blend_get()
    try:
        gpu.state.blend_set('ALPHA')
        shader.bind(); batch.draw(shader)
    finally:gpu.state.blend_set(previous)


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


def button(rect, text, scale, *, selected=False, primary=False, hover=False, pressed=False, enabled=True, dropdown=False, icon_name=None):
    x,y,w,h=rect
    fill=ORANGE if primary and enabled else PICKED if selected and enabled else CONTROL
    if hover and enabled:fill=tuple(min(1,c+.045) for c in fill[:3])+(1.,)
    if pressed and enabled:fill=tuple(c*.86 for c in fill[:3])+(1.,)
    rounded(rect,fill,radius=8*scale)
    if selected and not primary and enabled:
        rounded(rect,ORANGE,radius=8*scale)
        rounded((x+scale,y+scale,w-2*scale,h-2*scale),fill,radius=7*scale)
    color=(.10,.085,.045,1.) if primary and enabled else ORANGE if selected and enabled else TEXT if enabled else MUTED
    if icon_name and not text:
        icon(icon_name,(x+(w-9*scale)/2,y+(h-9*scale)/2,9*scale,9*scale),color,scale)
    else:
        pad=(3 if w<80*scale else 7)*scale
        label(text,(x+pad,y,max(0,w-((21*scale+pad) if dropdown else 2*pad)),h),12*scale,color,True)
        if dropdown:chevron((x+w-17*scale,y+(h-8*scale)/2,8*scale,8*scale),'DOWN',color,scale)


def navigation(rect,text,scale,selected=False,hover=False):
    if selected:rounded(rect,TEXT,radius=rect[3]/2)
    elif hover:rounded(rect,(.26,.28,.29,1),radius=rect[3]/2)
    label(text,rect,12*scale,CARD if selected else TEXT if hover else MUTED,True)


def directory_field(rect,path,scale,*,hover=False):
    from pathlib import Path
    x,y,w,h=rect
    button(rect,'',scale,hover=hover)
    space=max(0,w-36*scale)
    blf.size(0,12*scale)
    if blf.dimensions(0,path)[0]>space:
        root=Path(path).anchor
        tail=path[len(root):]
        while tail and blf.dimensions(0,root+'…'+tail)[0]>space:
            tail=tail[1:]
        path=root+'…'+tail
    label(path,(x+7*scale,y,space,h),12*scale)
    icon('FILE_FOLDER',(x+w-21*scale,y+(h-14*scale)/2,14*scale,14*scale),TEXT,scale)


def stroke(points,color,width):
    vertices=[];indices=[]
    for a,b in zip(points,points[1:]):
        dx,dy=b[0]-a[0],b[1]-a[1];length=math.hypot(dx,dy)
        if not length:continue
        nx,ny=-dy/length*width/2,dx/length*width/2;i=len(vertices)
        vertices.extend(((a[0]+nx,a[1]+ny),(a[0]-nx,a[1]-ny),(b[0]-nx,b[1]-ny),(b[0]+nx,b[1]+ny)))
        indices.extend(((i,i+1,i+2),(i,i+2,i+3)))
    if not vertices:return
    shader=gpu.shader.from_builtin('UNIFORM_COLOR')
    batch=batch_for_shader(shader,'TRIS',{'pos':vertices},indices=indices)
    shader.bind();shader.uniform_float('color',color);batch.draw(shader)


def chevron(rect,direction,color,scale):
    x,y,w,h=rect
    points={'DOWN':((0,.7),(.5,.25),(1,.7)),'UP':((0,.3),(.5,.75),(1,.3)),
            'RIGHT':((.3,1),(.75,.5),(.3,0)),'LEFT':((.7,1),(.25,.5),(.7,0))}[direction]
    stroke([(x+a*w,y+b*h) for a,b in points],color,1.*scale)


def check_control(rect,text,scale,*,selected=False,hover=False,pressed=False,enabled=True):
    x,y,w,h=rect;color=TEXT if enabled else MUTED
    if (hover or pressed) and enabled:rounded(rect,(.15,.165,.18,1),radius=4*scale)
    size=13*scale;bx=x+8*scale;by=y+(h-size)/2
    edge=ORANGE if selected and enabled else (.36,.39,.42,1)
    rounded((bx,by,size,size),edge,radius=2.5*scale)
    if selected:
        stroke([(bx+3*scale,by+6.5*scale),(bx+5.5*scale,by+4*scale),(bx+10.5*scale,by+9.5*scale)],
               (.12,.13,.14,1) if enabled else (.7,.72,.74,1),1.7*scale)
    else:rounded((bx+scale,by+scale,size-2*scale,size-2*scale),(.09,.10,.11,1),radius=1.5*scale)
    label(text,(x+29*scale,y,max(0,w-35*scale),h),12*scale,color)


def switch_control(rect,text,scale,*,selected=False,hover=False,pressed=False,enabled=True):
    x,y,w,h=rect
    if (hover or pressed) and enabled:rounded(rect,(.15,.165,.18,1),radius=4*scale)
    label(text,(x+7*scale,y,w-49*scale,h),12*scale,TEXT if enabled else MUTED)
    sw,sh=30*scale,16*scale;bx=x+w-sw-6*scale;by=y+(h-sh)/2
    rounded((bx,by,sw,sh),ORANGE if selected and enabled else TRACK,radius=sh/2)
    size=12*scale;cx=bx+(sw-size-2*scale if selected else 2*scale)
    rounded((cx,by+2*scale,size,size),TEXT if enabled else MUTED,radius=size/2)


def disclosure(rect,text,scale,*,selected=False,hover=False,pressed=False,enabled=True):
    x,y,w,h=rect
    rounded(rect,EDGE,radius=10*scale)
    rounded((x+scale,y+scale,w-2*scale,h-2*scale),CONTROL if hover and enabled else PANEL,radius=9*scale)
    color=TEXT if enabled else MUTED
    chevron((x+w-18*scale,y+(h-8*scale)/2,8*scale,8*scale),'UP' if selected else 'DOWN',
            color,scale)
    label(text,(x+12*scale,y,max(0,w-37*scale),h),12*scale,color)


def icon(name,rect,color,scale):
    x,y,w,h=rect
    directions={'TRIA_UP':'UP','TRIA_DOWN':'DOWN','DOWNARROW_HLT':'DOWN','TRIA_RIGHT':'RIGHT','TRIA_LEFT':'LEFT'}
    if name in directions:return chevron(rect,directions[name],color,scale)
    def line(points):stroke([(x+a*w,y+b*h) for a,b in points],color,1.5*scale)
    if name in ('ADD','REMOVE'):
        line(((.15,.5),(.85,.5)))
        if name=='ADD':line(((.5,.15),(.5,.85)))
    elif name in ('X','CANCEL'):
        line(((.2,.2),(.8,.8)));line(((.2,.8),(.8,.2)))
    elif name=='CHECKMARK':line(((.1,.5),(.4,.2),(.9,.8)))
    elif name in ('FILE_REFRESH','LOOP_BACK'):
        points=[(.5+.35*math.cos(t),.5+.35*math.sin(t)) for t in [i*math.pi/12 for i in range(21)]]
        line(points);line(((.66,.19),(.66,.02),(.83,.02)))
    elif name in ('SOLO_ON','SOLO_OFF'):
        points=[(.5+(.45 if i%2==0 else .2)*math.cos(math.pi/2+i*math.pi/5),
                 .5+(.45 if i%2==0 else .2)*math.sin(math.pi/2+i*math.pi/5)) for i in range(11)]
        line(points)
    elif name=='FILE_FOLDER':line(((.08,.18),(.08,.8),(.4,.8),(.52,.65),(.92,.65),(.92,.18),(.08,.18)))
    elif name=='COPYDOWN':
        line(((.25,.7),(.25,.08),(.9,.08),(.9,.7),(.25,.7)))
        line(((.08,.3),(.08,.9),(.7,.9)))
    elif name=='PIVOT_CURSOR':
        line(((.25,.25),(.25,.75),(.75,.75),(.75,.25),(.25,.25)))
        line(((.5,0),(.5,1)));line(((0,.5),(1,.5)))
    elif name=='PREFERENCES':
        outline=[]
        for i in range(33):
            angle=i*math.pi/16;radius=(.35,.46,.46,.35)[i%4]
            outline.append((.5+radius*math.cos(angle),.5+radius*math.sin(angle)))
        line(outline)
        line([(.5+.15*math.cos(i*math.pi/12),.5+.15*math.sin(i*math.pi/12)) for i in range(25)])
    elif name=='PLAY':line(((.25,.15),(.85,.5),(.25,.85),(.25,.15)))
    elif name=='IMAGE_DATA':
        line(((.08,.08),(.08,.92),(.92,.92),(.92,.08),(.08,.08)))
        line(((.08,.22),(.36,.52),(.53,.34),(.7,.58),(.92,.35)))
        line([(.68+.08*math.cos(i*math.pi/8),.75+.08*math.sin(i*math.pi/8)) for i in range(17)])
    else:line(((.2,.25),(.8,.25)));line(((.2,.5),(.8,.5)));line(((.2,.75),(.8,.75)))

