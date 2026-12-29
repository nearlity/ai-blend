"""Native drawing and hit regions for the vertical pose palette."""
from pathlib import Path
import math
import gpu
import numpy as np
from mathutils import Vector
from gpu_extras.batch import batch_for_shader
from . import sidebar_widgets as ui, preview_images

WIDTH,HEIGHT=600,702
CARD=(.141,.149,.153,1)
EDGE=(.247,.263,.275,1)
MAP=(.161,.173,.180,1)
TEXT=(.89,.90,.91,1)
MUTED=(.68,.70,.71,1)
SILVER=(.84,.87,.85,1)
FINGERS={'thumb':'拇指','index':'食指','middle':'中指','ring':'无名指','pinky':'小指'}
CHAINS={'thumb':[(15,16),(23,6),(30,-3),(36,-9)],'index':[(12,-8),(14,-25),(15,-37),(16,-47)],
        'middle':[(3,-10),(2,-29),(1,-43),(0,-55)],'ring':[(-6,-8),(-9,-25),(-11,-37),(-13,-46)],
        'pinky':[(-14,-3),(-19,-15),(-22,-23),(-26,-30)]}
TITLE={'hips':'骨盆','spine':'腰','chest':'胸','upper_chest':'上胸','neck':'颈','head':'头','thigh':'髋',
       'shin':'膝','foot':'脚踝','toe':'脚趾','shoulder':'肩带','upper_arm':'肩','forearm':'肘','hand':'手腕',
       'move':'整体位移','turn':'绕根旋转'}


def joint_title(key):
    for prefix,label in [('left_','左'),('right_','右')]:
        if key.startswith(prefix):return label+TITLE.get(key[len(prefix):],key[len(prefix):])
    return TITLE.get(key,key)


ICON_MOVE=[[(12,2),(12,22)],[(2,12),(22,12)],[(8.5,5.5),(12,2),(15.5,5.5)],[(8.5,18.5),(12,22),(15.5,18.5)],[(5.5,8.5),(2,12),(5.5,15.5)],[(18.5,8.5),(22,12),(18.5,15.5)]]
ICON_TURN=[[(12+7.5*math.cos(t*.13),12+7.5*math.sin(t*.13)) for t in range(-18,25)],[(3,5),(3,10),(8,10)],[(12+1.8*math.cos(t*math.tau/14),12+1.8*math.sin(t*math.tau/14)) for t in range(15)]]
ICON_HAND=[[(4,13),(2.8,10.5),(3,9),(4.4,9),(7,12),(6.5,5),(7.5,4),(8.6,5),(9.5,10),(9.5,3),(10.7,2),(12,3),(12.4,10),(13,3.5),(14,3),(15,4),(15,10),(16,6),(17.5,5.5),(19,7),(18.3,15),(16.8,19),(15,21),(9,21),(6.5,18),(4,13)]]
ICON_BODY=[[(12+2.6*math.cos(t*math.tau/16),5+2.6*math.sin(t*math.tau/16)) for t in range(17)],[(4,10),(12,9),(20,10)],[(12,9),(12,14),(8,22)],[(12,14),(16,22)]]
ICON_CLOSE=[[(5,5),(19,19)],[(19,5),(5,19)]]
ICON_KEY=[[(12,3),(21,12),(12,21),(3,12),(12,3)]]


class Grid:
    """Size the diagram and inspector separately in Blender UI units."""
    def __init__(self, width, height, ui_scale):
        self.width=410 * .95
        # The caller supplies the clear rectangle above the asset shelf.
        inspector_height = 479
        min_map_height = 226
        preferred = 1.20 * 1.15 * max(.58, .8*ui_scale)
        self.unit = max(.001, min(preferred, (width-8)/self.width,
                                  (height-8)/(inspector_height + min_map_height)))
        available = (height-8)/self.unit
        self.map_w=self.width-24
        self.map_h=min(349,max(min_map_height,available-inspector_height))
        self.info_w=self.map_w
        self.height=self.map_h+inspector_height
        self.stacked=True
        self.left=min(8*self.unit,max(4,width-self.width*self.unit-4))
        self.bottom=max(4,height-4-self.height*self.unit)

    def rect(self,x,y,w,h):
        if h>=690:
            return x,y,self.width-(600-w),self.height-(702-h)
        if y<83:
            if w>300:return x,y,self.width-(600-w),h
            if x>390:return self.width+x-600,y,w,h
            return x,y,w,h
        if y>=626:
            left=self.width+x-600 if x>=390 else x
            return left,self.height+y-702,self.width-(600-w) if w>300 else w,h
        if x<390:
            if y<=85 and w>=370:return x,y,self.map_w-(376-w),self.map_h-(532-h)
            if x>=310 or (x>=240 and y>570):return self.width+x-400,(83+self.map_h+y-615) if y>570 else y,w,h
            return x,y,w,h
        # The inspector sits below the diagram. All numeric fields, slider
        # tracks and their input hit rectangles use this same transformation.
        return (12+(x-401)*self.info_w/187,83+self.map_h+8+(y-85),
                w*self.info_w/187,h)

    def art(self, x, y):
        zoom = min(self.map_w/376, self.map_h/532)
        return (12+self.map_w/2+(x-200)*zoom,83+self.map_h/2+(y-349)*zoom)


class Canvas:
    def __init__(self,board):
        self.b=board
        self.scale=board.scale
        self.art_mode=False

    def rect(self,x,y,w,h):
        if self.art_mode:
            x0,y0=self.b.grid.art(x,y)
            x1,y1=self.b.grid.art(x+w,y+h)
            x,y,w,h=x0,y0,x1-x0,y1-y0
        else:x,y,w,h=self.b.grid.rect(x,y,w,h)
        return self.b.screen_rect(x,y,w,h)

    def fill(self,x,y,w,h,color,r=0):
        ui.rounded(self.rect(x,y,w,h),color,radius=r*self.scale)

    def label(self,label,x,y,w,h,size=12,color=TEXT,align='left'):
        rect=self.rect(x,y,w,h)
        if align=='right':
            import blf
            blf.size(0,size*self.scale)
            length=blf.dimensions(0,label)[0]
            rect=(rect[0]+max(0,rect[2]-length-1),rect[1],min(rect[2],length+2),rect[3])
        ui.label(label,rect,size*self.scale,color,center=align=='center')

    def hit(self,key,x,y,w,h):
        self.b.buttons[key]=self.rect(x,y,w,h)

    def button(self,key,label,x,y,w,h,picked=False,primary=False,plain=False):
        self.hit(key,x,y,w,h)
        if not plain:
            hover = key == self.b.hover
            self.fill(x,y,w,h,ui.ORANGE if primary or picked else EDGE,5)
            if not primary:
                normal=(.245,.26,.27,1) if hover else ui.CONTROL
                self.fill(x+1,y+1,w-2,h-2,ui.PICKED if picked else normal,4)
        self.label(label,x+2,y,w-4,h,12,(.10,.09,.06,1) if primary else ui.ORANGE if picked else TEXT,'center')

    def icon_button(self,key,x,y,w,h,paths,size=18,text='',picked=False,plain=False):
        self.button(key,'',x,y,w,h,picked,plain=plain)
        a,b,width,height=self.b.buttons[key]
        unit=self.scale
        side=min(size*unit,height-4*unit,width-4*unit)
        left=a+5*unit if text else a+(width-side)/2
        top=b+(height+side)/2
        color=ui.ORANGE if picked else TEXT
        for path in paths:
            ui.stroke([(left+u*side/24,top-v*side/24) for u,v in path],color,max(1.,1.7*side/24))
        if text:ui.label(text,(left+side+3*unit,b,width-side-9*unit,height),12*unit,color,True)

    def check(self,key,label,x,y,w,checked):
        self.hit(key,x,y,w,23)
        left,bottom,width,height=self.b.buttons[key]
        unit=self.scale
        side=14*unit
        by=bottom+(height-side)/2
        ui.rounded((left,by,side,side),ui.ORANGE if checked else (.46,.48,.49,1),radius=3*unit)
        if checked:
            ui.stroke([(left+dx*unit,by+dy*unit) for dx,dy in ((3,7),(6,4),(11,11))],(.18,.15,.11,1),max(1,2*unit))
        else:
            ui.rounded((left+unit,by+unit,side-2*unit,side-2*unit),CARD,radius=2*unit)
        ui.label(label,(left+20*unit,bottom,width-20*unit,height),12*unit,TEXT)

    def line(self,points,color,width=1):
        ui.stroke([self.rect(x,y,0,0)[:2] for x,y in points],color,max(1,width*self.scale))

    def dot(self,x,y,active=False,radius=6,*,joint=False,hover=False):
        px,py=self.rect(x,y,0,0)[:2]
        def disk(r,color):
            r*=self.scale
            ui.rounded((px-r,py-r,2*r,2*r),color,radius=r)
        if joint:
            if active or hover:
                disk(8 if active else 6,ui.ORANGE)
                disk(6.2 if active else 4.8,MAP)
                disk(4.2 if active else 3.1,ui.ORANGE)
            else:
                disk(3.8,(.10,.15,.18,1))
                disk(2.5,(.91,.96,1.,1))
            return
        if active:
            disk(11.5,ui.ORANGE);disk(9.,MAP);disk(6.8,ui.ORANGE)
        else:
            disk(radius+.9,(.17,.19,.20,1));disk(radius-.4,SILVER)

    def polygon(self,points,color):
        shader=gpu.shader.from_builtin('UNIFORM_COLOR')
        xy=[self.rect(*p,0,0)[:2] for p in points]
        center=tuple(sum(p[k] for p in xy)/len(xy) for k in (0,1))
        batch=batch_for_shader(shader,'TRIS',{'pos':[center,*xy]},indices=[(0,i+1,(i+1)%len(xy)+1) for i in range(len(xy))])
        shader.bind();shader.uniform_float('color',color);batch.draw(shader)


def hand_map(c,b):
    b.hand_hits={}
    for side,cx,cy,sign in [('right',125,248,1),('left',267,479,-1)]:
        if not any(key.startswith(side+'_') for key in b.s.fingers):continue
        def point(x,y):return (cx+x*sign*2.15,cy+y*2.15)
        c.label('右手' if side=='right' else '左手',cx-62,cy-137,80,22,15,ui.ORANGE if b.side==side else MUTED)
        palm=[(-16,-5),(-13,-9),(-6,-12),(9,-11),(14,-9),(18,0),(23,8),(22,16),(18,23),(12,33),(10,43),(5,45),(-10,43),(-11,32),(-16,24),(-19,14),(-19,4)]
        outline=[point(*p) for p in palm]
        c.polygon(outline,(.63,.68,.69,1));c.line(outline+[outline[0]],(.38,.43,.44,1),1.3)
        for stroke in [[(-12,4),(-6,6),(1,7)],[(16,1),(11,6),(8,12),(6,18)],[(-9,32),(0,35),(11,32)]]:
            c.line([point(*p) for p in stroke],(.39,.46,.47,1),1)
        for finger,chain in CHAINS.items():
            if not any(k.startswith(side+'_'+finger+'_') for k in b.s.fingers):continue
            percent=b.hand_amount(side,finger)/100
            line=[]
            for i,(x,y) in enumerate(chain):
                line.append(point(x,(y-chain[0][1])*(1-percent*.70)+chain[0][1]+percent*i*i*.5))
            for width,color in ((13,(.36,.43,.44,1)),(9,(.71,.76,.76,1))):
                c.line(line,color,width)
                for x,y in line:c.fill(x-width/2,y-width/2,width,width,color,width/2)
            x,y=line[1];b.hand_hits[(side,finger)]=(x,y)
            c.dot(x,y,b.side==side and b.finger==finger,5)
        x,y=point(0,20);b.hand_hits[(side,'all')]=(x,y)
        c.dot(x,y,b.side==side and b.finger=='all',6)


def restore_options(c, b, button_y):
    x, top, width = 454, button_y-83, 126
    c.fill(x+1,top+3,width,80,(.075,.08,.085,1),7)
    c.fill(x,top,width,78,(.43,.45,.47,1),7)
    c.fill(x+1,top+1,width-2,76,(.19,.205,.215,1),6)
    c.fill(x+5,top+39,width-10,1,(.32,.34,.35,1))
    for key, label, paths, y, enabled in (
            ('restore','恢复本帧动作姿态',ICON_TURN,top+4,bool(b.s.body_action())),
            ('rest','恢复默认站姿',ICON_BODY,top+42,True)):
        name = key if enabled else 'restore_disabled'
        c.hit(name,x+3,y,width-6,32)
        hovered = enabled and b.hover == key
        if hovered:
            c.fill(x+3,y,width-6,32,ui.PICKED,4)
        color = ui.ORANGE if hovered else TEXT if enabled else MUTED
        left,bottom,_,height = b.buttons[name]
        size = 16*b.scale
        icon_x,icon_top = left+7*b.scale,bottom+(height+size)/2
        for path in paths:
            ui.stroke([(icon_x+u*size/24,icon_top-v*size/24) for u,v in path],color,1.6*b.scale)
        c.label(label,x+21,y,width-27,32,13,color)


def draw(board,context):
    b=board;c=Canvas(b)
    b.buttons={};b.hand_hits={}
    if b.selected in b.s.names:
        from bpy_extras.view3d_utils import location_3d_to_region_2d
        bone=b.rig.pose.bones[b.s.names[b.selected]]
        point=Vector(b.front.marker(b.selected,np.asarray(bone.matrix)))
        pos=location_3d_to_region_2d(b.region,b.area.spaces.active.region_3d,b.rig.matrix_world@point)
        if pos is not None:
            ui.stroke([(pos.x+9*b.scale*math.cos(i*math.tau/32),pos.y+9*b.scale*math.sin(i*math.tau/32)) for i in range(33)],ui.ORANGE,max(1,2*b.scale))
    c.fill(1,3,598,699,(.076,.082,.085,1),13)
    c.fill(0,0,600,700,EDGE,13);c.fill(1,1,598,698,CARD,12)
    preview_images._paths[-24]=str(Path(__file__).with_name('motion-logo.png'))
    preview_images.paint(-24,c.rect(13,10,20,20))
    c.label('骨骼调节',42,3,148,34,15)
    for x in (553,557):
        for y in (17,21,25):c.fill(x,y,1.6,1.6,MUTED,1)
    c.icon_button('close',565,6,23,28,ICON_CLOSE,14,plain=True)
    c.fill(0,40,600,1,EDGE)
    role_w=min(245,b.grid.width-172,max(118,len(b.role_label())*12+30))
    from . import previs_action_ik, previs_waist
    convertible=previs_action_ik.supported(b.s)
    converted=convertible and previs_action_ik.active(b.s)
    if convertible:role_w=min(role_w,137)
    c.button('cycle','',13,49,role_w,26)
    c.label(b.role_label(),20,49,role_w-28,26,12)
    ui.chevron(c.rect(13+role_w-18,56,11,10),'DOWN',TEXT,b.scale)
    c.label('骨骼模式',450,49,61,26,11,MUTED,'right')
    if converted:
        c.label('原生 IK',521,49,68,26,12,ui.ORANGE,'center')
    else:
        c.button('fk','FK',518,50,35,24,not b.ik);c.button('ik','IK',557,50,31,24,b.ik)
        if convertible:c.button('convert_ik','动作转 IK',156,49,77,26)
    c.fill(12,83,376,532,EDGE,7)
    ui.rounded(c.rect(13,84,374,530),(.145,.157,.164,1),(.192,.204,.211,1),radius=6*b.scale)
    if b.page=='BODY':
        key=(b.rig.as_pointer(),context.scene.frame_current,context.scene.frame_subframe,b.x,b.y,b.scale)
        if b.cache!=key:
            b.tris=b.front.batch(b,(context.scene.frame_current,context.scene.frame_subframe));b.cache=key
        if b.tris:
            shader,batch=b.tris
            old_depth=gpu.state.depth_test_get()
            try:
                gpu.state.depth_test_set('NONE');shader.bind();batch.draw(shader)
            finally:gpu.state.depth_test_set(old_depth)
        c.art_mode=True
        for a,d in b.leaders:c.line([(a[0],HEIGHT-a[1]),(d[0],HEIGHT-d[1])],MUTED,.8)
        for name,(x,y) in b.points.items():
            c.dot(x,HEIGHT-y,name==b.selected,joint=b.front.anatomical,hover=b.hover=='@'+name)
        c.art_mode=False
        if b.s.fingers:c.icon_button('hands',20,92,58,25,ICON_HAND,17,'手部')
        c.icon_button('move',319,579,29,28,ICON_MOVE,picked=b.selected=='move')
        c.icon_button('turn',352,579,29,28,ICON_TURN,picked=b.selected=='turn')
        if b.root_changed():c.button('root_reset','重置整体',252,579,63,27)
        title = joint_title(b.selected)
        if b.rig.get('octap_previs_character_family') == 'BLOCK':
            side, _, segment = b.selected.partition('_')
            if segment in ('upper_arm', 'forearm', 'thigh', 'shin'):
                title = ('左' if side == 'left' else '右') + {
                    'upper_arm':'大臂', 'forearm':'小臂', 'thigh':'大腿', 'shin':'小腿'
                }[segment]
            else:
                title = {'hips':'裆部（骨盆）', 'spine':'腰部'}.get(b.selected, title)
        c.label(title+(' IK' if b.ik_target() else ''),401,85,185,32,18)
        global_item=b.selected in ('move','turn')
        if not global_item and not b.ik_target():
            for mode,name,x,w in [('FREE','万向',401,38),('BEND','弯曲',443,38),('TWIST','骨轴扭转',485,61)]:
                c.button(mode,name,x,121,w,24,b.axis==mode)
            if b.selected=='spine' and previs_waist.supported(b.rig,b.s.names):
                c.button('HEIGHT','升降',550,121,35,24,b.axis=='HEIGHT')
        y=118 if global_item else 155
        step=45
        position=b.is_position()
        c.label('世界位移' if b.selected=='move' else '本地旋转' if b.selected=='turn' else '目标位置增量' if position else '人物轴旋转增量',401,y,180,22,11,MUTED)
        labels=('X','Y','Z') if position or global_item else ('X 俯仰','Y 侧弯','Z 转向')
        values=b.display_values()
        for i,label in enumerate(labels):
            top=y+25+i*step;key='axis'+str(i);slider='slider'+str(i)
            writable=b.selected!='move' or i!=2
            field=526;field_w=62
            c.label(label,401,top,field-407,23,12,TEXT if writable else MUTED)
            editing=b.numeric is not None and b.input_axis==i
            c.fill(field,top,field_w,23,ui.ORANGE if editing else EDGE if b.hover==key else ui.CONTROL,5)
            if editing or b.hover==key:c.fill(field+1,top+1,field_w-2,21,ui.CONTROL,4)
            display=b.numeric if editing else (f'{values[i]:.2f}'.rstrip('0').rstrip('.') if abs(values[i])>=.005 else '0')
            unit='cm' if position else '°'
            unit_w=12 if position else 7
            c.label(display,field+4,top,field_w-unit_w-10,23,12,TEXT,'right')
            c.label(unit,field+field_w-4-unit_w,top,unit_w,23,11,MUTED,'right')
            soft=b.axis_range(i,values[i])
            factor=max(0.,min(1.,.5+values[i]/(2*soft)))
            track=top+31
            track_x=404;track_w=184
            px,py,pw,ph=c.rect(track_x,track,track_w,3)
            ui.rounded((px,py,pw,ph),ui.TRACK,radius=ph/2)
            pos=px+pw*factor;middle=px+pw*.5
            if writable and abs(pos-middle)>1:
                ui.rounded((min(pos,middle),py,abs(pos-middle),ph),ui.ORANGE,radius=ph/2)
            radius=(5.8 if b.hover==slider else 5.)*b.scale
            ui.rounded((pos-radius,py+ph/2-radius,2*radius,2*radius),ui.ORANGE if writable else MUTED,radius=radius)
            if writable:
                c.hit(key,field,top,field_w,23)
                c.hit(slider,track_x,track-5,track_w,13)
        sep=y+25+3*step;c.fill(401,sep,187,1,EDGE)
        if not global_item:c.check('mirror','镜像调节',401,sep+9,114,b.mirror)
        reset_y=sep+15 if global_item else sep+41
        c.button('single',{'move':'重置位移','turn':'重置旋转'}.get(b.selected,'重置当前关节'),401,reset_y,88,27)
        if not global_item:
            c.button('reset_menu','',494,reset_y,86,27,b.restore_menu)
            color = ui.ORANGE if b.restore_menu else TEXT
            c.label('恢复姿态',498,reset_y,62,27,12,color,'center')
            c.fill(562,reset_y+5,.65,17,EDGE)
            ui.chevron(c.rect(568,reset_y+8,6,11),'UP' if b.restore_menu else 'DOWN',color,1.6*b.scale)
    else:
        c.art_mode=True;hand_map(c,b);c.art_mode=False
        if not b.drag:b.amount=b.hand_amount(b.side,b.finger)
        c.icon_button('body',319,92,61,25,ICON_BODY,17,'全身')
        name=('左手' if b.side=='left' else '右手')+(' · '+FINGERS[b.finger] if b.finger in FINGERS else '')
        c.label(name,401,85,184,34,18)
        c.label('整手握合' if b.finger=='all' else '弯曲程度',401,134,120,23)
        c.label(f'{b.amount:.0f}%',532,134,55,23,13,ui.ORANGE,'right')
        c.fill(401,165,187,7,(.32,.33,.34,1),3)
        c.fill(401,165,187*b.amount/100,7,ui.ORANGE,3)
        c.fill(394+b.amount*1.87,161,15,15,ui.ORANGE,7.5)
        c.hit('curl',396,153,195,32);c.label('张开',401,179,60,22,11,MUTED)
        c.label('握拳',540,179,47,22,11,MUTED,'right')
        c.fill(401,215,187,1,EDGE);c.check('mirror','镜像调节',401,225,170,b.mirror)
    c.fill(12,626,576,1,EDGE)
    c.check('auto','自动关键帧',13,631,132,b.auto)
    timeline=context.scene.tool_settings.use_keyframe_insert_auto
    state='时间轴已开' if timeline else '浮窗与视口 G/R 已开' if b.auto else '跟随时间轴 · 已关'
    c.label(state,405,630,182,24,11,ui.ORANGE if timeline or b.auto else MUTED,'right')
    c.fill(0,657,600,1,EDGE)
    c.label(f'第 {context.scene.frame_current} 帧',13,662,122,32,11,MUTED)
    c.icon_button('key',121,668,27,25,ICON_KEY,15,plain=True)
    c.button('cancel','取消',442,665,57,29)
    c.button('apply','应用姿态',505,665,83,29,primary=True)
    if b.restore_menu and b.page=='BODY' and not global_item:
        restore_options(c,b,reset_y)
    if b.chooser is not None:
        rigs=b.choices(context);b.chooser=min(b.chooser,max(0,(len(rigs)-1)//12))
        visible=rigs[b.chooser*12:b.chooser*12+12];height=31*len(visible)+38
        c.fill(13,78,245,height,EDGE,7);c.fill(14,79,243,height-2,CARD,6)
        for i,rig in enumerate(visible):c.button('actor:'+rig.name,rig.name,18,82+31*i,232,28,rig==b.rig)
        if b.chooser:c.button('previous','上一页',18,78+height-30,73,25)
        if (b.chooser+1)*12<len(rigs):c.button('next','下一页',174,78+height-30,76,25)
