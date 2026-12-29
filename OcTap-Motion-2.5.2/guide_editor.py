"""Temporary screen-space rig guides; mesh and existing guides change only on commit."""
import math
import json
import bpy
import blf
from mathutils import Quaternion, Vector
from bpy_extras import view3d_utils as view
from . import characters, binding_tools as binding, sidebar_widgets as paint


class OM_OT_GuideEditor(bpy.types.Operator):
    bl_idname = 'octap_motion.mark_joints'
    bl_label = '定位与调整关节'
    bl_options = {'REGISTER', 'UNDO'}

    def invoke(self, context, event):
        try:
            self.selected=list(context.selected_objects);self.active=context.view_layer.objects.active
            self.existing=None
            try:self.sources = list(characters._sources(context))
            except ValueError:
                self.existing=characters.find_guides(context)
                self.sources=[context.scene.objects[name] for name in json.loads(self.existing['source_names'])]
            self.area, self.region = binding._view_window(context)
            self.rv = self.area.spaces.active.region_3d
            self.saved = (self.rv.view_rotation.copy(), self.rv.view_perspective,
                          self.rv.view_location.copy(), self.rv.view_distance)
            self.low, self.high = characters._bbox(self.sources)
            self.center = (self.low.x+self.high.x)/2
            self.points = []; self.joints = {}; self.drag = None; self.symmetry = True
            self.hover = ''; self.buttons = []; self.error = ''; self.screen_points = {}; self.center_pick=False
            if self.existing:
                stored=json.loads(self.existing.get('octap_five_markers','{}'))
                self.points=[Vector(stored[k]) for k in binding.MARKERS] if stored else []
                self.joints={o['octap_joint']:o.matrix_world.translation.copy() for o in self.existing.children if o.get('octap_joint')}
                self.center=self.joints['hips'].x
            self.rv.view_rotation = Quaternion((math.sqrt(.5), math.sqrt(.5), 0, 0))
            self.rv.view_perspective = 'PERSP'
            self.rv.view_location = (self.low+self.high)/2
            self.rv.view_distance = (self.high-self.low).length*1.4
            self.handle = bpy.types.SpaceView3D.draw_handler_add(self._draw_overlay, (), 'WINDOW', 'POST_PIXEL')
            context.window_manager.modal_handler_add(self)
            self.area.tag_redraw()
            return {'RUNNING_MODAL'}
        except (ValueError, RuntimeError) as exc:
            self.report({'ERROR'}, str(exc)); return {'CANCELLED'}

    def finish(self,restore=True):
        bpy.types.SpaceView3D.draw_handler_remove(self.handle, 'WINDOW')
        self.area.header_text_set(None)
        if restore:
            self.rv.view_rotation,self.rv.view_perspective,self.rv.view_location,self.rv.view_distance=self.saved
        self.area.tag_redraw()

    def _draw_overlay(self):
        if bpy.context.area != self.area:return
        import gpu
        gpu.state.blend_set('ALPHA')
        scale=bpy.context.preferences.system.ui_scale
        points=self.joints or {str(i):p for i,p in enumerate(self.points)}
        if not self.joints:
            for i,p in enumerate(self.points):
                if i in (1,2,3):
                    q=view.location_3d_to_region_2d(self.region,self.rv,Vector((2*self.center-p.x,p.y,p.z)))
                    if q:paint.rounded((q.x-4*scale,q.y-4*scale,8*scale,8*scale),(.35,.5,.6,1),radius=4*scale)
        self.screen_points={k:q for k,p in points.items()
                            if (q:=view.location_3d_to_region_2d(self.region,self.rv,p)) is not None}
        if self.joints:
            for _,head,tail,_ in characters._bone_layout():
                if head in self.screen_points and tail in self.screen_points:
                    paint.stroke([self.screen_points[head],self.screen_points[tail]],(.75,.78,.8,1),2*scale)
        for key,q in self.screen_points.items():
            selected=key==self.drag
            color=paint.ORANGE if selected else ((.25,.65,1,1) if key.startswith('left_') else (.9,.45,.4,1))
            paint.rounded((q.x-5*scale,q.y-5*scale,10*scale,10*scale),color,radius=5*scale)
            if self.joints:
                title=('左' if key.startswith('left_') else '右' if key.startswith('right_') else '')+binding.slot_label(key)
                title={'hips':'骨盆','head_top':'头顶','spine':'腰','chest':'胸','neck':'颈','head':'头'}.get(key,title)
            else:title=binding.MARKER_LABELS[int(key)].split('（')[0]
            if self.joints:
                local=key.removeprefix('left_').removeprefix('right_')
                title=('左' if key.startswith('left_') else '右' if key.startswith('right_') else '')+{'forearm':'肘','hand':'腕','shin':'膝','foot':'踝','upper_arm':'肩','thigh':'髋','hand_tip':'指尖','toe':'脚趾','toe_tip':'趾尖','head_top':'头顶'}.get(local,binding.slot_label(local))
                if local not in ('hand','forearm','shin','head','hips') and key not in (self.drag,self.hover):continue
            label_x=q.x+12*scale if not key.startswith('right_') else q.x-80*scale
            paint.label(title,(label_x,q.y+5*scale,80*scale,18*scale),11*scale,color)
        self._draw_controls(scale)
        gpu.state.blend_set('NONE')

    def _draw_controls(self,scale):
        from .viewport_notice import binding_toolbar_rects
        message=f'{len(self.points)+1}/5 · 点击{binding.MARKER_LABELS[len(self.points)]}' if not self.joints else ''
        message=self.error or message
        layout=binding_toolbar_rects(self.area,self.region,self.area.spaces.active,scale,show_hint=bool(message))
        self.buttons=[]
        if layout is None:
            self.area.header_text_set('扩大视图区以显示绑定控制 · Enter 确认 · Esc 取消')
            return
        self.area.header_text_set(None)
        panel,label,rectangles=layout
        paint.rounded(panel,(.06,.075,.085,.96))
        if message:paint.label(message,label,12*scale,center=True)
        controls=[('symmetry','对称：开' if self.symmetry else '对称：关'),('front','正面'),('side','侧面'),('center','调整中线'),('reset','重置'),('cancel','取消'),('confirm','确定绑定')]
        for (key,title),rect in zip(controls,rectangles):
            paint.button(rect,title,scale,enabled=key!='confirm' or bool(self.joints),selected=key=='symmetry' and self.symmetry)
            self.buttons.append((key,rect))

    def commit(self,context):
        if not self.joints:return {'RUNNING_MODAL'}
        guides=self.existing or binding.create_marked_guides(context,self.points,self.sources)
        for obj in guides.children:
            if obj.get('octap_joint') in self.joints:obj.location=self.joints[obj['octap_joint']]
        context.view_layer.update()
        context.scene.octap_motion.status='关节已确认，可生成绑定'
        self.finish(restore=False)
        binding.focus_subject(context,guides)
        return {'FINISHED'}

    def modal(self, context, event):
        x,y=event.mouse_x-self.region.x,event.mouse_y-self.region.y
        if event.type in {'ESC','RIGHTMOUSE'} and event.value=='PRESS':
            self.finish();return {'CANCELLED'}
        if event.type=='RET' and event.value=='PRESS':return self.commit(context)
        if event.type=='BACK_SPACE' and event.value=='PRESS':
            self.joints={}
            if self.points:self.points.pop()
        if event.type in {'LEFTMOUSE','MOUSEMOVE','MIDDLEMOUSE','WHEELUPMOUSE','WHEELDOWNMOUSE'} and self.drag is None:
            from .viewport_notice import content_rect
            left,bottom,right,top=content_rect(self.area,self.region,self.area.spaces.active,context.preferences.system.ui_scale,sidebar_full=True)
            if not (left+2<x<right-2 and bottom<y<top):return {'PASS_THROUGH'}
        if event.type=='LEFTMOUSE' and event.value=='PRESS':
            for key,(bx,by,bw,bh) in self.buttons:
                if bx<=x<=bx+bw and by<=y<=by+bh:
                    if key=='confirm':return self.commit(context)
                    if key=='cancel':self.finish();return {'CANCELLED'}
                    if key=='reset':self.points=[];self.joints={};self.error=''
                    if key=='center':self.center_pick=True;self.error='在模型上点击新的中线位置'
                    if key=='symmetry':
                        self.symmetry=not self.symmetry
                        if self.symmetry:
                            for name,p in list(self.joints.items()):
                                if name.startswith('left_'):self.joints['right_'+name[5:]]=Vector((2*self.center-p.x,p.y,p.z))
                    if key in {'front','side'}:
                        # Keep front while collecting; side is for full-guide depth refinement.
                        if key=='front' or self.joints:
                            self.rv.view_rotation=Quaternion((math.sqrt(.5),math.sqrt(.5),0,0)) if key=='front' else Quaternion((.5,.5,.5,.5))
                            self.rv.view_perspective='ORTHO'
                    self.area.tag_redraw();return {'RUNNING_MODAL'}
            if self.center_pick:
                point=view.region_2d_to_location_3d(self.region,self.rv,(x,y),(self.low+self.high)/2)
                delta=point.x-self.center;self.center=point.x;self.center_pick=False;self.error=''
                for i in (0,4):
                    if i<len(self.points):self.points[i].x=self.center
                for k,p in self.joints.items():
                    if k.startswith('right_') and self.symmetry:p.x+=2*delta
                    elif not k.startswith(('left_','right_')):p.x=self.center
                self.area.tag_redraw();return {'RUNNING_MODAL'}
            near=min(self.screen_points,key=lambda k:(self.screen_points[k]-Vector((x,y))).length,default=None)
            if near is not None and (self.screen_points[near]-Vector((x,y))).length<16:
                self.drag=near
            elif not self.joints and 0<x<self.region.width and 0<y<self.region.height:
                origin=view.region_2d_to_origin_3d(self.region,self.rv,(x,y));direction=view.region_2d_to_vector_3d(self.region,self.rv,(x,y))
                point=binding.raycast_surface_midpoint(context,self.sources,origin,direction)
                if point is None:self.error='未点到模型，请重新点击'
                else:
                    self.error=''
                    if len(self.points) in (0,4):point.x=self.center
                    self.points.append(point)
                    if len(self.points)==5:
                        try:self.joints={k:Vector(v) for k,v in binding.marked_layout(self.points,self.low,self.high,self.sources).items()}
                        except ValueError as exc:self.points.pop();self.error=str(exc)
        if event.type=='MOUSEMOVE':
            near=min(self.screen_points,key=lambda k:(self.screen_points[k]-Vector((x,y))).length,default=None)
            self.hover=near if near and (self.screen_points[near]-Vector((x,y))).length<18 else ''
        if event.type=='MOUSEMOVE' and self.drag is not None:
            points=self.joints if self.joints else {str(i):p for i,p in enumerate(self.points)}
            old=points[self.drag]
            point=view.region_2d_to_location_3d(self.region,self.rv,(x,y),old)
            if self.joints:
                key=self.drag
                if not key.startswith(('left_','right_')) and self.symmetry:point.x=self.center
                self.joints[key]=point
                if self.symmetry and key.startswith(('left_','right_')):
                    other=('right_' if key.startswith('left_') else 'left_')+key.split('_',1)[1]
                    self.joints[other]=Vector((2*self.center-point.x,point.y,point.z))
            else:
                if int(self.drag) in (0,4):point.x=self.center
                self.points[int(self.drag)]=point
        if event.type=='LEFTMOUSE' and event.value=='RELEASE':self.drag=None
        self.area.tag_redraw()
        if event.type in {'MIDDLEMOUSE','WHEELUPMOUSE','WHEELDOWNMOUSE'}:return {'PASS_THROUGH'}
        return {'RUNNING_MODAL'}
