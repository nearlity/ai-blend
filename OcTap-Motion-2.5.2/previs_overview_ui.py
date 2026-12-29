"""Shot cards and 3D badges follow the native Blender timeline."""
import bpy
from bpy_extras.view3d_utils import location_3d_to_region_2d
from mathutils import Vector
from . import sidebar_widgets as ui

ACCENT=(.96,.75,.39,1.)
ACTIVE=(.27,.21,.14,1.)

def sidebar_width(width,unit):
    return min(330*unit,max(175*unit,width*.27),width*.42)

class OM_OT_OverviewControls(bpy.types.Operator):
    bl_idname='octap_motion.overview_controls'
    bl_label='镜头总览'
    bl_options={'INTERNAL'}

    def invoke(self,context,event):
        self.area=context.area
        self.region=next(r for r in self.area.regions if r.type=='WINDOW')
        self.gallery=context.scene
        self.token=self.gallery.as_pointer()
        from .previs_overview import current_index
        self.last_index=current_index(self.gallery)
        self.timer=context.window_manager.event_timer_add(.16,window=context.window)
        self.buttons={}
        self.handle=bpy.types.SpaceView3D.draw_handler_add(self.paint,(), 'WINDOW','POST_PIXEL')
        context.window_manager.modal_handler_add(self)
        return {'RUNNING_MODAL'}

    def paint(self):
        from .previs_overview import markers,SOURCE
        ctx=bpy.context
        if ctx.area!=self.area or ctx.region!=self.region or ctx.scene.as_pointer()!=self.token:return
        g=ctx.scene;cuts=markers(g[SOURCE])
        from .viewport_notice import content_rect
        left,bottom,_,top=content_rect(self.area,self.region,self.area.spaces.active,ctx.preferences.system.ui_scale)
        width,height=self.region.width,top-bottom
        u=max(.65,min(ctx.preferences.system.ui_scale,height/510))
        panel=sidebar_width(width,u)
        right=width-panel-12*u
        self.buttons={}
        selected=max(0,sum(m.frame<=g.frame_current for m in cuts)-1)
        def fill(x,y,w,h,color,radius=5):
            ui.rounded((x,bottom+y,w,h),color,radius=radius*u)
        def label(text,x,y,w,h,size=13,color=ui.TEXT,center=False):
            ui.label(text,(x,bottom+y,w,h),size*u,color,center)
        def button(key,x,y,w,h,title,active=False,primary=False):
            rect=(x,y,w,h);self.buttons[key]=(x,bottom+y,w,h)
            fill(*rect,ACCENT if primary or active else ui.EDGE)
            if not primary:fill(x+u,y+u,w-2*u,h-2*u,ACTIVE if active else ui.CONTROL,4)
            label(title,*rect,size=12,color=ui.CARD if primary else ACCENT if active else ui.TEXT,center=True)
        top=height-49*u
        fill(left+10*u,top-1*u,right-left-20*u,32*u,ui.CARD,6)
        label('镜头总览',left+22*u,top,right-left-90*u,30*u,15)
        label(f'{len(cuts)} 个镜头',right-90*u,top,77*u,30*u,12,ui.MUTED,True)
        fill(right,12*u,panel,height-30*u,ui.CARD,8)
        x=right+13*u
        label('镜头设置',x,height-64*u,panel-26*u,37*u,16)
        fill(x,height-66*u,panel-26*u,u,ui.EDGE)
        label('镜头区间',x,height-103*u,panel-26*u,32*u,13)
        cols=2
        y=height-144*u
        rows_per_page=max(1,int((height-262*u)/(42*u)))
        page=selected//(cols*rows_per_page)
        start=page*cols*rows_per_page
        for index in range(start,min(len(cuts),start+cols*rows_per_page)):
            cut=cuts[index];end=cuts[index+1].frame-1 if index+1<len(cuts) else g.frame_end
            slot=index-start;cw=(panel-30*u)/2
            bx=x+(slot%cols)*(cw+4*u);by=y-(slot//cols)*42*u
            button(index,bx,by,cw,38*u,'',index==selected)
            label(f'镜头 {index+1}',bx+7*u,by+16*u,cw-14*u,20*u,12)
            label(f'{cut.frame} – {end} 帧',bx+7*u,by+u,cw-14*u,16*u,10,ui.MUTED)
        cut=cuts[selected]
        label('当前镜头',x,114*u,panel-26*u,25*u,12,ui.MUTED)
        end=cuts[selected+1].frame-1 if selected+1<len(cuts) else g.frame_end
        label(f'镜头 {selected+1}    {cut.frame} – {end} 帧',x,90*u,panel-26*u,25*u)
        button('back',x,55*u,panel-26*u,27*u,'返回之前的帧')
        button('enter',x,19*u,panel-26*u,30*u,'进入当前镜头',primary=True)
        for i,center in enumerate(g['octap_overview_centers']):
            point=location_3d_to_region_2d(self.region,self.area.spaces.active.region_3d,Vector((center,0,0)))
            if point and 25*u<point.x<right-24*u:
                button(('bay',i),point.x-15*u,max(22*u,point.y-bottom-52*u),30*u,23*u,f'{i+1:02d}',i==selected)

    def modal(self,context,event):
        from . import previs_overview as ov
        if context.window.scene.as_pointer()!=self.token:
            context.window_manager.event_timer_remove(self.timer)
            bpy.types.SpaceView3D.draw_handler_remove(self.handle,'WINDOW')
            return {'FINISHED'}
        if event.type=='TIMER':
            index=ov.current_index(context.window.scene)
            if index!=self.last_index:
                ov.frame_row(context,self.area,self.region,index);self.last_index=index
                self.area.tag_redraw()
            return {'PASS_THROUGH'}
        if event.type=='ESC' and event.value=='PRESS' and not context.screen.is_animation_playing:
            ov.leave(context)
        elif event.type=='LEFTMOUSE' and event.value in {'PRESS','DOUBLE_CLICK'}:
            x,y=event.mouse_x-self.region.x,event.mouse_y-self.region.y
            hit=next((key for key,(a,b,w,h) in reversed(list(self.buttons.items())) if a<=x<=a+w and b<=y<=b+h),None)
            if hit is None:return {'PASS_THROUGH'}
            scene=context.window.scene
            if hit=='back':ov.leave(context)
            elif hit=='enter':ov.leave(context,ov.current_index(scene))
            else:
                index=hit[1] if isinstance(hit,tuple) else hit
                ov.select_cut(context,index)
                if event.value=='DOUBLE_CLICK':ov.leave(context,index)
        else:return {'PASS_THROUGH'}
        self.area.tag_redraw()
        if context.window.scene.as_pointer()!=self.token:
            context.window_manager.event_timer_remove(self.timer)
            bpy.types.SpaceView3D.draw_handler_remove(self.handle,'WINDOW')
            return {'FINISHED'}
        return {'RUNNING_MODAL'}
