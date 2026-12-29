"""Compose locally observed FK inserts in the generated take, before publishing curves."""
import colorsys
from math import pi, cos, sin, atan, atan2

import bpy
from mathutils import Euler, Matrix, Vector

from . import previs_detail_gait as gait
from .previs_scene import _visibility
from .previs_stage_scene import _new_piece


def _reset(obj):
    # Only called on just-created controls. Do not edit a potentially shared source Action.
    if obj.animation_data:
        obj.animation_data.action = None
    obj.delta_location = (0,0,0)
    obj.delta_rotation_euler = (0,0,0)
    obj.delta_rotation_quaternion = (1,0,0,0)
    obj.location = (0,0,0)
    obj.rotation_mode = 'XYZ'
    obj.rotation_euler = (0,0,0)
    if obj.type == 'ARMATURE':
        for bone in obj.pose.bones:
            bone.rotation_mode = 'QUATERNION'
            bone.matrix_basis = Matrix.Identity(4)
    else:
        if obj.data.animation_data:
            obj.data.animation_data.action = None
        obj.data.clip_start = .017
        obj.data.clip_end = max(90.,obj.data.clip_end)
        obj.data.shift_x = obj.data.shift_y = 0
        obj.data.dof.use_dof = False
        obj.data.sensor_fit='HORIZONTAL'
        obj.data.sensor_width=36.


def _body(rig):
    return next((obj for obj in rig.children if obj.type=='MESH' and obj.find_armature()==rig), None)


def _material(cache, name, rgb):
    key = (name,tuple(rgb))
    if key not in cache:
        mat = bpy.data.materials.new(name)
        mat.diffuse_color = (*rgb, 1.)
        cache[key] = mat
    return cache[key]


def _stage(scene, shot, props, cache, distance, entrance):
    from . import previs_detail_evidence as observations
    # A linked prop or a reverse cut says nothing about the background.
    detail = shot['detail_view']
    setting = detail.get('evidence',{}).get('stage') or {}
    if not observations.verified(setting,entrance=entrance,portrait=detail.get('reverse')):
        return False
    for o in props:
        if o.animation_data:
            o.animation_data.action = None
        o.hide_render = o.hide_viewport = True
    def block(name, xyz, size, tone, role='wall'):
        rgb=(tone*.96,tone,tone*1.025)
        obj=_new_piece(scene,shot,name,role,xyz,size,_material(cache,name,rgb))
        if role=='floor':
            obj['octap_detail_floor']=True
        if role!='floor':
            obj.display.show_shadows=False
    block('地面',(0,0,-.065),(30,2*distance+32,.13),.41,'floor')
    if entrance:
        # In a receding follow the camera reaches the doorway while the
        # subject is already inside. Keep the frame out of the final crop.
        door=-.66 if detail.get('upper_crop') else 0.
        center=0.
        radius=1.24
        if detail.get('late_edges') and detail.get('crossing'):
            # A delayed reveal on the near jamb constrains the aperture.
            # The camera looks past the lead towards the open side.
            center=max(-.5,min(.5,(.5-detail['framing'][-1][1])*3.15))
            radius=1.09
            door=-.23
        for sign in (-1,1):
            block('入口侧墙',(center+sign*(radius+2.51),door,3.5),(5,.25,7),.32)
            block('门框',(center+sign*radius,door-.08,1.17),(.095,.32,2.34),.225)
            block('上窗',(center+sign*radius*.49,door-.16,3.05),(radius-.07,.08,1.19),.16)
        block('入口过梁',(center,door,4.69),(12,.25,4.78),.32)
        block('门楣',(center,door-.10,2.34),(radius*2+.12,.32,.12),.225)
        block('内景后墙',(0,6.6,1.47),(11,.2,3),.47)
        block('天花',(0,3.35+door/2,2.73),(11,6.7-door,.13),.56)
        for sign in (-1,1):
            block('立柱',(sign*3.22,4.95,1.34),(.38,.42,2.68),.39)
            block('顶灯',(sign*1.14,2.78,2.65),(1.14,.88,.05),.89)
        if len(detail.get('background',{})) >= 3:
            left,front,top=detail.get('counter_edge',(.72,3.05,.97))
            block('前台',((left+2.86)/2,(front+3.71)/2,top/2),(2.86-left,3.71-front,top),.36)
    else:
        end=distance+12
        length=end+8
        block('顶面',(0,end-length/2,2.8),(3.35,length,.18),.57)
        block('远墙',(0,end,1.4),(3.35,.18,2.8),.33)
        for side in (-1,1):
            block('墙体',(side*1.58,end-length/2,1.4),(.18,length,2.80),.48)
            block('墙脚',(side*1.46,end-length/2,.05),(.06,length,.1),.235)
            for j in range(int(end/3)):
                block('门面',(side*1.455,1.2+3.1*j+side*.48,1.04),(.08,1.,2.08),.31)
        for j in range(-2,int(end/2.5)):
            block('顶灯',(0,j*2.5,2.69),(.73,1.32,.05),.90)
    return True


def _prop(scene, shot, rig, cache):
    detail=shot['detail_view']
    kind=detail.get('prop')
    if kind not in ('folded_umbrella','cane','cup','bottle'):
        return None
    sign=1 if detail['side']=='right' else -1
    name={'folded_umbrella':'收伞','cane':'手杖','cup':'杯子','bottle':'水瓶'}[kind]
    pivot=bpy.data.objects.new(name+' · 握点',None)
    scene.collection.objects.link(pivot)
    pivot.empty_display_size=.034
    pivot['octap_detail_grip']=True
    pivot['octap_previs_shot_id']=str(shot['id'])
    pivot.parent=rig
    pivot.parent_type='BONE'
    pivot.parent_bone=detail['side']+'_forearm'
    # Measure the distal face of the actual rigid block. The two arms are
    # slightly asymmetric and the unweighted wrist is outside the mesh.
    bone=rig.data.bones[pivot.parent_bone]
    rest=bone.matrix_local @ Matrix.Translation((0,bone.length,0))
    body=_body(rig)
    group=body.vertex_groups[pivot.parent_bone].index
    points=[body.matrix_local @ v.co for v in body.data.vertices
            if any(g.group==group and g.weight>.95 for g in v.groups)]
    end=sorted(points,key=lambda p:p.z)[:4]
    center=sum(end,Vector())/len(end)
    depth=max(v.y for v in end)-min(v.y for v in end)
    seat=center+Vector((-.012*sign,.71*depth,.027))
    edge=bool(detail.get('grip_trace')) and kind in ('folded_umbrella','cane')
    if kind in ('cane','folded_umbrella'):
        seat=center+Vector((0.,0.,.042))
    anchor=Matrix.Translation(seat) @ Matrix.Rotation(pi,4,'Z')
    pivot.matrix_parent_inverse=rest.inverted() @ anchor
    hue=detail.get('hue')
    # Detector hue is measured in display RGB. Blender expects linear RGB.
    rgb=tuple(.016+v**2.2 for v in colorsys.hsv_to_rgb(hue/180,.94,.92)) if hue is not None else (.19,.21,.24)
    color=_material(cache,name,rgb)
    metal=_material(cache,'中灰',(.14,.15,.16))
    parts=[pivot]

    def tube(label, rows, mat, sides=12):
        verts, faces = [], []
        points=[Vector((sign*x,y,z)) for x,y,z,r in rows]
        for j, pt in enumerate(points):
            axis=(points[min(len(rows)-1,j+1)]-points[max(0,j-1)]).normalized()
            a=axis.cross(Vector((1,0,0) if edge else (0,1,0))).normalized()
            b=a.cross(axis).normalized()
            for k in range(sides):
                t=k*2*pi/sides
                verts.append(pt+rows[j][3]*(a*cos(t)+b*sin(t)))
                if j:
                    u=(j-1)*sides+k
                    v=(j-1)*sides+(k+1)%sides
                    faces.append((u,u+sides,v+sides,v))
        faces.extend([list(range(sides)),list(reversed(range(len(verts)-sides,len(verts))))])
        mesh=bpy.data.meshes.new(label)
        mesh.from_pydata(verts,[],[tuple(reversed(face)) for face in faces])
        mesh.update()
        mesh.materials.append(mat)
        obj=bpy.data.objects.new(label,mesh)
        scene.collection.objects.link(obj)
        obj.parent=pivot
        obj['octap_previs_shot_id']=str(shot['id'])
        parts.append(obj)
        for poly in mesh.polygons:
            poly.use_smooth=mat==color and poly.index<len(faces)-2

    if kind in ('cane','folded_umbrella'):
        # Keep a circular rigid return. A narrow projected hook faces
        # towards the camera, instead of passing through the wrist.
        x,y=(0.,0.) if edge else (.032,0.)
        azimuth=1.43 if edge else .30
        dx,dy=.041*cos(azimuth),.041*sin(azimuth)
        arc=[(x-dx*(1-cos(t)),-dy*(1-cos(t)),-.016+.041*sin(t),.013)
             for t in (pi*j/24 for j in range(25))]
        tip=(x-2*dx,-2*dy,-.044,.013)
        tube('弯柄',[(x,y,-.16 if edge else -.108,.013),*arc,tip],color)
        length=detail.get('shaft_length',.562)
        tube('杆身',[(x,y,-.072,.007),(x,y,-length,.007)],metal)
        if kind=='folded_umbrella':
            shade=_material(cache,'伞面',[v*.67 for v in rgb])
            tube('收拢伞面',[(x,y,-.146 if edge else -.084,.028),(x,y,-.20 if edge else -.148,.046),
                          (x,y,.122-length,.015),(x,y,.096-length,.009)],shade,9)
    else:
        profile=[(.0,0,.038,.032),(.0,0,-.104,.033)]
        if kind=='bottle':
            profile=[(.0,0,.089,.015),(.0,0,.055,.015),*profile]
        tube(name,profile,color)
    _visibility(parts,shot['first']+1,shot['end']+1)
    return pivot


def _pose(rig, name, frame, x, y=0., z=0.):
    bone=rig.pose.bones[name]
    basis=bone.bone.matrix_local.to_quaternion()
    q=basis.inverted() @ Euler((x,y,z)).to_quaternion() @ basis
    if q.w<0:
        q.negate()
    bone.rotation_quaternion=q
    bone.keyframe_insert('rotation_quaternion',frame=frame,group=name)


def _frames(first,last,stride):
    return [*range(first,last,max(1,int(stride))),last]


def _grip_opening(detail, elapsed):
    if not detail.get('grip_closing'):
        return 0.
    a,b=detail['grip_closing']
    phase=(elapsed-a)/max(1,b-a)
    t=max(0.,min(1.,(phase-.60)/.46))
    reach=max(0.,min(1.,(phase+.15)/.64))
    return (.28+.72*reach*reach*(3.-2.*reach))*(1.-t*t*(3.-2.*t))


def _grip_press(detail, elapsed):
    """Turn the open return under the block, then settle at its inner edge."""
    a,b=detail['grip_closing']
    phase=(elapsed-a)/max(1,b-a)
    press=max(0.,min(1.,(phase-.56)/.50))
    relax=max(0.,min(1.,(phase-1.26)/.45))
    return press*press*(3.-2.*press)*(1.-.88*relax*relax*(3.-2.*relax))


def _arms(rig, detail, first, last, fps):
    import numpy as np
    trace=np.asarray(detail.get('grip_trace',[]))
    sleeves=np.asarray(detail.get('sleeve_trace',[]))
    walk=detail.get('step_frames',0)
    stride=.10 if detail.get('grip_closing') else .17
    for f in _frames(first,last,fps*stride):
        angle=pi*(detail.get('phase',0)+(f-first)/walk) if walk else 0.
        swing=cos(angle)*(1 if detail.get('lead')=='left' else -1) if walk else 0.
        _pose(rig,'upper_chest',f,0,.009*sin(angle),.021*swing)
        _pose(rig,'head',f,.07 if detail.get('reverse') else .01*sin(2*angle),0,.032*swing)
        for sign, side in ((1,'right'),(-1,'left')):
            if detail.get('prop') and side==detail.get('side'):
                # Keep the wrist in reach of the torso through a witnessed
                # regrip. A lateral carrying gesture can remain wider.
                regrip=bool(detail.get('grip_closing'))
                spread=(.132 if regrip else .228) if len(trace) else .117
                _pose(rig,side+'_upper_arm',f,.067-.078*sign*swing,spread*sign)
                if len(trace):
                    times=f-first+np.linspace(-.10,.10,5)*fps
                    lean=float(np.mean(np.interp(times,trace[:,0],trace[:,4])))
                    offset=-.23*sign+.30*lean
                    # Compensate the camera's off-axis view before using
                    # the apparent hook tilt to infer forearm roll.
                    u=float(np.mean(np.interp(times,trace[:,0],trace[:,1])))
                    focal=detail.get('lens_mm',52.)
                    roll=-atan((u-.5)*36/focal)-.36*lean
                    if len(sleeves):
                        delta=np.mean(np.interp(times,sleeves[:,0],sleeves[:,1])
                                      -np.interp(times,trace[:,0],trace[:,1]))
                        offset=float(np.clip(-.09*sign-2.35*delta+.11*lean,-.40,.40))
                        roll+=.18*delta
                    opening=_grip_opening(detail,f-first)
                    if opening:
                        # Expose the hook as the wrist turns outward, then
                        # tuck its return against the same rigid forearm.
                        offset+=.48*sign*opening
                    if regrip:
                        press=_grip_press(detail,f-first)
                        roll=sign*(.185+.22*opening-.15*press)-.45*atan((u-.5)*36/focal)-.03*lean
                    pitch=-.05 if regrip else -.126
                    _pose(rig,side+'_forearm',f,pitch-.06*sin(angle)-.16*opening,offset,roll)
                elif detail.get('shaft_trace'):
                    shaft=np.asarray(detail['shaft_trace'])
                    center=np.asarray(detail['trace'])
                    dx=np.interp(f-first,shaft[:,0],shaft[:,1])-np.interp(f-first,center[:,0],center[:,1])
                    # Swing the carried shaft about the elbow, with clearance
                    # for both the outer leg and the passing foot.
                    # A crossing stride fans out on the swing. Limit only
                    # the inward reach so its silhouette clears the shaft.
                    inward=-.157 if detail.get('crossed_steps') else -.224
                    angle_y=float(np.clip((abs(dx)-.286)*1.65-.115,inward,.045))
                    _pose(rig,side+'_forearm',f,-.122-.032*sin(angle),sign*angle_y,.04*sign*swing)
                else:
                    _pose(rig,side+'_forearm',f,-.122-.032*sin(angle),.012*sign,.04*sign*swing)
            else:
                _pose(rig,side+'_upper_arm',f,.052-.21*sign*swing,.112*sign)
                _pose(rig,side+'_forearm',f,-.126+.038*sin(angle))


def _follow_gap(span, reverse):
    # Native reference breadth, including the upper arms. Bound the
    # perspective change for short portrait cuts and partial silhouettes.
    return max(1.26,min(2.50,.802/span)) if reverse else max(1.35,min(4.03,.706/span))


def _lens(detail):
    """Use stable intrinsics within the range of the reference crop geometry."""
    default = ((39. if detail.get('framing') else 44.) if detail.get('reverse')
               else {'foot':46.,'grip':52.,'approach':34.5}[detail['kind']])
    camera = detail.get('evidence',{}).get('camera') or {}
    if camera.get('observed') and not camera.get('varying') and detail['kind'] in ('foot','grip'):
        measured = camera.get('focal_mm',default)
        # Keep perspective within the usable reach / clipping envelope.
        return round(max(.92*default,min(1.08*default,measured)),3)
    return default


def _camera(scene, shot, cam, rig, pivot, rate, speed, start, fps, floor=0.):
    import numpy as np
    d=shot['detail_view']
    first,last=shot['first']+1,shot['end']
    kind=d['kind']
    reverse=d.get('reverse')
    scale=rig.scale.x
    framing=np.asarray(d.get('framing',[]))
    crop=np.asarray(d.get('upper_crop',np.zeros(len(framing))))
    if len(framing) and not reverse:
        # A narrowing silhouette in a forward follow shot must not cause
        # the camera to repeatedly accelerate past the subject or back up.
        spans=np.array([_follow_gap(max(.10,w),False)*scale for w in framing[:,3]])
        clipped=np.clip((framing[:,3]/2-np.minimum(framing[:,1],1.-framing[:,1]))/.10,0.,1.)
        spans*=1.-(.253+.11*clipped)*crop
        kernel=np.exp(-.5*((framing[:,0,None]-framing[None,:,0])/(fps*.52))**2)
        gaps=(kernel@spans)/kernel.sum(axis=1)
        for j in range(1,len(gaps)):
            advance=speed*(framing[j,0]-framing[j-1,0])/fps
            gaps[j]=min(gaps[j-1]+advance*.95,max(gaps[j-1],gaps[j]))
    cam.data.lens=d['lens_mm']
    width=36./cam.data.lens
    samples=np.asarray(d['trace'])
    grip=np.asarray(d.get('grip_trace',[]))
    if len(grip):
        hook=next(obj for obj in pivot.children if obj.name.startswith('弯柄'))
        if d.get('grip_closing'):
            sign=1 if d['side']=='right' else -1
            for f in _frames(first,last,.10*fps):
                opening=_grip_opening(d,f-first)
                lean=float(np.interp(f-first,grip[:,0],grip[:,4]))
                # Roll the handle over the rim before it settles against
                # the wrist. Preserve a rigid shaft and one bone parent.
                # A hanging shaft follows gravity even as the wrist turns.
                # Express vertical in the current bone attachment frame and
                # retain a small part of the measured lateral swing.
                scene.frame_set(f)
                basis=pivot.matrix_world.to_3x3() @ pivot.matrix_basis.to_3x3().inverted_safe()
                # A covered shaft follows gravity. While the grip opens,
                # use its observed inclination, limited by carrying reach.
                free_tilt=max(-.36,min(.36,(.14+.85*opening)*lean))
                up=basis.inverted_safe() @ Vector((-free_tilt,0.,1.))
                axis=Vector((0.,0.,1.))
                turn=axis.rotation_difference(axis.lerp(up.normalized(),.83).normalized())
                # Counter forearm roll so a loose grip opens the return
                # in projection and tightening seats it across the cuff.
                forward=(basis @ turn.to_matrix()).col[0]
                press=_grip_press(d,f-first)
                yaw=-atan2(forward.y,forward.x)-sign*(.235+.019*opening+.042*press)
                pivot.location=(-sign*(.019+.012*opening+.003*press),0.,.012-.079*opening-.006*press)
                pivot.rotation_euler=(turn @ Euler((0.,0.,yaw)).to_quaternion()).to_euler()
                for axis_index in (0,2):
                    pivot.keyframe_insert('location',index=axis_index,frame=f,group='握点收紧')
                pivot.keyframe_insert('rotation_euler',frame=f,group='握点收紧')
    if pivot:
        if kind=='grip' and not len(grip):
            for f in _frames(first,last,fps*.14):
                bend=float(np.interp(f-first+.15*fps,samples[:,0],samples[:,1])
                           -np.interp(f-first-.15*fps,samples[:,0],samples[:,1]))
                pivot.rotation_euler=(0.,max(-.105,min(.105,bend*2.6)),max(-.2,min(.2,-4*bend)))
                pivot.keyframe_insert('rotation_euler',frame=f,group='握柄转向')
        if d.get('prop') in ('folded_umbrella','cane'):
            from .previs_detail_contact import seat_hook
            seat_hook(pivot,_body(rig),first,last,far=bool(len(grip) and d.get('grip_closing')))
    # Remove detector jitter without freezing slow reframing.
    for f in _frames(first,last,fps*(.14 if kind=='grip' else .28)):
        t=(f-first)/max(1,last-first)
        x=float(np.mean(np.interp(f-first+np.array([-.17,0,.17])*fps,samples[:,0],samples[:,1])))
        y=start+speed*(f-first)/fps
        yaw=0.
        if kind=='grip' and len(grip):
            # Compose around the actual moving return, not the bone origin.
            scene.frame_set(f)
            def smooth(column, duration):
                times=f-first+np.linspace(-duration,duration,7)*fps
                return float(np.mean(np.interp(times,grip[:,0],grip[:,column])))
            x,top,thickness=smooth(1,.075),smooth(2,.066),smooth(3,.19)
            verts=[hook.matrix_world @ v.co for v in hook.data.vertices]
            anchor=sum(verts[-12:],Vector())/12
            gap=scale*max(.50,min(.98,.026/(thickness*width)))
            py=anchor.y-gap
            top_z=max(v.z for v in verts)
            columns=[anchor.x+(v.x-anchor.x)*gap/(v.y-py) for v in verts if v.z>top_z-.24*gap*width*rate]
            outer=min(columns) if d['side']=='right' else max(columns)
            px=.65*anchor.x+.35*outer-(x-.5)*gap*width
            z=top_z+(top-.5)*gap*width*rate
            if d.get('grip_closing'):
                # Keep the return in the crop through the short pull.
                z-=scale*.017*(1.-_grip_opening(d,f-first))
            tilt=0.
        elif kind=='grip':
            scene.frame_set(f)
            anchor=pivot.matrix_world.translation
            gap=(.745-.105*t)*scale
            px=anchor.x-(x-.5)*gap*width
            py=anchor.y-gap
            z=anchor.z-.01*scale
            tilt=0.
        elif kind=='foot':
            measured=d.get('evidence',{}).get('alternating_steps')
            gap=(1.51 if measured else 1.50)*scale*cam.data.lens/46.
            z=(.208 if measured else .272)*scale
            tilt=atan((d['baseline']-.5)*width*rate-z/gap)
            z+=floor
            px=rig.location.x-(x-.5)*gap*width
            py=y-gap
        elif len(framing):
            times=f-first+np.linspace(-.22,.22,9)*fps
            x,top,span=(float(np.mean(np.interp(times,framing[:,0],framing[:,k]))) for k in (1,2,3))
            gap=(_follow_gap(max(.10,span),True)*scale if reverse else
                 float(np.interp(f-first,framing[:,0],gaps)))
            tight=float(np.mean(np.interp(times,framing[:,0],crop)))
            if reverse:
                gap*=1.-.124*tight
            z=(.59 if reverse else .22+.67*sin(t*pi*.80)+.234*tight*(1-t)**3) * scale
            # Keep the head margin across distance changes. Pan in world
            # space so the door converges toward the observed horizon.
            crown=1.67 if reverse else 1.61
            tilt=atan((crown*scale-z)/gap)-atan((.5-top)*width*rate)
            yaw=pi if reverse else (.5-x)*.26
            lateral=(.5-x)*gap*width
            px=cos(yaw)*lateral+sin(yaw)*gap
            py=y-cos(yaw)*gap+sin(yaw)*lateral
        elif reverse:
            px=(x-.5)*width*1.36*scale
            py=y+1.36*scale
            z=.59*scale
            tilt=.476
            yaw=pi
        else:
            gap=(1.06+t*(min(2.93,max(2.44,.38/d['end_width']))-1.06))*scale
            z=(.735+.325*t)*scale
            tilt=atan((1.32*scale-z)/gap)-.043*t-.078*sin(pi*t)
            yaw=(.5-x)*.34
            lateral=(.5-x)*gap*width
            px=rig.location.x+cos(yaw)*lateral+sin(yaw)*gap
            py=y-cos(yaw)*gap+sin(yaw)*lateral
        cam.location=(px,py,z)
        cam.rotation_euler=(pi/2+tilt,0,yaw)
        cam.keyframe_insert('location',frame=f,group='跟拍')
        cam.keyframe_insert('rotation_euler',frame=f,group='跟拍')


def _background(scene, actors, detail, first, last, distance, entrance, fps):
    # Only generated tracks away from the lead. Keep the crossing lane free.
    pair=detail.get('passing_pair',{}) if entrance else {}
    # An overlapping companion neither takes a stationary slot nor changes
    # the alternating depths of people already standing at the counter.
    rows=sorted(detail['background'].items(),key=lambda item:(item[0]==pair.get('follower'),item[1]))
    lane=None
    occupied=[]
    detail.pop('counter_edge',None)
    support=None
    for j,(key,cx) in enumerate(rows):
        rig=actors[key]
        crossing=detail.get('crossing',{}).get(key)
        bend=detail.get('leaning',{}).get(key,0.)
        resting=detail.get('resting_arms',{}).get(key,{}) if entrance else {}
        if entrance:
            # The travelling lead is rarely centred at the entrance. Use
            # the observed screen separation, not distance to image centre.
            lead=detail.get('framing',detail['trace'])[-1][1]
            side=1 if cx>=lead else -1
            near=abs(cx-lead)<.14
            y=2.53 if near else (4.25+.86*(j%2) if side>0 else 4.15+.84*(1-j%2))
            x=side*max(.70,abs(cx-lead)*(y+2.16)*36/34.5*(.81 if side>0 else 1.))
            if near and detail.get('upper_crop'):
                # A stationary person revealed behind the approaching lead
                # stays inside the lead's silhouette until the camera pans.
                factor=.55 if resting else .74
                x=side*max(.31 if resting else .39,abs(cx-lead)*(y+2.16)*factor)
            # Space silhouettes in projected units, including actors at
            # different depths. Move away from the primary crossing lane.
            for _ in range(len(rows)*3):
                if all(abs(x/(y+2.16)-u)>.065 for u in occupied):
                    break
                x+=.21*side
            occupied.append(x/(y+2.16))
            yaw=side*1.82 if near else -side*.63
            if (near and side>0 and len(rows)>=3 and len(resting)==2
                    and all(1.1<=angle<2 for angle in resting.values())):
                support=rig
        else:
            depth=10.5 if detail.get('evidence',{}).get('alternating_steps') else 6.5
            y=distance+min(depth+j*.91,11.50-(len(rows)-1-j)*min(.91,5./len(rows)))
            # Project a distant witness onto the same side of the vanishing
            # point as the observation instead of centring it between the legs.
            side=1 if cx>=.5 else -1
            x=side*min(1.12,max(.96,abs(cx-.5)*(y-distance*.5+1.5)*36/46))
            yaw=(.5-cx)*1.3
        if entrance and crossing:
            a,b,dx=crossing
            duration=(b-a)/fps
            y=2.90 if detail.get('upper_crop') else 2.15
            direction=1 if dx>0 else -1
            if lane and key==pair['follower']:
                # Share the leader's final exposure, on a distinct depth
                # plane. A lower visible foot line is closer to the camera.
                end_x,depth=lane
                # Reserve the width of both moving elbows in the side view.
                y=depth+(-.76 if pair['nearer'] else .76)
                camera_x=(.5-lead)*4.
                end_x=camera_x+((end_x-camera_x)/(depth+2.55)+pair['offset']*36/34.5)*(y+2.55)
                travel=min(.84*duration,abs(dx)*(y+2.55))
                start_x=end_x-direction*travel
            else:
                travel=min(.84*duration,abs(dx)*(y+2.55))
                center=side*max(1.08,abs(cx-lead)*(y+2.55))
                if detail.get('late_edges'):
                    center+=side*(.60 if key==pair.get('leader') else .37)
                start_x=center-direction*travel*.5
                if key==pair.get('leader'):
                    lane=(center+direction*travel*.5,y)
            # Walk in through the side of the doorway. A detector's first
            # confident frame is usually already inside the visible set.
            run_in=min(a,round(min(2.50,2.25*duration/travel)*fps))
            start_x-=direction*run_in*travel/(duration*fps)
            gait.fit_walk(rig,first+a-run_in,first+b,fps,speed=travel/duration,
                          step_frames=max(3,.52*fps),lift=.061,lead='left',phase=.05,
                          origin=(start_x,y,0.),yaw=direction*pi/2)
        elif entrance and bend:
            gait.pose_stance(rig,first,last,(x+side*.51,3.95,0.),pi/2 if bend>0 else -pi/2)
        elif entrance and key in detail.get('late_edges',{}):
            # Edge witnesses obscured early in the follow enter through
            # the side of the set, instead of standing visible at the cut.
            arrival=first+detail['late_edges'][key]
            start=max(first,arrival-round(3.5*fps))
            rate=.86
            gait.fit_walk(rig,start,arrival,fps,speed=rate,step_frames=max(3,.52*fps),
                          lift=.052,lead='left',phase=.05,
                          origin=(x+side*rate*(arrival-start)/fps,3.95,0.),yaw=-side*pi/2)
        else:
            gait.pose_stance(rig,first,last,(x,y,0.),yaw)
        for f in _frames(first,last,max(2,(last-first)/5)):
            u=(f-first)/max(1,last-first)
            lean=abs(bend)
            if lean:
                _pose(rig,'spine',f,lean)
            _pose(rig,'head',f,-.042-.20*lean,0,.14*sin(pi*(u+j*.38)))
            for sign,side in ((1,'right'),(-1,'left')):
                flex=resting.get(side)
                if support==rig and flex:
                    # A projected right angle includes shoulder pitch. Ease
                    # the wrist down onto the support rather than above it.
                    flex=min(flex,1.24)
                reach=(.22 if flex>2 else .09) if flex else 0.
                _pose(rig,side+'_upper_arm',f,-.09-.82*lean-reach,.10*sign)
                _pose(rig,side+'_forearm',f,-flex if flex else -.32+.09*cos(pi*(u+j)))
    if support:
        # Fit the near corner to the stationary wrist closest to the desk.
        # Use evaluated skin vertices so the block rests above the surface.
        deps=scene.view_layers[0].depsgraph
        deps.update()
        skin=_body(support).evaluated_get(deps)
        arm=skin.vertex_groups['left_forearm'].index
        pts=[skin.matrix_world@v.co for v in skin.data.vertices
             if any(g.group==arm and g.weight>.5 for g in v.groups)]
        if pts:
            top=min(p.z for p in pts)
            front=max(p.y for p in pts)-.12
            left=max(p.x for p in pts)-.14
            if .87<top<1.12 and .33<left<.85 and 2.61<front<3.13:
                detail['counter_edge']=[left,front,top-.002]


def _reserve(shot, detail, props):
    """Recheck conflicts at assembly, including plans from older worker caches."""
    from . import previs_detail_evidence as observations
    if detail.get('scope') == 'observation':
        return 'observation'
    if reason:=observations.reserved(shot):
        return reason
    if any(o.get('octap_set_views') or o.get('octap_scene_part_kind')
           or o.get('octap_previs_stationary_seat') for o in props):
        return 'protected_set'
    evidence=detail.get('evidence') or {}
    if (evidence.get('camera') or {}).get('preserve'):
        return 'protected_camera'
    stage=evidence.get('stage') or {}
    if stage and any(not o.get('octap_blockout_id') or o.parent or o.constraints for o in props):
        return 'protected_set'
    if detail['kind']=='approach':
        if detail.get('reverse'):
            if not observations.verified(stage,portrait=True):
                return 'unconfirmed_reverse'
        elif not evidence.get('receding') or not observations.verified(stage,entrance=True):
            return 'unconfirmed_entrance'
    elif (detail.get('background') or stage) and not observations.verified(stage):
        return 'unconfirmed_background'
    if not observations.background_supported(detail):
        return 'unmeasured_background_actor'
    if detail['kind']=='foot' and not evidence.get('alternating_steps'):
        return 'unconfirmed_support'
    if detail['kind']=='foot' and not stage and not (evidence.get('camera') or {}).get('translation'):
        return 'unconfirmed_travel'
    if detail['kind']=='grip' and props and not detail.get('grip_trace'):
        return 'unconfirmed_grip'
    return ''


def install(scene, data, generated):
    if (data.get('block_model')!='REFERENCE' or data.get('motion_profile')!='SIMPLIFIED'
            or any(data.get('cast_signature',()))):
        return False
    first_frame=scene.frame_current
    cache={}
    previous=None
    count=0
    for shot in data['shots']:
        d=shot.get('detail_view')
        if not d:
            previous=None
            continue
        sid=str(shot['id'])
        owned=[o for o in generated if str(o.get('octap_previs_shot_id',''))==sid]
        rigs=[o for o in owned if o.type=='ARMATURE' and o.get('octap_previs_actor')]
        actors={str(o['octap_previs_actor']):o for o in rigs}
        cams=[o for o in owned if o.type=='CAMERA']
        props=[o for o in generated if str(o.get('octap_blockout_shot',''))==sid and o.type=='MESH']
        reason=_reserve(shot,d,props)
        if (reason or len(cams)!=1 or len(actors)!=len(rigs) or set(actors)!={d['actor'],*d['background']}
                or cams[0].parent or cams[0].constraints or cams[0].data.users>1
                or (d['kind']=='grip' and data.get('held_prop_mode')!='AUTO')
                or any(o.parent or o.constraints or o.get('octap_block_preset')!='REFERENCE'
                       or o.get('octap_custom_character') or _body(o) is None
                       or abs(o.scale.x-1.)>.10 or max(o.scale)-min(o.scale)>1e-5 for o in rigs)):
            d['applied']=False
            d['retained']=reason or 'unowned_controls'
            previous=None
            continue
        first,last=shot['first']+1,shot['end']
        fps=data['fps']
        rig=actors[d['actor']]
        mesh=_body(rig)
        d['lens_mm']=_lens(d)
        stage=(d.get('evidence') or {}).get('stage') or {}
        floor=0.
        if not stage.get('samples'):
            floors=[o for o in props if str(o.get('octap_set_asset','')).endswith('/ground')]
            if len(floors)==1:
                floor=max((floors[0].matrix_world@Vector(p)).z for p in floors[0].bound_box)
        for obj in (*rigs,cams[0]):
            _reset(obj)
        roles=shot.get('stage_roles',{}).get('actors',[])
        for person in rigs:
            body=_body(person)
            if body.animation_data:
                body.animation_data.action=None
            # Extend only supported inserts, stationary witnesses and short
            # measured occlusions. Controls and geometry share exposure.
            observed=next((x for x in roles if str(x['actor'])==str(person['octap_previs_actor'])),{})
            persistent=(person==rig or str(person['octap_previs_actor']) in d.get('fixed_witnesses',())
                        or str(person['octap_previs_actor']) in d.get('crossing',{}))
            begin=first if persistent else max(first,int(observed.get('first',first)))
            hidden_tail=str(person['octap_previs_actor']) in d.get('occluded_tails',())
            end=last if persistent or hidden_tail else min(last,int(observed.get('last',last)))
            _visibility([person,body],begin,end+1)
        if previous and (d.get('linked') or d.get('reverse')):
            if previous.parent.get('octap_previs_identity'):
                rig['octap_previs_identity']=previous.parent['octap_previs_identity']
            if previous.active_material and mesh.material_slots:
                mesh.material_slots[0].link='OBJECT'
                mesh.material_slots[0].material=previous.material_slots[0].material
        previous=mesh
        entrance=d['kind']=='approach' and not d.get('reverse')
        speed=d.get('speed',0.)
        start=-(last-first)*speed/fps+.51 if entrance else 0.
        if entrance and d.get('framing'):
            end_gap=_follow_gap(max(.10,d['framing'][-1][3]),False)*rig.scale.x
            speed=min(.56*fps/d['step_frames'],speed+max(0.,end_gap-3.06)*fps/(last-first))
            start=.51+max(0.,min(1.25,end_gap-3.06))-(last-first)*speed/fps
        if 'step_frames' in d and not d.get('reverse'):
            track=gait.fit_walk(rig,first,last,fps,speed=speed,step_frames=d['step_frames'],
                                lift=d['lift'],lead=d['lead'],phase=d['phase'],
                                origin=(0,start,floor),yaw=pi,narrow=d.get('evidence',{}).get('alternating_steps',False),
                                crossed=d.get('crossed_steps',False))
        else:
            track=gait.pose_stance(rig,first,last,(0,0,floor),pi)
        distance=track['speed']*(last-first)/fps
        _arms(rig,d,first,last,fps)
        pair=d.get('passing_pair')
        if entrance and pair and data.get('height_scaling') and pair.get('relative_height'):
            other=actors[pair['follower']]
            if abs(other.scale.x-1.)<1e-4:
                # Account for perspective only with a shared, visible foot
                # line. Preserve calibrated actors and the scene override.
                depth=(2.90 if d.get('upper_crop') else 2.15)+2.55
                relative=1.+(-.76 if pair['nearer'] else .76)/depth
                other.scale=(max(.91,min(1.09,pair['relative_height']*relative)),)*3
        _background(scene,actors,d,first,last,distance,entrance,fps)
        pivot=_prop(scene,shot,rig,cache) if data.get('held_prop_mode')=='AUTO' else None
        if entrance and pivot is not None and d.get('shoulder_bag'):
            from .previs_detail_carry import install as install_bag
            install_bag(scene,shot,rig,mesh,_material(cache,'肩包',(.33,.24,.18)))
        replaced=_stage(scene,shot,props,cache,distance,entrance)
        _camera(scene,shot,cams[0],rig,pivot,data['height']/data['width'],track['speed'],start,fps,floor)
        d['changes']=dict(actor=d['actor'], background=list(d['background']),
                          camera='insert_framing', stage=stage['kind'] if replaced else 'preserved',
                          prop=d.get('prop') if pivot else None)
        d['applied']=True
        count+=1
    scene.frame_set(first_frame)
    if count and count==len(data['shots']):
        # This is the newly created previs scene. A closed shell would
        # otherwise occlude the generic world light in final renders.
        scene.render.engine='BLENDER_WORKBENCH'
        scene.view_settings.view_transform='Standard'
        scene.view_settings.look='None'
        sh=scene.display.shading
        sh.light='STUDIO'
        sh.studio_light='paint.sl'
        sh.color_type='MATERIAL'
        sh.show_shadows=True
        sh.show_cavity=True
        sh.cavity_type='WORLD'
        sh.show_specular_highlight=False
        sh.shadow_intensity=.46
        scene.display.light_direction=(.33,-.37,.865)
    return count>0

