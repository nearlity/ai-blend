"""Blender authoring controls; scene inputs are frozen before worker launch."""
import json
import math
import numpy as np
import bpy
from bpy.props import FloatProperty, FloatVectorProperty, StringProperty, EnumProperty, IntProperty, BoolProperty, PointerProperty
from mathutils import Vector
from . import text_authoring as author, text_adapter, motion_asset

POSE_TYPES = [('FULL','全身姿态',''),('LEFT_HAND','左手',''),('RIGHT_HAND','右手',''),
              ('LEFT_FOOT','左脚',''),('RIGHT_FOOT','右脚','')]


class OM_TextSegment(bpy.types.PropertyGroup):
    prompt: StringProperty(name='Prompt', default='A person walks forward slowly.', maxlen=2001)
    duration: FloatProperty(name='秒', default=4, min=1, max=10, precision=1)


class OM_TextWaypoint(bpy.types.PropertyGroup):
    time: FloatProperty(name='秒', min=0, max=60, precision=2)
    position: FloatVectorProperty(name='位置', subtype='TRANSLATION', size=3)


class OM_TextPose(bpy.types.PropertyGroup):
    time: FloatProperty(name='秒', min=0, max=60, precision=2)
    kind: EnumProperty(name='类型', items=POSE_TYPES)
    payload: StringProperty(options={'HIDDEN'})
    target_name: StringProperty()
    title: StringProperty(name='名称', default='姿态')
    identity: StringProperty(options={'HIDDEN'})
    reference_space: StringProperty(options={'HIDDEN'})
    follow_path: BoolProperty(name='跟随路径', default=False,
        description='按目标时间自动对齐曲线位置；旧姿态保持原位置')
    follow_heading: BoolProperty(name='沿路径朝向', default=True)
    source_frame: IntProperty(options={'HIDDEN'})
    shape: PointerProperty(type=bpy.types.Mesh,options={'HIDDEN'})


class OM_UL_TextSegments(bpy.types.UIList):
    def draw_item(self, context, layout, data, item, icon, active_data, active_propname, index):
        row=layout.row(align=True)
        if not hasattr(layout,'leaf'):row.label(text=str(index+1))
        description=item.prompt.replace('\n',' ') or '空白描述'
        if hasattr(row,'leaf'):
            row.leaf('choice',data=active_data,prop=active_propname,value=index,text=description,plain_text=True)
        else:row.label(text=description)
        row.prop(item,'duration',text='')


def space(context):
    from .operators import _target, retarget_settings
    from . import characters, motion_asset_blender as native
    target = _target(context)
    mapping = characters.validate_mapping(target, retarget_settings(context).get('target_mapping') or characters.auto_mapping(target))
    native._assert_rigid_rig(target,mapping)
    unit=native._unit_scale(context.scene)
    _refs,q,positions,rotations=native._reference(target,mapping,unit)
    source, offsets, rest, _hash=text_adapter._load_skeleton()
    _, reference=text_adapter._fk(rest[None], offsets[0][None], source['parents'], offsets)
    source_points=np.zeros((52,3))
    source_points[:22]=reference[0,[source['names'].index(n) for n in text_adapter.SOMA_BODY]] @ text_adapter.SOURCE_TO_CANONICAL.T
    target_points=np.zeros((52,3))
    for key,p in positions.items():target_points[motion_asset.JOINTS.index(key)]=p
    proportion=native._leg_length(target_points,set(mapping))/native._leg_length(source_points,set(motion_asset.JOINTS[:22]))
    def point(world, planar=False):
        if planar:
            # A ground-plane marker is not a pelvis-height 3D point. Solve
            # the horizontal mapping at reference root height; rig reference
            # axes can lean slightly even for an upright character.
            axes=np.asarray(q.inverted().to_matrix()) @ text_adapter.SOURCE_TO_CANONICAL
            horizontal=axes[:2][:,[0,2]]*proportion/unit
            if abs(np.linalg.det(horizontal))<1.e-8:
                raise ValueError('角色方向不适合地面路径，请检查绑定参考姿态')
            origin=np.asarray(q.inverted() @ positions['hips'])/unit
            result=offsets[0].copy()
            result[[0,2]]+=np.linalg.solve(horizontal,np.asarray(world)[:2]-origin[:2])
            return result
        canonical=(q @ (Vector(world)*unit)-positions['hips'])/proportion
        return np.asarray(canonical) @ text_adapter.SOURCE_TO_CANONICAL + offsets[0]
    return target,mapping,q,rotations,point


def capture_pose(context):
    target,mapping,q,rotations,point=space(context)
    missing=[name for name in motion_asset.JOINTS[:22] if name not in mapping]
    if missing:
        raise ValueError('关键姿态需要完整身体映射，请先补齐绑定：'+', '.join(missing))
    delta=[]
    for key in motion_asset.JOINTS[:22]:
        pose_world=target.matrix_world @ target.pose.bones[mapping[key]].matrix
        rotation=(q @ pose_world.to_quaternion() @ rotations[key].inverted()).normalized()
        delta.append(list(rotation))
    root=point((target.matrix_world @ target.pose.bones[mapping['hips']].matrix).translation)
    return author.pose_from_canonical(delta,root).tolist(),target.name


def curve_points(obj):
    if obj is None or obj.type!='CURVE' or len(obj.data.splines)!=1:
        raise ValueError('请选择只有一条样条的曲线')
    if obj.modifiers:
        raise ValueError('路径曲线请先应用修改器，或复制一条纯曲线')
    spline=obj.data.splines[0]
    if spline.type=='BEZIER':
        points=list(spline.bezier_points)
        if not 2<=len(points)<=256:raise ValueError('曲线需要 2–256 个控制点')
        pairs=list(zip(points,points[1:]))
        if spline.use_cyclic_u:pairs.append((points[-1],points[0]))
        result=[]
        for a,b in pairs:
            for t in np.linspace(0,1,max(16,min(64,obj.data.resolution_u)),endpoint=False):
                result.append((1-t)**3*a.co+3*(1-t)**2*t*a.handle_right+3*(1-t)*t*t*b.handle_left+t**3*b.co)
        result.append(points[0].co if spline.use_cyclic_u else points[-1].co)
    elif spline.type=='POLY':
        if not 2<=len(spline.points)<=256:raise ValueError('曲线需要 2–256 个控制点')
        result=[p.co.xyz for p in spline.points]
        if spline.use_cyclic_u:result.append(result[0])
    else:
        raise ValueError('请将路径设为贝塞尔或多段线')
    return np.asarray([obj.matrix_world @ Vector(p) for p in result],dtype=float)


def duration_frames(value):
    return sum(round(p.duration*30) for p in value.segments) if value.mode=='SEQUENCE' else round(value.duration*30)


def path_samples(context, total=None):
    value=context.scene.octap_motion_text
    total=duration_frames(value) if total is None else total
    if total < 1:raise ValueError('请先设置动作时长')
    _target,_mapping,_q,_rots,point=space(context)
    poly=np.asarray([point(p, planar=True)[[0,2]] for p in curve_points(value.path_curve)])
    distance=np.r_[0,np.cumsum(np.linalg.norm(np.diff(poly,axis=0),axis=1))]
    valid=np.r_[True,np.diff(distance)>1.e-7]
    poly,distance=poly[valid],distance[valid]
    if len(poly)<2 or distance[-1]<.01:raise ValueError('路径在地面上的长度过短')
    samples=np.linspace(0,distance[-1],total)
    return np.stack([np.interp(samples,distance,poly[:,d]) for d in range(2)],axis=1)


def resolved_pose(context, pose, xy=None):
    from .text_pose_math import pose_array, place_pose
    value=context.scene.octap_motion_text
    raw=pose_array(json.loads(pose.payload))
    frame=author.frame_at(pose.time,duration_frames(value))
    if pose.follow_path and value.path_mode=='CURVE':
        xy=path_samples(context) if xy is None else xy
        direction=xy[min(frame+1,len(xy)-1)]-xy[max(frame-1,0)]
        raw=place_pose(raw,xy[frame],direction if pose.follow_heading else None)
    return raw.tolist()


def input_key(value):
    """Small authoring definition only; no runtime, asset or model I/O in draw."""
    curve=None
    if value.path_mode=='CURVE' and value.path_curve:
        obj=value.path_curve
        curve=[obj.name,list(sum((list(row) for row in obj.matrix_world),[]))]
        for spline in obj.data.splines:
            points=spline.bezier_points if spline.type=='BEZIER' else spline.points
            curve.append([spline.type,spline.use_cyclic_u,[list(p.co) for p in list(points)[:256]]])
            if spline.type=='BEZIER':curve.append([[list(p.handle_left),list(p.handle_right)] for p in list(points)[:256]])
    return author.digest({'mode':value.mode,'prompt':value.prompt,'duration':value.duration,'seed':value.seed,
        'segments':[(p.prompt,p.duration) for p in value.segments], 'transition':value.transition,
        'continue':value.continue_previous,'path_mode':value.path_mode,'curve':curve,
        'waypoints':[(p.time,list(p.position)) for p in value.waypoints],
        'poses':[(p.time,p.kind,p.payload,p.follow_path,p.follow_heading) for p in value.poses]})


def snapshot(context):
    value=context.scene.octap_motion_text
    rows=[{'prompt':p.prompt,'duration':p.duration} for p in value.segments] if value.mode=='SEQUENCE' else [{'prompt':value.prompt,'duration':value.duration}]
    authored=value.mode=='SEQUENCE' or value.continue_previous or value.path_mode!='NONE' or len(value.poses)>0
    result={'prompt':value.prompt,'duration':value.duration,'seed':value.seed,'input_key':input_key(value)}
    if not authored:return result
    spec={'contract':author.CONTRACT,'segments':rows,'transition':value.transition,'constraints':[],
          'preserve_root':value.path_mode!='NONE' or bool(value.poses) or value.continue_previous}
    result['authoring']=spec
    total=author.plan(result)['frames']
    xy=None
    if value.continue_previous:
        if not value.result_path:raise ValueError('请先生成一段动作，再续接')
        roots,_local,_meta=author.load_prefix(value.result_path)
        if len(roots)+total>author.MAX_FRAMES:raise ValueError('续接后总时长不能超过 60 秒')
        spec['prefix']=value.result_path
    if value.path_mode!='NONE':
        _target,_mapping,_q,_rots,point=space(context)
        if value.path_mode=='CURVE':
            xy=path_samples(context,total)
            spec['constraints'] += [{'kind':'PATH','time':i/30,'position':p.tolist()} for i,p in enumerate(xy)]
            direction=xy[1]-xy[0]
            spec['heading']=math.atan2(direction[0],direction[1])
        else:
            if not 1<=len(value.waypoints)<=19:raise ValueError('请添加 1–19 个路点')
            spec['constraints'] += [{'kind':'WAYPOINT','time':p.time,'position':point(p.position, planar=True)[[0,2]].tolist()} for p in value.waypoints]
    for pose in value.poses:
        if not pose.payload:raise ValueError('关键姿态尚未捕获')
        spec['constraints'].append({'kind':pose.kind,'time':pose.time,'pose':resolved_pose(context,pose,xy)})
    author.constraint_arrays(author.plan(result))
    return result


def control(layout,action,icon='NONE',text='',index=-1,selected=False):
    op=layout.operator('octap_motion.text_control',text=text,icon=icon,depress=selected)
    op.action,op.index=action,index
    return op


class OM_OT_TextControl(bpy.types.Operator):
    bl_idname='octap_motion.text_control'
    bl_label='动作创作'
    bl_options={'UNDO'}
    action:StringProperty()
    index:IntProperty(default=-1)

    def execute(self,context):
        value=context.scene.octap_motion_text
        try:
            from . import jobs
            if context.scene.octap_motion.busy or any(t.get('kind')=='text' for t in jobs._running.values()):
                raise ValueError('生成中，请稍后修改条件')
            if self.action=='SEGMENT_SELECT':
                if 0<=self.index<len(value.segments):value.segment_index=self.index
            elif self.action=='SEGMENT_ADD':
                if len(value.segments)>=16:raise ValueError('最多 16 段')
                row=value.segments.add();row.prompt=value.prompt;row.duration=value.duration
                value.segment_index=len(value.segments)-1
            elif self.action=='SEGMENT_REMOVE':
                if 0<=value.segment_index<len(value.segments):value.segments.remove(value.segment_index)
                value.segment_index=max(0,min(value.segment_index,len(value.segments)-1))
            elif self.action in ('SEGMENT_UP','SEGMENT_DOWN'):
                destination=value.segment_index+(-1 if self.action.endswith('UP') else 1)
                if 0<=value.segment_index<len(value.segments) and 0<=destination<len(value.segments):
                    value.segments.move(value.segment_index,destination);value.segment_index=destination
            elif self.action=='WAYPOINT_ADD':
                if len(value.waypoints)>=19:raise ValueError('最多 19 个路点')
                next_time=(value.waypoints[-1].time+1 if value.waypoints else
                           max(0,(context.scene.frame_current-context.scene.frame_start)/(context.scene.render.fps/context.scene.render.fps_base)))
                row=value.waypoints.add();row.position=context.scene.cursor.location
                row.time=min(60,next_time)
            elif self.action=='WAYPOINT_CURSOR':value.waypoints[self.index].position=context.scene.cursor.location
            elif self.action=='WAYPOINT_REMOVE':value.waypoints.remove(self.index)
            elif self.action in ('POSE_ADD','POSE_REFRESH'):
                if self.action=='POSE_ADD' and len(value.poses)>=19:raise ValueError('最多 19 个关键姿态')
                payload,target=capture_pose(context)
                from . import text_pose_math
                import uuid
                reference=text_pose_math.source_to_world(space(context)[-1]).tolist()
                from . import pose_markers
                shape=pose_markers.capture_shape(context)
                if self.action=='POSE_ADD':
                    row=value.poses.add();row.kind=value.pose_kind;row.time=value.pose_time
                    row.identity=uuid.uuid4().hex;row.title=f'姿态{len(value.poses):02d}'
                    row.follow_path=True
                else:row=value.poses[self.index]
                row.payload=json.dumps(payload,separators=(',',':'));row.target_name=target
                row.reference_space=json.dumps(reference);row.source_frame=context.scene.frame_current
                old_shape=row.shape;row.shape=shape
                if old_shape and old_shape.users==0:bpy.data.meshes.remove(old_shape)
                value.pose_index=len(value.poses)-1 if self.action=='POSE_ADD' else self.index
            elif self.action=='POSE_REMOVE':
                old_shape=value.poses[self.index].shape;value.poses.remove(self.index)
                if old_shape and old_shape.users==0:bpy.data.meshes.remove(old_shape)
                value.pose_index=max(0,min(value.pose_index,len(value.poses)-1))
            elif self.action=='POSE_FOCUS':
                from . import pose_markers
                pose_markers.focus(context,self.index)
            elif self.action=='POSE_SELECT':
                for obj in context.selected_objects:
                    if obj.get('octap_pose_guide'):obj.select_set(False)
                value.pose_index=self.index
            from . import pose_markers
            pose_markers.sync(context,force=True)
            return {'FINISHED'}
        except Exception as exc:
            self.report({'ERROR'},str(exc));return {'CANCELLED'}


def draw_inputs(column,context):
    value=context.scene.octap_motion_text
    row=column.row(align=True);row.prop(value,'mode',expand=True)
    if value.mode=='SEQUENCE':
        row=column.row(align=True)
        row.template_list('OM_UL_TextSegments','',value,'segments',value,'segment_index',rows=3,maxrows=5)
        buttons=row.column(align=True)
        buttons.ui_units_x=1.3
        for action,icon in [('ADD','ADD'),('REMOVE','REMOVE'),('UP','TRIA_UP'),('DOWN','TRIA_DOWN')]:
            control(buttons,'SEGMENT_'+action,icon)
        total=sum(row.duration for row in value.segments)
        column.label(text=f'共 {total:g} 秒',icon='TIME')
    row=column.row(align=True)
    row.prop(value,'continue_previous',text='延续')
    if value.mode=='SINGLE':
        if hasattr(column,'slider_track'):
            row.prop(value,'duration',text='',suffix='s',fixed_width=70)
            column.slider_track(value,'duration')
        else:row.prop(value,'duration',text='s',slider=True)
    if value.continue_previous:
        column.label(text=f'前段 {value.result_duration:g} 秒保持',icon='INFO')


def draw_conditions(column,context):
    value=context.scene.octap_motion_text
    column.prop(value,'controls_expanded',emboss=False,icon='TRIA_DOWN' if value.controls_expanded else 'TRIA_RIGHT')
    if not value.controls_expanded:return
    box=column.box();box.prop(value,'path_mode',text='路径')
    if value.path_mode=='CURVE':box.prop(value,'path_curve',text='曲线')
    elif value.path_mode=='WAYPOINTS':
        for i,point in enumerate(value.waypoints):
            row=box.row(align=True);row.prop(point,'time');control(row,'WAYPOINT_CURSOR','PIVOT_CURSOR',index=i);control(row,'WAYPOINT_REMOVE','X',index=i)
            box.prop(point,'position',text='')
        control(box,'WAYPOINT_ADD','ADD','从 3D 游标添加路点')
    box=column.box();box.label(text='关键姿态')
    row=box.row(align=True)
    if hasattr(row,'slider_track'):
        track=row.column(align=True);track.scale_y=26/16
        track.slider_track(value,'pose_time')
        row.prop(value,'pose_time',text='',suffix='s',fixed_width=70)
    else:row.prop(value,'pose_time',text='',slider=True)
    box.prop(value,'pose_kind',text='')
    control(box,'POSE_ADD','ADD','添加当前姿态')
    if not value.poses:box.label(text='停在喜欢的一帧，或摆好姿势后添加')
    for i,pose in enumerate(value.poses):
        card=box.box();row=card.row(align=True)
        control(row,'POSE_FOCUS','NONE',f'{i+1:02d}',index=i,selected=i==value.pose_index)
        row.prop(pose,'title',text='');row.prop(pose,'time',text='秒')
        if pose.time > duration_frames(value)/30:card.label(text='超出动作时长，请调整秒数',icon='ERROR')
        if i==value.pose_index:
            row=card.row(align=True);row.prop(pose,'kind',text='')
            control(row,'POSE_REFRESH','FILE_REFRESH','更新',index=i)
            control(row,'POSE_REMOVE','X','删除',index=i)
            if value.path_mode=='CURVE':
                row=card.row(align=True);row.prop(pose,'follow_path');row.prop(pose,'follow_heading')
    if value.poses:
        box.prop(value,'pose_display',text='显示标记')
        if value.pose_marker_error:box.label(text=value.pose_marker_error,icon='ERROR')
        box.label(text='点击序号定位；秒数从新增动作开始')


CLASSES=(OM_TextSegment,OM_TextWaypoint,OM_TextPose,OM_UL_TextSegments,OM_OT_TextControl)
