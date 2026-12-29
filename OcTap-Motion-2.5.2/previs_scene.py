"""Independent, reversible film-previs scene with native cameras and FK actions."""
import json,uuid
from pathlib import Path
import numpy as np

OWNER='octap_previs_owner'
SCREEN_FIRST_GROUND = True
LIMB_GROUND_MODE = 'OFF'  # FULL and UNSEEN failed the visible-mesh floor gate.
SOURCE_TORSO_FIT = True
TRUSTED_SUPPORT_FLOOR = True
_undo_views = {}
_undo_from = {}


def _viewport_modes(screen):
    return [dict(index=i,screen=screen.name,perspective=area.spaces.active.region_3d.view_perspective)
            for i,area in enumerate(screen.areas) if area.type=='VIEW_3D']


def _set_views(window,views,default=None):
    modes={v['index']:v['perspective'] for v in views if v.get('screen',window.screen.name)==window.screen.name}
    for i,area in enumerate(window.screen.areas):
        if area.type=='VIEW_3D':
            mode=modes.get(i,default)
            if mode=='CAMERA' and not window.scene.camera:mode='PERSP'
            if mode:area.spaces.active.region_3d.view_perspective=mode
        area.tag_redraw()


def switch_scene(context, scene):
    """Activating a scene re-evaluates its keyed channels, including unsaved pose edits."""
    import bpy
    from .agent_animation import capture_placements, restore_placements
    if not bpy.app.background:
        window = context.window
        _undo_views.setdefault(window.as_pointer(),{})[window.scene.name_full] = _viewport_modes(window.screen)
    placements=capture_placements(scene)
    context.window.scene=scene
    context.view_layer.update()
    restore_placements(placements)
    context.view_layer.update()


def remember_undo_views(_):
    import bpy
    _undo_from.clear()
    for window in bpy.context.window_manager.windows:
        views = _undo_views.get(window.as_pointer())
        if views is None:
            continue
        name = window.scene.name_full
        _undo_from[window.as_pointer()] = name
        views[name] = _viewport_modes(window.screen)


def restore_undo_views(_):
    import bpy
    for window in bpy.context.window_manager.windows:
        key = window.as_pointer()
        name = window.scene.name_full
        if key in _undo_from and name != _undo_from[key]:
            views = _undo_views[key].get(name)
            if views is not None:
                _set_views(window,views)
    _undo_from.clear()


def reset_undo_views(_):
    _undo_views.clear()
    _undo_from.clear()


def return_to_source(context):
    scene=context.scene
    source=scene.octap_motion_shots.original_scene
    if scene.get('octap_previs_transaction') or not scene.get('octap_previs_result'):
        raise ValueError('请先应用或取消预演')
    if scene.get('octap_agent_prop_preview'):raise ValueError('请先应用或取消握持预览')
    if scene.get('octap_previs_replacement'):raise ValueError('请先应用或取消换角预览')
    if source is None or source==scene:raise ValueError('此工程缺少原场景')
    scene['octap_previs_edit_views']=json.dumps(_viewport_modes(context.window.screen))
    source.octap_motion_shots.applied_scene=scene
    switch_scene(context,source)
    _set_views(context.window,[],default='PERSP')


def applied_for(source,result=None):
    """Prefer the last applied/visited copy; legacy files only have a forward link."""
    import bpy
    def matches(scene):
        return (scene is not None and scene!=source and scene.octap_motion_shots.original_scene==source
                and scene.get('octap_previs_result') and not scene.get('octap_previs_transaction')
                and not scene.get('octap_previs_replacement')
                and (result is None or scene['octap_previs_result']==result))
    last=source.octap_motion_shots.applied_scene
    if matches(last):return last
    candidates=[scene for scene in bpy.data.scenes if matches(scene)]
    if len(candidates)==1:return candidates[0]
    if candidates:raise ValueError('有多个已应用预演，请从右上角场景列表选择，再点「返回原场景」')
    return None


def revisit(context,scene):
    if scene is None or scene.octap_motion_shots.original_scene!=context.scene:
        raise ValueError('此工程缺少对应的已应用预演')
    scene['octap_previs_source_views']=json.dumps(_viewport_modes(context.window.screen))
    context.scene.octap_motion_shots.applied_scene=scene
    switch_scene(context,scene)
    _set_views(context.window,json.loads(scene.get('octap_previs_edit_views','[]')),default='CAMERA')


def validate(path,retake=None):
    if str(path).startswith('//'):
        import bpy
        path=bpy.path.abspath(str(path))
    value=json.loads(Path(path).read_text(encoding='utf8'))
    if value.get('schema')!='octap-previs-1' or not value.get('shots'):raise ValueError('镜头预演数据无效')
    if not 1<=value.get('fps',0)<=240 or min(value.get('width',0),value.get('height',0))<=0:raise ValueError('视频尺寸或帧率无效')
    last=0
    for shot in value['shots']:
        if shot['first']!=last or shot['end']<=last:raise ValueError('镜头时间轴不连续')
        last=shot['end']
        if retake and str(shot['id'])!=str(retake):continue
        with np.load(shot['camera'],allow_pickle=False) as data:
            n=shot['end']-shot['first']
            if shot.get('local_motion'):
                from . import previs_insert_geometry
                previs_insert_geometry.validate(shot['local_motion'],n)
            if data['camera_to_world'].shape!=(n,4,4) or data['timestamps_s'].shape!=(n,) or not np.isfinite(data['camera_to_world']).all():raise ValueError('相机轨迹无效')
            K=data['intrinsics'];t=data['timestamps_s']
            if K.shape!=(3,3) or not np.isfinite(K).all() or min(K[0,0],K[1,1])<=0 or not np.isclose(K[0,0],K[1,1]):raise ValueError('相机内参无效')
            if 'intrinsics_frames' in data:
                ks=data['intrinsics_frames']
                if ks.shape!=(n,3,3) or not np.isfinite(ks).all() or np.any(ks[:,0,0]<=0) or not np.allclose(ks[:,0,0],ks[:,1,1]):raise ValueError('相机逐帧内参无效')
            if not np.isfinite(t).all() or not np.allclose(t,np.arange(n)/value['fps'],atol=.002):raise ValueError('相机时间轴无效')
            R=data['camera_to_world'][:,:3,:3]
            if not np.allclose(R.transpose(0,2,1)@R,np.eye(3),atol=1e-4) or not np.allclose(np.linalg.det(R),1,atol=1e-4):raise ValueError('相机旋转无效')
        for actor in shot['actors']:
            interval=actor.get('presence',{}).get('visible_range')
            if interval is not None and not (isinstance(interval,list) and len(interval)==2
                    and all(type(v) is int for v in interval) and 0<=interval[0]<interval[1]<=n):
                raise ValueError('人物入场范围无效')
            with np.load(actor['data'],allow_pickle=False) as data:
                indices=data['indices'];count=len(indices)
                if not count or (np.diff(indices)<=0).any() or indices[0]<0 or indices[-1]>=n:raise ValueError('人物时间范围无效')
                if data['world_rotations'].shape!=(count,24,3,3) or data['root_positions'].shape!=(count,3):raise ValueError('人物轨迹无效')
                if not np.isfinite(data['world_rotations']).all() or not np.isfinite(data['root_positions']).all():raise ValueError('人物轨迹包含无效值')
    if last!=value['frames']:raise ValueError('镜头时间轴不完整')
    return value


def bake(context,rig,rotations,roots,frames,*,source_pose=False,diagnostics=None,guard=None,digits=None):
    import bpy
    from mathutils import Matrix,Vector
    from .base_bodies import NAMES,MODEL_TO_BODY
    from .previs_geometry import PARENTS
    from .previs_deck_contact import _positions
    from .motion_asset_blender import write_action_samples
    bones=[rig.data.bones[name] for name in NAMES]
    rest=np.array([bone.head_local[:] for bone in bones])@MODEL_TO_BODY
    if source_pose and rig.get('octap_block_preset'):
        from .previs_shape_calibration import calibrate
        if diagnostics is None:
            rotations,roots=calibrate(rig,rotations,roots,rest)
        else:
            with diagnostics.measure('小人姿态校准'):
                rotations,roots=calibrate(rig,rotations,roots,rest)
    from .previs_characters import stabilize_rotations
    rotations=stabilize_rotations(rig,rotations)
    if guard is not None:
        rotations, roots = guard(rotations, roots)
    bind=[bone.matrix_local.copy() for bone in bones]
    parent_bind=[bone.parent.matrix_local.copy() if bone.parent else None for bone in bones]
    orient=np.array([matrix.to_3x3() for matrix in bind])
    joints=_positions(rotations,roots,rest)
    channels={name:np.zeros((len(frames),10)) for name in NAMES}
    if digits:channels.update(digits)
    master=rig.data.bones.get('motion_root') if rig.get('octap_block_preset') else None
    if master:
        channels[master.name]=np.tile([0.,0.,0.,1.,0.,0.,0.,1.,1.,1.],(len(frames),1))
        carrier=roots.copy()
        carrier[:,2]=joints[:,[4,5,7,8,10,11],2].min(1)-.025
        carrier-=np.asarray(master.head_local)
        channels[master.name][:,:3]=carrier@np.asarray(master.matrix_local.to_3x3())
    previous=[None]*len(bones)
    world=np.zeros((len(bones),4,4),dtype=np.float32)
    world[:,3,3]=1.
    for i in range(len(frames)):
        # Blender's matrix storage is float32. Construct one pose at a time;
        # its bone inheritance and decomposition still use Blender's own API.
        world[:,:3,:3]=rotations[i]@MODEL_TO_BODY.T@orient
        world[:,:3,3]=joints[i]
        mats=[Matrix(value) for value in world.tolist()]
        for j,name in enumerate(NAMES):
            kw={'parent_matrix':mats[PARENTS[j]],'parent_matrix_local':parent_bind[j]} if j else {}
            if master and j==0:
                parent=master.matrix_local.copy()
                parent.translation+=Vector(carrier[i])
                kw=dict(parent_matrix=parent,parent_matrix_local=master.matrix_local)
            local=bones[j].convert_local_to_pose(mats[j],bind[j],invert=True,**kw);loc,q,scale=local.decompose()
            if previous[j] is not None and q.dot(previous[j])<0:q.negate()
            previous[j]=q;channels[name][i]=(*loc,*q,*scale)
    action=bpy.data.actions.new('OcTap · 镜头动作');write_action_samples(action,rig,frames,channels,compact_static=True)
    for bone in rig.pose.bones:bone.rotation_mode='QUATERNION'
    return action


def _visibility(objects,first,end):
    # Each shot/run is visible only on its own source interval.
    for obj in objects:
        for frame,hidden in [(0,True),(first-1,True),(first,False),(end,True)]:
            obj.hide_viewport=obj.hide_render=hidden
            obj.keyframe_insert('hide_viewport',frame=frame);obj.keyframe_insert('hide_render',frame=frame)
        if obj.animation_data and obj.animation_data.action:
            from .compat import action_curves
            for curve in action_curves(obj.animation_data.action):
                if curve.data_path in {'hide_viewport','hide_render'}:
                    for key in curve.keyframe_points:key.interpolation='CONSTANT'


def _retake_room_surface(scene, row, prior_rows, pieces):
    """Register one cut without rebaking the edited mesh or any other cut's placement."""
    import bpy
    from . import previs_set_objects
    from .compat import action_curves
    asset=row['set_asset'];sid=str(row['shot_id']);start,end=row['frames']
    piece=pieces[0]
    previous_views=json.loads(piece.get('octap_set_views','[]')) or [str(piece.get('octap_blockout_shot',''))]
    if any((json.loads(o.get('octap_set_views','[]')) or [str(o.get('octap_blockout_shot',''))])!=previous_views
           for o in pieces):return False
    sources=sorted((r for r in prior_rows if r.get('set_asset')==asset and r['name']==row['name']
                    and str(r.get('shot_id')) in previous_views),key=lambda r:r['frames'][0])
    if not sources:return False
    # Placement controllers retain the last cut's transform during a hidden interval.
    basis=next((r for r in reversed(sources) if r['frames'][0]<=start),sources[0])
    _,solutions=previs_set_objects.layout([basis,row])
    if basis['id'] not in solutions:return False
    matrix=solutions[basis['id']][1][-1][3]
    owner=piece.get('octap_blockout_owner')
    roots=set()
    for obj in pieces:
        root=obj
        while root.parent and root.parent.type=='EMPTY' and root.parent.get('octap_blockout_owner')==owner:
            root=root.parent
        if root.parent:return False
        roots.add(root)
    # Only our room layer is replaced on a later retake of the same cut. User
    # transforms and the original controller keys remain on their own objects.
    layer=next((o for o in scene.objects if o.get('octap_room_layer_asset')==asset
                and o.get('octap_room_layer_shot')==sid),None)
    scene.frame_set(start)
    if layer is not None:
        outer=layer.parent
        if outer is None:return False
        parent=outer.parent
        roots=set(layer.children)
        matrix=matrix@np.asarray(outer.matrix_local)@np.asarray(layer.matrix_local)
    else:parent=None
    if not np.allclose(matrix,np.eye(4),atol=1e-7) or layer is not None:
        collection=piece.users_collection[0]
        before=set(collection.objects)
        placements=[('before',start-1,start,np.eye(4)),(sid,start,end,matrix),('after',end,end+1,np.eye(4))]
        previs_set_objects.place(collection,[],asset,placements,owner)
        new_inner=next(o for o in set(collection.objects)-before if o.parent)
        new_inner.parent.parent=parent
        new_inner['octap_room_layer_asset']=asset;new_inner['octap_room_layer_shot']=sid
        for obj in roots:obj.parent=new_inner
        if layer is not None:
            bpy.data.objects.remove(layer,do_unlink=True);bpy.data.objects.remove(outer,do_unlink=True)
    if sid not in previous_views:
        scene.frame_set(end)
        restore={o:(o.hide_viewport,o.hide_render) for o in pieces}
        for obj in pieces:
            ad=obj.animation_data
            if ad and ad.action and ad.action.users>1:ad.action=ad.action.copy()
            for name,value in zip(('hide_viewport','hide_render'),restore[obj]):
                for f,v in ((start,False),(end,value)):
                    setattr(obj,name,v);obj.keyframe_insert(data_path=name,frame=f)
            ad=obj.animation_data
            for curve in action_curves(ad.action,ad.action_slot):
                if curve.data_path in ('hide_viewport','hide_render'):
                    for key in curve.keyframe_points:
                        if key.co.x in (start,end):key.interpolation='CONSTANT'
            obj['octap_set_views']=json.dumps(sorted([*previous_views,sid],
                key=lambda key: (0,int(key)) if str(key).isdigit() else (1,str(key))))
            if 'octap_blockout_shot' in obj:del obj['octap_blockout_shot']
            if 'octap_previs_shot_id' in obj:del obj['octap_previs_shot_id']
    return True


def _retake_blockout(context,old,blockout,retake):
    from . import blockout_scene
    from .storage import read_json
    scene=context.scene;sid=str(retake)
    old_spec=json.loads(scene.get('octap_blockout_spec','{}'))
    rows=[r for r in blockout['objects'] if str(r.get('shot_id'))==sid]
    prior=read_json(old.get('octap_previs_result',''),{}) or {}
    prior_rows=(read_json(prior['blockout'],{}) or {}).get('objects',[]) if prior.get('blockout') else []
    shared_assets={o.get('octap_set_asset') for o in scene.objects if o.get('octap_set_views')}
    kept=[r for r in old_spec.get('objects',[]) if str(r.get('shot_id'))==sid and r.get('set_asset') in shared_assets]
    protected={r['name'] for r in kept}
    room=any(str(r.get('shot_id'))==sid and r.get('returning_room') for r in blockout.get('reports',[]))
    restored=[];add=[]
    for row in rows:
        asset=row.get('set_asset')
        if room and asset and row['name'] in {'室内远墙','地面'}:
            if any(r['name']==row['name'] and r.get('set_asset')!=asset for r in kept):
                # An edited shared surface already serves this cut under another
                # identity. Do not overlay a second wall or detach its neighbor views.
                continue
            pieces=[o for o in scene.objects if o.type=='MESH' and o.get('octap_set_asset')==asset
                    and o.get('octap_blockout_owner')]
            if pieces and _retake_room_surface(scene,row,prior_rows,pieces):
                restored.append(row)
                continue
            if pieces and not any(str(r.get('set_asset'))==asset for r in kept):
                # Incompatible or manually reparented source. Keep that source intact
                # and give the new cut a separately editable surface instead.
                add.append(dict(row,set_asset=asset+'/cut-'+sid))
                continue
        if asset not in shared_assets and row['name'] not in protected:add.append(row)
    replaced={r['set_asset'] for r in restored}
    old_spec['objects']=[r for r in old_spec.get('objects',[]) if str(r.get('shot_id'))!=sid
                         or (r in kept and r.get('set_asset') not in replaced)]+restored
    scene['octap_blockout_spec']=json.dumps(old_spec,ensure_ascii=False)
    if add:
        blockout_scene.preview(context,dict(blockout,objects=add),replace=False,only_new=True)
        blockout_scene.finish(context,True)


def begin(context,path,family=None,*,retake=None,preserve_existing_cast=False,diagnostics=None,progress=None,
          motionbricks_config=None):
    import bpy
    from mathutils import Matrix
    from . import previs_characters,previs_contact_native,previs_deck_contact,previs_door_hand,previs_project
    data=validate(path,retake);old=context.scene
    from .diagnostic_performance import Timeline
    perf = Timeline(diagnostics or Path(path).parent)
    if preserve_existing_cast and (not retake or not old.get('octap_previs_result')):
        raise ValueError('补回人物需要已有的镜头预演')
    model=None
    if family is None:
        motion_profile=data.get('motion_profile',old.octap_motion_shots.motion_mode)
        model=data.get('character_model',old.octap_motion_shots.standard_model)
        if motion_profile not in {'SIMPLIFIED','STANDARD'}:raise ValueError('动作版本无效')
        if model not in {'BASE_1','BASE_2','X_BOT','Y_BOT'}:raise ValueError('标准角色无效')
        family='BLOCK' if motion_profile=='SIMPLIFIED' else ('BASE' if model.startswith('BASE') else 'BOTS')
    elif family not in {'BASE','BOTS','BLOCK'}:raise ValueError('预演角色无效')
    if old.get('octap_previs_transaction') and not retake:raise ValueError('请先应用或取消当前镜头预演')
    pools=('objects','meshes','armatures','materials','actions','cameras','lights','shape_keys','worlds','images','collections')
    before={name:set(getattr(bpy.data,name)) for name in pools}
    if retake:
        bpy.ops.scene.new(type='FULL_COPY')
        scene=context.scene
        scene.name=f'OcTap · 镜头 {retake} 重算'
    else:scene=bpy.data.scenes.new('OcTap · 镜头预演')
    # FULL_COPY also duplicates user-authored objects and actions. Take the
    # exposure ownership boundary after the copy, before generating the cut.
    existing_objects = set(bpy.data.objects) if retake else before['objects']
    existing_actions = set(bpy.data.actions) if retake else before['actions']
    owner=uuid.uuid4().hex;scene[OWNER]=owner
    views=_viewport_modes(context.window.screen)
    scene['octap_previs_transaction']=json.dumps(dict(original=old.name,result=str(path),owner=owner,views=views,retake=retake))
    scene['octap_previs_result']=str(path)
    scene[previs_project.PROFILE]='SIMPLIFIED' if family=='BLOCK' else 'STANDARD'
    scene.octap_motion_shots.original_scene=old.octap_motion_shots.original_scene if retake else old
    if retake:scene['octap_retake_previous']=old
    switch_scene(context,scene)
    try:
        if preserve_existing_cast:
            from . import previs_cast_addition
            actual = previs_cast_addition.install(context, old, path, data, retake, family, model)
            transaction = json.loads(scene['octap_previs_transaction'])
            transaction['result'] = str(actual)
            scene['octap_previs_transaction'] = json.dumps(transaction)
            scene['octap_previs_result'] = str(actual)
            previs_project.capture(scene)
            previs_project.restore(scene)
            for name in pools:
                for block in set(getattr(bpy.data,name))-before[name]:
                    block[OWNER] = owner
            return scene
        saved_cast = []
        if any(shot.get('cast_additions') for shot in data['shots']):
            from . import previs_cast_addition
            data_with_additions = data
            data, saved_cast = previs_cast_addition.separate_saved(data, retake)
        if not retake:
            scene.render.engine=old.render.engine
            scene.unit_settings.system='METRIC';scene.unit_settings.scale_length=1
            scene.render.fps=round(data['fps']);scene.render.fps_base=scene.render.fps/data['fps']
            scene.frame_start=1;scene.frame_end=data['frames']
            scene.render.resolution_x=data['width'];scene.render.resolution_y=data['height'];scene.render.resolution_percentage=100
            scene.world=bpy.data.worlds.new('OcTap · 预演背景');scene.world.color=(.035,.04,.05)
        scene.octap_motion.video_path=data['source'];scene.octap_motion_shots.expanded=True
        measured_cast = []
        contact_shots = {str(row['id']) for row in data['shots']
                         if any(group.get('adopted_ranges') for group in row.get('contact_groups', ()))}
        assembly_trace = None
        if not retake and not preserve_existing_cast:
            from .previs_adaptation import reference_guard_baseline
            from .previs_step_guard import AssemblyTrace
            assembly_trace = AssemblyTrace(path, data)
        protected_travellers, retired_travel_actions = {}, []
        from . import previs_cast
        if not retake:
            previs_cast.copy_settings(old.octap_motion_shots,scene.octap_motion_shots)
            if old.octap_motion_shots.is_property_set('show_reference'):
                scene.octap_motion_shots.show_reference=old.octap_motion_shots.show_reference
            scene.octap_motion.render_template=old.octap_motion.render_template
            scene.octap_motion.render_appearance=old.octap_motion.render_appearance
        scene.octap_motion_shots.character_family=family
        scene.octap_motion_shots.block_model=data.get('block_model','CLASSIC')
        if model:scene.octap_motion_shots.standard_model=model
        scene.octap_motion_shots.include_blockout=bool(data.get('include_blockout',old.octap_motion_shots.include_blockout))
        scene.octap_motion_shots.enhanced_blockout=data.get('enhanced_blockout',True)
        scene.octap_motion_shots.height_scaling=bool(data.get('height_scaling',old.octap_motion_shots.height_scaling))
        blockout=None
        if data.get('blockout') and scene.octap_motion_shots.include_blockout:
            blockout=json.loads(Path(data['blockout']).read_text('utf8'))
        coverage={str(row['shot_id']):row['ground_edge_coverage'] for row in (blockout or {}).get('reports',())
                  if row.get('ground_edge_coverage',{}).get('state')=='covered'}
        surfaces=previs_deck_contact.confirmed_surfaces(blockout or {})
        hands={(report['shot_id'],hand['person_id']):hand for report in (blockout or {}).get('reports',[])
               if (hand:=report.get('door_hand_contact',{})).get('targets') and hand.get('person_id')}
        scene.octap_motion_shots.held_prop_mode=data.get('held_prop_mode','AUTO')
        scene.octap_motion_shots.people_focus=data.get('people_focus','ALL')
        shared_landmarks={}
        continuity=data.get('scene_continuity') or {}
        source_views={str(v['shot']):v for v in continuity.get('views',[])}
        semantic=continuity.get('performance_candidates') or {}
        valid_semantic=(semantic.get('state')=='observed' and continuity.get('cut_key')
                        and data.get('source_sha256') and semantic.get('cut_key')==continuity['cut_key']
                        and semantic.get('source_sha256')==data['source_sha256'])
        layouts={str(v['shot']):v.get('layout') for v in semantic.get('shots',[])} if valid_semantic else {}
        if not retake and scene.octap_motion_shots.cast_lead_only:
            from .my_characters import lead_identity
            scene.octap_motion_shots.lead_identity=lead_identity(data['shots'])
        tiered_shots = set()
        for shot_index,shot in enumerate(data['shots']):
            if retake and shot_index+1!=retake:continue
            from . import previs_retake
            if retake:
                from . import previs_traveller_pose
                protected_travellers, retired_travel_actions = previs_traveller_pose.prepare_retake(scene, shot, before)
            previous_marker=previs_retake.remove_cut(scene,shot,before) if retake else None
            shot_before=set(scene.objects)
            camera_data=np.load(shot['camera'],allow_pickle=False);K=camera_data['intrinsics'];times=camera_data['timestamps_s'];frames=1+(times+shot['start_seconds'])*data['fps']
            display_cameras=camera_data['camera_to_world']
            trace_K = (camera_data['intrinsics_frames'] if 'intrinsics_frames' in camera_data
                       else np.broadcast_to(K, (len(frames),3,3)))
            from . import previs_driving_interior
            settings=scene.octap_motion_shots
            stock_cabin=(family=='BLOCK' and data.get('block_model') in ('REFERENCE','RIGIFY')
                         and not preserve_existing_cast and settings.cast_source!='SCENE'
                         and not any(row.target for row in settings.cast_overrides))
            cabin_fit=previs_driving_interior.prepare(shot,data,layouts.get(str(shot['id']))) if stock_cabin else None
            constructed = any(group.get('construction_ranges') for group in shot.get('contact_groups', ()))
            source_contact, sole_pixels = {}, {}
            screen_ground = False
            if SCREEN_FIRST_GROUND and not retake and not preserve_existing_cast and family == 'BLOCK' and blockout:
                from . import previs_floor_contact, previs_limb_ground, previs_source_joints
                screen_ground = previs_floor_contact.general_support(shot, blockout, layouts.get(str(shot['id'])))
                if screen_ground:
                    contact_faces = previs_floor_contact.ground_faces(blockout, shot['id'])
                    screen_ground = bool(contact_faces)
                    root_budget = max(6., .012*data['height'])
            contact_reference, pending_contact = {}, []
            floor_frame=None
            if family=='BLOCK' and blockout and not shot.get('gravity_orientation'):
                from . import previs_floor_depth
                floor_frame=previs_floor_depth.support_frame(shot,blockout,camera_data,(data['width'],data['height']),data['fps'])
                if floor_frame is not None:display_cameras=floor_frame @ display_cameras
            if cabin_fit and (cabin_fit['window'] or {}).get('steady_mount'):
                display_cameras=np.repeat(display_cameras[len(display_cameras)//2:len(display_cameras)//2+1],len(frames),axis=0)
            if (stock_cabin and shot.get('foot_contact_mode') and floor_frame is None
                    and not shot.get('gravity_orientation') and Path(shot['footwear_detail']).is_file()):
                from . import previs_leg_insert
                display_cameras=previs_leg_insert.support_views(display_cameras,shot['foot_contact_mode'])
            from .storage import read_json
            people_manifest = read_json(shot['role_manifest'], {}) if shot.get('role_manifest') else {}
            role_tracks = {t['id']: t for t in people_manifest.get('tracks', [])
                           if t.get('role_type') == 'anthropomorphic'}
            starts=[]
            for actor in shot['actors']:
                with np.load(actor['data'],allow_pickle=False) as p:starts.append(int(p['indices'][0]))
            edge_hold=min(starts,default=0)
            if edge_hold>data['fps']*.3:edge_hold=0
            cam=bpy.data.objects.new('镜头 '+shot['id'],bpy.data.cameras.new('镜头 '+shot['id']));scene.collection.objects.link(cam)
            place=source_views.get(str(shot['id']),{}).get('place')
            if place:
                cam['octap_scene_place']=place
            cam.data.sensor_fit='HORIZONTAL';cam.data.sensor_width=36;cam.data.lens=float(K[0,0]*36/data['width']);cam.data.shift_x=float((data['width']/2-K[0,2])/data['width']);cam.data.shift_y=float((K[1,2]-data['height']/2)/data['width'])
            from .previs_exterior import CLIP_NEAR, CLIP_FAR
            floor_coverage=coverage.get(str(shot['id']),{})
            cam.data.clip_start=CLIP_NEAR;cam.data.clip_end=floor_coverage.get('clip_depth_m',CLIP_FAR)
            cam.rotation_mode='QUATERNION';lastq=None
            if floor_frame is not None:cam['octap_depth_support_plane']=True
            for ci,(frame,matrix) in enumerate(zip(frames,display_cameras)):
                loc,q,_=Matrix(matrix.tolist()).decompose()
                if lastq is not None and lastq.dot(q)<0:q.negate()
                lastq=q.copy();cam.location=loc;cam.rotation_quaternion=q
                cam.keyframe_insert('location',frame=frame);cam.keyframe_insert('rotation_quaternion',frame=frame)
                if 'intrinsics_frames' in camera_data:
                    cam.data.lens=float(camera_data['intrinsics_frames'][ci,0,0]*36/data['width']);cam.data.keyframe_insert('lens',frame=frame)
            from .compat import action_curves
            for curve in action_curves(cam.animation_data.action):
                for key in curve.keyframe_points:key.interpolation='LINEAR'
            if cam.data.animation_data and cam.data.animation_data.action:
                for curve in action_curves(cam.data.animation_data.action):
                    for key in curve.keyframe_points:key.interpolation='LINEAR'
            marker=previous_marker or scene.timeline_markers.new('镜头 '+shot['id'],frame=shot['first']+1);marker.camera=cam
            if scene.camera is None:scene.camera=cam
            cast=[]
            face_targets={}
            folded_observations={}
            partner_observations={}
            upright_gaps={}
            profile_targets={}
            outlines={}
            travelling=bool(read_json(shot['quality'],{}).get('background_travel_v1')) if shot.get('quality') else False
            entry_targets={}
            paired_heads = {}
            pair = shot.get('paired_head_framing')
            if family == 'BLOCK' and pair and Path(pair['path']).is_file():
                with np.load(pair['path'], allow_pickle=False) as evidence:
                    paired_heads = {name:evidence[name] for name in evidence.files}

            from . import previs_paired_heads
            pair_ids = previs_paired_heads.members(pair if paired_heads else None, shot['actors'])
            settings=scene.octap_motion_shots
            crop_guides = {}
            crop_targets = (previs_paired_heads.close_pair(shot,data,camera_data,crop_guides)
                            if family=='BLOCK' and not paired_heads and not preserve_existing_cast
                            and settings.cast_source!='SCENE' else {})
            if (family=='BLOCK' and not paired_heads and not crop_targets and not preserve_existing_cast
                    and settings.cast_source!='SCENE'):
                from . import previs_tiered_portraits
                crop_targets = previs_tiered_portraits.targets(shot,data)
                if crop_targets:
                    tiered_shots.add(shot['id'])
            footwear=bool(shot.get('footwear_detail') and family=='BLOCK' and not preserve_existing_cast
                          and Path(shot['footwear_detail']).is_file() and data.get('block_model') in ('REFERENCE','RIGIFY')
                          and settings.cast_source!='SCENE' and not any(row.target for row in settings.cast_overrides))
            for segment,actor in enumerate(shot['actors']):
                if footwear:continue
                inferred_partial = actor.get('exposure_outline') or actor.get('occluded_passer') or (actor.get('schematic') and actor.get('edge_framing'))
                if inferred_partial and family!='BLOCK':continue
                kind=('BASE_2' if model in {'BASE_2','X_BOT'} else 'BASE_1') if model and family!='BLOCK' else actor['kind']
                created=previs_characters.create(context,family,kind,actor.get('color_id',actor['id']),display_color_id=actor.get('display_color_id'),height_scale=actor.get('height_scale',1.));rig=created['armature'];rig.name=f"镜头 {shot['id']} · 人物 {actor['id']}";rig['octap_previs_actor']=actor['id']
                rig['octap_previs_actor_segment']=segment
                if not rig.get('octap_custom_character'):
                    measured_cast.append((cam, rig, shot, actor))
                rig['octap_previs_character_family']='CUSTOM' if rig.get('octap_custom_character') else family;rig[previs_project.PROFILE]=scene[previs_project.PROFILE]
                rig['octap_previs_character_model']=model if family!='BLOCK' and model else kind
                rig['octap_previs_schematic']=actor.get('schematic',False)
                if inferred_partial and (rig.get('octap_block_preset')!='REFERENCE' or rig.get('octap_custom_character')):
                    for obj in created['objects']:obj.hide_viewport=obj.hide_render=True
                    continue
                if actor.get('exposure_profile') and (rig.get('octap_block_preset')!='REFERENCE' or rig.get('octap_custom_character')):
                    witness=actor['exposure_profile']
                    actor=dict(actor,data=witness['source'],presence=witness['previous_presence'])
                if actor.get('countershot_source') and (rig.get('octap_block_preset')!='REFERENCE' or rig.get('octap_custom_character')):
                    actor=dict(actor,**actor['countershot_source'])
                with np.load(actor['data'],allow_pickle=False) as pose:
                    if 'entry_bounds' in pose:entry_targets[rig.name]=pose['entry_bounds']
                    indices=pose['indices'];roots=pose['root_positions'].copy()
                    calibrated_rotations = None
                    # Establish the observed portrait baseline before the motion guard.
                    # Depth fitted to a cropped partner is not a valid jitter reference.
                    if ((actor.get('portrait_relay') or actor['id'] in crop_targets)
                            and rig.get('octap_block_preset')=='REFERENCE' and not rig.get('octap_custom_character')):
                        from . import previs_portrait_framing
                        observed = (pose['portrait_framing'] if actor.get('portrait_relay')
                                    else crop_targets[actor['id']][indices])
                        calibrated_rotations = previs_characters.adapt_motion(rig,actor['kind'],pose['world_rotations'])
                        if actor.get('portrait_relay') and 'portrait_arms' in pose:
                            from . import previs_portrait_relay
                            calibrated_rotations = previs_portrait_relay.arms(
                                rig,calibrated_rotations,pose['portrait_arms'],camera_data['camera_to_world'][indices])
                        roots = previs_portrait_framing.rig_roots(rig,kind,calibrated_rotations,observed,
                            camera_data['camera_to_world'][indices],trace_K[indices])
                    capture = assembly_trace is not None and not rig.get('octap_custom_character')
                    if capture:
                        assembly_trace.arrays(rig, shot, actor, 'read_roots', indices, pose['world_rotations'],
                                              roots, camera_data['camera_to_world'], trace_K, source=True)
                    # Individual close-up reframing would change a multi-person
                    # scene's depth order and make a supported foreground actor drift.
                    if shot.get('framing_actor_count',len(shot['actors']))==1 and not actor.get('support') and not actor.get('complete_partial'):
                        roots=previs_characters.framing_roots(rig,actor['kind'],pose['world_rotations'],roots,camera_data['camera_to_world'][indices],K,data['width'],data['height'])
                        if capture:
                            _, roots = assembly_trace.arrays(rig, shot, actor, 'framing_roots', indices, pose['world_rotations'],
                                                  roots, camera_data['camera_to_world'], trace_K, source=True)
                    classic=rig.get('octap_previs_character_family')=='BLOCK' and rig.get('octap_block_preset','CLASSIC')=='CLASSIC'
                    if calibrated_rotations is not None:
                        rotations = calibrated_rotations
                    else:
                        rotations=pose['block_rotations'] if classic and 'block_rotations' in pose else previs_characters.adapt_motion(rig,actor['kind'],pose['world_rotations'])
                    flowed=actor.get('quality',{}).get('source_face_flow_frames') or []
                    if flowed and rig.get('octap_previs_character_family')=='BLOCK' and not classic:
                        # The block retargeter filters adjacent arm samples. Keep its
                        # former exit pose when only a face-texture tail was added.
                        prefix=int(np.searchsorted(indices,flowed[0]))
                        if 0<prefix<len(indices):
                            complete_report=rig.get('octap_block_motion_report')
                            rotations[:prefix]=previs_characters.adapt_motion(rig,actor['kind'],pose['world_rotations'][:prefix])
                            if complete_report is not None:
                                rig['octap_block_motion_report']=complete_report
                    rotations=previs_characters.adapt_bot_feet(rig,actor['kind'],rotations)
                    rotations=previs_characters.stabilize_rotations(rig,rotations)
                    if capture:
                        guard_baseline = reference_guard_baseline(rig, actor['kind'], pose['world_rotations'])
                        rotations, roots = assembly_trace.arrays(rig, shot, actor, 'adapt_motion', indices, rotations,
                                              roots, camera_data['camera_to_world'], trace_K,
                                              before_rotations=guard_baseline)
                    if (not rig.get('octap_custom_character')
                            and previs_contact_native.protected_intervals(shot, actor)):
                        contact_reference[rig.name] = (indices.copy(),rotations.copy(),roots.copy())
                    trusted = None
                    if screen_ground:
                        source_contact[rig.name] = previs_source_joints.observations(
                            shot, actor, (data['width'],data['height']), data['fps'])
                        trusted = previs_floor_contact.observed_points(
                            source_contact[rig.name][indices][:,[15,16]], data['width'], data['height'],confidence=.65).all(1)
                    aligned=previs_characters.align_block_feet(
                        rig,actor['kind'],pose['world_rotations'],rotations,roots,trusted=trusted)
                    if screen_ground:
                        lift, spent = previs_limb_ground.limit_root_z(
                            roots.astype(float), aligned[:,2]-roots[:,2], camera_data['camera_to_world'][indices],
                            trace_K[indices], root_budget, fps=data['fps'], indices=indices)
                        aligned = roots.copy()
                        aligned[:,2] += lift
                        sole_pixels[rig.name] = spent
                        rig['octap_ground_sole_budget_px'] = float(spent.max(initial=0.))
                    if actor.get('support'):
                        distance=np.maximum(actor['support']['first']-indices,indices-actor['support']['last']).clip(0)
                        blend=np.clip(distance/(data['fps']*.5),0,1);blend=blend*blend*(3-2*blend)
                        aligned=roots+(aligned-roots)*blend[:,None]
                    roots=pose['block_root_positions'].copy() if classic and 'block_root_positions' in pose and not screen_ground else aligned
                    if capture:
                        rotations, roots = assembly_trace.arrays(rig, shot, actor, 'align_block_feet', indices, rotations,
                                              roots, camera_data['camera_to_world'], trace_K)
                    if 'portrait_framing' in pose:
                        from . import previs_portrait_framing
                        ks=camera_data['intrinsics_frames'][indices] if 'intrinsics_frames' in camera_data else np.broadcast_to(K,(len(indices),3,3))
                        roots=previs_portrait_framing.rig_roots(rig,kind,rotations,pose['portrait_framing'],
                            camera_data['camera_to_world'][indices],ks,measured_eyes=pose.get('portrait_eye_centers'))
                    rotations,roots=previs_deck_contact.adapt(created,actor,shot['id'],surfaces,indices,rotations,roots,data['fps'])
                    people=actor.get('source_person_ids',[])
                    if len(people) == 1 and people[0] in role_tracks and not actor.get('schematic'):
                        from . import previs_role_motion
                        ks = camera_data['intrinsics_frames'][indices] if 'intrinsics_frames' in camera_data else np.broadcast_to(K,(len(indices),3,3))
                        rotations,roots = previs_role_motion.adapt(created,role_tracks[people[0]],indices,rotations,roots,
                            camera_data['camera_to_world'][indices],ks,data['fps'],data['height'],width=data['width'])
                    hand=hands.get((shot['id'],people[0])) if len(people)==1 else None
                    if hand:
                        rotations=previs_door_hand.adapt(rig,rotations,roots,frames[indices],hand,data['fps'])
                        rig['octap_previs_door_hand']=json.dumps(hand)
                    if (not actor.get('support') and not actor.get('schematic') and not actor.get('complete_partial')
                            and not any((shot['id'], person) in surfaces for person in people)):
                        rotations=previs_deck_contact.adapt_stance(created,rotations,roots,frames[indices],data['fps'])
                    if capture:
                        rotations, roots = assembly_trace.arrays(rig, shot, actor, 'before_closeup', indices, rotations,
                                              roots, camera_data['camera_to_world'], trace_K)
                    if rig.get('octap_block_preset')=='REFERENCE' and not actor.get('complete_partial') and 'portrait_framing' not in pose and not (paired_heads and actor['id'] in pair_ids and not rig.get('octap_custom_character')):
                        from . import previs_closeup
                        observed=previs_closeup.observations(shot,actor,indices,data['fps'])
                        ks=camera_data['intrinsics_frames'][indices] if 'intrinsics_frames' in camera_data else np.broadcast_to(K,(len(indices),3,3))
                        if (observed is not None and len(indices)>=.85*len(frames) and not rig.get('octap_custom_character')
                                and not actor.get('support') and not actor.get('schematic') and not actor.get('presence',{}).get('tracked_entry')):
                            outlines[rig.name]=observed
                        if not rig.get('octap_custom_character'):partner_observations[rig.name]=observed
                        from . import previs_profile_crop
                        profile=previs_profile_crop.measure(shot,actor,observed,data['width'],data['height'])
                        if profile is not None and not rig.get('octap_custom_character'):
                            profile_targets[rig.name]=profile
                        else:
                            rotations,roots,face_targets[rig.name]=previs_closeup.fit(
                                rig,rotations,roots,observed,camera_data['camera_to_world'][indices],ks,
                                data['width'],data['height'],data['fps'],source=(shot,actor,indices))
                            if rig.get('octap_folded_support_reference_samples'):folded_observations[rig.name]=observed
                    if capture:
                        rotations, roots = assembly_trace.arrays(rig, shot, actor, 'closeup_fit', indices, rotations,
                                              roots, camera_data['camera_to_world'], trace_K)
                    if family=='BLOCK' and actor.get('gap_frames') and not rig.get('octap_custom_character'):
                        from . import previs_gap_legs
                        ks=camera_data['intrinsics_frames'][indices] if 'intrinsics_frames' in camera_data else np.broadcast_to(K,(len(indices),3,3))
                        rotations,upright_gaps[rig.name]=previs_gap_legs.correct(shot, actor, indices, rotations, rig,
                            camera_data['camera_to_world'][indices], ks, data['height'], data['fps'])
                    if floor_frame is not None:
                        rotations=floor_frame[:3,:3] @ rotations
                        roots=roots @ floor_frame[:3,:3].T + floor_frame[:3,3]
                    if capture:
                        rotations, roots = assembly_trace.arrays(rig, shot, actor, 'gap_legs', indices, rotations, roots,
                                              display_cameras, trace_K, basis=floor_frame)
                    cast.append((created,actor,indices,rotations,roots))
            centre,foot_offsets=0.,{}
            planted, camera_mount = {}, None
            if (blockout and cast and not constructed and all(c['armature'].get('octap_block_preset') in {'CLASSIC','REFERENCE'}
                                          and not c['armature'].get('octap_custom_character') for c,*_ in cast)):
                from . import previs_floor_contact, previs_occluded_stance
                faces = previs_floor_contact.ground_faces(blockout, shot['id'])
                if len(faces) == 1 and np.ptp(faces[0][0][:,2]) < .02:
                    support_cast = previs_occluded_stance.measured_door_cast(cast, shot, blockout)
                    tracks = previs_occluded_stance.evidence(
                        shot, data['width'], data['height'], data['fps'],
                        sampled_indices=({actor['id']: indices for _, actor, indices, _, _ in support_cast}
                                         if support_cast is not cast else None))
                    ks = camera_data['intrinsics_frames'] if 'intrinsics_frames' in camera_data else np.broadcast_to(K,(len(frames),3,3))
                    planted, camera_mount = previs_occluded_stance.solve(support_cast, tracks, display_cameras, ks,
                                                                       float(faces[0][0][0,2]), data['fps'])
                    if planted:
                        cast = support_cast
            if camera_mount is not None:
                for frame, (lift, pitch), view in zip(frames, camera_mount, display_cameras):
                    cam.delta_location.z = float(lift)
                    cam.keyframe_insert('delta_location', index=2, frame=frame)
                    # Blender applies a delta before the camera's world rotation.
                    # Express the local pitch axis in world coordinates.
                    cam.delta_rotation_quaternion = (np.cos(.5*pitch),*(np.sin(.5*pitch)*view[:3,0]))
                    cam.keyframe_insert('delta_rotation_quaternion',frame=frame)
                cam['octap_upper_body_support'] = len(planted)
            if family=='BLOCK' and blockout and not planted:
                from . import previs_floor_contact
                calibrated = None
                if TRUSTED_SUPPORT_FLOOR and screen_ground and floor_frame is None:
                    from . import previs_ground_camera, previs_support_floor
                    camera_fit = read_json(shot['quality'],{}) if shot.get('quality') else {}
                    if previs_ground_camera.unresolved_translation(camera_fit or {}):
                        calibrated = previs_support_floor.calibrate(
                            cast, shot, blockout, (data['width'], data['height']), data['fps'], source_contact)
                    if calibrated:
                        cam['octap_trusted_support_floor'] = json.dumps(calibrated)
                        contact_faces = previs_floor_contact.ground_faces(blockout, shot['id'])
                centre,foot_offsets=previs_floor_contact.settle(
                    cast,shot,blockout,camera_data,data['width'],data['height'],data['fps'],floor_frame,
                    source=source_contact if screen_ground else None, fixed_floor=bool(calibrated))
                if (stock_cabin and data.get('block_model')=='REFERENCE' and not retake
                        and len(cast)==1 and not any(data.get('cast_signature',()))
                        and cast[0][1].get('seat_view') and floor_frame is None and not calibrated):
                    from . import previs_sitting_surface
                    centre=previs_sitting_surface.calibrate_view(cast[0],shot,blockout,display_cameras,centre)
                cam.delta_location.z=-centre
            layered_floor = None
            if (shot.get('layered_profiles') and stock_cabin and blockout and not centre
                    and floor_frame is None and not planted and camera_mount is None):
                from . import previs_layered_profile
                layered_floor = previs_layered_profile.support(cast,shot,blockout,display_cameras,trace_K)
            final_mount=None
            deferred_walks=[]
            interaction_cast=[]
            seated_cast={}
            cropped_backs={}
            if (family=='BLOCK' and len(cast)==2 and not paired_heads
                    and not profile_targets and np.array_equal(cast[0][2],cast[1][2])):
                from . import previs_cropped_dialogue
                for slot,(created,_,_,_,_) in enumerate(cast):
                    name=created['armature'].name
                    other=cast[1-slot][0]['armature'].name
                    if name not in outlines:
                        continue
                    partner=outlines.get(other)
                    if partner is None and cast[1-slot][0]['armature'].get('octap_generated_custom_cast'):
                        # A custom performer is still a reference for a cropped
                        # bystander. Never apply built-in proportions to the custom rig.
                        from . import previs_closeup
                        _,peer,peer_indices,_,_=cast[1-slot]
                        partner=previs_closeup.observations(shot,peer,peer_indices,data['fps'])
                    result=previs_cropped_dialogue.back_shoulder(outlines[name],partner,
                                                                data['width'],data['height'],data['fps'])
                    if (result is None and not shot.get('held_props') and not shot.get('contact_groups')
                            and not shot.get('grasp_segments') and not cast[slot][1].get('hand_supports')):
                        result=previs_cropped_dialogue.quiet_edge(outlines[name],partner,
                                                                 data['width'],data['height'],data['fps'])
                    if result is not None:cropped_backs[name]=result
            low_light_edges = {}

            def guarded_bake(rig, actor, indices, rotations, roots, visibility, *,
                             origin=0., rotation_offset=None, allow_defer=True):
                reference = contact_reference.get(rig.name)
                if reference is not None and allow_defer:
                    rotations, roots = previs_contact_native.preserve_reference(
                        shot, actor, indices, rotations, roots, reference,
                        fps=data['fps'], basis=floor_frame, origin=origin)
                    pending_contact.append((rig, actor, indices, rotations, roots,
                                            visibility, origin, rotation_offset))
                    return None
                sweep = (shot.get('layered_profiles') or {}).get(actor['id'])
                if (sweep and layered_floor is not None and not preserve_existing_cast and rotation_offset is None and reference is None
                        and family=='BLOCK' and rig.get('octap_block_preset')=='REFERENCE'
                        and not rig.get('octap_custom_character')):
                    rig['octap_layered_profile'] = True
                    start = sweep['first']
                    span = np.arange(start,start+len(sweep['xy']))
                    sample = np.clip(span-indices[0],0,len(indices)-1)
                    rotations,roots,indices = rotations[sample],roots[sample],span
                    visibility = (visibility[0],frames[span[0]],frames[span[-1]]+1)
                else:
                    sweep = None
                guard = None
                digits = {}
                if not rig.get('octap_custom_character') and not preserve_existing_cast:
                    cameras = display_cameras.copy()
                    cameras[:, 2, 3] -= origin
                    if rotation_offset is not None:
                        cameras[:, :3, :3] = cameras[:, :3, :3] @ rotation_offset
                    if assembly_trace is not None:
                        rotations, roots = assembly_trace.arrays(
                            rig, shot, actor, 'before_shape_calibration', indices, rotations, roots, cameras, trace_K)

                    def guard(matrices, positions):
                        if reference is not None:
                            matrices, positions = previs_contact_native.preserve_reference(
                                shot, actor, indices, matrices, positions,
                                (indices, rotations, roots), fps=data['fps'])
                        if assembly_trace is not None:
                            matrices, positions = assembly_trace.arrays(
                                rig, shot, actor, 'shape_calibration', indices, matrices, positions, cameras, trace_K)
                        from . import motion_events, previs_performance_guard, base_bodies
                        from .previs_deck_contact import _positions
                        rest = np.array([rig.data.bones[n].head_local[:] for n in base_bodies.NAMES]) @ base_bodies.MODEL_TO_BODY
                        if (blockout and len(shot['actors'])==1 and rig.name in outlines and family=='BLOCK'
                                and not retake and not any(data.get('cast_signature',())) and not cabin_fit
                                and rotation_offset is None and floor_frame is None and not origin and reference is None):
                            from . import previs_portrait_support
                            matrices,positions=previs_portrait_support.apply(shot,blockout,actor,rig,indices,matrices,positions,
                                cameras[indices],trace_K[indices],(data['width'],data['height']),data['fps'],outlines[rig.name])
                        matrices,positions = previs_performance_guard.apply(
                            rig,actor,shot,data,indices,matrices,positions,rest,cameras,trace_K,blockout)
                        if actor.get('continuity_subject') and rig.get('octap_block_preset')=='REFERENCE':
                            from . import previs_frame_continuity
                            matrices,positions = previs_frame_continuity.fit(
                                rig,actor,indices,matrices,positions,cameras[indices],trace_K[indices],rest,data['fps'])
                        if (actor.get('seat_event') and blockout and len(shot['actors'])==1
                                and family=='BLOCK' and not retake and not any(data.get('cast_signature',()))
                                and not cabin_fit and rotation_offset is None):
                            from . import previs_sitting_surface
                            matrices,positions=previs_sitting_surface.install(
                                rig,actor,shot,blockout,indices,matrices,positions,cameras[indices],data['fps'])

                        if actor.get('crop_return') and rig.get('octap_block_preset')=='REFERENCE':
                            from . import previs_returning_crop
                            matrices,positions=previs_returning_crop.fit(
                                actor,indices,matrices,positions,rest,cameras[indices],trace_K[indices],data['fps'])
                        if sweep:
                            from . import previs_layered_profile
                            matrices,positions=previs_layered_profile.fit(rig,actor['kind'],sweep,indices,
                                matrices,positions,cameras[indices],trace_K[indices],rest,layered_floor)
                        if (blockout and family=='BLOCK' and assembly_trace is not None
                                and reference is None and not sweep and rotation_offset is None):
                            from . import previs_approach_framing
                            matrices = previs_approach_framing.steady(
                                rig,shot,actor,indices,matrices,data,assembly_trace,positions,rest,cameras,trace_K)
                        motion_events.attach(rig,data,shot,actor,indices,_positions(matrices,positions,rest),base_bodies.NAMES)
                        return matrices, positions

                elif (rig.get('octap_generated_custom_cast') and not preserve_existing_cast
                      and reference is None and not shot.get('held_props') and not shot.get('contact_groups')
                      and not shot.get('grasp_segments') and not actor.get('hand_supports')
                      and len(indices)>=5 and np.all(np.diff(indices)==1)):
                    from . import previs_source_joints
                    points=previs_source_joints.observations(shot,actor,(data['width'],data['height']),data['fps'])
                    if points is not None and len(points)>indices[-1]:
                        from . import previs_custom_reach
                        views=display_cameras[indices].copy()
                        views[:,2,3]-=origin
                        if rotation_offset is not None:
                            views[:,:3,:3]=views[:,:3,:3]@rotation_offset

                        def guard(matrices, positions):
                            from . import base_bodies
                            bind=np.array([rig.data.bones[n].head_local[:] for n in base_bodies.NAMES]) @ base_bodies.MODEL_TO_BODY
                            observed=points[indices]
                            adjusted=matrices
                            if len(shot['actors'])==1:
                                adjusted,count=previs_custom_reach.refine(matrices,positions,bind,views,
                                                                           trace_K[indices],observed,data['fps'],rig=rig)
                                if count:rig['octap_custom_raised_samples']=count
                            adjusted,moved=previs_custom_reach.gestures(
                                adjusted,positions,bind,views,trace_K[indices],observed,
                                (data['width'],data['height']),data['fps'],indices=indices,
                                repeats=shot.get('repeated_exposures',()))
                            if moved:rig['octap_custom_gesture_samples']=moved
                            if actor.get('gesture_hands'):
                                from . import previs_gesture_hands, previs_swing_separation
                                adjusted=previs_gesture_hands.fit(rig,actor['gesture_hands'],indices,
                                                                  adjusted,views,data['fps'],digits,
                                                                  observed,data['height'],positions,bind,
                                                                  repeats=shot.get('repeated_exposures',()))
                                adjusted=previs_swing_separation.restore(
                                    adjusted,positions,bind,views,trace_K[indices],observed,
                                    (data['width'],data['height']),data['fps'],actor['gesture_hands'],
                                    indices,shot.get('repeated_exposures',()))
                            return adjusted,positions

                action = bake(context, rig, rotations, roots, frames[indices],
                              source_pose=True, diagnostics=perf, guard=guard, digits=digits)
                _visibility(*visibility)
                return action

            for i,(created,actor,indices,rotations,roots) in enumerate(cast):
                rig=created['armature']
                if actor['id'] in planted:
                    rotations, roots = planted[actor['id']]
                    if assembly_trace and not rig.get('octap_custom_character'):
                        # The support fit may change the camera and the actor together.
                        rotations, roots = assembly_trace.arrays(rig, shot, actor, 'occluded_stance', indices, rotations, roots,
                                              display_cameras, trace_K, mount=camera_mount)
                    first,end = actor.get('presence',{}).get('visible_range',(indices[0],indices[-1]+1))
                    from . import previs_door_entry
                    arrival = previs_door_entry.extend(blockout,shot,actor,tracks[actor['id']],rotations,
                                                       roots,indices,display_cameras,ks,data['fps'])
                    if arrival is not None:
                        indices,rotations,roots,reason = arrival
                        first = int(indices[0])
                        rig['octap_previs_door_entry'] = reason
                    if first == indices[0] and first <= .20*data['fps'] and tracks[actor['id']][2]:
                        first=0
                    visibility = (created['objects'],shot['first']+first+1,shot['first']+end+1)
                    guarded_bake(rig, actor, indices, rotations, roots, visibility)
                    rig['octap_upper_body_support'] = True
                    rig.show_in_front=False
                    continue
                if centre or i in foot_offsets:
                    roots=roots.copy()
                    offset = foot_offsets.get(i,0.)
                    if screen_ground and i in foot_offsets:
                        spent = sole_pixels[rig.name]
                        limited, pixels = previs_limb_ground.limit_root_z(
                            roots.astype(float), offset, display_cameras[indices], trace_K[indices],
                            np.maximum(0.,root_budget-spent), fps=data['fps'], indices=indices)
                        rig['octap_ground_budget_max_px'] = float((spent+pixels).max(initial=0.))
                        rig['octap_ground_budget_limited_frames'] = int(np.count_nonzero(np.abs(limited-offset)>1e-5))
                        offset = limited
                    roots[:,2]+=offset-centre
                if assembly_trace and not rig.get('octap_custom_character'):
                    trace_cameras = display_cameras.copy()
                    trace_cameras[:,2,3] -= centre
                    rotations, roots = assembly_trace.arrays(rig, shot, actor, 'floor_settle', indices, rotations, roots,
                                          trace_cameras, trace_K, mount=camera_mount, origin_shift=centre)
                if (screen_ground and LIMB_GROUND_MODE != 'OFF' and not planted and camera_mount is None
                        and not actor.get('schematic') and not actor.get('complete_partial')
                        and not rig.get('octap_custom_character') and not actor.get('role_type')):
                    cameras = display_cameras[indices].copy()
                    cameras[:,2,3] -= centre
                    rotations, corrections = previs_limb_ground.solve(
                        rig, rotations, roots, contact_faces, source_contact[rig.name][indices], cameras,
                        trace_K[indices], (data['width'],data['height']),data['fps'],
                        only_unseen=LIMB_GROUND_MODE == 'UNSEEN')
                    rig['octap_ground_limb_frames'] = corrections
                    if assembly_trace:
                        rotations, roots = assembly_trace.arrays(rig, shot, actor, 'limb_ground', indices, rotations, roots,
                                              trace_cameras, trace_K)
                if face_targets.get(rig.name) is not None:
                    from . import previs_closeup
                    cameras=display_cameras[indices].copy();cameras[:,2,3]-=centre
                    ks=camera_data['intrinsics_frames'][indices] if 'intrinsics_frames' in camera_data else np.broadcast_to(K,(len(indices),3,3))
                    roots=previs_closeup.protect_head(rig,rotations,roots,cameras,ks,face_targets[rig.name])
                    if family=='BLOCK' and blockout and not rig.get('octap_custom_character') and rig.get('octap_folded_support_reference_samples'):
                        faces=previs_floor_contact.ground_faces(blockout,shot['id'])
                        from . import previs_kneeling_camera
                        quality=read_json(shot['quality'],{}) if shot.get('quality') else {}
                        background=previs_kneeling_camera.trusted_background(quality,len(frames),data['fps'])
                        result=previs_kneeling_camera.recover(rig,actor['kind'],rotations,roots,cameras,ks,
                            folded_observations.get(rig.name),face_targets[rig.name],data['width'],data['height'],data['fps'],faces,background=background)
                        if result is None:
                            roots=previs_floor_contact.settle_folded_closeup(actor['kind'],rig,
                                rotations,roots,cameras,ks,data['width'],data['height'],faces)
                        else:
                            roots,orientations=result
                            cam['octap_planted_pan']=True
                            mount=Matrix((cameras[0,:3,:3].T@orientations[0]).tolist()).to_quaternion() if background else None
                            final_mount=np.array(mount.to_matrix()) if mount is not None else None
                            previous=None
                            transition=max(1,round(.35*data['fps']))
                            locations=np.arange(len(frames))
                            samples=np.searchsorted(indices,locations).clip(0,len(indices)-1)
                            for pos,k in enumerate(samples):
                                raw=Matrix(display_cameras[pos,:3,:3].tolist()).to_quaternion()
                                if mount is not None:
                                    # Keep the same physical framing through actor entry, dropout and exit.
                                    q=raw@mount
                                else:
                                    distance=abs(pos-indices[k])
                                    if distance>transition:continue
                                    correction=Matrix((orientations[k]@cameras[k,:3,:3].T).tolist()).to_quaternion()
                                    q=raw.slerp(correction@raw,1-distance/transition)
                                if previous is not None:q.make_compatible(previous)
                                cam.rotation_quaternion=q;previous=q.copy()
                                cam.keyframe_insert('rotation_quaternion',frame=frames[pos])
                if rig.name in profile_targets:
                    cameras=display_cameras[indices].copy();cameras[:,2,3]-=centre
                    ks=camera_data['intrinsics_frames'][indices] if 'intrinsics_frames' in camera_data else np.broadcast_to(K,(len(indices),3,3))
                    rotations,roots=previs_profile_crop.fit(rig,rotations,cameras,ks,profile_targets[rig.name])
                elif (len(cast)==2 and rig.name in partner_observations
                      and any(not target[3] for target in profile_targets.values())):
                    cameras=display_cameras[indices].copy();cameras[:,2,3]-=centre
                    ks=camera_data['intrinsics_frames'][indices] if 'intrinsics_frames' in camera_data else np.broadcast_to(K,(len(indices),3,3))
                    rotations,roots=previs_profile_crop.facing_partner(rig,rotations,roots,partner_observations[rig.name],
                        cameras,ks,data['width'],data['height'])
                if rig.name in entry_targets:
                    from . import previs_closeup
                    cameras=display_cameras[indices].copy();cameras[:,2,3]-=centre
                    ks=camera_data['intrinsics_frames'][indices] if 'intrinsics_frames' in camera_data else np.broadcast_to(K,(len(indices),3,3))
                    roots=previs_closeup.entry_roots(rig,rotations,roots,cameras,ks,entry_targets[rig.name],data['width'],data['height'],actor['kind'])
                if rig.name in outlines and face_targets.get(rig.name) is None and rig.name not in entry_targets and rig.name not in profile_targets:
                    from . import previs_shot_framing
                    cameras=display_cameras[indices].copy();cameras[:,2,3]-=centre
                    ks=camera_data['intrinsics_frames'][indices] if 'intrinsics_frames' in camera_data else np.broadcast_to(K,(len(indices),3,3))
                    solo=np.ones(len(indices),dtype=bool)
                    for other,other_actor,tracked,_,_ in cast:
                        if other['armature']==rig or (other_actor.get('schematic') and other_actor.get('edge_framing')):continue
                        start,end=other_actor.get('presence',{}).get('visible_range',(tracked[0],tracked[-1]+1))
                        solo &= (indices<start)|(indices>=end)
                    if travelling:
                        other_boxes=[]
                        for other,_,tracked,_,_ in cast:
                            observed=partner_observations.get(other['armature'].name)
                            if observed is not None and other['armature'] != rig:
                                _,here,there=np.intersect1d(indices,tracked,return_indices=True)
                                other_boxes.append((here,observed[0][there]))
                        roots=previs_shot_framing.travelling_subject(rig,rotations,roots,cameras,ks,outlines[rig.name],other_boxes,data['width'],data['height'],data['fps'])
                        offset=None
                    else:
                        offset=previs_shot_framing.camera_offsets(rig,rotations,roots,cameras,ks,outlines[rig.name],data['width'],data['height'],data['fps'],solo)
                    if offset is not None:
                        final_mount=None
                        cam['octap_framed_to_outline']=True
                        for frame_id,shift in zip(indices,offset):
                            cam.location=display_cameras[frame_id,:3,3]+shift
                            cam.keyframe_insert('location',frame=frames[frame_id])
                        for curve in action_curves(cam.animation_data.action):
                            if curve.data_path=='location':
                                for key in curve.keyframe_points:key.interpolation='LINEAR'
                if paired_heads and actor['id'] in pair_ids and rig.get('octap_block_preset') == 'REFERENCE' and not rig.get('octap_custom_character'):
                    cameras = display_cameras[indices].copy()
                    cameras[:, 2, 3] -= centre
                    ks = camera_data['intrinsics_frames'][indices] if 'intrinsics_frames' in camera_data else np.broadcast_to(K,(len(indices),3,3))
                    rotations, roots = previs_paired_heads.fit(rig, actor, indices, rotations, cameras, ks, pair, paired_heads)
                elif (actor['id'] in crop_targets and rig.get('octap_block_preset')=='REFERENCE'
                      and not rig.get('octap_custom_character')):
                    from . import previs_portrait_framing
                    cameras = display_cameras[indices].copy()
                    cameras[:,2,3] -= centre
                    ks = camera_data['intrinsics_frames'][indices] if 'intrinsics_frames' in camera_data else np.broadcast_to(K,(len(indices),3,3))
                    if actor['id'] in crop_guides:
                        rotations = previs_paired_heads.guide_arms(rig,rotations,cameras,crop_guides[actor['id']])
                    roots = previs_portrait_framing.rig_roots(rig,kind,rotations,crop_targets[actor['id']][indices],cameras,ks)
                if ((actor.get('foreground_pass') or actor.get('occluded_faces')) and rig.get('octap_block_preset')=='REFERENCE'
                        and not rig.get('octap_custom_character')):
                    from . import previs_foreground_pass
                    cameras = display_cameras[indices].copy()
                    cameras[:, 2, 3] -= centre
                    ks = camera_data['intrinsics_frames'][indices] if 'intrinsics_frames' in camera_data else np.broadcast_to(K,(len(indices),3,3))
                    rotations = previs_foreground_pass.measured_heading(actor,indices,rotations,cameras,data['fps'])
                    roots = previs_foreground_pass.fit(rig,actor,indices,rotations,roots,cameras,ks,data['fps'])
                if actor.get('cropped_sleeve') and rig.get('octap_block_preset')=='REFERENCE' and not rig.get('octap_custom_character'):
                    from . import previs_cropped_sleeve
                    cameras=display_cameras[indices].copy()
                    cameras[:,2,3]-=centre
                    ks=camera_data['intrinsics_frames'][indices] if 'intrinsics_frames' in camera_data else np.broadcast_to(K,(len(indices),3,3))
                    rotations,roots=previs_cropped_sleeve.fit(rig,actor,indices,rotations,roots,cameras,ks,data['width'])
                if (data['width'] >= 2.35*data['height'] and rig.name in outlines and actor['id'] not in pair_ids
                        and not actor.get('occluded_faces') and not actor.get('foreground_pass')
                        and not actor.get('cropped_sleeve') and rig.name not in profile_targets and final_mount is None):
                    from . import previs_close_face_scale
                    cameras=display_cameras[indices].copy();cameras[:,2,3]-=centre
                    ks=camera_data['intrinsics_frames'][indices] if 'intrinsics_frames' in camera_data else np.broadcast_to(K,(len(indices),3,3))
                    roots=previs_close_face_scale.fit(rig,shot,actor,indices,outlines[rig.name],rotations,roots,
                                                      cameras,ks,data['width'],data['height'],data['fps'])
                if cropped_backs:
                    cameras=display_cameras[indices].copy();cameras[:,2,3]-=centre
                    ks=camera_data['intrinsics_frames'][indices] if 'intrinsics_frames' in camera_data else np.broadcast_to(K,(len(indices),3,3))
                    if rig.name in cropped_backs:
                        rotations,roots=previs_cropped_dialogue.fit_back(rig,rotations,cameras,ks,cropped_backs[rig.name])
                    elif rig.name in outlines:
                        rotations,roots=previs_profile_crop.facing_partner(rig,rotations,roots,outlines[rig.name],
                                                                          cameras,ks,data['width'],data['height'])
                elif (family=='BLOCK' and rig.get('octap_block_preset')=='REFERENCE' and not rig.get('octap_custom_character')
                        and len(cast)==1 and data['width']>=2.35*data['height'] and final_mount is None
                        and not (actor.get('schematic') or actor.get('support') or actor.get('complete_partial'))
                        and actor['id'] not in pair_ids and not profile_targets):
                    from . import previs_closeup,previs_cropped_dialogue
                    observed=outlines.get(rig.name)
                    if observed is None and .4*data['fps']<=len(indices)<data['fps']:
                        observed=previs_closeup.observations(shot,actor,indices,data['fps'],min_seconds=.4)
                    crop=previs_cropped_dialogue.profile_collar(observed,data['width'],data['height'],data['fps'])
                    if crop is not None:
                        cameras=display_cameras[indices].copy();cameras[:,2,3]-=centre
                        ks=camera_data['intrinsics_frames'][indices] if 'intrinsics_frames' in camera_data else np.broadcast_to(K,(len(indices),3,3))
                        rotations,roots=previs_cropped_dialogue.fit_collar(rig,rotations,cameras,ks,crop)
                if actor.get('seated_profile') and rig.get('octap_block_preset')=='REFERENCE' and not rig.get('octap_custom_character'):
                    from . import previs_reverse_profiles
                    record = actor['seated_profile']
                    if record.get('entry_frames'):
                        start = max(0, round(record['start'] * data['fps'] / record['fps']))
                        extra = np.arange(start, indices[0], dtype=int)
                        if len(extra):
                            rotations = np.concatenate((np.repeat(rotations[:1], len(extra), axis=0), rotations))
                            roots = np.concatenate((np.repeat(roots[:1], len(extra), axis=0), roots))
                            indices = np.r_[extra, indices]
                            rig['octap_seated_entry_frames'] = len(extra)
                    cameras=display_cameras[indices].copy();cameras[:,2,3]-=centre
                    ks=camera_data['intrinsics_frames'][indices] if 'intrinsics_frames' in camera_data else np.broadcast_to(K,(len(indices),3,3))
                    rotations,roots=previs_reverse_profiles.fit(rig,actor,indices,rotations,roots,cameras,ks,data['fps'])
                if actor.get('occluded_passer'):
                    from . import previs_cropped_dialogue
                    cameras=display_cameras[indices].copy();cameras[:,2,3]-=centre
                    ks=camera_data['intrinsics_frames'][indices] if 'intrinsics_frames' in camera_data else np.broadcast_to(K,(len(indices),3,3))
                    targets=np.asarray(actor['occluded_passer']['framing'])
                    roots=previs_cropped_dialogue._frame(rig,rotations,cameras,ks,targets)
                if actor.get('low_light_pose') and rig.get('octap_block_preset')=='REFERENCE' and not rig.get('octap_custom_character'):
                    from . import previs_portrait_framing
                    face = previs_portrait_framing.low_light_face(actor['low_light_pose'], indices, data['fps'], (data['width'], data['height']))
                    if face is not None:
                        framing, held, head_only = face
                        cameras=display_cameras[indices].copy();cameras[:,2,3]-=centre
                        ks=camera_data['intrinsics_frames'][indices] if 'intrinsics_frames' in camera_data else np.broadcast_to(K,(len(indices),3,3))
                        rotations=previs_portrait_framing.hold_unseen_limbs(rig,rotations,held,head_only,cameras,framing)
                        roots=previs_portrait_framing.rig_roots(rig,actor['kind'],rotations,framing,cameras,ks)
                        rig['octap_low_light_face_samples']=len(framing)
                        rig['octap_low_light_held_limbs']=json.dumps(held)
                if actor.get('exposure_profile') and rig.get('octap_block_preset')=='REFERENCE' and not rig.get('octap_custom_character'):
                    from . import previs_cropped_dialogue
                    witness=actor['exposure_profile']
                    cameras=display_cameras[indices].copy();cameras[:,2,3]-=centre
                    ks=camera_data['intrinsics_frames'][indices] if 'intrinsics_frames' in camera_data else np.broadcast_to(K,(len(indices),3,3))
                    rotations,roots=previs_cropped_dialogue.fit_collar(rig,rotations,cameras,ks,(witness['side'],np.asarray(witness['samples'])[indices]))
                if actor.get('exposure_outline') and rig.get('octap_block_preset')=='REFERENCE' and not rig.get('octap_custom_character'):
                    from . import previs_exposure_silhouette
                    cameras=display_cameras[indices].copy();cameras[:,2,3]-=centre
                    ks=camera_data['intrinsics_frames'][indices] if 'intrinsics_frames' in camera_data else np.broadcast_to(K,(len(indices),3,3))
                    inherited=previs_exposure_silhouette.inherit(scene,rig,actor,cameras,ks,(data['width'],data['height']))
                    if inherited is None:
                        for obj in created['objects']:obj.hide_viewport=obj.hide_render=True
                        continue
                    rotations,roots=inherited
                if (actor.get('exchange') and rig.get('octap_block_preset')=='REFERENCE'
                        and not rig.get('octap_custom_character')):
                    from . import previs_occluded_exchange
                    cameras=display_cameras[indices].copy();cameras[:,2,3]-=centre
                    ks=camera_data['intrinsics_frames'][indices] if 'intrinsics_frames' in camera_data else np.broadcast_to(K,(len(indices),3,3))
                    rotations,roots=previs_occluded_exchange.fit(rig,actor,indices,rotations,roots,cameras,ks,data['width'])
                if (actor.get('corridor_staging') and rig.get('octap_block_preset')=='REFERENCE'
                        and not rig.get('octap_custom_character')):
                    from . import previs_corridor_staging
                    witness=actor['corridor_staging']
                    last=witness.get('profile',{}).get('last',int(indices[-1]))
                    if indices[-1]<last<len(frames):
                        extra=np.arange(indices[-1]+1,last+1)
                        rotations=np.concatenate((rotations,np.repeat(rotations[-1:],len(extra),axis=0)))
                        roots=np.concatenate((roots,np.repeat(roots[-1:],len(extra),axis=0)))
                        indices=np.r_[indices,extra]
                    cameras=display_cameras[indices].copy();cameras[:,2,3]-=centre
                    ks=camera_data['intrinsics_frames'][indices] if 'intrinsics_frames' in camera_data else np.broadcast_to(K,(len(indices),3,3))
                    rotations,roots=previs_corridor_staging.fit(rig,witness,indices,rotations,roots,cameras,ks)
                interval=actor.get('presence',{}).get('visible_range')
                if rig.get('octap_seated_entry_frames') and interval is not None:
                    interval = (int(indices[0]), interval[1])
                if actor.get('passenger_exit') and rig.get('octap_block_preset')=='REFERENCE' and not rig.get('octap_custom_character'):
                    from . import previs_seated_background
                    record=actor['passenger_exit']
                    last=min(len(frames)-1,round((record['start']+len(record['samples'])-1)*data['fps']/record['fps']))
                    if last>indices[-1]:
                        extra=np.arange(indices[-1]+1,last+1)
                        rotations=np.concatenate((rotations,np.repeat(rotations[-1:],len(extra),axis=0)))
                        indices=np.r_[indices,extra]
                    cameras=display_cameras[indices].copy();cameras[:,2,3]-=centre
                    ks=camera_data['intrinsics_frames'][indices] if 'intrinsics_frames' in camera_data else np.broadcast_to(K,(len(indices),3,3))
                    rotations,roots=previs_seated_background.fit_exit(rig,record,indices,rotations,cameras,ks,data['fps'])
                    interval=(interval[0] if interval else indices[0],indices[-1]+1)
                    rig['octap_passenger_exit_frames']=int(indices[-1]-indices[0]+1)
                if (family=='BLOCK' and rig.get('octap_block_preset') and not rig.get('octap_custom_character')
                        and len(actor.get('source_person_ids', []))==1
                        and actor.get('quality',{}).get('framing') != 'measured profile close-up'
                        and not any(actor.get(key) for key in ('support','schematic','passenger_exit','seated_profile',
                                    'occluded_exchange','corridor_staging','foreground_pass','cropped_sleeve'))):
                    from . import base_bodies,previs_closeup,previs_closeup_arms
                    observed=previs_closeup.observations(shot,actor,indices,data['fps'],min_seconds=.35,include_held_edges=True)
                    if observed is not None:
                        cameras=display_cameras[indices].copy()
                        cameras[:,2,3]-=centre
                        ks=camera_data['intrinsics_frames'][indices] if 'intrinsics_frames' in camera_data else np.broadcast_to(K,(len(indices),3,3))
                        rest=np.array([rig.data.bones[n].head_local[:] for n in base_bodies.NAMES])@base_bodies.MODEL_TO_BODY
                        if shot.get('framing_actor_count',len(shot['actors'])) == 1 and final_mount is None:
                            roots=previs_closeup_arms.register_contact(rotations,roots,rest,observed,cameras,ks,data['height'],data['fps'])
                        revised=previs_closeup_arms.fit(rotations,roots,rest,observed,cameras,ks,data['height'],data['fps'])
                        if revised is not rotations:
                            rig['octap_measured_closeup_arms']=True
                            rotations=revised
                    if actor.get('dark_face_entry'):
                        from . import previs_portrait_framing
                        cameras=display_cameras[indices].copy()
                        cameras[:,2,3]-=centre
                        ks=camera_data['intrinsics_frames'][indices] if 'intrinsics_frames' in camera_data else np.broadcast_to(K,(len(indices),3,3))
                        roots=previs_portrait_framing.fit_held_entry(rig,kind,actor,indices,rotations,roots,cameras,ks)
                if (actor.get('partition_entry') and blockout and rig.get('octap_block_preset') == 'REFERENCE'
                        and not rig.get('octap_custom_character')):
                    from . import previs_partition_entry
                    ks = camera_data['intrinsics_frames'] if 'intrinsics_frames' in camera_data else np.broadcast_to(K, (len(frames),3,3))
                    indices, rotations, roots = previs_partition_entry.fit(
                        rig, actor['partition_entry'], shot['cabin_partition'], indices, rotations, roots,
                        display_cameras, ks, data['width'], centre)
                    if indices[0] == 0 and interval is not None:
                        interval = (0, interval[1])
                if family=='BLOCK' and rig.get('octap_block_preset')=='REFERENCE' and not rig.get('octap_custom_character'):
                    for mark in actor.get('hand_supports',()):
                        if mark.get('rim') and mark.get('contact_frames'):
                            from . import previs_dim_brace
                            rotations,roots=previs_dim_brace.plant_native(rig,rotations,roots,indices,mark,data['fps'])
                first=frames[indices[0]];end=min(shot['end']+1,frames[indices[-1]]+1)
                if actor.get('cropped_sleeve') and (rig.get('octap_block_preset')!='REFERENCE' or rig.get('octap_custom_character')):
                    interval=actor['presence']['cropped_sleeve']['previous_range']
                if actor.get('presence',{}).get('occluded_exchange') and (rig.get('octap_block_preset')!='REFERENCE' or rig.get('octap_custom_character')):
                    interval=actor['presence']['occluded_exchange']['previous_range']
                if interval is not None:
                    first=shot['first']+1+interval[0]
                    end=shot['first']+1+interval[1]
                elif edge_hold and indices[0]==edge_hold:
                    # A bounded hold only fills a wholly empty shot prefix.
                    # It does not reveal another person before their entrance.
                    first=frames[0];rig['octap_previs_edge_hold']=int(edge_hold)
                if blockout and len(cast)==2 and upright_gaps.get(rig.name):
                    deferred_walks.append(((created,actor,indices,rotations,roots), first, end))
                else:
                    if (family=='BLOCK' and rig.get('octap_block_preset')=='REFERENCE'
                            and not rig.get('octap_custom_character') and final_mount is None
                            and rig.name in outlines and face_targets.get(rig.name) is None
                            and actor['id'] not in pair_ids and not profile_targets
                            and not any(shot.get(k) for k in ('near_seats','cabin_partition','pavement_support'))
                            and not any(actor.get(k) for k in ('support','foreground_pass','occluded_faces','hand_supports'))):
                        from . import previs_closeup
                        observed=outlines[rig.name]
                        cameras=display_cameras[indices].copy();cameras[:,2,3]-=centre
                        ks=camera_data['intrinsics_frames'][indices] if 'intrinsics_frames' in camera_data else np.broadcast_to(K,(len(indices),3,3))
                        roots,samples=previs_closeup.restore_visible_head(
                            rig,rotations,roots,cameras,ks,observed,data['width'],data['height'],data['fps'])
                        if samples:rig['octap_visible_head_crop_samples']=samples
                    if ((actor.get('confirmed_cropped_faces') or actor.get('short_face_alignment') or actor.get('edge_profile')) and rig.get('octap_block_preset')=='REFERENCE'
                            and not rig.get('octap_custom_character') and final_mount is None):
                        from . import previs_portrait_framing,previs_source_cropped_face
                        cameras=display_cameras[indices].copy();cameras[:,2,3]-=centre
                        ks=camera_data['intrinsics_frames'][indices] if 'intrinsics_frames' in camera_data else np.broadcast_to(K,(len(indices),3,3))
                        if actor.get('short_face_alignment'):
                            rotations,roots=previs_source_cropped_face.fit_short(rig,actor,indices,rotations,roots,cameras,ks)
                        elif actor.get('confirmed_cropped_faces'):
                            roots=previs_source_cropped_face.fit(rig,actor,indices,rotations,roots,cameras,ks)
                        else:
                            profile=np.asarray(actor['edge_profile'])
                            if np.array_equal(indices,profile[:,0]):
                                roots=previs_portrait_framing.rig_roots(rig,kind,rotations,profile[:,1:],cameras,ks)
                    if rig.get('octap_block_preset')=='REFERENCE' and not rig.get('octap_custom_character'):
                        if actor.get('low_light_pose'):
                            for edge in (0,-1):
                                low_light_edges[int(indices[edge])] = (rotations[edge], (actor['id'],actor.get('color_id')))
                        elif actor.get('low_light_gap') and final_mount is None:
                            from . import previs_low_light_gap_pose
                            cameras=display_cameras[indices].copy();cameras[:,2,3]-=centre
                            ks=camera_data['intrinsics_frames'][indices] if 'intrinsics_frames' in camera_data else np.broadcast_to(K,(len(indices),3,3))
                            with np.load(actor['data'],allow_pickle=False) as light_motion:
                                rotations,roots=previs_low_light_gap_pose.fit(rig,actor,indices,rotations,cameras,ks,
                                                                              light_motion['portrait_framing'],low_light_edges,data['fps'])
                    if (shot_index > 0 and len(shot['actors']) == 2 and final_mount is None
                            and rig.get('octap_block_preset') == 'REFERENCE' and not rig.get('octap_custom_character')
                            and not any(actor.get(k) for k in ('interaction_heads','cropped_sleeve','support','foreground_pass'))):
                        from . import previs_cropped_sleeve
                        cut = previs_cropped_sleeve.adjacent_cuts(data, shot_index)[0]
                        if cut['check_reverse_angle'] and cut['after']['framing'] in ('close','close_up','extreme_close'):
                            cameras = display_cameras[indices].copy()
                            cameras[:,2,3] -= centre
                            ks = camera_data['intrinsics_frames'][indices] if 'intrinsics_frames' in camera_data else np.broadcast_to(K,(len(indices),3,3))
                            roots = previs_cropped_sleeve.preserve_edge_position(
                                rig,shot,actor,indices,rotations,roots,cameras,ks,(data['width'],data['height']),data['fps'])
                    if (actor.get('edge_framing') and rig.get('octap_block_preset')=='REFERENCE'
                            and not rig.get('octap_custom_character') and final_mount is None):
                        from . import previs_cropped_dialogue
                        cameras=display_cameras[indices].copy(); cameras[:,2,3]-=centre
                        ks=camera_data['intrinsics_frames'][indices] if 'intrinsics_frames' in camera_data else np.broadcast_to(K,(len(indices),3,3))
                        rotations,roots=previs_cropped_dialogue.fit_countershot(rig,actor,indices,rotations,roots,cameras,ks,data['width'])
                        guarded_bake(rig, actor, indices, rotations, roots, (created['objects'],first,end),
                                     origin=centre, rotation_offset=final_mount)
                    elif (actor.get('interaction_heads') and rig.get('octap_block_preset')=='REFERENCE'
                            and not rig.get('octap_custom_character') and final_mount is None):
                        from . import previs_interaction_heads
                        cameras=display_cameras[indices].copy();cameras[:,2,3]-=centre
                        ks=camera_data['intrinsics_frames'][indices] if 'intrinsics_frames' in camera_data else np.broadcast_to(K,(len(indices),3,3))
                        rotations,roots=previs_interaction_heads.fit(
                            rig,rotations,roots,indices,cameras,ks,actor['interaction_heads'],data['fps'])
                        interactive=(rig,indices,rotations,roots,cameras,actor['interaction_heads'])
                        interaction_cast.append((interactive,(created['objects'],first,end)))
                    else:
                        source_arm_points = None
                        if (not retake and data.get('motionbricks', {}).get('enabled')
                                and rig.get('octap_block_preset')=='REFERENCE'
                                and not rig.get('octap_custom_character') and final_mount is None):
                            from . import previs_motionbricks
                            body_cameras = display_cameras[indices].copy()
                            body_cameras[:,2,3] -= centre
                            body_ks = (camera_data['intrinsics_frames'][indices] if 'intrinsics_frames' in camera_data
                                       else np.broadcast_to(K,(len(indices),3,3)))
                            try:
                                rotations, transition_report = previs_motionbricks.refine(
                                    rig,actor,shot,data,indices,rotations,roots,body_cameras,body_ks,
                                    config=motionbricks_config, adopt=False)
                            except (RuntimeError, ValueError, OSError) as error:
                                transition_report = [dict(state='candidate_preparation_failed', invoked=False,
                                                          applied=False, message=str(error))]
                            if transition_report:
                                rig['octap_motionbricks_review'] = json.dumps(transition_report, ensure_ascii=False)
                        if (rig.get('octap_block_preset') == 'REFERENCE' and not rig.get('octap_custom_character')
                                and final_mount is None and not actor.get('schematic') and not actor.get('support')
                                and not shot.get('near_seats') and not actor.get('hand_supports')):
                            from . import previs_observed_arms
                            observation_cameras = display_cameras[indices].copy()
                            observation_cameras[:,2,3] -= centre
                            observation_ks = (camera_data['intrinsics_frames'][indices] if 'intrinsics_frames' in camera_data
                                              else np.broadcast_to(K,(len(indices),3,3)))
                            rotations, checks = previs_observed_arms.refine(rig, actor, shot, data, indices, rotations,
                                                                          roots, observation_cameras, observation_ks)
                            if checks:
                                rig['octap_observed_arm_checks'] = json.dumps(checks)
                            if actor.get('cropped_walk'):
                                from . import previs_cropped_walk
                                rotations,roots=previs_cropped_walk.fit(rig,actor,indices,rotations,roots,
                                                                        observation_cameras,observation_ks,data['fps'])
                                rig['octap_occluded_walk_intervals']=actor['cropped_walk']['measured_intervals']
                            from . import previs_limb_denoise,previs_source_joints
                            points=previs_source_joints.observations(shot,actor,[data['width'],data['height']],data['fps'])
                            source_arm_points=points[indices]
                            rotations,filtered=previs_limb_denoise.smooth(rotations,indices,points[indices],
                                                                         data['height'],data['fps'],
                                                                         shoulders=not shot.get('crowd_face_evidence'))
                            if filtered:rig['octap_limb_filtered_samples']=filtered
                            if shot.get('grasp_segments'):
                                from . import previs_supported_profile
                                rotations,roots=previs_supported_profile.fit(
                                    rig,shot,actor,indices,points[indices],rotations,roots,observation_cameras,
                                    observation_ks,(data['width'],data['height']),data['fps'])
                        if (SOURCE_TORSO_FIT and screen_ground and final_mount is None
                                and rig.get('octap_block_preset') and not rig.get('octap_custom_character')
                                and not actor.get('schematic') and not actor.get('complete_partial')
                                and np.any(rotations[:,0,2,1]<.77)):
                            from . import base_bodies,previs_block_motion
                            with np.load(actor['data'],allow_pickle=False) as original:
                                measured = original['world_rotations'] if np.array_equal(indices,original['indices']) else None
                            if measured is not None:
                                if floor_frame is not None:
                                    measured = floor_frame[:3,:3] @ measured
                                basis = base_bodies.MODEL_TO_BODY
                                rest = np.array([rig.data.bones[n].head_local[:] for n in base_bodies.NAMES])@basis
                                raw_rest = base_bodies.data()['joints'][int(actor['kind']!='BASE_1')]@basis
                                rotations,roots,fitted = previs_block_motion.fit_torso(
                                    rotations,roots,rest,measured,raw_rest,source_contact[rig.name][indices],
                                    (data['width'],data['height']),data['fps'])
                                if fitted:
                                    rig['octap_source_torso_fit_frames'] = fitted
                                    if assembly_trace:
                                        rotations, roots = assembly_trace.arrays(rig,shot,actor,'source_torso_fit',indices,
                                                              rotations,roots,trace_cameras,trace_K)
                        if rig.get('octap_block_preset')=='REFERENCE' and not rig.get('octap_custom_character'):
                            from . import previs_arm_contact
                            rotations=previs_arm_contact.fit(rig,shot,actor,indices,rotations,roots,data['fps'])
                            if (source_arm_points is not None and not shot.get('grasp_segments')
                                    and not shot.get('crowd_face_evidence')
                                    and np.all(np.diff(indices)==1)):
                                from . import base_bodies,previs_closeup_arms
                                size=(data['width'],data['height'])
                                rest=np.asarray([rig.data.bones[n].head_local[:] for n in base_bodies.NAMES])
                                rotations, cropped=previs_closeup_arms.relax_cropped_forearms(
                                    rotations,roots,rest@base_bodies.MODEL_TO_BODY,source_arm_points,
                                    observation_cameras,observation_ks,size,data['fps'])
                                if cropped:
                                    rig['octap_offscreen_forearm_frames']=cropped
                                from . import previs_observed_gesture
                                rotations,sides=previs_observed_gesture.fit(
                                    rig,actor,shot,data,indices,rotations,roots,observation_cameras,observation_ks)
                                if sides:rig['octap_previs_cropped_arms']=','.join(('left','right')[s] for s in sides)
                                if len(shot['actors'])>1 and not sides:
                                    rotations=previs_observed_arms.clear_edge_fold(
                                        rig,shot,actor,source_arm_points,rotations,roots,rest@base_bodies.MODEL_TO_BODY,
                                        observation_cameras,observation_ks,data['height'],data['fps'])
                                if len(shot['actors'])==1:
                                    from . import previs_portrait_framing
                                    rotations,roots=previs_portrait_framing.leaning_closeup(
                                        rig,shot,source_arm_points,rotations,roots,observation_cameras,observation_ks,size,data['fps'])
                        if blockout and len(shot['actors'])==1:
                            from . import previs_office_contact
                            seat_cameras=display_cameras[indices].copy()
                            seat_cameras[:,2,3]-=centre
                            rotations,roots=previs_office_contact.fit(rig,actor,shot,blockout,rotations,roots,seat_cameras,data['fps'])
                        if cabin_fit and rig.get('octap_block_preset')=='REFERENCE' and not rig.get('octap_custom_character'):
                            cabin_cameras=display_cameras[indices].copy();cabin_cameras[:,2,3]-=centre
                            rotations,roots=previs_driving_interior.fit(rig,cabin_fit,actor,shot,indices,rotations,roots,
                                cabin_cameras,trace_K[indices],(data['width'],data['height']),data['fps'])
                        guarded_bake(rig, actor, indices, rotations, roots, (created['objects'],first,end),
                                     origin=centre, rotation_offset=final_mount)
                    rig.show_in_front=False
                    if (shot.get('near_seats') and actor.get('seated_profile') and
                            rig.get('octap_block_preset')=='REFERENCE' and not rig.get('octap_custom_character')):
                        cameras=display_cameras[indices].copy()
                        cameras[:,2,3]-=centre
                        seated_cast[str(actor['id'])]=(created,actor,rotations,roots,frames[indices],first,end,cameras)
            if interaction_cast:
                previs_interaction_heads.restore_face_visibility([item for item,_ in interaction_cast],data['fps'])
                for (rig,indices,rotations,roots,*_),visibility in interaction_cast:
                    actor = next(item for _, subject, _, item in measured_cast if subject == rig)
                    guarded_bake(rig, actor, indices, rotations, roots, visibility,
                                 origin=centre, rotation_offset=final_mount)
            for entry,first,end in deferred_walks:
                created,actor,indices,rotations,roots=entry
                if final_mount is not None:
                    from . import previs_pavement_walk
                    cameras=display_cameras.copy()
                    cameras[:,:3,:3]=cameras[:,:3,:3]@final_mount
                    cameras[:,2,3]-=centre
                    ks=camera_data['intrinsics_frames'] if 'intrinsics_frames' in camera_data else np.broadcast_to(K,(len(frames),3,3))
                    roots=previs_pavement_walk.correct(shot,blockout,entry,cameras,ks,(data['width'],data['height']),data['fps'])
                guarded_bake(created['armature'], actor, indices, rotations, roots, (created['objects'],first,end),
                             origin=centre, rotation_offset=final_mount)
                created['armature'].show_in_front=False
            if pending_contact:
                pending_contact = previs_contact_native.approach_cast(shot, pending_contact, data['fps'])
                paired_rotations, arm_links = previs_contact_native.hold_arms(shot, pending_contact, data['fps'], cameras=display_cameras, intrinsics=trace_K)
                for row, rotations in zip(pending_contact, paired_rotations):
                    rig, actor, indices, _, roots, visibility, origin, rotation_offset = row
                    guarded_bake(rig, actor, indices, rotations, roots, visibility, origin=origin,
                                 rotation_offset=rotation_offset, allow_defer=False)
                if arm_links:
                    cam['octap_contact_arm_links'] = json.dumps(arm_links, ensure_ascii=False)
            if blockout and family=='BLOCK' and shot.get('near_seats'):
                from . import previs_seat_occlusion
                rigs=[entry[0]['armature'] for entry in cast]
                for number,record in enumerate(shot['near_seats'],1):
                    previs_seat_occlusion.install(scene,cam,shot,record,frames,rigs,number,_visibility,blockout)
                if seated_cast:
                    from . import previs_seated_contact
                    previs_seated_contact.apply_cast(context,seated_cast,set(scene.objects)-shot_before,
                                                    cam,rigs,blockout,shot,data['fps'],frames)
            if shot.get('local_motion') and blockout and family=='BLOCK' and not preserve_existing_cast:
                from . import previs_insert_geometry
                previs_insert_geometry.add(scene,shot,camera_data,data['width'],data['height'])
            if shot.get('detail_proxy'):
                from .previs_detail_mesh import add_characters
                add_characters(context,data['shots'],shot_index,camera_data,family,model,data['fps'])
            if shot.get('hand_detail'):
                from .previs_paw_hand import add_character, camera_context
                insert_fit = camera_context(shot, continuity, blockout, camera_data)
                add_character(context,shot,camera_data,family,model,shot_camera=cam,camera_fit=insert_fit)
            from .blockout_spec import validate as validate_blockout,mesh_parts
            if footwear:
                from . import previs_leg_insert
                previs_leg_insert.add(context,cam,data,shot_index,blockout=blockout)
                if blockout:
                    blockout['objects']=[row for row in blockout['objects'] if
                        str(row.get('shot_id'))!=str(shot['id']) or row.get('name')!='背景占位']
            elif shot.get('partials'):
                from .compat import solid_material
                spec=validate_blockout(dict(schema='octap-blockout-1',objects=shot['partials']))
                for row in spec['objects']:
                    material = solid_material(row['name'], (*row['color'],1))
                    for suffix,verts,faces in mesh_parts(row):
                        mesh=bpy.data.meshes.new(row['name']);mesh.from_pydata(verts,[],faces);mesh.update()
                        obj=bpy.data.objects.new(row['name'],mesh);scene.collection.objects.link(obj);obj.location=row['location'];obj.data.materials.append(material)
                        obj['octap_previs_partial']=True;obj['octap_previs_color']=row.get('color_identity',0)
                        _visibility([obj],*row['frames'])
            if (shot.get('edge_reach') and len(shot['actors'])==1 and not shot.get('held_props')
                    and not preserve_existing_cast and family=='BLOCK' and not cabin_fit and not footwear):
                from . import previs_edge_reach
                previs_edge_reach.add(context,cam,shot,data)
            if cabin_fit and 'chair' in cabin_fit:
                from . import previs_driving_cabin
                previs_driving_cabin.install(blockout,cabin_fit,shot,data['source'],(data['width'],data['height']))
                cam['octap_driving_interior']=json.dumps(shot['driving_interior'],ensure_ascii=False)
            if family=='BLOCK' and len(cast)>=2 and not preserve_existing_cast and not cabin_fit and not constructed:
                from . import previs_shape_calibration
                previs_shape_calibration.camera_framing(scene,cam,cast,shot,data)
            if blockout is not None and data.get('scene_continuity'):
                from . import previs_scene_landmarks
                previs_scene_landmarks.observe(scene,cam,shot,data['scene_continuity'],shared_landmarks)
            for obj in set(scene.objects)-shot_before:obj[previs_retake.SHOT]=str(shot['id'])
        from . import blockout_scene
        if shared_landmarks:
            previs_scene_landmarks.install(scene,shared_landmarks,retake)
        previs_project.capture(scene,data);previs_project.restore(scene)
        if blockout is not None:
            from .blockout_cast_clearance import fit_observed_doors
            fit_observed_doors(context,blockout,retake)
            from . import blockout_screen_fit
            blockout_screen_fit.align(context,blockout,retake,previs=data)
            from .blockout_library_fit import clear_display_cast
            clear_display_cast(context,blockout,retake)
            if retake:
                _retake_blockout(context,old,blockout,retake)
            else:
                blockout_scene.preview(context,blockout);blockout_scene.finish(context,True)
        from . import previs_source_exposure
        for number, shot in enumerate(data['shots'], 1):
            if (not retake or number == retake) and (retake or shot.get('source_exposure')):
                previs_source_exposure.install(scene, shot)
        if family=='BLOCK':
            from . import previs_traveller_pose
            from .people_contact_groups import construction_intervals
            for shot_camera,subject,setup,actor in measured_cast:
                if construction_intervals(setup,actor):
                    continue
                if (actor.get('layered_face_reference') and subject.get('octap_block_preset') == 'REFERENCE'
                        and not subject.get('octap_custom_character')):
                    from . import previs_layered_fit
                    current = [(shot_camera, subject, setup, actor)]
                    if assembly_trace:
                        assembly_trace.baked(scene, current, 'before_layered_fit', checkpoint=True)
                    previs_layered_fit.apply(scene, shot_camera, subject, setup, actor,
                                             (data['width'], data['height']))
                    if assembly_trace:
                        assembly_trace.baked(scene, current, 'layered_fit', enforce=True)
                if actor.get('travel_garment') and previs_traveller_pose.actor_key(subject) not in protected_travellers:
                    previs_traveller_pose.fit_native(scene,shot_camera,subject,setup,actor,data)
                if (actor.get('source_crossing_gap') or actor.get('source_exposed_entry')) and previs_traveller_pose.actor_key(subject) not in protected_travellers:
                    from . import previs_crossing_native
                    previs_crossing_native.fit(scene,shot_camera,subject,setup,actor,(data['width'],data['height']))
        perf.lap('后台场景组装与姿态校准')
        if progress:
            progress('复核原片关节')
        if assembly_trace:
            assembly_trace.baked(scene, measured_cast, 'before_review_cast', checkpoint=True)
        from . import previs_pose_constraints
        with perf.measure('后台关节复核'):
            previs_pose_constraints.review_cast(scene, measured_cast, path, data, retake, measure_only=family!='BLOCK')
        if assembly_trace:
            assembly_trace.baked(scene, measured_cast, 'review_cast', enforce=True)
        if family=='BLOCK' and not preserve_existing_cast:
            from . import previs_close_pair_clearance
            outside_contact = [row for row in measured_cast if str(row[2]['id']) not in contact_shots]
            previs_close_pair_clearance.apply(scene,outside_contact,data['width'],data['height'],data['fps'])
            if blockout is not None:
                if assembly_trace:
                    assembly_trace.baked(scene, measured_cast, 'before_ground_camera')
                from . import previs_ground_camera
                previs_ground_camera.apply(scene,outside_contact,data,blockout,
                                          limit_root_speed=SCREEN_FIRST_GROUND and not retake)
                if assembly_trace:
                    assembly_trace.baked(scene, measured_cast, 'ground_camera')
        if blockout is not None and any(s.get('grasp_segments') for s in data['shots']):
            from . import previs_grasp_mesh
            previs_grasp_mesh.install(scene, measured_cast, data, _visibility)
        if blockout is not None and any(s.get('observed_solids') or s.get('source_prop_observations') for s in data['shots']):
            from . import previs_solid_mesh,previs_quality
            solid_report = previs_solid_mesh.install(scene, data, _visibility, retake)
            previs_quality.store_solids(scene, solid_report)
        if retake:
            previs_traveller_pose.restore_retake(scene, str(retake), protected_travellers, retired_travel_actions, before)
        if saved_cast:
            previs_cast_addition.restore_saved(context, data_with_additions, saved_cast, family, model)
        if family=='BLOCK' and not retake and not preserve_existing_cast:
            from .previs_head_review import refine_self_occluded_eyes
            with perf.measure('贴面手与眼部原片校准'):
                for camera,rig,shot,actor in measured_cast:
                    resolved = refine_self_occluded_eyes(scene,camera,rig,shot,actor,
                                                         (data['width'],data['height']),data['fps'])
                    if resolved:
                        rig['octap_self_occluded_eyes']=json.dumps(resolved,ensure_ascii=False)
        if family=='BLOCK' and not preserve_existing_cast:
            from . import previs_contact_projection
            if assembly_trace:
                assembly_trace.baked(scene, measured_cast, 'before_contact_projection', checkpoint=True)
            previs_contact_projection.apply(scene,measured_cast,data)
            if assembly_trace:
                assembly_trace.baked(scene, measured_cast, 'contact_projection', enforce=True)
            if blockout and not retake:
                from . import previs_sole_guard
                if assembly_trace:
                    assembly_trace.baked(scene, measured_cast, 'before_sole_guard', checkpoint=True)
                previs_sole_guard.apply(scene,measured_cast,data,blockout)
                if assembly_trace:
                    assembly_trace.baked(scene, measured_cast, 'sole_guard', enforce=True, hard_constraints=True)
        if not preserve_existing_cast and any(shot.get('object_tracks') for shot in data['shots']):
            from . import previs_object_animation
            previs_object_animation.install(scene, data, blockout, retake)
        scene.frame_set(data['shots'][retake-1]['first']+1 if retake else 1);context.view_layer.update()
        from . import previs_lighting
        reports = (blockout or {}).get('reports', [])
        if retake:
            previs_lighting.update_cut(scene, retake, reports)
        elif scene.octap_motion.render_template == 'TENNIS_STUDIO':
            from .render_template import studio_look
            studio_look(scene, scene.octap_motion.render_appearance, world=scene.world, portable=True)
            previs_lighting.apply_background_palette(scene, data['shots'], reports)
        else:
            previs_lighting.build(scene, reports, data['shots'])
        # Keep other shot cameras editable in the Outliner without drawing
        # their frustums over the current shot's actors.
        for obj in scene.objects:
            if obj.type=='CAMERA' and (not retake or obj.get(previs_retake.SHOT)==str(retake)):
                obj.hide_set(obj != scene.camera)
            obj.select_set(False)
        visible=next((obj for obj in scene.objects if obj.type=='ARMATURE' and not obj.hide_viewport),None)
        context.view_layer.objects.active=visible
        if visible is not None:
            visible.select_set(True);scene.octap_motion.target=visible
        for a in context.window.screen.areas:
            if a.type=='VIEW_3D':a.spaces.active.region_3d.view_perspective='CAMERA'
            a.tag_redraw()
        exposure_shots = [data['shots'][retake-1]] if retake else data['shots']
        if any(s.get('repeated_exposures') for s in exposure_shots):
            from .previs_repeat_exposure import hold_curves
            if assembly_trace:
                assembly_trace.baked(scene, measured_cast, 'before_source_exposure_holds', checkpoint='cut')
            scene['octap_held_exposure_keys'] = hold_curves(
                set(scene.objects) - existing_objects, set(bpy.data.actions) - existing_actions, exposure_shots)
            if assembly_trace:
                assembly_trace.baked(scene, measured_cast, 'source_exposure_holds', enforce=True, coupled=True,
                                     source_clock=True)
        if (family == 'BLOCK' and not preserve_existing_cast
                and any(s.get('verified_exit_framing') for s in exposure_shots)):
            from . import previs_exit_framing
            previs_exit_framing.apply(scene, measured_cast, data)
        from . import previs_keyframe_reduce
        generated = set(scene.objects) - existing_objects
        pair_support = []
        if family == 'BLOCK' and blockout and not preserve_existing_cast:
            from . import previs_standing_pair_ground
            if assembly_trace:
                assembly_trace.baked(scene, measured_cast, 'before_standing_pair_ground', checkpoint='cut')
            pair_support = previs_standing_pair_ground.apply(
                scene, data, [shot for shot in exposure_shots if str(shot['id']) not in contact_shots])
            if assembly_trace:
                assembly_trace.baked(scene, measured_cast, 'standing_pair_ground', enforce=True, coupled=True, hard_constraints=True)
            if pair_support:
                scene['octap_standing_pair_ground'] = json.dumps(pair_support)
        finish_metrics = None
        step_seats = []
        if assembly_trace:
            assembly_trace.write(complete=False)
            from . import previs_finish_camera, previs_finish_collision, previs_finish_hinges, previs_finish_jitter, previs_finish_placement
            with perf.measure('落位和重复人物检查'):
                placement = previs_finish_placement.assess(context, measured_cast, data, repair=True)
            removed = set(placement['discarded'])
            finishing_cast = [item for item in measured_cast if item[1].name not in removed]
            assembly_trace.baked(scene, finishing_cast, 'placement_finish')
            if family=='BLOCK' and blockout and not retake and not preserve_existing_cast:
                from . import previs_spectator_seat
                seated = previs_spectator_seat.install(context,finishing_cast,data,path)
                if seated:
                    scene['octap_spectator_seats'] = json.dumps(seated,ensure_ascii=False)
                    assembly_trace.baked(scene,finishing_cast,'spectator_seat')
                if any(s.get('step_seat') for s in data['shots']):
                    from . import previs_step_seat
                    step_seats = previs_step_seat.install(context,finishing_cast,data)
                    if step_seats:
                        assembly_trace.baked(scene,finishing_cast,'step_seat')
            with perf.measure('时间连续性修正'):
                assembly_trace.baked(scene, finishing_cast, 'before_temporal_finish', checkpoint=True)
                temporal = previs_finish_jitter.finish(context, finishing_cast, data)
                assembly_trace.baked(scene, finishing_cast, 'temporal_finish', enforce=True, checkpoint=True)
                scene['octap_previs_temporal_finish'] = json.dumps(temporal, ensure_ascii=False)
            if progress:
                progress('检查反关节')
            with perf.measure('反关节修正'):
                initial_hinges = previs_finish_hinges.check(scene, finishing_cast, data['fps'], repair=True)
                restored_hinges = assembly_trace.baked(scene, finishing_cast, 'hinge_finish',
                                                       enforce=True, checkpoint=True, hard_constraints=True)
                restored_hinge_ids = {(str(shot['id']), str(actor['id']))
                                      for _, rig, shot, actor in finishing_cast if rig.name in restored_hinges}
                for row in initial_hinges:
                    if (row['shot'], row['actor']) in restored_hinge_ids and row.get('repaired'):
                        row['repaired'] = []
            if progress:
                progress('修正膝盖和接地')
            from . import previs_finish_ground
            with perf.measure('膝盖和接地'):
                ground = previs_finish_ground.finish(context, finishing_cast, data,
                                                     assembly_limits=assembly_trace.leg_limits(finishing_cast),
                                                     assembly_root_limits=assembly_trace.root_limits(finishing_cast))
                restored_ground = assembly_trace.baked(scene, finishing_cast, 'ground_finish', enforce=True,
                                                       checkpoint='cut', hard_constraints=True)
                if restored_ground:
                    restored_cast = [row for row in finishing_cast if row[1].name in restored_ground]
                    restored_metrics = previs_finish_ground.measure(context, restored_cast, data)['actors']
                    shots = {rig.name: shot for _, rig, shot, _ in restored_cast}
                    for row in restored_metrics:
                        shot = shots[row['rig']]
                        row['fallback'].append(dict(first=shot['first']+1, last=shot['end'],
                                                    reason='restored_by_assembly_motion_guard'))
                    by_rig = {row['rig']: row for row in restored_metrics}
                    ground['actors'] = [by_rig.get(row['rig'], row) for row in ground['actors']]
            if progress:
                progress('逐帧检查穿模')
            with perf.measure('穿模修正'):
                collision = previs_finish_collision.finish(context, finishing_cast, data)
                if len(finishing_cast)==1 and finishing_cast[0][1].get('octap_planted_approach'):
                    from . import previs_seat_lap
                    sleeves=previs_seat_lap.finish(context,finishing_cast,data,collision)
                    if sleeves:
                        collision['repairs'].append(sleeves)
                assembly_trace.baked(scene, finishing_cast, 'collision_finish')
            with perf.measure('核对原片时钟与相机运动'):
                camera_review = previs_finish_camera.finish(context, finishing_cast, data)
                if camera_review:
                    scene['octap_previs_camera_finish'] = json.dumps(camera_review, ensure_ascii=False)
                    assembly_trace.baked(scene, finishing_cast, 'camera_finish')
                    from .storage import atomic_json
                    atomic_json(Path(path).with_name('camera-finish.json'), camera_review)
            if (family=='BLOCK' and not preserve_existing_cast
                    and any(s.get('verified_exit_framing') for s in exposure_shots)):
                from . import previs_exit_framing
                previs_exit_framing.finish(scene,finishing_cast,data)
            if blockout and not retake and not preserve_existing_cast and family=='BLOCK':
                from . import previs_approach_framing
                previs_approach_framing.finish(scene,finishing_cast,data)
                if len(finishing_cast)>=6:
                    from . import previs_elevated_walk
                    elevated = previs_elevated_walk.install(context,finishing_cast,data)
                    if elevated:
                        scene['octap_elevated_walk'] = json.dumps(elevated,ensure_ascii=False)
                        assembly_trace.baked(scene,finishing_cast,'elevated_walk')
                from . import blockout_actor_sight
                with perf.measure('复核人物与白模遮挡'):
                    sight = blockout_actor_sight.apply(context,finishing_cast,data,blockout)
                    if sight:
                        from .storage import atomic_json
                        scene['octap_previs_actor_sight']=json.dumps(sight,ensure_ascii=False)
                        atomic_json(Path(path).with_name('actor-sight.json'),sight)
            hinges = previs_finish_hinges.check(scene, finishing_cast, data['fps'])
            for row, previous in zip(hinges, initial_hinges):
                row['repair'] = previous.get('repaired', [])
            if collision.get('repairs') and not collision.get('rolled_back'):
                after_ground = previs_finish_ground.measure(context, finishing_cast, data)
                earlier = {row['rig']: row for row in ground['actors']}
                for row in after_ground['actors']:
                    prior = earlier.get(row['rig'], {})
                    row['fallback'] = prior.get('fallback', [])
                    if 'source_ground_smoothing' in prior:
                        row['source_ground_smoothing'] = prior['source_ground_smoothing']
                ground = after_ground
            finish_metrics = (ground, hinges, collision, placement)
        if assembly_trace:
            with perf.measure('写入组装追踪'):
                assembly_trace.baked(scene, measured_cast, 'final')
                assembly_trace.write()
                arm_review = assembly_trace.adaptation_review()
                if arm_review:
                    from . import previs_quality, storage
                    review = previs_quality.store_adaptation_review(scene, arm_review)
                    folder = Path(path).resolve().parent
                    if folder.parent == (storage.data_root()/'jobs').resolve():
                        try:
                            storage.atomic_json(folder/'generation-quality.json', review)
                        except OSError:
                            pass
        merged_cast = []
        if family=='BLOCK' and not retake and not preserve_existing_cast:
            from . import previs_cast_segments
            with perf.measure('合并同一人物的可见段'):
                merged_cast = previs_cast_segments.merge(measured_cast, path, data['fps'])
            if merged_cast:
                scene['octap_previs_merged_cast'] = json.dumps(merged_cast, ensure_ascii=False)
                scene.frame_set(scene.frame_current, subframe=scene.frame_subframe)
        generated = set(scene.objects) - existing_objects
        rigs = [o for o in generated if o.type=='ARMATURE' and (o.get('octap_rigify_template') or o.get('octap_publish_stock_rigify'))]
        if rigs:
            from .previs_rigify_cast import publish
            shots = {str(s['id']):s for s in data['shots']}
            for source in rigs:
                shot = shots[str(source['octap_previs_shot_id'])]
                publish(context,source,shot['first']+1,shot['end'])
            generated = set(scene.objects) - existing_objects
            if pair_support and finish_metrics is None:
                native_support = previs_standing_pair_ground.finish_rigify(scene, data, pair_support)
                if native_support:
                    scene['octap_native_pair_ground'] = json.dumps(native_support)
        if retake and not preserve_existing_cast:
            from . import agent_cast_color
            agent_cast_color.apply_saved(scene, generated)
        animated = [obj for obj in generated if obj.get('octap_previs_actor') or obj.type=='CAMERA']
        animated.extend({obj.data for obj in generated if obj.type=='CAMERA' and obj.data.users==1})
        stage_result, prop_result = {}, {}
        interaction_changes = {}
        if blockout and not preserve_existing_cast and any(s.get('court_boundary') for s in data['shots']):
            from . import previs_scene_landmarks
            courts = previs_scene_landmarks.install_courts(scene,data,retake=retake)
            if courts:
                interaction_changes['courts'] = courts
                scene['octap_court_review'] = json.dumps(courts)
                previs_project.capture(scene,data)
        if family=='BLOCK' and not preserve_existing_cast:
            if blockout and data.get('stage_review'):
                from . import previs_stage_scene
                with perf.measure('装配分层场地与角色支撑'):
                    stage_result = previs_stage_scene.install(scene,data,retake=retake)
            if tiered_shots and data.get('people_focus')=='ALL' and blockout and data.get('held_prop_mode')=='AUTO':
                from . import previs_tiered_portraits
                ordered = previs_tiered_portraits.install(scene,data,retake=retake)
                if ordered:
                    interaction_changes['tiered_portraits'] = ordered
                    previs_project.capture(scene,data)
            if (data.get('held_prop_mode')=='AUTO' and data.get('block_model')!='RIGIFY'
                    and any(s.get('held_props') for s in data['shots'])):
                from . import previs_prop_scene, previs_prop_framing
                with perf.measure('装配手持道具与握点'):
                    framing = previs_prop_framing.guard(scene,data,retake=retake)
                    if framing:
                        scene['octap_prop_framing']=json.dumps(framing)
                        previs_project.capture(scene,data)
                    from . import previs_prop_posture
                    posture = previs_prop_posture.install(scene,data,retake=retake)
                    if posture:
                        scene['octap_prop_posture']=json.dumps(posture,ensure_ascii=False)
                        previs_project.capture(scene,data)
                    prop_result = previs_prop_scene.install(scene,data,retake=retake)
                    if interaction_changes.get('tiered_portraits'):
                        previs_tiered_portraits.clear_holds(context,data,interaction_changes['tiered_portraits'])
                    scene['octap_prop_install']=json.dumps(prop_result,ensure_ascii=False)
                    if framing and not retake:
                        from . import previs_orbit_settle
                        settled = previs_orbit_settle.settle(context,measured_cast,data,framing)
                        if settled:
                            scene['octap_prop_orbit_settle'] = json.dumps(settled,ensure_ascii=False)
                            previs_project.capture(scene,data)
            if (not retake and not preserve_existing_cast and data.get('motion_profile')=='SIMPLIFIED'
                    and data.get('block_model')=='REFERENCE' and not any(data.get('cast_signature', ()))):
                from . import previs_clipped_foreground
                foreground = previs_clipped_foreground.install(context, measured_cast, data)
                if foreground:
                    scene['octap_foreground_review'] = json.dumps(foreground)
                    previs_project.capture(scene,data)
            if (blockout and data.get('held_prop_mode')=='AUTO' and data.get('block_model')=='REFERENCE'
                    and data.get('motion_profile')=='SIMPLIFIED' and not any(data.get('cast_signature', ()))
                    and any(s.get('string_instrument') for s in data['shots'])):
                from . import previs_string_stage
                with perf.measure('核对琴颈与双臂握点'):
                    instruments = previs_string_stage.install(scene,data,retake=retake)
                    if instruments:
                        scene['octap_string_review'] = json.dumps(instruments,ensure_ascii=False)
                        previs_project.capture(scene,data)
            if blockout and any(s.get('street_context') for s in data['shots']):
                from . import previs_street_context
                with perf.measure('装配街道与路面标线'):
                    street=previs_street_context.install(scene,data,retake=retake)
                    if street:
                        scene['octap_street_review']=json.dumps(street,ensure_ascii=False)
            if (blockout and data.get('block_model')=='REFERENCE' and data.get('motion_profile')=='SIMPLIFIED'
                    and data.get('people_focus')=='ALL' and data.get('held_prop_mode')=='AUTO'
                    and not any(data.get('cast_signature', ()))):
                from . import previs_fixed_support, previs_table_dialogue, previs_vehicle_contact
                with perf.measure('核对固定支撑和接触'):
                    fixed = previs_fixed_support.install(scene,data,retake=retake)
                    if fixed.get('changed'):
                        interaction_changes['support'] = fixed['shots']
                    if any(s.get('mobile_support') for s in data['shots']):
                        from . import previs_mobile_support
                        moving = previs_mobile_support.install(scene,data,retake=retake)
                        if moving.get('changed'):
                            interaction_changes['mobile_support'] = moving['shots']
                    if any(s.get('stack_contact') for s in data['shots']):
                        from . import previs_stack_contact
                        stack = previs_stack_contact.install(scene,data,retake=retake)
                        if stack.get('changed'):
                            interaction_changes['stack_contact'] = stack['shots']
                    vehicles = previs_vehicle_contact.install(scene,data,retake=retake)
                    if vehicles.get('changed'):
                        interaction_changes['vehicles'] = vehicles['changed']
                        if not retake:
                            # Only the contact pass knows the final window, wheel and
                            # folded-arm release. Verify the actual cabin before reduction.
                            from . import previs_folded_roll
                            previs_folded_roll.finish(context, data, vehicles['changed'])
                    dialogue = previs_table_dialogue.install(scene,data,retake=retake)
                    if dialogue:
                        interaction_changes['dialogue'] = dialogue
                    from . import previs_tracking_travel, previs_industrial_set
                    routes = previs_tracking_travel.install(scene,data,retake=retake)
                    if routes:
                        interaction_changes['travel'] = routes
                    industrial = previs_industrial_set.install(scene,data,retake=retake)
                    if industrial.get('changed'):
                        interaction_changes['industrial'] = industrial['groups']
                    if any(s.get('acro_support') for s in data['shots']):
                        from . import previs_acro_support
                        acro = previs_acro_support.install(scene,data,retake=retake)
                        if acro.get('changed'):
                            interaction_changes['acro_support'] = acro['shots']
                    from . import previs_raised_portrait
                    knee_portraits = previs_raised_portrait.install(scene,data,retake=retake)
                    if knee_portraits:
                        interaction_changes['raised_portrait'] = knee_portraits
                    from . import previs_raised_reach
                    reaches = previs_raised_reach.install(scene,data,retake=retake)
                    if reaches:
                        interaction_changes['raised_reach'] = reaches
                    if any(s.get('edge_device') for s in data['shots']):
                        from . import previs_edge_device_stage
                        devices = previs_edge_device_stage.install(scene,data,retake=retake)
                        if devices:
                            interaction_changes['edge_device'] = devices
                    if any(s.get('upright_palm') for s in data['shots']):
                        from . import previs_gesture_palm
                        gestures=previs_gesture_palm.install(scene,data,retake=retake)
                        if gestures:
                            interaction_changes['upright_palm']=gestures
                    if any(s.get('floor_motion') for s in data['shots']):
                        from . import previs_floor_motion
                        low = previs_floor_motion.install(scene,data,blockout,retake=retake)
                        if low:
                            interaction_changes['floor_motion'] = low
                    if any(s.get('lane_release') for s in data['shots']):
                        from . import previs_lane_ball
                        release = previs_lane_ball.install(context,data,blockout,retake=retake)
                        if release:
                            interaction_changes['lane_release'] = release
                    if any((s.get('partial_report') or {}).get('mode')=='moving lower-body insert' for s in data['shots']):
                        from . import previs_partial_shins
                        shins = previs_partial_shins.install(scene,data,blockout,retake=retake)
                        if shins:
                            interaction_changes['partial_shins'] = shins
                    if any(len(s.get('actors',()))==2 and s['end']-s['first']<=1.4*data['fps']
                           for s in data['shots']):
                        from . import previs_guard_contact
                        guards = previs_guard_contact.install(context,data,retake=retake)
                        if guards:
                            interaction_changes['close_guard'] = guards
                    if any(s.get('forearm_exchange') for s in data['shots']):
                        from . import previs_forearm_exchange
                        recovered=previs_forearm_exchange.install(scene,data,retake=retake)
                        if recovered:
                            interaction_changes['forearm_exchange']=recovered
                    if any(s.get('arm_lock') for s in data['shots']):
                        from . import previs_arm_lock
                        holds=previs_arm_lock.install(scene,data,retake=retake)
                        if holds:
                            interaction_changes['arm_lock']=holds
                    if any(s.get('paired_grip') for s in data['shots']):
                        from . import previs_paired_grip
                        holds=previs_paired_grip.install(scene,data,retake=retake)
                        if holds:
                            interaction_changes['paired_grip']=holds
                    if any(s.get('edge_reach') for s in data['shots']):
                        from . import previs_edge_reach
                        guards=previs_edge_reach.install(context,data,retake=retake)
                        if guards:
                            interaction_changes['edge_guard']=guards
                    if any(s.get('tilt_stride') for s in data['shots']):
                        from . import previs_occluding_stride
                        strides = previs_occluding_stride.install(context,data,retake=retake)
                        if strides:
                            interaction_changes['tilt_stride'] = strides
                    from . import previs_high_step
                    raised = previs_high_step.install(context,data,retake=retake)
                    if raised:
                        interaction_changes['high_step'] = raised
                    if any(a.get('presence',{}).get('knee_prefix') for s in data['shots'] for a in s.get('actors',())):
                        from . import previs_knee_prefix
                        inserts = previs_knee_prefix.install(context,data,retake=retake)
                        if inserts:
                            interaction_changes['knee_prefix'] = inserts
                    if any(s.get('lane_view') for s in data['shots']):
                        from . import previs_lane_view
                        lane = previs_lane_view.install(context,data,blockout,retake=retake)
                        if lane:
                            interaction_changes['lane_view'] = lane
                    if interaction_changes:
                        scene['octap_interaction_review'] = json.dumps(interaction_changes,ensure_ascii=False)
                        previs_project.capture(scene,data)
        if (blockout and family=='BLOCK' and not retake and not preserve_existing_cast
                and any(s.get('detail_view') for s in data['shots'])):
            from . import previs_detail_scene
            with perf.measure('校准局部特写机位与握持'):
                if previs_detail_scene.install(scene, data, generated):
                    interaction_changes['detail']=True
                    previs_project.capture(scene,data)
        # Record the finished take. Prop posture and stage support can still adjust
        # generated curves, and must be present on both sides of the edit switch.
        if blockout and not preserve_existing_cast and any(o.get('octap_generated_custom_cast') for o in generated):
            from . import previs_custom_ground
            previs_custom_ground.apply(context,generated,data)
        if (family=='BLOCK' and blockout and not retake and not preserve_existing_cast
                and data.get('block_model')=='REFERENCE' and data.get('motion_profile')=='SIMPLIFIED'
                and not any(data.get('cast_signature') or ())):
            from . import previs_support_evidence
            support_review = previs_support_evidence.finish(context, measured_cast, data, blockout)
            if support_review:
                interaction_changes['clearance'] = support_review
                scene['octap_interaction_review'] = json.dumps(interaction_changes,ensure_ascii=False)
                previs_project.capture(scene,data)
            from . import previs_pair_contact
            pair_contact = previs_pair_contact.finish(context, data)
            if pair_contact:
                interaction_changes['pair_contact'] = pair_contact
                scene['octap_interaction_review'] = json.dumps(interaction_changes,ensure_ascii=False)
                previs_project.capture(scene,data)
            from . import previs_contact_tasks
            if (data.get('stage_review') and previs_contact_tasks.enabled(data,retake)
                    and any(previs_contact_tasks.task(s) for s in data['shots'])):
                with perf.measure('核对手持道具、操作面与支撑'):
                    contacts = previs_stage_scene.install(scene,data,contact_pass=True)
                    if contacts['changed']:
                        interaction_changes['contact_tasks'] = contacts['shots']
                        scene['octap_interaction_review'] = json.dumps(interaction_changes,ensure_ascii=False)
                        previs_project.capture(scene,data)
        if (blockout and family=='BLOCK' and not preserve_existing_cast
                and data.get('block_model')=='REFERENCE' and data.get('motion_profile')=='SIMPLIFIED'
                and not any(data.get('cast_signature') or ())):
            from . import previs_reveal
            reveals = previs_reveal.finish(scene, measured_cast, data)
            if reveals:
                interaction_changes['reveal'] = reveals
                scene['octap_interaction_review'] = json.dumps(interaction_changes,ensure_ascii=False)
                previs_project.capture(scene,data)
        previs_keyframe_reduce.remember_generated(scene,animated)
        from . import motion_curve_publish
        published_sparse = False
        if not retake and not preserve_existing_cast:
            scene.octap_motion.editable_motion = motion_curve_publish.enabled(old)
            if scene.octap_motion.editable_motion:
                with perf.measure('按控制器精简动作与复核'):
                    published_sparse = motion_curve_publish.generated(scene, animated, data)
        if (blockout and family=='BLOCK' and not preserve_existing_cast
                and data.get('held_prop_mode')=='AUTO' and any(s.get('carried_flag') for s in data['shots'])):
            from . import previs_carried_flag_stage
            with perf.measure('核对持杆接触与布面出画'):
                flags = previs_carried_flag_stage.install(scene,data,retake=retake)
                if flags:
                    interaction_changes['carried_flag'] = flags
                    scene['octap_interaction_review'] = json.dumps(interaction_changes,ensure_ascii=False)
                    previs_project.capture(scene,data)
        if step_seats:
            previs_step_seat.frame_view(context,finishing_cast,data,step_seats)
            scene['octap_step_seats'] = json.dumps(step_seats,ensure_ascii=False)
        if any(o.type=='CAMERA' and o.get('octap_walk_rate') for o in scene.objects):
            from . import previs_prop_surface
            previs_prop_surface.install(scene,data,retake)
        if (blockout and not retake and not preserve_existing_cast and family=='BLOCK'
                and any(report.get('road_verge') for report in blockout.get('reports',()))):
            from . import previs_road_verge
            with perf.measure('沿实测路缘布置灌木与路面'):
                verge=previs_road_verge.install(scene,data,blockout)
                if verge:
                    scene['octap_road_verge']=json.dumps(verge,ensure_ascii=False)
        if interaction_changes.get('detail'):
            for shot in data['shots']:
                if shot.get('detail_view',{}).get('applied'):
                    cast=[row for row in measured_cast if str(row[2]['id'])==str(shot['id'])]
                    if cast:
                        previs_pose_constraints.review_cast(scene,cast,path,data,shot['id'],measure_only=True)
        if blockout and family=='BLOCK' and not preserve_existing_cast and retake is None:
            from . import previs_contact_tasks, previs_floor_sight
            if previs_contact_tasks.enabled(data,retake):
                with perf.measure('核对相机和地面遮挡'):
                    sight = previs_floor_sight.install(scene,data)
                    if sight:
                        interaction_changes['floor_sight'] = sight
                        scene['octap_interaction_review'] = json.dumps(interaction_changes,ensure_ascii=False)
                        previs_project.capture(scene,data)
        if finish_metrics is not None:
            from . import previs_acceptance
            with perf.measure('整片验收检查'):
                ground,hinges,collision,placement = finish_metrics
                final_cast = previs_acceptance.current_cast(scene,data,set(placement['discarded']))
                if rigs and not merged_cast and not published_sparse:
                    ground = previs_finish_ground.measure(context,final_cast,data)
                    hinges = previs_finish_hinges.check(scene,final_cast,data['fps'])
                    collision = {'shots':previs_finish_collision.scan(context,final_cast,data)}
                measured_placement = previs_finish_placement.assess(context,final_cast,data)
                previous={row['rig']:row for row in placement['actors']}
                for row in measured_placement['actors']:
                    if recovery:=previous.get(row['rig'],{}).get('recovery'):
                        row['recovery']=recovery
                measured_placement['actors'].extend(row for row in placement['actors'] if row.get('discarded'))
                measured_placement['discarded']=placement['discarded']
                # Merge can interpolate a visible gap after the generated measurements.
                previs_acceptance.store(context,data,path,assembly_trace if not rigs else None,
                                        ground,hinges,collision,measured_placement,remeasure=bool(merged_cast or published_sparse
                                            or interaction_changes or stage_result.get('changed') or prop_result.get('installed')))
        for name in pools:
            for block in set(getattr(bpy.data,name))-before[name]:block[OWNER]=owner
        return scene
    except Exception:
        for name in pools:
            for block in set(getattr(bpy.data,name))-before[name]:block[OWNER]=owner
        finish(context,False);raise


def finish(context,keep=False):
    import bpy
    scene=context.scene;text=scene.get('octap_previs_transaction')
    if not text:return
    saved=json.loads(text);owner=saved['owner']
    from . import blockout_scene
    if scene.get(blockout_scene.TRANSACTION):raise ValueError('请先应用或取消白模预览')
    if scene.get('octap_agent_animation_preview'):raise ValueError('请先应用或取消动作修整')
    if scene.get('octap_agent_prop_preview'):raise ValueError('请先应用或取消握持预览')
    if scene.get('octap_previs_replacement'):raise ValueError('请先应用或取消换角预览')
    if keep:
        from .storage import read_json
        result=read_json(scene.get('octap_previs_result',''),{})
        raw=read_json(result['raw_shots'],{}) if result.get('raw_shots') else {}
        if raw.get('exposure_clock'):
            from .previs_exposure_playback import build as build_timed_playback
            build_timed_playback(scene,raw['exposure_clock'])
        original=scene.octap_motion_shots.original_scene
        if 'octap_retake_index' in scene:
            from .previs_retake import check_adoption
            check_adoption(scene)
            initiator=scene.get('octap_retake_origin')
            if initiator and initiator.octap_motion_shots.retake_job_id==scene.get('octap_retake_job_id'):
                initiator.octap_motion_shots.retake_job_id=''
            if original:
                from .shot_timeline import input_key
                shots=original.octap_motion_shots
                shots.previs_result=saved['result'];shots.previs_key=input_key(original);shots.previs_job_id=scene['octap_retake_job_id']
            for key in ('octap_retake_origin','octap_retake_index','octap_retake_job_id'):del scene[key]
            for key in ('octap_retake_previous','octap_retake_source_result','octap_retake_source_applied'):
                if key in scene:del scene[key]
        if original is not None:
            original.octap_motion_shots.applied_scene=scene
        scene['octap_previs_source_views']=json.dumps(saved.get('views',[]))
        del scene['octap_previs_transaction']
        for area in context.window.screen.areas:area.tag_redraw()
        return
    original=scene.get('octap_retake_origin') or scene.get('octap_retake_previous') or scene.octap_motion_shots.original_scene or bpy.data.scenes.get(saved['original'])
    if original is None:raise ValueError('原场景已移除；请保留当前预演')
    if not saved.get('retake'):
        for block_owner in {obj.get(blockout_scene.OWNER) for obj in scene.objects if obj.get(blockout_scene.OWNER)}:
            blockout_scene._erase(block_owner)
    switch_scene(context,original)
    bpy.data.scenes.remove(scene)
    _set_views(context.window,saved.get('views',[]))
    # Remove orphan containers before their members, then repeat for modifier
    # and parent dependencies. A single pass can leave the cancelled rig and
    # its Actions behind even though the preview scene has disappeared.
    while True:
        removed=0
        for name in ('collections','objects','actions','armatures','meshes','shape_keys','materials','cameras','lights','worlds','images'):
            pool=getattr(bpy.data,name)
            for block in list(pool):
                if block.get(OWNER)!=owner:continue
                # Real users in another scene must survive. A generated
                # Action's fake user alone is not such an external reference.
                if block.users==int(block.use_fake_user):
                    block.use_fake_user=False;pool.remove(block);removed+=1
        if not removed:break
