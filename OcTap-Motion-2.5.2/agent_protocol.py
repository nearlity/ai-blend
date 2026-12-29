"""Public tool descriptions shared with the dependency-free stdio client."""
from pathlib import Path

CUSTOMER_PROMPT = ('请用 OcTap Motion 按本次要求处理视频或工程。先看现有预演，同一原片继续修整，新素材新建可编辑预演。'
                   '我指定的镜头、角色、范围和风格优先。沿用已选自定义角色及原绑定。保留已有手改和锁定。'
                   '简化白模默认沿用同一原生参考小人，保持方块外形、手臂长度、骨长和缩放。特写沿用原骨架或已有局部方块，不另建替身。默认不加衣服、鞋子、手掌或指节。'
                   '逐镜核对原片。开场布景只保留走位、支撑和遮挡需要的大体块，回切复用同一场地。脚步特写保留低机位跟脚和交替落地。持物时核对原手臂末端、握点、道具远端及递接，按证据补齐道具。'
                   '按现有 IK/FK 调姿态，检查人物消失、穿模、肘膝弯向、地面接触、漂移、抖动和身份色。对照切点两侧及留出邻帧后采用调整，说明仍无法确认的部分。'
                   '同镜遮挡后确认同一人被拆成两段时，用 motion_join_actor_segments 预检接续。仅改色时允许同色，不自动交换。'
                   '先读 motion_capabilities 的 workflow。四肢或停顿用 motion_inspect_action 检查，再用 motion_preview_action_edit 调整动作段，禁止逐帧铺键。')

_ADVANCED_REVIEW = (CUSTOMER_PROMPT + ' 先读 motion_scene_state 和 motion_capabilities.default_review，再逐镜读取 motion_review_previs.default_review。检查 detail_view 的 kind、side、prop 和 evidence。approach 核对走近方向与背景视差，foot 核对低机位跟拍和交替支撑，grip 核对持物与切点前后的手臂归属。线索缺失或与画面冲突时复查原片。对 investigate 帧先查原片；compare_source 项逐项查同帧及切点。已有工程内的局部指令按指定范围执行；仅供参考的视频用于对照。'
            '在每一镜用 frames 读取实际鞋底、轮胎与承托面的距离；另据原片区别起跳、跨台阶、真实遮挡或出画。关联同场地固定地标、辨认同一个演员再配色。原片确有问题且能修时默认预览、用留出帧验证并采用，证据不足时给出具体镜头与原因。'
            '泛指自动调整时逐镜检查全体演员的站位、遮挡和镜头调度。先用 motion_review_previs 的 adjacent_cuts 看切点两侧原片，核对反打主体、对面的演员及局部入画的手臂。competing_face_actors 表示两个骨架可能借了同一张脸，先核实归属。用 motion_adjust_animation_window 省略 joint 做原片驱动的整体站位或肘膝与手脚修整，检查穿插及留出帧。仅镜头本身有多余抖动时用 motion_adjust_camera，默认保留推摇和焦距。'
            '点名调整关节或机位时按指定范围局部编辑，未指定帧段的单个摆姿操作默认当前帧。只有用户明确要求整段重做才使用 new_take=true 创建独立版本。'
            '姿态修改用现有骨架的 Pose Bone 控制器（相当于 Ctrl+Tab 的姿态模式），关节旋转与根位移分开。保留角色网格、静置骨长及对象和骨骼的缩放。逐镜读 stage_roles 和 motion_review_props 区分主体、配角、支撑层和左右手。contact_objects 给出原片推断和当前工程内的部件，空列表须复看，不能据此认定接触成立。detail_grips 是已挂在原前臂的只读握点，不重复补道具。仅对常规 items 用 motion_preview_prop_refine 预览缺失或错位握持，核对持有、释放、遮挡与邻帧后采用或撤消 held_props。只有用户明确要额外手部建模时另传 add_hand_details=true。穿戴饰品仅按明确要求处理。'
            '先读 motion_review_previs.actors[].basic_locomotion，逐人逐段核实走、跑、起跳落地、四肢爬行或攀爬。观察交替支撑、腾空和手脚接触；上半身持物可与走路并存。证据不足时保持原动作并看前后机位，不用动作库名称替代识别。'
            '改动支撑面、人物整体走位、场地机位配准或精简下肢关键帧后，另存前执行 motion_capabilities.workflow 的「改动后复检步态接触」。'
            '通话镜头读 default_review.phone_performances，按原片检查肩肘腕及掌端到耳侧的实际网格。姿势有偏差时用返回的 preview 工具在同一演员上修整，核对接听前后和留出曝光。人物从画边进入时，用背景与已露出的头肩比较真实横移与进深。'
            '逐镜读 default_review.background，保留必要支撑和遮挡，核实可复用的地标、位置和朝向。'
            '已建实体用 motion_register_scene_views 配准到相关机位，库件用 motion_find_set_parts 查询、motion_place_set_part 直接放置或 motion_replace_set_part 替换占位。'
            '缺少必要体块时用 motion_build_scene_meshes 建可编辑网格，再登记并复用。精细陈列或装饰仅按明确要求添加。'
            '从同一场地的同一资产追踪到每个可见机位，按原片区别正反打中确实不同的店面和车辆。用默认、修整和原片的同帧及留出帧比较遮挡、轮廓和视差；只改人物的镜头如实记为背景沿用或待修。'
            '给出用于生成的视频时，如素材为原片与白模拼接，先按真人层实际边界裁出独立原片，排除铺底，并保留人物和每一帧。用 motion_start_white_previs 复用同源预演或为新素材生成可编辑初稿。'
            '轮询 motion_job_status，完成后打开预演。若打开返回 submitted，轮询准备任务完成并重新读取 motion_scene_state。用 motion_review_previs 取全部镜头和异常区间，'
            '调整四肢和停顿先用 motion_inspect_action 读主控和锁，调用 motion_preview_action_edit 预览动作段并核对相邻帧。可编辑动作禁止逐帧写入。旧版原始动作可单独用 motion_simplify_keyframes(mode=EDITABLE) 创建精简副本，mode=RAW 切回原始动作。读 motion_scene_state.keyframe_state 和 generated_keyframe_review 核对保留原因及误差。'
            '用 motion_compare_frames 逐镜看同帧图，覆盖起中末与遮挡、交汇、漏人和切点前后；用户另给同画幅同时间的白模参考时加入 reference_video。'
            '需要还原时先用人物、遮挡、物件与动作复核列出问题。逐镜按缺人、前后关系、主要物件、动作、细节的顺序处理。每项最多两次，每镜最多十项。'
            '调整帧和留出帧分开。物件用多帧配准，Blender 自由建模和画面材质判断可用 motion_register_scene_asset 登记独立网格及可编辑材质。原片无足够证据时保留无法判断。'
            '每项先进入候选，再对照留出帧实际画面、轮廓、遮挡和动作。通过才采用，较差就取消。最后另存工程并记录每项改前、改后和剩余偏差。'
            '有对标视频时以它的构图、动作节奏、人物占幅和遮挡为主。保持静物刚性，逐帧核对出画的肘腕和相机视差。结合原片坐标用 motion_adjust_screen_pose 定头手脚，'
            '保留已选自定义角色或插件原生参考小人的绑定网格。屏幕部件限可辨道具或环境。已有演员短时漏帧可据原片延续其骨架。补回圈中的漏人并保留已有演员与机位时，将同帧实际人脸框作为 person_hints，在 motion_retake_shot 中设 preserve_existing_cast=true。保护支撑与锁定部位。看每帧 actors[].source 与可见探针，单独列出的 screen_geometry 不计作人物。'
            '用 motion_measure_relative_motion 量取同一镜内髋、头或手相对固定椅背或窗框的连续位移，并与原片对照。'
            '车厢座椅先查 motion_scene_state 的 seats，结合相邻帧确认座面伸出方向、靠背倾角和遮挡。用 motion_update_blockout 的 seat 调整同一个固定实体。'
            '在候选上核对前后景人数、身体占幅、承重接触、跨镜角色身份及实际显示的材质色，用相同帧和左右相邻帧复看，采用更好的结果，较差时取消并换方法。'
            '先读 source_quality 查看初稿的漏人、头部出画、轮廓合并和原片不支持的晃动。从 generated_joint_review 定位超限关节。修改前后用 motion_review_previs 的 shot_id 和 frames（每次 1 至 6 帧）读取 current_joint_review，覆盖问题曝光和未参与修改的邻帧。无观测、缺少绑定及无法投影的项目须单列。整段验收通过后再导出成片。待修时返回帧号、残差和静图。'
            '保持用户指定的镜头及下肢锁定。写入带最新 revision 和唯一 request_id。多实例指定 session_id。')
WORKFLOW = (CUSTOMER_PROMPT + ' 先 motion_analyze_video 核对原片，再 motion_generate_previs 复用或生成。用 motion_review_all 逐镜看 source_review 的帧段。'
            '核对 transition_edges 前后的主体与机位，叠化和划入不可跨镜补轨。群像接地前后对照同排人物与背景。'
            '遇 viewpoint_task 先 motion_compare_frames。同帧区分空镜、特写与第一视角，核对边缘肢体、器材和交替接触。分清地面投影和真人，复看远人失踪至片尾。不得凭缺人补全身或删人。'
            '有 check_reentry 时核对每次进入、摆动和退出。check_support 要查支点、交接动作和高低角度切换，末段空画面单独核查。'
            '即使机检通过，也对照原片核实互动双方、遮挡补段、短时入画、连续推近及双手握持。跟踪轮廓不能证明接触。'
            '读 contact_task 的 check_track 核对分屏、步态和失检前后。按 partner 检查双方站位、遮挡和手臂可及性。'
            '有 check_background_motion 时先根据固定景物核对机位，再看出画时机和 distant_interval 中的远人，空镜也逐镜对照。'
            '有 contact_task 时对照道具轴向、握持侧与放手时机，核对乐器分工、换拍和桌面操作。用 check_visibility 复查遮挡前后和段内身份，区分座椅运动、运镜和出画。只拍到手臂时保留原构图。'
            '用 motion_refine_previs 一次试调一项，采用后 motion_deliver 另存。先查 motion_review_previs 的 default_review，'
            '按 comparison_frames 与原片同机位对照。review_window 只是线索，先确认角色、镜头运动和接触归属。'
            '保留 holdout_frames 不参与拟合，修后复看邻帧，破坏其他人或机位就撤销。用 motion_acceptance_check 复核各场地的主要体块，'
            '再补齐人物和核对接触。复测并在全部过线后另存，最多三轮。专题用 motion_capabilities 的 workflow_topic 读取。')
_WORKFLOW_TOPICS = ('held-props','detailed-review', 'review-first', 'scene-editing', 'user-intent', 'cabin', 'source-performance', 'specific-edits', 'video-scene-workflow', 'scope-checks', 'advanced-review')


def workflow_text(topic=None):
    package=Path(__file__).parent
    if topic is None:
        return (package/'agent-skill.md').read_text(encoding='utf8'), None
    if topic not in _WORKFLOW_TOPICS:
        raise ValueError('未知的操作专题')
    if topic=='advanced-review':
        return _ADVANCED_REVIEW,topic
    start=f'<!-- topic:{topic} -->'
    text=(package/'agent-workflow-topics.md').read_text(encoding='utf8')
    return text.split(start,1)[1].split('<!-- topic:',1)[0].strip(),topic


XYZ = {'type':'array', 'items':{'type':'number'}, 'minItems':3, 'maxItems':3}
ANIMATION_SPEC = {'type':'object', 'required':['actor'], 'additionalProperties':False, 'properties':{
    'actor':{'type':'string'}, 'first':{'type':'integer'}, 'last':{'type':'integer'}, 'fade':{'type':'integer','minimum':0,'maximum':120},
    'smooth':{'type':'number','minimum':0,'maximum':1},
    'action_signature':{'type':'string','description':'可编辑动作使用 motion_inspect_action 返回的签名'},
    'segment':{'type':'string','description':'与 action_signature 同传。可编辑模式只接受同一中间姿态的 bones[].keys，每个控制器一个时刻'},
    'bones':{'type':'array','items':{'type':'object','required':['name'],'additionalProperties':False,
        'oneOf':[{'required':['rotation']},{'required':['keys']}],
        'properties':{'name':{'type':'string'},'rotation':XYZ,'keys':{'type':'array','minItems':1,'maxItems':64,
            'items':{'type':'object','required':['frame','rotation'],'additionalProperties':False,
                     'properties':{'frame':{'type':'integer','minimum':1},'rotation':XYZ}}}}}},
    'root_keys':{'type':'array','items':{'type':'object','required':['frame','offset'],'additionalProperties':False,'properties':{'frame':{'type':'integer'},'offset':XYZ}}},
    'ik_targets':{'type':'array','minItems':1,'maxItems':4,'description':'Rigify 原生手脚 IK 修整，在帧段内按世界空间米偏移',
        'items':{'type':'object','required':['name','offset'],'additionalProperties':False,'properties':{'name':{'type':'string','enum':['left_hand','right_hand','left_foot','right_foot']},'offset':XYZ}}},
    'lower_body':{'type':'object','required':['mode'],'additionalProperties':False,'properties':{
        'mode':{'type':'string','enum':['PRESERVE','HOLD'],'description':'PRESERVE保留原腿部和根运动，HOLD固定参考帧的下半身世界姿势'},
        'reference_frame':{'type':'integer','description':'仅用于HOLD，默认第一帧'}}},
    'library_pose':{'type':'object','required':['asset_id','sample'],'additionalProperties':False,'properties':{
        'asset_id':{'type':'string','description':'motion_find_actions 返回的本地动作 ID'},'sample':{'type':'integer','minimum':1,'description':'动作库中从1开始的采样帧'},
        'region':{'type':'string','enum':['LOWER_BODY','FULL_BODY'],'description':'默认下半身，保留原上身动作'}}},
    'hand_clearance':{'type':'boolean','description':'用当前蒙皮验证双手避开躯干。无法求解时取消预览'}
}}
def _object(properties, required):
    return dict(type='object', properties=properties, required=required, additionalProperties=False)


def _array(items, minimum, maximum):
    return dict(type='array', items=items, minItems=minimum, maxItems=maximum)


_FRAME = {'type':'integer','minimum':1}
_NUMBER = {'type':'number'}
_POSITIVE = {'type':'number','exclusiveMinimum':0}
_XY = _array(_NUMBER, 2, 2)
_SEAT = _object({
    'width':_POSITIVE, 'height':_POSITIVE, 'reach':_POSITIVE, 'thickness':_POSITIVE,
    'base':{'type':'number','minimum':0},
    'floor_z':{'type':'number','description':'实测的世界支撑面高度。省略时移动到目标 XY 的同镜地面或台阶上，无法测到时沿用已有高度。转向和修改座型后脚底仍贴合'},
    'recline_degrees':{'type':'number','minimum':-60,'maximum':60,'description':'正值向座面后方倾斜'},
    'facing_xy':dict(_XY,description='世界水平朝向，指向座垫伸出的一侧'),
    'restore_previous':{'const':True,'description':'单独使用，预览恢复上一次调整前的原始网格与位置'}
}, [])
_UV = _array({'type':'number','minimum':0,'maximum':1}, 2, 2)
_FRAME_EDGE = {'type':'string','enum':['LEFT','RIGHT','TOP','BOTTOM'],
               'description':'根据穿过画边的可见轮廓估计目标位置，最多延伸半幅。'}
_SOURCE_POINT = {'xy':_XY,'edge':_FRAME_EDGE,
                 'confidence':{'type':'number','minimum':0,'maximum':1,'description':'原片标注置信度。低于 0.65 仅供预览。'},
                 'observation':{'type':'string','enum':['VISIBLE','CROPPED'],'description':'原片仅可辨裁剪轮廓时选 CROPPED；画外点可明确标出 edge。'}}
_LIMB_POINT = {'oneOf':[_XY, _object(_SOURCE_POINT, ['xy'])]}
_SCREEN_KEY = _object({'frame':_FRAME, 'head':_object({**_SOURCE_POINT,'width':_POSITIVE}, ['xy']),
                       **{name:_LIMB_POINT for name in ('left_hand','right_hand','left_foot','right_foot',
                                                'left_elbow','right_elbow','left_knee','right_knee')}}, ['frame'])
SCREEN_POSE_SPEC = _object({
    'actor':{'type':'string'}, 'shot':_FRAME, 'first':_FRAME, 'last':_FRAME, 'keys':_array(_SCREEN_KEY,1,64),
    'coordinates':{'type':'string','enum':['NORMALIZED','PIXELS']}, 'source_size':_array(_FRAME,2,2),
    'preserve_lower_body':{'type':'boolean','description':'默认保留腿与根。膝或脚目标需要显式关闭。'},
    'fade':{'type':'integer','minimum':0,'maximum':120}}, ['actor','shot','first','last','keys'])
_PART_SAMPLE = _object({'frame':_FRAME, 'points':_array(_UV,2,32), 'width':_POSITIVE, 'depth':_POSITIVE},
                       ['frame','points'])
_SCREEN_PART = _object({
    'name':{'type':'string'}, 'kind':{'type':'string','enum':['HAND','HEAD','SLEEVE','CLOTH','ROCK_EDGE','PROP']},
    'depth':_POSITIVE, 'thickness':_POSITIVE, 'actor':{'type':'string'}, 'color':_array({'type':'number','minimum':0,'maximum':1},3,3),
    'visible_ranges':_array(_array(_FRAME,2,2),1,96), 'samples':_array(_PART_SAMPLE,1,96)},
    ['name','kind','depth','thickness','samples'])


TOOLS = {
 'motion_build_scene_meshes': ('根据原片基准帧制作任意布景和道具。每件输入独立名称、稳定编号、顶点 [左上归一化 x,y,相机轴向深度]、面索引与可选颜色。产生有真实三维坐标的独立可编辑网格，指定解析返回的 landmark_id 时，同一批分件按各镜真实可见的位置一起建模。用邻帧核对后以 kind=blockout 采用或取消。', {'shot_id':{'type':'string'},'frame':_FRAME,'landmark_id':{'type':'string'},'objects':_array(_object({'id':{'type':'string'},'name':{'type':'string'},'vertices':_array(XYZ,4,128),'faces':_array(_array({'type':'integer','minimum':0},3,16),1,256),'color':XYZ},['id','name','vertices','faces']),1,300)}),
 'motion_inspect_scene_object': ('按场景对象的实际名称读取类型、变换、局部网格顶点和面。start 和 count 可分页。',{'name':{'type':'string'},'start':{'type':'integer','minimum':0},'count':{'type':'integer','minimum':1,'maximum':512}}),
 'motion_edit_scene_objects': ('在独立布景副本中编辑已点名的物体，可同时处理插件布景和导入道具。move 为父级空间增量，rotate 为局部旋转增量（XYZ 弧度），scale 为倍率；vertices 为要修改的局部顶点坐标。保留其他物体与原场景。',{'edits':_array(_object({'name':{'type':'string'},'rename':{'type':'string'},'geometry_revision':{'type':'string','description':'修改或恢复网格时传入 inspect 返回的当前网格版本'},'restore_proxy':{'type':'boolean','description':'将已验证的布景零件换回其原方块'},'color':XYZ,'move':XYZ,'rotate':XYZ,'scale':XYZ,'vertices':_array(_object({'index':{'type':'integer','minimum':0},'co':XYZ},['index','co']),1,4096)},['name']),1,64)}),
 'motion_compare_frames': ('对照原片、预演和可选的用户参考视频。每列是真实时间轴同一帧，返回原片尺寸和人物投影。暗处可另看提亮图。', {
    'frames':dict(_array(_FRAME,1,6),uniqueItems=True),'shot_id':{'type':'string'},
    'reference_video':{'type':'string','description':'可选的本地独立对标视频，画幅、帧数和时间须匹配原片'},
    'lift_shadows':{'type':'boolean'}}),
 'motion_set_cast_color': ('为简化白模人物选择身份色。默认只更改所选身份在各镜头中的配色，允许不同角色同色。同色不合并动作。需要互换时使用 motion_swap_cast_color。采用或取消 cast_color 候选。', {'actors':_array({'type':'string'},1,64),'palette_id':{'type':'integer','minimum':1,'maximum':10,'description':'依次为蓝、红、绿、紫、黄、粉、青、棕、黄绿、灰蓝'},'swap_on_collision':{'type':'boolean','default':False,'description':'仅显式开启时，单人选色与同镜唯一占用该颜色的角色互换'},'only_shot':{'type':'boolean','default':False}}),
 'motion_swap_cast_color': ('互换两位简化白模人物的当前身体配色，使用骨架名称。采用或取消 cast_color 候选。', {'actor_a':{'type':'string'},'actor_b':{'type':'string'},'only_shot':{'type':'boolean','default':False}}),
 'motion_match_cast_color': ('将参考白模当前的身体材质复制给目标白模，保留参考角色原色。可预览、采用、取消或恢复。使用骨架名称。', {'actors':_array({'type':'string'},1,64),'reference_actor':{'type':'string'},'only_shot':{'type':'boolean','default':False}}),
 'motion_restore_cast_color': ('按本次候选 ID 恢复白模原本的身份色。', {'preview_id':{'type':'string'}}),
 'motion_join_actor_segments': ('只读预检同镜头、短暂遮挡、没有同帧出现的两段原生 FK 白模。先用原片核实同一演员，按骨架名称选人，保留 reference_actor 的骨架和颜色。返回来源帧段和间隔。核对后用物体模式 motion_apply_preview 或 motion_discard_preview，kind=actor_join。沿用参考骨架编辑原生关键帧。', {
     'shot_id':{'type':'string','minLength':1},'reference_actor':{'type':'string','minLength':1},
     'other_actor':{'type':'string','minLength':1}}),
 'motion_extend_actor_visibility': ('原片相邻帧能确认同一人物持续在场时，延长本镜已有演员的显隐区间。在 actor_range 副本核对遮挡、头手脚，并对延续帧校准姿势。若同编号其实是同帧可辨的不同人，distinct_actors 须准确列出其他重叠骨架的名称。', {'shot_id':{'type':'string'},'actor':{'type':'string'},'first':_FRAME,'last':_FRAME,'distinct_actors':_array({'type':'string'},1,32)}),
 'motion_restore_actor_visibility': ('按候选 ID 回退已采用的角色显隐延续。', {'preview_id':{'type':'string'}}),
 'motion_adjust_screen_pose': ('按原片标注调整人物。左上角为原点，像素模式须给原片尺寸。checks.acceptance 列出每个目标帧的实测投影。画外目标验证出画方向。采用 animation 时会重新检查候选，失败可取消后重调。', {'spec':SCREEN_POSE_SPEC}),
 'motion_refit_phone_pose': ('对本镜已有参考小人的原片通话段，在动作副本上拟合实际掌端、耳侧和肘向。逐帧对照后以 animation 采用或取消。', {'shot_id':{'type':'string'},'actor':{'type':'string'}}),
 'motion_build_screen_parts': ('按原片可见轮廓补道具与环境边缘。简化白模仅接受 PROP、ROCK_EDGE，角色通过原生骨架调整。左上归一化坐标；两点线段另给占画宽的 width。核对前后帧后采用或取消 screen_parts 候选。', {'shot_id':{'type':'string'},'spec':_object({'parts':_array(_SCREEN_PART,1,16)},['parts'])}),
 'motion_restore_screen_parts': ('撤回指定的已采用局部白模候选。', {'preview_id':{'type':'string'}}),
 'motion_start_white_previs': ('同源预演继续编辑，新素材生成可编辑初稿。已选自定义角色时省略 block_model。简化白模沿用原生参考小人。', {'video':{'type':'string'},'new_take':{'type':'boolean','description':'用户明确要求整段重做时设为 true，在独立场景生成新版'},'block_model':{'type':'string','enum':['REFERENCE','CLASSIC','RIGIFY'],'description':'内置小人。RIGIFY 使用原生手脚 IK'}}),
 'motion_acceptance_check': ('逐项检查当前整片预演，返回待确认与未过线的镜头和帧段。可提交原片对照的确认和实测数据。',
     {'contact_review':{'type':'object'},'scene_review':{'type':'object'},
      'camera_review':{'type':'object'},'picture':{'type':'object'},
      'refresh':{'type':'boolean','description':'对当前工程复测全片，适合修整后验收'}}),
 'motion_review_props': ('查看手持道具、握点、持有人、可见时段和未采用证据，省略 shot_id 查看全片。detail_grips 单列已挂在前臂的只读握点。detail_events 为局部接触观测，使用工程帧号。first/last 表示镜头范围，实际接触需对照原片。', {'shot_id':{'type':'string','minLength':1}}),
 'motion_preview_prop_refine': ('在当前镜头预览补齐或复核握持，保留已锁定对象。只读握点 detail_grips 不支持此操作。默认不加手部模型。仅用户明确要求时另传 add_hand_details=true，只预览附加手部。按 kind=held_props 采用或取消。', {'shot_id':{'type':'string','minLength':1}, 'prop_id':{'type':'string','minLength':1}, 'add_hand_details':{'type':'boolean','default':False}}),
 'motion_review_previs': ('按原片逐镜复查。若有 detail_view，结合原片查走近、脚步和持物，切镜用 adjacent_cuts。default_review 给出八项检查、同场地镜头、问题和留出帧。传 frames 实测鞋底与轮胎接地、网格相交、肘膝弯向、源轨、抖动及身份材质色；与原片核对后再采用修整。', {'shot_id':{'type':'string'}, 'frames':{'type':'array','minItems':1,'maxItems':6,'uniqueItems':True,'items':{'type':'integer','minimum':1}}}),
 'motion_retake_shot': ('从当前预演重算指定镜头，保留原版本。可用原片所见的脸框提示局部人物，模型须在原片连续验证', {
     'shot_id':{'type':'string'},
     'object_regions':{'type':'array','minItems':1,'maxItems':4,'description':'跟踪原片可见的车辆、飞行器或机械部件。框使用左上原点归一化坐标。',
        'items':{'type':'object','additionalProperties':False,'required':['frame','box','category'],'properties':{
            'frame':{'type':'integer'},'box':{'type':'array','minItems':4,'maxItems':4,'items':{'type':'number','minimum':0,'maximum':1}},
            'category':{'type':'string','enum':['vehicle','aircraft','machine']},'label':{'type':'string','maxLength':64}}}},
     'preserve_existing_cast':{'type':'boolean','default':False,'description':'保留当前可编辑工程的演员、动作和机位，仅补入 person_hints 中经原片验证的缺失人物'},
     'person_hints':{'type':'array','minItems':1,'maxItems':4,'items':{'type':'object','additionalProperties':False,
         'required':['frame','first','last','face_box'],'properties':{
             'frame':{'type':'integer','description':'原片清晰露脸的 Blender 时间轴帧'},
             'first':{'type':'integer'},'last':{'type':'integer'},
             'source_track':{'type':'integer','minimum':1,'description':'可选，本镜已核对的源轨编号。连续脸部观测唯一吻合时可保留该人物参与重算'},
             'roll_degrees':{'type':'number','minimum':-180,'maximum':180,
                             'description':'可选，原片中人脸从竖直方向顺时针倾斜的角度'},
             'face_box':{'type':'array','minItems':4,'maxItems':4,'items':{'type':'number','minimum':0,'maximum':1},
                         'description':'原片归一化 [左,上,右,下]，框住可辨认的人脸'}}}}}),
 'motion_capabilities': ('读取插件能力、默认流程或指定的操作专题',
                         {'workflow_topic':{'type':'string','enum':list(_WORKFLOW_TOPICS)}}),
 'motion_scene_state': ('读取当前场景、镜头、人物与白模。current_detail_view 提供本镜已有的局部镜头线索。修改前读取 revision', {}),
 'motion_simplify_keyframes': ('按每个有键姿态控制器精简，并核对人物和相机的实际动作。EDITABLE 生成或切回精简副本，RAW 切回精简前的动作。', {'mode':{'type':'string','enum':['EDITABLE','RAW']},'spacing':{'type':'integer','minimum':0,'maximum':30,'description':'控制器目标间隔（帧）。0 为自适应，接触和转折处会按需加密。省略时使用面板值。'}}),
 'motion_reference_frames': ('指定 Blender 时间轴帧号读取同帧原片；不指定帧时读取镜头缩略图', {'shot_id':{'type':'string'},'frame':{'type':'integer'}}),
 'motion_preview_image': ('生成指定帧预览图，恢复原时间与渲染设置', {'frame':{'type':'integer'}}),
 'motion_actor_pose': ('读取预演人物在指定帧的骨骼世界位置和局部旋转', {'actor':{'type':'string'},'frame':{'type':'integer'}}),
 'motion_find_actions': ('搜索当前本地动作库，返回可用资产 ID、动作名称和采样帧数', {'query':{'type':'string'},'limit':{'type':'integer','minimum':1,'maximum':50}}),
 'motion_restore_animation': ('恢复上一版已应用的助手修整之前的完整动作，保留修整后的副本', {'actor':{'type':'string'}}),
 'motion_camera_projection': ('读取指定输出帧实际相机原点及画面四角的世界方向。对角点作双线性插值后，原点加方向乘相机深度即为该像素对应的世界位置', {'frame':{'type':'integer'}}),
 'motion_measure_relative_motion': ('逐帧量取本镜插件角色的指定关节相对固定实体的原片像素位置。anchor_id 来自 seats.object_id 或 blockout_spec；anchor_top 采用网格局部顶部中心。配合同帧图判断真实遮挡和出入画。', {'shot_id':{'type':'string'},'actor':{'type':'string'},'joint':{'type':'string'},'anchor_id':{'type':'string'},'anchor_top':{'type':'boolean'},'frames':_array(_FRAME,2,96)}),
 'motion_adjust_camera': ('在单镜独立相机副本上锁定、平滑或校准机位。LOCK 固定机位，SMOOTH 平滑轨迹，REFRAME 用 framing_keys 校准画面坐标和占幅。TRANSLATE 用 world_offset [X,Y,Z] 将整镜相机按世界坐标平移（米），保留原运镜和焦距，可按近远景视差校准机位高度。随后比较并应用或取消 camera 预览', {'shot_id':{'type':'string'},'mode':{'type':'string','enum':['LOCK','SMOOTH','REFRAME','TRANSLATE']},'world_offset':XYZ,'framing_keys':_array(_object({'frame':_FRAME,'from_xy':_UV,'to_xy':_UV,'scale':{'type':'number','minimum':.5,'maximum':2}},['frame','from_xy','to_xy','scale']),1,64),'channels':{'type':'array','minItems':1,'uniqueItems':True,'items':{'type':'string','enum':['POSITION','ORIENTATION','LENS']}},'start_frame':{'type':'integer'},'end_frame':{'type':'integer'},'anchor_frame':{'type':'integer'},'radius':{'type':'integer','minimum':1,'maximum':12}}),
 'motion_restore_camera': ('恢复指定镜头上一次应用相机修整之前的版本，保留修整副本', {'shot_id':{'type':'string'}}),
 'motion_adjust_animation': ('在动作副本上修整 FK 预演人物。旋转使用局部 XYZ 度，根位移使用世界米；可保留腿部原动作、固定腿姿、从本地动作库取姿势和验证双手避开躯干', {'spec':ANIMATION_SPEC}),
 'motion_build_scene_splats': ('在 Blender 5.3 的独立场景副本中为指定镜头建立高斯背景。默认使用本镜原片、离线深度和多帧颜色证据。也可导入已有 PLY 或 SPZ，使用 location、rotation（弧度）和 scale 放置。保留原工程的角色、相机、白模与编辑。', {'shot_id':{'type':'string'},'filepath':{'type':'string'},'location':XYZ,'rotation':XYZ,'scale':{'type':'number','exclusiveMinimum':0,'maximum':10000}}),
 'motion_refine_with_motion_bricks': ('使用本地 MotionBricks 在同镜可见人物的原动作副本上生成姿态补间。起终点及 locked_frames 保留，相邻指定姿态至少相隔约 0.57 秒，长区间自动衔接。先看同帧及邻帧，再应用或取消 animation 候选。', {'actor':{'type':'string'},'first':_FRAME,'last':_FRAME,'locked_frames':{'type':'array','items':_FRAME,'uniqueItems':True}}),
 'motion_submit_job': ('解析镜头、生成预演或白模。立即返回 job_id', {'kind':{'type':'string','enum':['shots','previs','blockout']},'video':{'type':'string'},'mode':{'type':'string','enum':['AUTO','DOOR','MIRROR','SLOPE','BOX']},'people_focus':{'type':'string','enum':['KEY','ALL'],'description':'仅预演可指定主要人物或全部人物，省略时使用面板设置'},'motion_profile':{'type':'string','enum':['SIMPLIFIED','STANDARD'],'description':'仅预演可选简化白模或标准角色'},'include_blockout':{'type':'boolean','description':'预演时是否同时生成场景白模'}}),
 'motion_job_status': ('查询此实例启动的任务', {'job_id':{'type':'string'}}),
 'motion_cancel_job': ('取消此实例启动的任务', {'job_id':{'type':'string'}}),
 'motion_preview_result': ('预览已完成镜头、单镜候选或场景白模', {'kind':{'type':'string','enum':['previs','retake','blockout']}}),
 'motion_apply_preview': ('应用指定类型预览', {'kind':{'type':'string','enum':['previs','blockout','animation','camera','screen_parts','actor_range','cast_color','scene_restore','recovered_person','held_props']},'preview_id':{'type':'string'}}),
 'motion_discard_preview': ('取消指定类型预览，保留原始结果', {'kind':{'type':'string','enum':['previs','blockout','animation','camera','screen_parts','actor_range','cast_color','scene_restore','recovered_person','held_props']},'preview_id':{'type':'string'}}),
 'motion_build_blockout': ('按结构化几何描述创建白模预览；支持 BOX/WEDGE/DOOR/MIRROR/CAR/HULL。镜面仅占位', {'spec':{'type':'object'},'replace':{'type':'boolean'}}),
 'motion_find_set_parts': ('按中文、英文、资产 ID 或分类查询内置汽车、门窗、桌椅等。返回尺寸（米）、模型前向与面数。省略 query 列出全库。', {'query':{'type':'string'}}),
 'motion_place_set_part': ('从内置库放置实物。每个可见机位提供原片底部锚点、画框、沿相机前向的深度（米）、世界Z朝向（度）和可见特征。同一实物共用 instance_id。按返回的 kind 采用或取消。首次放置为 blockout，向已有实物追加机位为 scene_restore，existing 表示已经存在。',
     {'part_id':{'type':'string'},'place_id':{'type':'string'},'instance_id':{'type':'string'},
      'name':{'type':'string'},'scale':{'type':'number','exclusiveMinimum':0},
      'views':_array(_object({'shot_id':{'type':'string'},'frame':_FRAME,
          'bottom_xy':_array({'type':'number','minimum':0,'maximum':1},2,2),
          'depth':{'type':'number','exclusiveMinimum':0},'yaw_degrees':{'type':'number'},
          'source_box':_array({'type':'number','minimum':0,'maximum':1},4,4),'evidence':{'type':'string'}},
          ['shot_id','frame','bottom_xy','depth','yaw_degrees','source_box','evidence']),1,24)}),
 'motion_replace_set_part': ('在独立预览中将指定单件布景方块换成库零件，保持物体地面基准、显隐及父级。name 取自当前网格，part_id 取自 motion_find_set_parts。quarter_turn 是相对方块局部轴逆时针旋转的四分之一圈数。scale 是相对库尺寸的等比缩放。用 scene_restore 应用或取消。', {'name':{'type':'string'},'part_id':{'type':'string'},'quarter_turn':{'type':'integer','minimum':0,'maximum':3},'scale':{'type':'number','exclusiveMinimum':0,'maximum':100}}),
 'motion_update_blockout': ('预览调整已生成的场景物体。普通白模按代理编号改变换。固定座椅使用 scene_state.seats 的 object_id，seat 为座面及靠背的形状或世界朝向，location 为座面和靠背接缝的世界坐标。用 kind=blockout 应用或取消', {'object_id':{'type':'string'},'location':XYZ,'rotation':XYZ,'size':XYZ,'seat':_SEAT}),
}
TOOLS['motion_preview_recast']=('将当前镜头工程中的一位人物换成本机保存的角色，在独立场景预览。按身份编号选人，未指定资产时使用默认。',dict(identity={'type':'string','minLength':1},asset_id={'type':'string'}))
TOOLS['motion_preview_library_action']=('将 motion_find_actions 返回的动作预览到当前或默认角色，保留原动作。',dict(asset_id={'type':'string','minLength':1}))
for _name in ('motion_apply_preview','motion_discard_preview'):
    TOOLS[_name][1]['kind']['enum'].extend(['recast','library_action','actor_join'])
TOOLS['motion_characters']=('查看当前工程可用角色、本机角色和默认角色 ID',{})
TOOLS['motion_use_character']=('指定动作库及新预演的角色。SELECT 用场景骨架或网格，DEFAULT 按本机 ID 或默认角色，IMPORT 追加本机角色文件。仅在用户明确要求时 SAVE 设为跨工程默认或 RESET 恢复内置。',
    {'action':{'type':'string','enum':['SELECT','DEFAULT','IMPORT','SAVE','RESET']},
     'object_name':{'type':'string'},'asset_id':{'type':'string'},'filepath':{'type':'string'},
     'auto_bind':{'type':'boolean','description':'无骨架人形自动绑定，默认开启'}})
TOOLS['motion_start_white_previs'][1].update(
    people_focus={'type':'string','enum':['ALL','KEY']},
    fast_mode={'type':'boolean'}, include_blockout={'type':'boolean'}, enhanced_blockout={'type':'boolean'})
TOOLS['motion_build_scene_meshes'][1]['instance_id'] = {
    'type':'string','minLength':1,'maxLength':64,
    'description':'同一场地同一自建实物的稳定编号，回切沿用同一编号。已有实体时返回原物件供配准。'}
for _read_tool in ('motion_scene_state','motion_compare_frames'):
    TOOLS[_read_tool][1]['compact']={'type':'boolean','description':'初审用简表，保留真实同帧图或工程镜头目录。需要逐点测量时省略。'}
READ_ONLY={'motion_inspect_scene_object','motion_measure_relative_motion','motion_compare_frames','motion_camera_projection','motion_capabilities','motion_scene_state','motion_reference_frames','motion_job_status','motion_preview_image','motion_actor_pose','motion_review_previs','motion_acceptance_check','motion_find_actions'}
READ_ONLY.update({'motion_characters','motion_find_set_parts','motion_inspect_action','motion_review_props','motion_join_actor_segments'})
for _tool in ('motion_submit_job','motion_start_white_previs'):
    TOOLS[_tool][1]['held_prop_mode']={'type':'string','enum':['AUTO','OBSERVE','OFF'],
        'description':'预演时手持道具模式，自动、仅识别或关闭。沿用当前设置，初始自动'}
_ACTION_RANGE = dict(actor={'type':'string'}, first=_FRAME, last=_FRAME,
                     controls={'type':'array','minItems':1,'maxItems':6,'uniqueItems':True,'items':{'type':'string'}})
TOOLS['motion_inspect_action'] = (
    '读取同镜角色的动作证据、可写四肢主控、停顿和速度峰值、锁定时刻、动作签名和邻帧。first/last 为场景帧，含两端。', _ACTION_RANGE)
TOOLS['motion_preview_action_edit'] = (
    '使用读段返回的 segment、action_signature、同一帧段及激活且未锁定的主控。retime_release 调整停顿结束时间。pose_offset 的 FK 用局部 XYZ 度，IK 目标用局部米，ROLL 仅单独用 [0,局部扭转度数,0]。端姿与未选肢体锁定。用 animation 采用或撤销。',
    dict(_ACTION_RANGE, segment={'type':'string'}, action_signature={'type':'string'},
         intent={'type':'string','enum':['retime_release','pose_offset']},
         event_frame=_FRAME, shift_seconds={'type':'number','minimum':-.5,'maximum':.5},
         offsets={'type':'object','additionalProperties':XYZ,'minProperties':1,'maxProperties':6},
         partner=_object(dict(actor={'type':'string'}, controls=_ACTION_RANGE['controls'], action_signature={'type':'string'},
                              segment={'type':'string'}, offsets={'type':'object','additionalProperties':XYZ}),
                         ['actor','controls','action_signature','segment']),
         preview_only={'const':True}))

if __package__:
    from . import (agent_restore_animation_protocol, agent_restore_geometry_protocol,
                   agent_restore_people_protocol, agent_restore_review_protocol)
else:
    import agent_restore_animation_protocol
    import agent_restore_geometry_protocol
    import agent_restore_people_protocol
    import agent_restore_review_protocol

RESTORE_READ = {}
RESTORE_WRITE = {}
RESTORE_REQUIRED = {}
for contract, read, write in (
        (agent_restore_geometry_protocol, agent_restore_geometry_protocol.TOOLS, agent_restore_geometry_protocol.WRITE),
        (agent_restore_review_protocol, agent_restore_review_protocol.TOOLS, {}),
        (agent_restore_people_protocol, agent_restore_people_protocol.TOOLS, agent_restore_people_protocol.WRITE),
        (agent_restore_animation_protocol, {}, agent_restore_animation_protocol.TOOLS)):
    TOOLS.update(read)
    TOOLS.update(write)
    READ_ONLY.update(read)
    RESTORE_REQUIRED.update(contract.REQUIRED)
    RESTORE_READ.update(dict.fromkeys(read, contract))
    RESTORE_WRITE.update(dict.fromkeys(write, contract))

REFINE = {'actor': 'motion_adjust_animation_window', 'camera': 'motion_adjust_camera',
          'prop': 'motion_preview_prop_refine'}
TOOLS.update({
    'motion_analyze_video': ('先核对本地视频内容和当前工程，不发起推理。', {'video': {'type':'string'}}),
    'motion_generate_previs': ('优先复用同源预演。新素材与面板共用生成器和当前角色选择。', dict(TOOLS['motion_start_white_previs'][1])),
    'motion_review_all': ('逐镜返回原片时间线、对照帧和留出邻帧。source_review 标出待核帧段，补段与跟踪结果须用原片同机位复看。', {}),
    'motion_refine_previs': ('一次只预览一项。actor 传 actor、first、last。camera 传 mode。prop 可传 prop_id。核对后按 animation、camera 或 held_props 采用或取消。',
        {**TOOLS[REFINE['actor']][1], **TOOLS[REFINE['camera']][1],
         'prop_id':TOOLS[REFINE['prop']][1]['prop_id'],
         'target':{'type':'string','enum':list(REFINE)},
         'mode':{'type':'string','enum':['FIT_SOURCE', *TOOLS[REFINE['camera']][1]['mode']['enum']]}}),
    'motion_deliver': ('另存原片、白模、上下对照与可编辑工程。异步任务通过 motion_job_status 取目录。待确认项须说明，不能宣称过线。', {})
})
READ_ONLY.update({'motion_analyze_video', 'motion_review_all'})


def route(name, args):
    if name == 'motion_generate_previs':
        return 'motion_start_white_previs', args
    if name != 'motion_refine_previs':
        return name, args
    params = dict(args)
    target = params.pop('target', None)
    if not isinstance(target, str) or target not in REFINE or not params.get('shot_id'):
        raise ValueError('需要 target 与有效的 shot_id')
    if target == 'actor' and (not params.get('actor') or 'first' not in params or 'last' not in params):
        raise ValueError('人物调整需要 actor、first 和 last')
    if target == 'camera' and not params.get('mode'):
        raise ValueError('请指定相机调整方式')
    return REFINE[target], params


def catalog():
    rows=[]
    for name,(description,props) in TOOLS.items():
        properties=dict(props,session_id={'type':'string'},request_id={'type':'string'},revision={'type':'string'})
        required=[] if name in READ_ONLY else ['request_id','revision']
        required+= RESTORE_REQUIRED.get(name, [])
        if name in {'motion_analyze_video','motion_generate_previs'}:required.append('video')
        if name=='motion_refine_previs':required+=['target','shot_id']
        if name=='motion_use_character':required.append('action')
        if name=='motion_preview_recast':required.append('identity')
        if name=='motion_preview_library_action':required.append('asset_id')
        if name in {'motion_inspect_action','motion_preview_action_edit'}:
            required+=['actor','first','last']
        if name=='motion_preview_action_edit':
            required+=['action_signature','segment','intent','controls','event_frame','preview_only']
        required+= {'motion_start_white_previs':['video'],'motion_preview_prop_refine':['shot_id'],'motion_retake_shot':['shot_id'],'motion_submit_job':['kind'],'motion_job_status':['job_id'],'motion_cancel_job':['job_id'],
                    'motion_preview_result':['kind'],'motion_apply_preview':['kind','preview_id'],
                    'motion_discard_preview':['kind','preview_id'],'motion_build_blockout':['spec'],
                    'motion_update_blockout':['object_id'],'motion_replace_set_part':['name','part_id'],
                    'motion_place_set_part':['part_id','place_id','instance_id','views'],'motion_adjust_animation':['spec'],'motion_actor_pose':['actor'],'motion_find_actions':['query'],'motion_restore_animation':['actor'],
                    'motion_set_cast_color':['actors','palette_id'],'motion_swap_cast_color':['actor_a','actor_b'],
                    'motion_match_cast_color':['actors','reference_actor'],'motion_restore_cast_color':['preview_id'],
                    'motion_join_actor_segments':['shot_id','reference_actor','other_actor'],
                    'motion_extend_actor_visibility':['shot_id','actor','first','last'],'motion_restore_actor_visibility':['preview_id'],
                    'motion_build_screen_parts':['shot_id','spec'],'motion_restore_screen_parts':['preview_id'],'motion_adjust_screen_pose':['spec'],
                    'motion_measure_relative_motion':['shot_id','actor','joint','anchor_id','frames'],'motion_refit_phone_pose':['shot_id','actor'],
                    'motion_adjust_camera':['shot_id'],'motion_restore_camera':['shot_id'],
                    'motion_build_scene_meshes':['shot_id','frame','objects'],'motion_inspect_scene_object':['name'],
                    'motion_edit_scene_objects':['edits'],'motion_build_scene_splats':['shot_id'],'motion_refine_with_motion_bricks':['actor','first','last']}.get(name,[])
        schema=dict(type='object',properties=properties,required=required,additionalProperties=False)
        if name=='motion_retake_shot':
            schema.update({'if':{'required':['preserve_existing_cast'],'properties':{'preserve_existing_cast':{'const':True}}},
                           'then':{'required':['person_hints']}})
        if name == 'motion_acceptance_check':
            confirmations = ('contact_review', 'scene_review', 'camera_review', 'picture')
            schema.update({'if':{'anyOf':[{'required':[field]} for field in confirmations]},
                           'then':{'required':['request_id', 'revision']}})
        rows.append(dict(name=name,description=description,inputSchema=schema,
                         annotations=dict(readOnlyHint=name in READ_ONLY and name != 'motion_acceptance_check',
                                          destructiveHint=False)))
    return rows


