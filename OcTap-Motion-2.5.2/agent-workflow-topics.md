<!-- topic:detailed-review -->
# OcTap Motion

简化白模以表演、遮挡和走位为主。开场只用地面、墙面、门洞和必要的前后景大体块交代空间。在 `motion_review_previs.default_review.background` 读布局识别的原片候选、实际在工程里的库件、同地点已有的实体和独立网格。对照原片，标记影响构图或接触的缺口。同一种型号可能有两件不同实物；正反打也可能看向对面店铺。依据多个曝光中的固定地标、深度、遮挡与演员方向确认身份。

同一实体先从已有布景复用。已有模型可用 `motion_register_scene_views` 配准到有证据的机位。没有现成实体就用 `motion_find_set_parts` 查内置库；有合适库件时，用 `motion_place_set_part` 从实际机位直接放置，在多个相关镜头使用同一个 `place_id` 和 `instance_id`。已有粗占位适合替换时用 `motion_replace_set_part`。白模默认保留主要轮廓。只有明确要求精细布景时，再逐项核对店招、陈列或玻璃分格。缺少必要结构时用 `motion_build_scene_meshes` 调用 Blender 建成可编辑实体，按需用 `motion_register_scene_asset` 登记，用同一个物件或网格贯穿已确认的机位。保留视角、遮挡和画框裁切，不在每次回切重新造一套。

逐镜记录用了哪个现有实体、库件编号或新建模型，以及未参与拟合的原片曝光。用不同机位的画面检查同一地标和几何是否同步，再采用。清点对象、采用人物动作或原片对照取图本身均不能记为背景已改；原画面足够准确时记录依据，缺乏证据时记录仍待确认的物件和镜头。

只发视频时也执行默认逐镜修整。连接后读 `motion_capabilities.default_review` 和精简的 `motion_scene_state`，按实际绑定的控制器和各肢的 IK/FK 状态工作。优先保留已有预演、指定人物、角色库绑定和用户明确限定的编辑范围。新建素材沿用验证过的默认角色。一个角色使用 Rigify 只能说明它有相应控制器，精度要看原片和最终蒙皮。

每镜读取 `motion_review_previs.default_review`。先查有帧号的线索，再从原机位对照场地与人物。用 `frames` 量实物地面到鞋底、轮胎的距离；查头手脚与衣物、桌椅、车门的接触或穿插；对照肘膝弯向、连续支撑和原片没有的短时往返。遇到角色消失或变色，核对同一身份的出入画、遮挡和实际材质；遇到反打，对照固定地标、人物前后及同一辆车的方向。真实出画、光照变化、抬脚和原片里的快速表演按原片保留。

每个有证据的问题都在副本中尝试局部修整。按骨架选用原生 IK 目标或 FK 控制器，用未参与调整的邻帧、下一次回切和实际网格复核，再采用或撤销。记录没有原片观测、没有可测支撑面、现有工具不能修的具体镜头；清单与可见的测量都不等于画质已经通过。

遇到人物从画边入镜，连续对照原片头顶、肩宽、进场速度与静止背景。通过画边逐渐露出的身体会让检测框变宽，取相邻帧已露出的头肩尺寸判断真实远近。遇到接听电话，读取每镜 `default_review.phone_performances`，核对左右手及原片中抬手、持机、放手的时段。旧工程的参考小人可调用 `motion_refit_phone_pose(shot_id, actor)` 生成同一人物的动作副本。看掌端是否在原片所示耳侧、肘在手腕哪一侧、前臂是否遮住面部，以及接听前后的交接；切出画框的肘只比方向。核对新动作的连续邻帧后采用或撤回 `animation` 候选。

新素材尚未选角时，简化白模默认参考小人，另可选经典与 Rigify 白模。只发视频时省略 `block_model`，以便沿用工程角色、角色库指定人物或当前已绑定角色。用户明确点名内置 Rigify 白模时才传 `block_model="RIGIFY"`，明确另做一版再传 `new_take=true`。Rigify 白模使用参考小人的网格和手脚 IK。读 `motion_scene_state.actors[].controls` 和 `motion_actor_pose`，按每一肢当前的 IK/FK 与原生控制器编辑。元骨架须先生成控制架并绑定。Blender 工程可继续编辑控制器，交换格式使用烘焙后的骨骼动作。

逐镜检查运动物体时，读取 `motion_review_previs` 的 `object_motion_review`。每条记录含类别、测得的运动状态、Blender 对象和可见帧段，末帧为不含端点。传 `frames` 可对照同帧原片框。停车沿用布景资产，可靠的运动轨迹生成独立对象动作。机械与飞行器的单目深度和图像内转动都有观测范围。自动识别漏掉可见部件时，可用 `motion_retake_shot.object_regions` 在本镜头副本指定起始帧和原片左上原点的归一化框；检查遮挡和重新出现的帧。

导出人物时默认沿用当前动作。需要可编辑的 IK 工程时选完整 Blender 工程；仍为 FK 的内置人形可勾选「导出时将内置角色转为 IK」。跨软件使用 FBX 时，按重新导入后的骨骼动作核对，原生 IK 控制与约束在 Blender 工程中编辑。

汽车、门窗和桌椅用 `motion_find_set_parts` 查询型号、尺寸和前向。新增库件用 `motion_place_set_part`，换已有占位用 `motion_replace_set_part`。需补充影响表演或用户点名的自建部件时，给 `motion_build_scene_meshes` 传入实物的稳定 `instance_id`。查看返回的实体和机位，核对原片同帧与邻帧中的朝向、遮挡和接地，按工具返回的事务类型采用或撤销。

<!-- topic:review-first -->
## 拿到工程后的第一轮审片

1. 以 `compact=true` 读取 `motion_scene_state`。用同一参数在 `motion_compare_frames` 一次取最多六个真实曝光，把镜头首、中、尾和切点前后排成对照，已取过的曝光直接复用。初审用图，需核对关节时再取对应镜头的详细数字。另留动作过程中的邻帧，到修改结束才看。连接端的 `motion_capabilities.workflow` 包含本操作说明。
2. 根据画面逐镜记录具体差异。区分说话人、越肩前景和远处路人，记录脸或手腕的屏幕位置、占幅、遮挡顺序，以及可跨镜复认的门框、货架或地面线。特写中只露出衣袖时，检查原角色整条手臂和躯干的真实位置。
3. 先处理漏人、错位、机位和共用布景，再处理动作。用 `motion_review_previs` 和 `motion_measure_animation_window` 核对问题段与两侧曝光。每项写下原片依据、预计改善的数值和不能牺牲的可见动作。Qwen 的场地和实体标签用于寻找线索，画质评分由助手查看同帧完成。
4. 在已有工程副本中完成一轮调整，再从原机位截图，复核留出帧；共享布景另从自由机位检查固定位置。记录改善、仍有的偏差和未能确认的镜头。只有数字与原片画面都支持时才采用。

### 保留原绑定，按原片核对局部镜头

先确认 `motion_scene_state.current_shot_id` 和 `current_detail_view`。指定镜头用 `motion_review_previs(shot_id)` 的 `detail_view`，结合 `kind`、`side`、`prop` 与 `evidence` 复核。简表省略详细证据。没有识别结果的工程照常按原片检查，不凭标签补动作。

- `approach` 走近时，先看背景视差和人物占幅，区分人物靠近、推镜和遮挡解除。开场保留地面、门洞和影响走位的大体块，回切复用同一布景。
- `foot` 脚步特写保留低机位跟脚。用地面和门框对照相机的跟随速度，按原片核对先迈脚、落点、支撑交换和脚尖离地。支撑段按实际蒙皮量接地。脚端随小腿一起运动的参考小人用原髋膝和根位移求解，禁止补鞋或另建腿。
- `grip` 持物特写从同一个人的肩肘追到原前臂末端。用 `motion_review_props` 核对左右手、握点、道具远端、放手和切点衔接。主体只有局部入画也保留整副原骨架。先从侧面检查臂长与躯干穿插，再看相机画面。
- 用 `adjacent_cuts` 找切点两侧，核对实际出入画、身份色和道具归属。比较原片、插件初稿、候选的同帧与留出邻帧，连续播放动作。单帧或重复曝光无法证明动作流畅。

同场地可从 `scene_continuity.background_links` 的 `source_frames` 和 `matched_xy` 找回原片里的同一组地标。检查货架端头、墙角等静物的实际轮廓，舍去人物、倒影和重复纹理。使用 `motion_register_scene_views` 时，锚镜提供原片位置与相机深度，接收镜头可直接给对应原片位置；留出另一组地标复核，可另外指定曝光。确认后同一件布景固定在锚镜世界位置，接收机位和该镜头人物一起刚体变换。替换其他占位前逐一核对物件，两镜共用的地标不足时保留独立机位。

角色表演使用原骨架的姿态控制器。界面操作选中骨架，按 Ctrl+Tab 进入姿态模式；MCP 直接写同一组 Pose Bone 的旋转及根位移副本。保留角色网格、静置骨长、对象和各骨骼的缩放，用调度、机位和关节解决构图及接触。可见手持物默认随表演识别，核查握持和递接。默认沿用同一原生参考小人的方块躯干和四肢，保持手臂长度。禁止为特写或持物另做替身、加衣鞋、手掌或指节。明确指定的自定义角色沿用原外形和绑定。精简后检查 `controller_review.actors[].bone_keyed_times` 中各控制器的独立帧数。客户可指定 `spacing` 作为目标间隔。

默认调整先读每镜 `motion_review_previs.actors[].basic_locomotion`。walk、run、jump、crawl 和 climb 分别对应步行、跑步、起跳落地、四肢爬行和攀爬；只在返回的帧段内使用。stepping 表示可见交替迈步，走或跑仍需回看；uncertain 表示证据不足。对照原片脚的交替支撑、双脚腾空、上下肢承重及竖向移动，区分持物等同时发生的上身动作。保持已经识别的支撑与腾空时段，避免用动作库替换真实表演。

### 改动后复检步态接触

改动地面、台阶、角色整体走位、镜头与布景配准，或精简下肢关键帧后，复检所有受影响人物的支撑段。对同一只脚从落地到离地取连续帧，用 `motion_review_previs(shot_id, frames)` 的 `default_review.physical_samples.samples` 读取 `gap_mm`、`lowest_world_xy_mm` 和 `support`。对照原片区分脚跟滚动、转脚与整只支撑脚滑移。支撑面移动时，在该物体的局部坐标比较。缺少支撑面、坐标或无法区分滚动和滑移时，在 Blender 工程副本中直接量最终蒙皮与承托网格。

修整支撑脚与根位移时沿用原控制器，保留源片的跨步、腾空和重心转移。按原机位复看落脚、离地、留出邻帧及跨镜连续处，同时检查膝盖和上身轮廓。鞋底出画时，另用自由机位检查模型里的接触，把推定的步点标明为推定。另存前记录接触高度、同一次支撑的水平位移与无法从原片确认的帧。

调用 `motion_start_white_previs` 新建白模时，省略 `people_focus` 会保留插件识别到的全部人物，包含背景演员。用户明确只要主要人物时传 `people_focus="KEY"`，复用已有工程时沿用其设置。

新动作保留解算依据。以 `motion_scene_state.keyframe_state` 和 `generated_keyframe_review` 核对当前工作副本与保留原因。旧版逐帧动作可单独调用 `motion_simplify_keyframes(mode=EDITABLE)`，需恢复解算版时用 `mode=RAW`。已有手改或来源未知的动作予以保留。

1. 用 `motion_inspect_action(actor,first,last)` 看同镜动作段、源片时间和可信关节、当前四肢控制器、保护事件与复核帧。姿态速度推断的停顿需对照原片。源证据不足时如实报告。先读结构化结果，在素材授权范围内再读必要画面。
2. 用 `motion_preview_action_edit` 提交相同 actor、first、last，原样带回 segment、action_signature 和 revision，另给唯一 request_id。使用 7–96 帧，controls 选原生主控名，preview_only 固定为 true。移动一个停顿结束用 intent=retime_release、event_frame 取 hold_end 帧、shift_seconds 指定秒数。改一个过渡姿态用 intent=pose_offset、event_frame 取段内帧，offsets 为主控名到三元组的映射，FK 是局部 XYZ 度，IK 是局部米。只选 active 为真且未锁定的控制器，避开 hand_contacts 中该侧的握持时段。若有 ROLL，可单独调整内置 Rigify 白模的上臂或大腿扭转，使用 [0,角度,0]，先试一度。只改 pose_offset，检查 max_skin_change_mm、max_segment_degrees 和端点位移。不得在共享接触上使用。共享接触时分别读两人同一段，partner 带对方的 actor、controls、segment、action_signature 和对应 offsets。双人同步预览与恢复。只允许上肢小幅修正，接触端点位移超过 4 毫米时保留原动作。
3. 查看 controllers 的时刻、曲线误差与 checks 的锁定肢体偏差。按原速、动作锚和留出邻帧检查，核对接触和出画方向。以 kind=animation 和 preview_id 调用 `motion_apply_preview` 或 `motion_discard_preview`。需恢复采用前动作时用 `motion_restore_animation`。后续先重新读段。不拆单帧请求。兼容客户端也可向 `motion_adjust_animation` 的 spec 提交 actor、first、last、segment、action_signature、bones。每个 FK 主控只提交一个相同 frame 的 keys 旋转增量，仍走按段预览。

`motion_scene_state.fast_mode` 为真时，本次初稿跳过了部分模型复核。只有原片显示该镜需要补做时，再用标准流程重算这一镜。

手脚特写沿用当前小人原有的手、前臂、脚和小腿。用腕踝、接触位置和取景调整骨架，保留原有模型的形状、比例和材质。

<!-- topic:scene-editing -->
## 助手还原场景与角色动画

1. 用 `motion_scene_state` 定位镜头和已经生成的演员。用 `motion_review_missing_people` 检查漏人，再用 `motion_measure_depth_order`、`motion_measure_scene_geometry` 和 `motion_measure_animation_window` 查看有观测的偏差。保留无观测项及其原因。
2. 逐镜依次处理漏人、前后关系、主要物件、动作和细节。每项最多尝试两次，每镜最多处理十项。修改前选好拟合与留出曝光。应用前在实际画面上确认角色、遮挡、支撑和机位。前后关系依据可见的分割交界和工程几何首交，反射和折射处保留人工复核。
   对持续缺失且可辨身份的人，用至少两个原片曝光的同人框调用 `motion_recover_person`。低置信的横卧候选也需核对同人、朝向、占幅及承托面。已有演员短时丢失时优先延续其原骨架。
3. 场景优先复用已登记的场地物件和零件。需自建时，可用可执行本地 Blender 建模的助手自由做网格、开口和细节，并根据多帧画面判断材质。用 `motion_register_scene_asset` 登记物件身份和可选的材质属性。网格、节点和材质槽可在 Blender 里继续编辑。水、玻璃和倒影的占位层与实际材质证据一并记录。
4. 已有独立硬表面物件可调用 `motion_align_scene_object`，至少两帧使用同一组几何锚点。先看未参与拟合的投影误差，再查遮挡和轮廓。用 `motion_shift_scene_depth` 预览独立道具的视线方向移动并检查占幅。同场地多个机位先读 `registered_returns` 并逐镜复核。
5. 用 `motion_adjust_animation_window` 在已有动作副本内按原片联合校准手或脚。检查实际网格相交、原片接触和前后邻帧。失败的候选用对应的预览类型取消。
6. 最后另存工程。报告逐项给出原片帧、调整帧、留出帧、修改前后数值和剩余偏差。

从画面还原场景时先搭可编辑多边形。用 `motion_scene_state` 查看已有物体、镜头与角色，用 `motion_reference_frames` 查看原片并记录基准帧和留出帧。根据镜头拆分实际可见的布景与道具，不限品类。对重复部件、内外框、开口和遮挡物分别建模，单件可在 Blender 中选择、改形或换材质。

解析后从 `motion_scene_state.scene_continuity.places` 读取场地归属。分镜的 `visible` 记录实际可见的物件，`registered_returns` 记录有几何配准的回切。布景修改优先复用已有 `set_asset`。同一物件在不同机位有观测时，通过 `landmark_id` 一次生成分件。已配准的回切也会自动接收画面内的新分件。返回的 `object_ids` 是可编辑实体，`visible_shots` 是可见镜头。反打或移镜露出的新区域可以补建在同一场地。

用 `motion_build_scene_meshes(shot_id, frame, objects)` 追加网格。每件给独立 id、名称、顶点和面。顶点为左上原点的画幅比例 x、y 和沿光轴的实际场景深度，面使用从零开始的顶点编号。参考原片深度、人物距离和其他曝光确定前后层次。后表面、侧面和开口建成真实拓扑。该镜内的物体固定在世界坐标系。用 `motion_compare_frames` 核对同帧、未参与建模的邻帧和有视差的远帧，最后采用或取消 `kind=blockout` 候选。

按场景中的实际名称调用 `motion_inspect_scene_object` 可查变换、顶点和面。多个素材库中有同名道具时，用场景返回的 object_key 指定具体物体。用 `motion_edit_scene_objects` 在独立工程场景副本中批量改名、位移、旋转、缩放、换纯色材质或改选定顶点，修改顶点时带上读取到的 geometry_revision。首次编辑生成场景副本，后续编辑沿用这份副本，各件可继续按返回的名称操作。用户指定 Codex 直调 Blender 时，同样沿用插件默认角色与镜头，保留原始场景。Blender 5.3 的 `motion_build_scene_splats` 可在需要时生成高斯参考副本或导入 PLY、SPZ。

表演修整可参考 `animation`。以原片的接触、重心转移和交汇前后的关键姿态为依据，在对应人物的已有动作副本内调整。使用插件默认小人或用户指定的已绑定角色。按原速查看整段，再逐帧对齐原片、修改帧和预留邻帧，检查其他人物、机位和遮挡关系。动作补间沿用下文的 MotionBricks 预览流程。

布景表面闪烁或蒙皮异常时，读取 `motion_capabilities.asset_checks`。插件随包提供实际 Blender 程序和检查脚本的路径。在独立进程对已保存的工程副本执行 `<blender> -b --disable-autoexec <副本.blend> --python-exit-code 1 -P <script> -- geometry <网格名> --scene <场景名> --frame <帧号>`。检查蒙皮时把 `geometry <网格名>` 换成 `rig <骨架名>`，脚本会找到该场景里绑定到这副骨架的网格。将路径和名称分别作为参数传入。结果含场景、帧号及重叠面或权重读数。再对原片同帧与邻帧检查实际遮挡。工程里有原始预演及补人副本时，使用用户要看的那个场景。

核对握持时，骨架检查结果的 `bone_skin_coverage` 汇总所选蒙皮。每根形变骨的 `weighted_vertices` 统计直接权重大于 0.0001 的顶点，`majority_vertices` 统计其权重超过该顶点有效形变权重一半的顶点。手、掌骨读数为零时，检查前臂末端在相机里遮住了什么，再测实际蒙皮到道具的距离。

<!-- topic:user-intent -->
## 按用户意图选择参与程度

读取单镜重算结果时，从 `motion_review_previs.body_recovery` 核对 `fallback_runs` 和 `skipped_runs`。前者列出使用二维估计的片段，后者列出未能恢复的动作。遇到这些记录时回到该人物的原片和任务记录核实，让用户看到此次生成实际保住了哪些角色和动作。

用户要求用 MotionBricks 补间时，先读场景，确认同镜头内持续可见的 FK 人物、两个保留姿态的帧号及可选中间锁定帧。调用 `motion_refine_with_motion_bricks(actor, first, last, locked_frames)`，按返回的 `preview_id` 在动作副本上检查起终点、区间中段、锁定帧和邻帧。使用 `motion_apply_preview` 或 `motion_discard_preview` 处理 `kind=animation` 的候选。

用户已生成预演并手动摆过人物、加过动作或调过站位时，先读取 `motion_scene_state`。按场景中的人物、已有动作、时间轴和镜头标记定位本次编辑。用户只说「调摄像头」时，在对应镜头用 `motion_adjust_camera` 预览相机副本，保留演员站位和整段表演。用户只说「改这个人的姿态」时，在该人物现有动作副本用 `motion_adjust_animation` 修改指定关节。默认改当前帧，用户指定区间时传入 `first/last`。对照修改帧、区间外的帧及其他人物后，再应用相应的 camera 或 animation 预览。只有明确要求整段重做时，才用 `motion_start_white_previs(video, new_take=true)` 新建独立版本。

角色对象有 `actor_segments` 时，用实际骨架名称编辑。每段的 `first/last` 是源帧范围。在要修改的段及其前后各取一帧，用 `motion_review_previs` 核对对应观测和显隐。旧工程沿用各自的骨架名称和可见区间。

原片中清楚可见脸部、初次预演漏掉人物时，在同镜头的清晰帧读取原片并圈定脸部。补入此人并保留已有演员、动作和机位时，在当前已应用的预演上调用 `motion_retake_shot`，传 `preserve_existing_cast=true`。每条 `person_hints` 包含 Blender 时间轴的 `frame/first/last` 和原图左上为原点的归一化 `face_box=[左,上,右,下]`。可用 `motion_review_previs` 核对同帧身体框后提供 `source_track`。检查新人物真实可见的区间，以及已有演员、动作、机位在原片同帧和相邻帧的表现，再采用或取消预览。隐藏的四肢和无法确认的身份须在审片中说明。

若 `source_quality.issues` 返回 `crowd_faces`，先打开条目中的原片帧。`regions` 记录在多个曝光可辨的归一化脸框和首尾帧。对照邻帧排除画中照片、屏幕影像和已有角色。每次从确认漏掉的真人中选取最多四人，将条目的 `frame` 与各人对应的 `first/last/face_box` 交给上述重算。如果在场表已有此人的源轨，但 `actor_ids` 为空，在同帧核实五官和身体框后，将该条 `source_track` 的整数编号传入提示。多帧只匹配这一条身体轨时，重算会保留其原检测框并将其纳入选角。采用前逐一核对新增人物、原有前景人物及其遮挡。

多人交汇时用 `motion_review_previs.source_presence.tracks` 建立本镜的人物在场表。`observed_ranges` 是原片时间轴上与检测命中对应的闭区间，`actor_ids` 是对应的生成角色编号。传入要看的原片 `frames`，可从 `source_presence.frame_samples` 读出各条源轨在该帧的实测身体框。坐标按原图左上为原点归一化；同一原片曝光如对应多个检测采样，逐个列出。结合脸、衣着、位置和行进方向，按入画、交叠前、交叠后、出画核对人物身份。区间中断时回看遮挡处。旧工程同时查看 `flags_complete`、`source_presence.mapping` 和各轨的 `unmapped_observation_count`。映射为 `unavailable` 或有未定位的观测时，直接回看原片判断在场情况。原片的最后一个曝光和音画时码按原样保留。

遇到暗景，逐镜查看原片、预演的同一帧，再对照该帧前后的连续动作。先确认岩体、门框等前景遮住了身体的哪一部分，再检查头、躯干与肢体的方向。翻滚或扶墙时按可见轮廓核对倾斜和重心。遇到极暗跳切，分别查看切点两侧。车厢等拥挤画面要区分座位后局部可见的乘客、走过过道的人和镜头主角。按实际入画、遮挡与出画的顺序复核，保留真正的过路人。

在支持本机 MCP stdio 的客户端里，先调用 `motion_list_sessions` 确认目标 Blender。有多个实例时，将目标 `session_id` 用于后续工具调用。客户端未载入本技能时，先读 `motion_capabilities` 获取流程；如果客户端只能显示文字，在本机打开工具返回的同帧图路径完成视检。

只收到本地视频或路径也可以开始。先看当前工程和本次要求。同一原片已有预演时接着修整，新素材按需新建独立预演。只给修改要求时从当前工程定位目标。用户指定参考片、只读审片、特定角色、镜头范围或另做一版时，以该意图决定操作。简化白模默认沿用原生参考小人和原骨架，保留方块外形、手臂长度和身份色。用户已选或指定自定义角色时，保留该角色并省略 `block_model`。在实际处理范围内核对原片同帧和留出邻帧。

若输入是上下分屏、左右分屏或带模糊铺底的对标片，先看首、中、尾帧，确定真人层的完整矩形，坐标取自视频原始像素。保留烧录字幕覆盖的原画区域，避免为了去字切掉额头或脚。用连接配置中的 Python 和 `agent_client.py --prepare-plate 合成片 --rect X Y 宽 高 --output 真人.mp4` 导出真人层。逐条视频核对完整裁幅和时长，单独将真人层交给识别。需要审片时对下层另行裁切，把它作为同步参考。

1. 调用 `motion_capabilities` 和 `motion_scene_state`。对新素材用 `motion_start_white_previs(video)` 建立初稿。返回 `submitted` 时轮询任务，完成后调用 `motion_preview_result(kind=previs)`。打开预演也可能返回 `submitted`，继续轮询该后台准备任务。完成后读取 `motion_scene_state`，已切到预演就接着编辑；保留在原场景时可再次请求打开。
2. 调用 `motion_review_previs` 获取各镜头帧号。对每镜用 `motion_compare_frames` 读取首、中、尾及问题附近的同帧图。每列代表一个 Blender 帧号。原片和预演共用时间位置；用户提供配对的独立白模参考视频时传入 `reference_video`。单独收到原片时直接依据原片精修。以原片判断哪个人确实在场，以参考白模判断占幅、运动和遮挡的呈现程度。低照度时对照原帧和辅助提亮图。

   轮廓增强会记录有连续原片证据的球体和瓶杯类道具。`source_quality.observed_props` 包含生成的可见帧段、独立邻帧的轮廓重合度及缺少三维依据的帧号。对照原片复核人物与道具的前后顺序、手部接触和支撑面。原片裁掉底部时只评价可见部分。
有用户指定的对标视频时，优先复核它的动作节奏、身体轮廓、入出画时刻、景别和相机路径。场景用大块刚体表达遮挡。跟拍中观察同一椅背相对另一张椅背的视差与轮廓，避免把机位移动转为静物变形。连续对照至少覆盖动作转折以及遮挡前、遮挡中、再露出的时刻。

插件面板与 `motion_review_previs.source_quality` 共用生成时的逐镜质量记录。`criteria` 给出本镜原片像素容差与目检项目，`issues` 给出待查帧和人物轨迹。位置容差为画高的 2%（至少 3 像素）。遇到 `face_position`，复查原片可见脸点和最终相机中的头部轮廓。检查晃动时传入同镜头连续帧，`current_joint_review.temporal_triplets` 计入同一关节前后都有原片观测的曝光，`unsupported_reversals_px` 衡量预演额外产生的往返偏移，提示线为画高的 0.5%（至少 1.5 像素）。遇到 `surface_motion`，对照条目中的前后两个源帧，查看可见肢体表面是否跟着原片移动，并核对另一侧手脚的归属。`insufficient_evidence` 的镜头需要回看原片。`visual_review` 的镜头仍需用未参与调整的邻帧核对人物、构图、接触、遮挡和用户提供的对标成片。

3. 逐镜检查出入画与交汇处是否换人或闪失，相机下摇时站位是否跟着下沉，受力手脚、头顶留白、人物大小和前景遮挡是否对得上。在有偏差的帧选可辨认的屏幕目标，记下帧号、原片尺寸及需保护的部位。已有角色用 `motion_adjust_screen_pose(spec)` 在动作副本中拟合头部中心与可见头宽、手或脚。特写切掉头顶时，可依据相邻帧的下颌与发际估计头宽，用 head 的 xy、width 和 edge 表示出画的头中心，再核对仍在画内的双手。腕踝位置正确但肘膝朝向不对时，按可见轮廓提供 left_elbow、right_elbow、left_knee 或 right_knee。复核腕踝接触位置、关节残差和两锚帧之间的弯折方向。抬手时若手点吻合但前臂突然横过面部，连续检查肘和腕，沿上一帧一致的深度方向校正，再播放整段。肩膀入镜而前臂明显从画面下边缘出画时，可用带边界的目标，例如 `left_hand: {"edge":"BOTTOM","xy":[0.6,1.1]}`（归一化）。它是对出画方向的估计，检查返回的 `outside` 以及相邻帧，避免为了指定手腕而让前臂出现在画内。默认保留下半身，只有原片和用户约束允许时才解除。角色被遮住时，使用同一插件角色调整有画面证据的可见关节，让真实场景几何遮住其余部位。岩边、柱子或椅背挡在角色前面时，用同一工具设定实际可见轮廓与前后深度。若同一镜内已有骨架在连续可辨的原片区间误消失，用 `motion_extend_actor_visibility` 对紧邻原动作的漏帧延续同一骨架。审片采用 `actor_range` 后，按头与承重手脚校正姿态并检查两端；真实出画、身份不明或从岩石背后尚未露出的身体保留遮挡。若用户指定跨镜同人，使用 `motion_match_cast_color(actors, reference_actor)` 将目标白模的身体颜色匹配到参考白模当前材质。参数使用本预演中的真实骨架名称，白眼和胸标保留。用 `cast_color` 逐镜预览、采用或取消，采用后可用 `motion_restore_cast_color` 恢复。用户指定色号时使用 `motion_set_cast_color`。桌板、水瓶等确有画面证据的道具可用 `PROP` 补可见轮廓。缺少观测时分成不同显隐区间。完整人物漏检且原片露脸时可做带 `person_hints` 的单镜重算。
4. 当整个画面的构图、景别均有偏差，且用户允许修改镜头时，用 `motion_adjust_camera` 的 `REFRAME` 模式。取同一固定参照点当前和目标的左上归一化坐标，用 `scale` 表示目标占幅除以当前占幅；在变化前后给出锚帧，保留自然入画与出画。若只有角色位置不准，优先调整角色。
5. 在候选上复用相同的帧号做同帧图，再看动作前后一帧，检查修正带来的邻帧跳动、穿插或原有正确动作的损失。屏幕姿势返回逐目标残差；偏差持续时换目标或调节方式。骨盆转向、翻滚或撑起时，可在 `motion_adjust_animation` 的 `bones[].keys` 提供按帧测量的局部旋转，随后重新对齐手脚及头部。用 `motion_apply_preview` 采用有效的 animation、camera、actor_range 或 screen_parts 候选；更差的候选用 `motion_discard_preview` 撤回。在已采用的结果上再取图。可编辑部件通过 `motion_restore_screen_parts(preview_id)` 按该次修改撤回。
6. 在生成结果中核对实际几何与最终画面。为前后景各记一名可辨角色的身份、占幅、躯干方向和承重手脚；从 wide 切到 close-up 时重点核对是谁入镜、头宽变了多少、脚是否本应出画。同一镜头取修前、修后和未参与拟合的邻帧，验证受力点、身体方向和遮挡边缘。核对反打时同一人的实际显示色。
7. 从 `motion_review_previs` 的 `generated_joint_review` 找出初稿超限关节和帧号。修整前后用相同的 `shot_id`、`frames` 再调用一次，每次取该镜头 1 至 6 帧，至少包含一帧未用于调整的邻帧。`current_joint_review` 返回当前骨架在当前镜头的投影、原片关节和像素误差。缺少可信点、旧工程绑定不明确或关节无法投影时，记录具体帧，再用同帧图检查遮挡、承重、动作方向和切镜连续性。整段通过后再导出成片。仍有问题时交付问题帧、静图和误差。用户指定固定机位、腿部锁定或允许改动的范围时，按这些约束复查。

逐帧查看 `current_joint_review.samples[].head_framing`。它按当前活动相机投影已变形的头部蒙皮，`bounds_px` 使用原片左上角为原点的像素，可超出画幅。`inside`、`partial`、`outside` 分别表示完整入画、部分入画、整头出界。`rig_hidden` 表示骨架和可定位的头部蒙皮一起隐藏，`unmeasurable` 的原因见 `reason`。只有同帧有对应原片脸部观测且头部完全出界时，`source_face_conflict` 才为真。前景遮挡仍须核对同帧相机图。能唯一匹配的旧角色若不支持关节测量，可在 `unavailable[].head_samples` 查看同样的取景读数。

- **默认整体调整**。从 `motion_review_previs.adjacent_cuts` 取切点两侧的源帧、取景、前后层和人物动作。反打时用 `motion_compare_frames` 分别读取两镜，确定上一镜的面对关系、本镜主体以及对方实际入画的袖子、手或肩。结合邻帧区分真实接触、原片前景遮挡与白模网格穿插。遇到 `competing_face_actors`，先对照两人各自可见部位，避免两副骨架去拟合同一张脸。仅凭反打不能推断场景更换、演员换位或左右身份。
- 核对背景参照后，对人物用 `motion_adjust_animation_window(shot_id,actor,first,last)`。默认从同镜可信的肩、髋判断整体偏移，再查肘膝的弯折方向和手脚，自动留出邻帧并核对实际网格。循环检查画面中其余演员，保留正确动作和用户指定的支撑点。根据固定背景确认多余晃动后再在本镜用 `motion_adjust_camera`；默认平滑位置与方向，并保留焦距。需要固定机位时明确使用 LOCK。最后用 `motion_simplify_keyframes` 的 EDITABLE 对照动作转折、接触和镜头边界。
- **中等**。从默认结果出发，围绕看得出差异的镜头，对照手脚接触、发力方向和重心。用动作副本修整具体时段。按参考画面的遮挡、尺度和地面位置调整主要场景占位物。
- **高级**。检查相关镜头整段的动作稳定性、人物身份和相机运动的连续性，再细化影响表演的背景层次、几何轮廓和人物相对位置。区分摇镜与人物根位移。需要超出 Motion 接口的相机或建模操作时，只在用户允许且有相应 Blender 工具时处理，在副本中预览。对快速动作保留速度峰值，对遮挡处标明推断。交付时指出具体改了哪个镜头、保留了什么动作、还有哪些误差。

镜头观测中的 source_group 含多帧可重复定位的人脸和原帧号。face_scale_order 给出两人持续可见的头部尺寸顺序。disputed_relations 与 posture_readings 记录相冲突的读数，摆位前结合原片和相机深度复核。

解析后，从 `motion_scene_state.current_shot_observations` 读取当前镜头的场地、画幅、机位运动、主要演员、群众和道具。用 `frames` 中的原片和留出邻帧核实前后遮挡、握持及群众出入。参与画面运动判断时，`background_motion` 给出有分布的背景点相对位移、缩放和画面滚转。跨切镜复用布景前，读取全片 `scene_continuity` 中的场地和已配准机位。室内检查地板、墙脚、顶面及远端，从镜头内检查门洞通行和人物遮挡。远端被黑暗遮住时，把估计面放到可见人物和门洞之后，并在内部复核中标明。

本地输出默认使用「网球棚拍」。整场预演沿用原有镜头标记、所有演员和场景几何。检查暗场时分别看原曝光真人、棚拍预演和标明提亮的辅助原片。检查场景模型时看前后层次、真实开口、接触和遮挡，并在一个未用于调整的邻帧复核。

<!-- topic:cabin -->
## 固定座椅与车厢遮挡

用 `motion_compare_frames` 观察椅背首次进入、挡住演员、离开画面三个阶段。找出椅背顶沿、靠背与坐垫的接缝、坐垫前缘。结合过道走向、乘客实际面向及机位移动的视差，判定哪一侧朝前。只露出一条椅背边缘时，可以用相邻清楚帧确认；仍辨不出的尺寸沿用当前值。

相机移动时，用固定的椅背、窗框或隔断校准机位，再对照过路者的头肩。两条椅背顶沿在连续帧中能分开时，分别核实各自的空间位置，辨清乘客坐在哪一把、哪一把在前面遮挡。复看遮挡前后乘客露出的头肩、骨盆与座面的接触，以及画内可见的鞋底。脚部出画的区间标为推断。

读取 `motion_scene_state.seats`，按 `shot_id` 和世界位置找到实拍中同一把椅子。`occupant_id` 非空时表示识别到了与这把椅子关联的乘客。调整同排遮挡时优先校准没有坐人的前椅，检查被遮乘客仍坐在原来那把椅子上。`location` 是接缝世界坐标，`facing_xy` 从靠背指向座垫前缘。`reach` 是座面向前伸出的米数，`height` 是靠背高出座面的米数，正的 `recline_degrees` 表示背顶向后倾。通过 `motion_update_blockout(object_id=实际编号, seat={...})` 只填写有画面依据的修改。保持物体在切镜内固定，分别复看椅背遮挡和人物重新出现的帧，再用 `motion_apply_preview` 或 `motion_discard_preview` 处理 `kind=blockout`。已采用的调整可以用 `seat={"restore_previous":true}` 预览恢复。

同款座椅先核对 `actual.width/depth/height` 的实际世界尺度，`actual.bottom_z` 是脚底，`actual.seat_z` 是座面接缝。用一致的座型沿过道摆放，将近大远小交给真实相机透视。先移动世界位置和调整朝向，再核对相邻帧的轮廓与遮挡；只有用户明确改款或原片可辨出其它座型时才改宽度、坐深或靠背高。移动到新的世界 XY 时，插件读取同镜头该处地面或台阶的上表面。转向、改款与地面不可见时沿用已记录的 `floor_z`。可明确传入实测 `seat.floor_z` 来指定其他支撑面。应用前检查 `grounded` 和同排的脚底高度。

没有语义编号时，从 `blockout_spec` 查已有座垫和靠背。需要补做且能辨出形状时，在世界空间以共用接缝放置水平座面和后倾靠背，一次预览两部分，用原片首、中、末帧检查；保留通道及人物，随镜头保持相同世界位置。模糊竖条还可能是门框或玻璃隔断，只有确认座椅和人员的遮挡顺序后才补几何。

<!-- topic:source-performance -->
## 仅给原片时的动作复查

1. 用同一镜头中确实固定的椅背、窗框或门槛作锚点。选入画前、开始露出、露出一半和完全可见的帧，再留一组中间帧验证。在原片分别量头、肩或手到同一锚点的水平与垂直距离；坐着的身体会随相机过画，胳膊和头可以有独立表演。
2. 从 `motion_scene_state` 读取骨架和实体编号。用 `motion_measure_relative_motion(shot_id, actor, joint, anchor_id, frames)` 量同一关节的像素轨迹，`anchor_top=true` 取实体局部最高处的中心。把返回的关节与锚点投影在同帧图上认准，只有地标对应时才比较残差。露出程度用画面和遮挡边缘核对。若坐客相对静物漂移，校正有证据的根位置、坐姿支撑与显隐；若手势有偏差，先调该手和肘，检查腿脚接触、头部构图及相邻人物。以同帧原片及留出帧判断是否采用。
3. 白模演员必须由本镜头的插件骨架、绑定网格和动画形成。逐帧看 `motion_compare_frames` 的 `actors[].source`、可见探针和实际画面。独立屏幕部件单列于 `screen_geometry`，只用于道具及环境。黑暗、遮挡或切点附近看不清时，检查相邻帧和提亮原片；有证据则延续同一骨架或单镜重算，再调原生骨骼。禁止用独立头、手、色块、画面贴片或自建网格充当人物，禁止把这些几何标成道具绕过。缺乏动作证据时保留原姿势与支撑，记录尚无法确认的部分。

<!-- topic:specific-edits -->
## 按具体要求修改

- 用户只说「白模预演」，直接打开可播放的第一版，逐镜对照。用户看得到的交付包含同帧画面或可打开的预演、实际改动、仍需人工判断的镜头。复述分析不能代替执行。
- 用户提到「镜头不要动」「只稳朝向」，在所选镜头调用 `motion_adjust_camera`，固定机位用 `mode=LOCK`，只稳朝向用 `mode=SMOOTH, channels=["ORIENTATION"]`。指定时段时用 Blender 时间轴上的 `start_frame/end_frame`，保留范围外运动。逐帧查看构图并应用或取消 `kind=camera`，已应用可用 `motion_restore_camera` 回退。
- 「改上身，腿不要动」默认在 `motion_adjust_animation` 指定 `lower_body={"mode":"PRESERVE"}`，保护原有腿部和根运动。「把腿固定在这一帧」用 `HOLD` 和 `reference_frame`。两者都核对区间首、中、末的骨盆、膝和踝。
- 「用动作库单膝跪地」先用 `motion_find_actions` 查本机可用的 `kneel` 等动作。按所查资产的帧数选取左右膝有明显高差的采样并做候选。传入真实 `asset_id`、从 1 起的 `sample`，保留上身时选 `region=LOWER_BODY`。选择前检查实际姿势。用 `hand_clearance=true` 检查支持的蒙皮和手部避让，再核对头颈衔接、双膝支撑、手掌和前后遮挡。工具报告冲突或验证失败时，保留原动作。采用动作副本后可用 `motion_restore_animation` 回到上一版。
- 漏人的镜头先在同一帧原片上量出可见的脸框。用 `motion_retake_shot` 的 `person_hints`，传真实起止帧、锚定帧和归一化脸框，倾斜脸可给 `roll_degrees`。多人分框核对。仅在连续原片能验证该人时采用新候选；对看得清楚的举手等动作，可在候选动作副本中对齐原片肩、肘、腕方向，随后同帧复查。
- 剪影、挡住的手脚、画外演员按原片的可见部分处理。能确认座椅、窗框、门廊时优先核对其轮廓和遮挡。针对未生成的、有证据的结构，先用 `motion_camera_projection(frame)` 读取实际镜头的世界原点和四角射线。按原片相对位置、人物前后关系与多个取样帧确定位置和深度，用 `motion_build_blockout` 或 `motion_update_blockout` 在场景副本中添加或调整；保持原始景别和真实摇镜。比例和接触判断要看起止与中间画面。

各档都以原片和预演的实际差异决定是否编辑。连接后读取 `motion_capabilities`、`motion_scene_state`，使用本机视频路径。对 `previs` 可传 `motion_profile=SIMPLIFIED` 或 `STANDARD`，以及 `include_blockout`。旧版本只提供面板已有的动作版本时，核实当前设置后再生成。收到素材但取不到本地文件时请用户提供可访问的文件或路径。

Read `motion_capabilities` and `motion_scene_state` before work. If multiple Blender instances are enabled, use `motion_list_sessions` and select the intended `session_id`; do not guess. Current versions enable the local connection automatically; settings provide one “复制配置（AI助手）” action. Inspect an older version's actual capabilities before giving connection instructions.

<!-- topic:video-scene-workflow -->
## Video and scene workflow

- `motion_submit_job` kinds: `shots` parses a video; `previs` generates the current parsed shots' cameras and characters; `blockout` reuses completed depth/camera caches for simple scene proxies. Poll `motion_job_status`; submission success is not completion.
- `motion_preview_result` opens completed results. `motion_preview_image` returns the current camera frame; `motion_reference_frames` provides original shot reference images.
- `motion_build_blockout` accepts `schema: octap-blockout-1` and an `objects` list. Supported kinds: BOX, WEDGE, DOOR, MIRROR, CAR, HULL. Every object needs a unique id and kind. Optional name, location [x,y,z], rotation [radians XYZ], size [x,y,z], color [0..1 RGB], frames [first,end-exclusive]. DOOR opening is relative [width,height]; HULL requires local vertices and indexed faces. CAR is a two-block silhouette, not detailed modelling.
- Read the existing camera matrices, object dimensions and actor positions from scene state before choosing proxy coordinates. Reference images/depth give estimates, not metric ground truth. Do not invent precise spatial measurements or claim occluded geometry was recovered.
- `motion_update_blockout` derives a new preview from an applied proxy object's stable ID. Apply or discard the current preview before starting a new one. For adding proxies, include existing spec objects if replacing; use replace=false for additive geometry.
- Writes require the latest scene `revision` and a unique `request_id`; retry the same request with the same ID only when parameters are identical. Re-read state after scene changes. Apply/discard specifies kind and preview_id. Keep original inputs, animation and cameras.

<!-- topic:scope-checks -->
## Scope and visual checks

Default output is a coarse previs reference for subsequent video generation: ground, door openings, wall masses, slope silhouettes and vehicle occupancy. Prioritize actor/background positions, occlusion and shot continuity. Do not spend time on detailed modelling unless requested.

Compare reference and preview at multiple frames before applying. Read current_shot_observations and scene_continuity when the connected version supplies them: local Qwen observations can guide actor, prop and place continuity, while depth, camera and source joints provide geometric evidence. Do not infer successful semantic recognition merely from a model being installed. Reuse a registered place's editable set across camera cuts; verify ambiguous openings, occlusion and source-frame evidence before changing geometry. Keep uncertain objects coarse and report the limitation.

Keep the original rig and bound mesh across cuts, including cropped hands and feet. Preserve the reference block silhouette, arm lengths and scales. Skip extra clothing, shoes, hand parts and replacement limbs unless requested. Keep the user’s selected custom character and rig. When the user specifically requests external environment modelling, their Blender connector may refine the set geometry. Motion MCP intentionally does not execute arbitrary Python. Use `motion_actor_pose` and `motion_preview_image` with a `frame` to inspect the animation. `motion_adjust_animation` creates a cancellable Action copy for generated FK actors: spec contains actor, first/last frames, fade, smooth (0..1), bones [{name,rotation:[local XYZ degrees]}], and root_keys [{frame,offset:[world metres]}]. Apply/discard with kind=animation and preview_id. Smooth only small jitter, preserve fast gestures; compare the whole affected interval. This is a correction tool, not automatic foot-contact solving or Rigify retargeting. For requested advanced animation edits, preserve a duplicate Action and original scene, use the available animation tools, compare the whole relevant interval, and report actual verification. A visually plausible frame alone does not establish correct motion or successful Seedance output.

If a tool is unavailable, report that capability gap; do not bypass the plugin's authorization, job queue or preview transactions by writing internal task files. Client model credentials remain in Codex/Claude; the Motion connection does not require model API keys.

<!-- topic:held-props -->
## 手持道具和支撑面

只给视频时也要复核持物。先读 `motion_capabilities`、`motion_scene_state` 和各镜 `motion_review_previs.stage_roles`，区分镜头主体、互动者、遮挡者和台上、地面、座位等实际支撑。人物范围独立于主配角判断。默认沿用 `held_prop_mode=AUTO`。用户只要动作时设 `OFF`，只要观测设 `OBSERVE`。已有工程保留手改、材质和锁定，同一物件不重复生成。

持物特写先看 `motion_review_previs.detail_view` 的 `grip` 线索，再核实切点两侧实际持物人。保留原方块臂长和缩放，先调站位、肩肘、腕端和道具位置。手部在画面外时沿用原角色，保留真实出画。

`motion_review_props.detail_grips` 返回原骨架上已核实的特写握点。这些条目只供查看，请勿把它们传给 `motion_preview_prop_refine`。需要继续调整时使用原角色的关节和机位，复核道具的两端。

用 `motion_review_props(shot_id)` 查持有人、左右手、握点、远端、遮挡与释放。逐镜查原片和留出邻帧，有可靠缺漏或偏差再用 `motion_preview_prop_refine(shot_id, prop_id)`，可省略物件编号。道具和握持默认沿用原手臂，不另建手掌、指节或握持套。只要求道具或提高还原度时保持默认。只有用户明确要求附加手部模型时，先完成握持复核，再单独用 `motion_preview_prop_refine(shot_id, add_hand_details=true)` 预览额外手部。指定 prop_id 时只为该物件操作。用最新 revision 和独立 request_id，核对物件轮廓、前后、手臂可达与支撑。仅对返回的 preview_id 调用 `motion_apply_preview` 或 `motion_discard_preview`，kind 为 `held_props`。无改善、持有人不明或遮挡错误时撤回。接口缺失、证据不足、只读或不支持的骨架要明确报告。穿戴饰品按用户要求处理。
