---
name: octap-motion
description: 用 OcTap Motion 把本地视频生成 Blender 人物、镜头和场景预演。支持简化白模、标准角色，以及默认、中等和高级三档助手修整。
---

# OcTap Motion

## 默认的一键流程

在 motion_review_previs 的 visibility_and_grip 中查看当前工程已应用的接续校准、躺卧手臂、双手持物和前景支撑。空列表只表示没有对应记录。用 motion_compare_frames 分别检查遮挡前、头部刚露出、完全露出和离场，face_return 是检测重新稳定的时刻，可能晚于实际露头。保持前后顺序和脚底高度，禁止通过隐藏角色或提前播放整段动作制造露头。躺卧镜头对照肩肘腕连续轮廓。双手持物时同时核对两端接触与原动作，不加手型。前景先沿用已有对象，核对桌沿、床沿等相对人物的前后和遮挡，切镜检查可见范围。

先读 motion_capabilities 和 motion_scene_state。收到视频时用 motion_analyze_video 核对文件，再用 motion_generate_previs 传入同一绝对路径。保留当前角色，不要求用户配置模型。返回 submitted 就按 job_id 轮询 motion_job_status，按返回的 next 继续。已有同源工程就继续编辑，不创建重复任务。

有预演后先用 motion_review_all 逐镜定位，再用 motion_review_previs 和 motion_compare_frames 对照原机位、原片与动作转折。先确认主体、遮挡和真实接触。只有画面证实偏差才用 motion_refine_previs 一次预览一个人物、机位或握持修改。保留未参与拟合的邻帧。对照后只采用有改善的候选，其余 motion_discard_preview。最多三轮，禁止用换色代替动作修整。

采用预演并结束所有预览后，用 motion_acceptance_check 复查。用户要求交付时用 motion_deliver，轮询 motion_job_status 并核对工程、原片、白模和上下对照。输出文件齐全不能代表画质验收通过。区分机检、目检、仍需确认的区间与原因。工具缺失时按当前版本的 capabilities 调用原有入口。

### 第一视角和边缘主体

在 `motion_review_all` 看到 `source_review.viewpoint_task` 时，先调 `motion_compare_frames` 看本镜 `comparison_frames`。即使没有完整人体，也要对照真实画面。这条路径不重跑模型，不修改原工程。

- `no_body` 先分清空镜、局部特写和第一视角。跟踪轮缘、把手或其他器材在画框内的固定关系，观察路面相对运动，再核实鞋尖和手臂的滑行、交替发力与停顿。将过曝、出画和遮挡分段。真实空镜不补人。器材轮廓明确时可用 `motion_build_screen_parts` 仅预览 PROP，不拿道具拼假肢体。禁止臆造不可见的整个人、车速和连续踩踏。
- `foreground_and_lead` 核对近处轮廓是否贴地随光照变形，远人是否独立运动。检查 `unobserved_tail` 首末与中点，只有连续同人证据才能用 `motion_extend_actor_visibility` 试延续，再用原骨架和原机位复核。不得仅凭置信度把投影当成真人，也不得仅凭此提示隐藏人物。
- 第一视角即使没有专项提示，也按同一流程看原片。每次只试一项，复核留出帧再采用，证据不足则撤回，报告看不清的范围。若原片有清晰动作而输出空白，不能以文件齐全作为通过。

## 逐镜复核标准

先看 motion_review_all 的 source_review。它只提示原始记录中的线索，不代表当前画面已通过或仍有问题。重点复看无人区间、候选角色、同一人中断或更换主配角、近景误判背景、手持物被拒。partial 为真时还有未列出的线索，继续查分镜。用相邻曝光区分真实出画、遮挡和误切，保护未参与拟合的留出帧。

以下字段存在时，按工程帧号复看区间首尾、段中和两侧不同曝光。每次最多 6 帧。保留 `holdout_frames` 供改后验收。

- `interaction_pairs` 按主体、互动者列出。对照前后景、肩线和双方受力方向。即使角色轨迹连续，也查 `inferred_presence` 中遮挡补段和边缘续跟。核实重现的是同一个人，不能把旁观者当搭档。
- 查看 `contact_task` 中的 `check_track`。分屏分别看每一栏，核实上下半身是否属于同一个人。对照 `reacquired_interval` 前后和中段的身份、重心和步态，不能靠定格延长人物。遇到 `partner` 时先看两人的相对站位、前后遮挡，再按肩到落点的距离和实际臂长核对接触。
- 看到 `group_support` 时先对照背景、脚底和相邻站位，区分镜头拉远和人物后退。近处只有头顶探入时，避免把看不到的手臂抬进画面。
- 遇到 `check_reentry` 逐次检查入画、收腿、出画与相邻帧。悬挂人物核对座板、绳端和双臂接触，不能按站姿把脚拉到地面。遇到 `vertical_view` 对照绳索、平台、远景人物及切点两边，工程中有几何体仍需确认原机位看得到。
- 有 `check_background_motion` 时先用固定景物判断机位、方向和速度，再核对人物与背景的相对运动。人物出画后继续检查，空镜也要看。对照 `distant_interval` 和 `motion_review_props` 返回的 `distant_actors`，核实短暂入画的人有没有丢失或重复。原片证据和工程里实际可见的结果要分开确认。
- 逐镜读 `source_review.contact_task`。先看 `comparison_frames` 与原片，再用 `holdout_frames` 复查。同一人手腕延长线、道具轴向和遮挡关系要连贯。提示来自原片推断，须对照实际网格，缺失道具、穿模、漏人要列为待修。坐姿弹奏核对按弦手、扫弦手和伸手返回的时机。人物坐在操作台后时核实头部、台面、俯身起坐和双臂落点。轮廓留在台面时不要把它当作手持物。检查坐着的配角有没有在遮挡前后消失。人物随座位移动时，先区分机位移动和座位摆动，核对骨盆、护栏和持握关系，以及真实出画的时机。持拍动作逐镜检查换手和画边搭档，切镜后核实同一人。俯拍操作保留桌面构图，核对翻面、出画和放回。保留方块前臂，不额外加手型。
- `court_review` 只列有证据的球员和裁判轨迹。先核对攻防双方、起跳、出手、接球及落脚，切镜后重新确认身份和场地。重点看 `edge_tracks` 存在的镜头两端。`ball_observed` 是直接观测，`wrist_extension` 由手腕续跟，`no_direct_ball` 可能是遮挡或出画。不能据插值球路强行绑定持球人。出现 `rim_support` 时，按 `segment` 对照同一个人的起跳、扣入、挂筐摆动、松手和落地。`span` 是推断的支撑时段，球离手后仍可能挂筐。检查双臂末端和篮圈的实际接触，保留摆腿与落地缓冲。
- `short_tracks` 标出只有短轨迹提供人物证据的时段所涉及的角色。快速摇镜时先顺着背景视差追人，再查进出画、遮挡和脚底支撑。勿因只看见几帧就删人或延长到整镜。
- `continuous_spikes` 记录判为同一镜头的突变后首帧。向前后核对脸、手、道具的占幅和背景视差，分清连续推近、重复曝光与真正切镜。不能靠固定机位或补出画外身体来消除跳动。
- `shaft_grips` 的 `near_to_far` 是从面部沿杆到远端的持手顺序。核对原片与 `motion_review_props.items` 中的安装状态，再看两只方块前臂末端、握点和杆端。`observed` 是双手与轮廓同时有证据的区间，`tracked` 只续跟轮廓，`cropped` 提示出画。后两项不能单独证明握紧或脱手。

逐镜还要核对以下内容。

- 人物先查近景、互动和影响遮挡的人。远处无关群众可简化，镜像不另建。不同人物身体颜色可区分，同一人跨镜保持一致。内置方向标识默认统一用白色，按原片看向的对象核对朝向。复看肩线、躯干倾转、重心起伏与细微动作，拒绝定姿滑行、突然缩放、悬空、反关节和明显穿插。
- 遇到 `transition_edges` 对照过渡前、交界与过渡后稳定画面。群像中优先对照前排脚位和固定背景，发现整排突然错位时先查接地和机位，不逐人拉回。核实后排人头是否真的有独立身体。
- `suspended_crop` 逐次核对入画、最高点和真实出画，允许原片空镜。`vertical_view` 先看高低落差、边沿、绳索交接及远景主体。无完整骨架时仍须对照原片，避免补一个站立人或将空画面当作成功。
- 场景核对同一地点的透视与尺度、近景轮廓与主色。地面、座面、台阶、车内和托举分别看实际承托关系。光影用实际渲染核对主光、明暗氛围、人物阴影和闪烁。仅有工作台画面时写明未核验光影。
- 关键物体用最简可辨几何体，核对握点、远端、交接和遮挡。柔性物仅在不影响表演时可简化。默认保留方块，不加手型。
- 默认对照上原片、下白模，无缝满幅，不叠字、不拉伸、不额外加黑边。按时间戳、切点和动作事件复查同步。用户要求三层时另做上原片、中插件、下修整的对照。只在本机交付。

## 默认保留简化白模

用户指定的角色、范围和风格优先。已有工程沿用选定角色。新素材未指定角色且没有自定义选择时，使用插件的原生参考小人。切镜时核对同一演员的身份色、比例和原绑定。特写已有完整骨架时保留原骨架，按原机位取景。仅有局部轨迹时保留原生方块端部及实际持物，勿补造画外全身。

保留方块躯干和四肢、手臂长度、骨长、网格、蒙皮和缩放。默认不加衣服、鞋子、头发、手掌、指节或独立替身。握持时移动肩肘、腕端和道具，手臂够不到就核对站位与前后关系。要求“打磨”或“提高还原度”时仍遵循这套规则。用户明确指定自定义角色时保留其原模型、服饰和绑定。

开场先交代走位和空间，场景只保留支撑、遮挡和辨认地点所需的大体块。手持道具按动作需要保留。精细布景按明确要求另做。

## 自定义角色与动作库

用户说用自己的角色或默认角色时，先用 motion_characters 检查本机默认和场景选择。motion_use_character 可 SELECT 既有目标、DEFAULT 加载本机 ID 或 IMPORT 用户提供的本地角色文件。导入后检查 character 和 status，多角色文件先 SELECT。新预演沿用所选角色，不要附带 block_model。动作库也沿用当前角色。仅在用户要求时 SAVE 设跨工程默认，或 RESET 清除默认。同片只修动作时沿用原预演，明确要求更换角色时使用 motion_preview_recast 在独立场景预览，不丢弃原镜头。用 motion_find_actions 搜索动作，motion_preview_library_action 按 asset_id 预览。换角和动作分别用 recast、library_action 加返回的 preview_id 应用或取消。

## 遮挡接续和改色

先用 `motion_scene_state` 读骨架名、`actor_shot_id` 和已接续的 `actor_segments`。对照原片检查遮挡前后走向、身形、同屏人物和出画时机。同一骨架已有两段时直接沿用。只有确认同一镜头内同一演员被拆成两个独立 FK 白模时，才用 `motion_join_actor_segments(shot_id, reference_actor, other_actor)` 只读预检。两项 actor 都填完整骨架名，保留参考骨架和颜色。核对 `source_segments` 和 `gap_frames`，用同一会话、返回的 revision、preview_id 和新 request_id，在物体模式按 `actor_join` 采用或取消。回看间隔和邻帧。遇同屏、跨镜或证据不足时保留两段，不重算或替换人物。

仅改色用 `motion_set_cast_color`，默认允许同色。只改本镜传 `only_shot=true`。匹配参考用 `motion_match_cast_color`，明确要求互换才用 `motion_swap_cast_color`。按 `cast_color` 采用或取消。颜色一致不能证明身份。

接续后用返回的 actor 重新读动作。手动编辑时在姿态模式选 motion_root 或关节，用 G 移动根、R 旋转关节、I 插入原生关键帧。用户明确点名某帧的 FK 姿态时，先核对 `motion_actor_pose` 和已有手改，在未锁定的原生 FK 动作副本用 `motion_adjust_animation`，将 first 和 last 都设为该帧，bones 用局部旋转增量，按 `animation` 采用或取消。受保护的动作段遵循下节的签名和锁定检查。

## 调停顿和四肢姿态

先用 `motion_inspect_action` 读取同镜动作段。用 `motion_preview_action_edit` 移动停顿结束时机或调整四肢主控。预览只涉及所选主控，保留两端姿态。核对原速、动作锚、邻帧与接触后，用 `animation` 采用或取消。遇到手改、锁定、共享接触或不可达时说明冲突并保留原动作。不要拆成连续单帧请求。操作参数见内置 `review-first`。

修整前按 `active`、`locked` 和 `source.hand_contacts` 核对该段可用的控制器和实际握持侧。遇到已精简的动作沿用读段结果中的主控名和签名。需要原地扭转内置 Rigify 白模的上臂或大腿时，只在返回 `ROLL` 时单独预览该控制器的局部 Y 轴微调。检查蒙皮随动、端点稳定及相邻帧穿插。内置方块不添手型，有指骨的角色也只依据实测手势。没有可靠手指证据时保留原动作。

## 只发视频时

1. 用 `motion_scene_state` 查看当前工程和角色。已有同源预演时继续修整。新素材调用 `motion_start_white_previs(video)`，沿用已选角色和人物范围，默认保留全部人物。按 `motion_job_status` 等生成结束，再用 `motion_preview_result(kind=previs)` 打开。打开返回 `submitted` 时继续等准备任务。
2. 调 `motion_acceptance_check` 读整片结果。逐镜读 `motion_review_previs` 的 `default_review`，用 `motion_compare_frames` 对照 `comparison_frames`。先看背景和机位，再看人物交叠、支撑脚、握持和松开。特写只处理看得见的部分，保留原方块，不添加手型。
   `review_window` 是待核对范围。确认真人关节有连续观测、角色对应且工具可用时，才把窗口首尾、角色和 `holdout_frames` 交给 `motion_adjust_animation_window` 预览。留出帧不得用于拟合。复查同帧、留出帧、相邻人物和机位，退步就撤销。手脚出画、证据不足或仅有背景错位时保留原动作，记录观察不到的部分。
3. 先在 `default_review.background` 核对同场地的大体块和固定地标。仅缺必要结构时用 `motion_find_set_parts` 查库件、`motion_place_set_part` 放置，或用 `motion_build_scene_meshes` 补简化实体。用 `motion_register_scene_views` 跨镜复用同一实物。
4. 补原片中持续可见的缺失角色。按原角色的控制器修有证据的接触问题，确认谁在前、手臂围住谁，并回填逐镜证据。若改动支撑、整体走位、场地配准或下肢关键帧，读 `review-first` 的步态接触复检。
5. 再调 `motion_acceptance_check`。有工程改动时按需使用 `refresh=true` 复测。按提示核对残余失败范围，细化和验收合计最多三轮。
6. 全部过线后另存工程再交付。第三轮后仍有场景或接触未过线，报告第一行写明镜头和缺失项。硬性指标未过线时保留工作副本与实测回执。

按明确的镜头、角色、对白、参考片或编辑范围执行。写入前读取当前 `revision`，使用独立 `request_id`。采用前核对现场画面和留出曝光。保留原工程、角色绑定和动作；收到具体局部修改时在对应预演和范围内处理。

## 切镜与局部特写

先看 `motion_scene_state.current_detail_view`。用 `motion_review_previs(shot_id)` 读取指定镜头的 `detail_view` 和 `adjacent_cuts`。局部特写的 `detail_view` 中接触、起落时间从本镜头零帧算起，加上 `frame_range` 首帧才是工程帧号。道具可直接读 `motion_review_props.detail_events` 的工程帧号，`contact_part=runner` 仅指推滑套的手。按接触前后和释放相邻帧核对，不重复补道具或强加整人。镜头线索可能缺失，`side`、`prop`、`evidence` 仅供定位。核对切点两侧的原片、预演和未参与调整的邻帧，再判断身份和动作。

- `approach` 先查人物走近的方向、占幅、背景视差和真实遮挡，保留简化场景。
- `foot` 对照原片的低机位跟脚，核对哪只脚先迈、左右交替、落地与离地。跟拍靠相机移动，支撑脚在地面坐标中站稳。
- `grip` 从肩沿原手臂找到接触点，查持物侧、握点、远端和释放。切到手部时保留原方块末端及同一道具。逐帧从相机核对袖口、道具露出宽度和前后遮挡，尤其留意转腕时短弯头和后方长杆是否被误拍成完整拱形。网格接触只能证明相接，仍须看原片同帧和邻帧。证据不足时先看相邻镜头，保留无法确认的部分。

## 按需读取

用 `motion_capabilities(workflow_topic=...)` 读取一项。在本机技能目录也可打开 [专题原文](agent-workflow-topics.md)。

- `review-first` 起中末初审及改动后步态接触。
- `scene-editing` 场地、实体和角色动作的编辑接口。
- `held-props` 自动手持道具、握点、移交与场地支撑。
- `detailed-review` 布景、边缘入画、通话、Rigify、运动道具和导出。
- `user-intent` 默认、中等、高级与上下或左右拼接对标。
- `cabin` 固定座椅、车厢遮挡与配景。
- `source-performance` 坐姿、原片锚点与遮挡复核。
- `specific-edits` 固定机位、局部身体、漏人及按动作库修整。
- `video-scene-workflow` 视频处理、布景规格与写入约定。
- `scope-checks` 范围与现场画面限制。
- `advanced-review` 旧工程深度审片和原生工具说明。

## 手持道具和支撑面

查看 `motion_review_props.tracked_objects` 时，将球路等自由运动与 `items` 中的连续握持分开。出现 `ownership=unresolved` 时只报告可见轨迹和待核对时段，不把短暂贴近手部当成整段握持。占位形状仅表示观测到的轮廓。

只给视频时也要复核持物。先读 `motion_capabilities`、`motion_scene_state` 和各镜 `motion_review_previs.stage_roles`，区分镜头主体、互动者、遮挡者和台上、地面、座位等实际支撑。人物范围独立于主配角判断。默认沿用 `held_prop_mode=AUTO`。用户只要动作时设 `OFF`，只要观测设 `OBSERVE`。已有工程保留手改、材质和锁定，同一物件不重复生成。

用 `motion_review_props(shot_id)` 查持有人、左右手、握点、远端、遮挡与释放。逐镜查原片和留出邻帧，有可靠缺漏或偏差再用 `motion_preview_prop_refine(shot_id, prop_id)`，可省略物件编号。道具和握持默认沿用原手臂，不另建手掌、指节或握持套。只要求道具或提高还原度时保持默认。只有用户明确要求附加手部模型时，先完成握持复核，再单独用 `motion_preview_prop_refine(shot_id, add_hand_details=true)` 预览额外手部。指定 prop_id 时只为该物件操作。用最新 revision 和独立 request_id，核对物件轮廓、前后、手臂可达与支撑。仅对返回的 preview_id 调用 `motion_apply_preview` 或 `motion_discard_preview`，kind 为 `held_props`。无改善、持有人不明或遮挡错误时撤回。接口缺失、证据不足、只读或不支持的骨架要明确报告。穿戴饰品按用户要求处理。
