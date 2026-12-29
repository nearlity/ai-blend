# OcTap Image3D：来源与许可证

0.25.0 本地重构候选：Generate3D 集成独立生成引擎、多视图输入、模型细化与贴图增强，使用 OcTap 宿主授权和资源管理。集成说明见 `generate_0250/UPSTREAM.md`，开发比对记录单独保存在项目文档中。本地测试未公开发布。以下为各版本组件及第三方依赖的来源记录。

0.24.26：增强界面合并为 Shape Only / Repaint Texture 模式选择与一个执行按钮，质量和独立面数滑块收进增强设置；默认继续仅增强几何。贴图颜色冲突仍在研究，不把实验规则作为通用修复。

0.24.25：增强面数改为以所选对象当前面数为初值的独立滑块；默认只增强几何，明确勾选后再串接贴图准备和用户选择的Paint。对上半部高度对称的主图，只有几何边缘一致且全图轮廓损失有界时保留正面相机并重新优化平移缩放，减少侧尾误导相机造成的眼睛重影。均为本项目实现，不改变模型、权重、图像文件或自动剪除几何；龙的人工遮罩单尾仍仅为既有独立样例，不宣称自动解决。

0.24.24：增强目标面数与生成面数分离，默认保持所选对象当前面数，内联可选50万/100万/自定义；不增面也可直接增强。高面数UV微面修复采用有界比例阈值，预留区后复验；高密度4K图块超过统计预算时使用等价的行块掩码扩散。以上为本项目实现，不改变Hi3D/Pixal/Hunyuan模型权重。旧资源02–10继续复用。

0.24.23：新增离线安装的按字节进度、整包校验取消、总空间预检与资源体积/依赖说明。原图投射在深度可见且通过朝向/Alpha检查的主图区域使用线性朝向优先权，减少侧图错位眼睛覆盖主图；不修改网格、UV或模型权重。沿用原07–10资源包和许可，无新增下载或权重量化。

0.24.22：明确选择生成/贴图引擎，面板内贴图和增强开关、旧工程选项迁移、对象空间贴图守卫、已提供侧背照片的深度保护融合为本项目实现。复用既有模型，不增加下载。07 Paint 2.1 / 08 Pixal3D / 09 TRELLIS.2 编码器 / 10 Hi3D 离线资源是现有本地资源的独立归包，原 02–06 不变；资源 ZIP 内含模型/依赖的许可证、源码修订及逐文件 SHA256。07 依赖旧 05 的 Hunyuan Python，09 仅用于 Pixal 独立上色。独立源码来源、第三方 Windows 二进制与许可仍按各资源的 provenance/licenses 记录，归包与导入验证不代表另一台实体电脑或全部 GPU 档位已验收。

0.24.21 候选：新增两个可选引擎，权重不打入插件包，由用户连接本地目录（或启用时自动连接同级目录）。
- Pixal3D 生成：TencentARC/Pixal3D 代码 `f7cf38429b0bd264f1995f0f8743a88b1c728b94`、权重 `b0cb2e1b794cab9aa0ac38a95d794a4d9337437f`（MIT），相机估计 MoGe-2（MIT），DINOv3 按其自有许可；在独立 Pixal3D 环境的子进程中运行，使用上游 1024/1536 cascade 采样与 to_glb 导出。清单 runtime/pixal_generate_catalog.json、runtime/pixal_requirements.lock。
- Hi3D 1.0 增强细节：模型修订 `d502e938cbedc6e87aba8884614c5ca6d177a4b6`、代码 `13657ad0`，Hi3D Open License；界面显示 Powered by Hi3D 1.0。在独立 Hi3D 环境中运行，分阶段驻留显存，权重严格加载。清单 runtime/hi3d_catalog.json。
- OKLab 分簇调色（palette_transfer）、Pixal 正面原图投射、Hi3D 包围盒对齐与接续 Paint、引擎目录自动连接为本项目实现。

0.24.20 候选：新增两个可选上色引擎，权重不打入插件包，由用户在设置中连接本地目录。
- Hunyuan Paint 2.1 PBR：`tencent/Hunyuan3D-2.1` 修订 `0b94677654c57bb9a6b6845cd7b704ccf551d327` 的 `hunyuan3d-paintpbr-v2-1`，代码 `Tencent-Hunyuan/Hunyuan3D-2.1` 提交 `82920d643c0dc2f7bfd7255f45f62d386edfe60c`（仅 hy3dpaint 推理部分），Tencent Hunyuan 3D 2.1 Community License（与 2.0 同类，不适用于欧盟、英国、韩国）；DINOv2 `facebook/dinov2-giant` 修订 `611a9d42f2335e0f921f1e313ad3c1b7178d206d`，Apache-2.0。复用 Hunyuan Python、项目 CPU 控制图与回投；不编译 custom_rasterizer、不用官方 RealESRGAN/重网格/UV。
- Pixal3D 像素对齐上色：Pixal3D 纹理流（TencentARC/Pixal3D 代码 `f7cf3842`、权重 `b0cb2e1b`，MIT）配合 TRELLIS.2 形状编码器（`microsoft/TRELLIS.2-4B` 修订 `af44b45f2e35a493886929c6d786e563ec68364d`，MIT）；DINOv3 按其自有许可。在独立 Pixal3D 环境中运行。
- 左右侧图朝向检查、正面剪影预对齐、小特征整块取舍、Pixal 照片颜色标定和 Paint 视角先验为本项目实现。资源清单见 runtime/paint21_catalog.json、runtime/pixal_texture_catalog.json。

0.24.18 候选：基础受光材质按需展开原色分支、Paint 可见视角细节连续融合和深度权重渐变为本项目实现。没有新增模型、权重、依赖或 AI 推理轮次。人工鼻部定位、下巴皮肤修正、领口微法线、指缝重网格与冲突尾巴遮罩仅为独立样例实验，不包含在插件自动功能中。

0.24.17：深度可见原图的局部配准、眼睛等高对比特征的完整性保护和局部低频色差处理为本项目实现；复用 OpenCV / SciPy。Paint 参考图约束使用已装官方模型的 ref_scale 参数（1.3），不新增权重、依赖或推理轮次。高级设置的仅主图重试为输入选择，不是手指或尾巴的语义修复模型。

本版还让原图细纹层跟随主贴图做有界配准，并在有效观测范围内计算细节，防止旧位置的眉眼/鼻部边缘或投射空洞形成伪轮廓。保留原始推理帧用于复核。

0.24.13：贴图融合为本项目实现，复用已装 Paint 环境中的 OpenCV DIS 双向光流、SciPy 图像滤波与 NumPy；不新增权重或二进制依赖。原图只在可靠配准区域保留，六视角按同一表面的低频颜色校正；原始推理图、模型和 UV 保持。

核对日期：2026-10-23。覆盖 M0–M6 实际代码、宿主、模型和独立运行环境。docs/来源清单.md 与安装包 SOURCES.md 同步；清单不代表已经公开发布。

## 插件代码、宿主和参考

| 项目 | 实际使用 | 来源与许可 |
| --- | --- | --- |
| Image Scene Builder | 本项目新编写的面板、材质、几何、worker/队列、AI 接入、固化和资产管理代码 | Image Scene Builder contributors；GPL-3.0-or-later；完整 LICENSE 随插件提供 |
| 用户实施方案 | 用户提供的 Blender图片搭景插件_Codex实施方案.txt 与本项目完整方案 | 需求输入，不打入插件 ZIP |
| Blender | 4.5–5.2；使用 bpy/mathutils/GPU/UI/渲染 API | [4.5 API](https://docs.blender.org/api/4.5/)、[5.2 API](https://docs.blender.org/api/5.2/)；插件 ZIP 不含 Blender 二进制及其 Python |
| Python / Windows | 宿主标准库与独立 CPython 3.10.4；Windows 进程、Job Object、命名管道与只读图片剪贴板接口 | [Python 许可](https://docs.python.org/3.10/license.html)、[Microsoft Win32 文档](https://learn.microsoft.com/windows/win32/api/)；不在 ZIP 再分发 Python |
| 图像/几何 | PNG 数值解码、深度采样、耳切/细分/封边为本项目实现；OpenEXR 解码经 Blender，测试 FLOAT32 EXR 写入器为本项目代码 | 未加入第三方几何或 OpenEXR Python 包 |
| 测试素材 | 棋盘、渐变、深度/alpha 样例和房间场景由本项目程序或 Blender 构造 | 不使用外部素材库；不把测试图片、私人图、缓存或日志打入插件 ZIP |

GPL 文本来源：[GNU GPL v3 官方文本](https://www.gnu.org/licenses/gpl-3.0.txt)。插件自身许可不替代模型和独立运行环境各自的许可。

## MoGe：实际深度模型

| 字段 | 固定值 |
| --- | --- |
| 模型 ID / 官方仓库 | moge-2-vits-normal / Ruicheng/moge-2-vits-normal-onnx |
| revision | e50ffda41565591092adea54c6ac83d6212e1e23 |
| 文件 / 大小 | model.onnx / 140852051 bytes |
| SHA256 | 24eacb5dc7a2c54c7bc98f7de085ffbed79ad006ea5b664c2c2cdc02ff3a52f0 |
| 摘要依据 | 官方 HF LFS 元数据，与实际下载正文计算值核对 |
| 参考代码 commit | 74fbce054ebed49800de42d0ad0e83495065719a |

官方下载：[固定 revision 文件](https://huggingface.co/Ruicheng/moge-2-vits-normal-onnx/resolve/e50ffda41565591092adea54c6ac83d6212e1e23/model.onnx)。[Microsoft 固定版本 ONNX 文档](https://github.com/microsoft/MoGe/blob/74fbce054ebed49800de42d0ad0e83495065719a/docs/onnx.md) 指向该作者仓库。

许可链：MoGe 代码 MIT、DINOv2 部分 Apache-2.0，见 [固定 commit LICENSE](https://github.com/microsoft/MoGe/blob/74fbce054ebed49800de42d0ad0e83495065719a/LICENSE)。原始 ViT-S Normal 权重的 [固定模型卡](https://huggingface.co/Ruicheng/moge-2-vits-normal/blob/26b477f41595707c5db6770294c0d1721e8ed4ed/README.md) 标明 MIT，官方文档建立 ONNX 导出来源关系。所选 ONNX 仓库本身没有单独 LICENSE/模型卡，不能称为“ONNX 仓库自带 MIT 文本”。

本项目自行编写 RGB /255 预处理及相对深度后处理，未复制完整 MoGe/PyTorch 源码；消费 raw affine z 和 mask，不声称实现完整公制相机恢复。

## BiRefNet：实际去背景模型

| 字段 | 固定值 |
| --- | --- |
| 模型 ID | birefnet-lite-tiny-general |
| 本项目 revision | v1-asset186739942-epoch232 |
| 官方仓库 / release / asset ID | ZhengPeng7/BiRefNet / v1 / 186739942 |
| 文件 | BiRefNet-general-bb_swin_v1_tiny-epoch_232.onnx |
| 大小 | 224005088 bytes |
| SHA256 | 5600024376f572a557870a5eb0afb1e5961636bef4e1e22132025467d0f03333 |
| 摘要依据 | 2026-10-23 从官方 release 实际下载计算；上游 API digest=null，不是作者发布的摘要 |
| release tag commit | a0cf9925880620000aa2d1948d61bf659ddfdfaa |
| 参考代码 commit | 97e4f35d74043427b0e9ba935ca10991853a36bc |
| 实际图 | IR 8 / ONNX opset 17；1024×1024 RGB 输入，单通道 logits 输出 |

官方下载：[官方 release 文件](https://github.com/ZhengPeng7/BiRefNet/releases/download/v1/BiRefNet-general-bb_swin_v1_tiny-epoch_232.onnx)。代码 [固定 commit LICENSE](https://github.com/ZhengPeng7/BiRefNet/blob/97e4f35d74043427b0e9ba935ca10991853a36bc/LICENSE) 为 MIT，Copyright (c) 2024 ZhengPeng；[官方 Lite 固定模型卡](https://huggingface.co/ZhengPeng7/BiRefNet_lite/blob/aa62cd87eafb9cc43056d08ef3615a14628b831d/README.md) 标明 MIT，作者 release 提供 ONNX 转换权重。

未把该旧 release 与其他 Lite/2K/Matting 权重混称，未声称与当前 safetensors 逐值相同；未用镜像替代官方文件。本项目自行编写 ImageNet 预处理、sigmoid/缩放、原 alpha 相乘及预览，没有复制完整 BiRefNet 源码。

## 独立 runtime：准确版本与本机许可核对

CPython 3.10.4 x64 创建独立 venv，与 Blender Python 分离。包来自官方 PyPI；版本、wheel 文件名、大小、SHA256 和元数据 URL 锁定于 runtime/catalog.json，runtime/requirements.lock 由 --require-hashes 校验。未安装 PyTorch、CUDA、SciPy、OpenCV 或完整模型仓库。

下表来自本机已安装包的 METADATA 和 LICENSE。路径相对 venv 的 Lib/site-packages/。顶层包许可不能替代其所有内置组件的许可。

| 包 | 版本 | 已核对许可 | 本机主要许可文件 |
| --- | --- | --- | --- |
| onnxruntime | 1.23.2 | MIT | onnxruntime/LICENSE |
| numpy | 2.2.6 | NumPy 主体 BSD-3-Clause，另含 wheel 第三方许可 | numpy-2.2.6.dist-info/LICENSE.txt |
| Pillow | 12.3.0 | METADATA 明确 MIT-CMU，另含图像库许可 | pillow-12.3.0.dist-info/licenses/LICENSE |
| coloredlogs | 15.0.1 | MIT | coloredlogs-15.0.1.dist-info/LICENSE.txt |
| flatbuffers | 25.9.23 | Apache-2.0 | flatbuffers-25.9.23.dist-info/LICENSE |
| packaging | 25.0 | Apache-2.0 OR BSD-2-Clause；主 LICENSE 明示二选一 | packaging-25.0.dist-info/licenses/LICENSE、LICENSE.APACHE、LICENSE.BSD |
| protobuf | 6.33.0 | BSD-3-Clause | protobuf-6.33.0.dist-info/LICENSE |
| sympy | 1.14.0 | 主体 BSD-3-Clause，另有特定组件条款 | sympy-1.14.0.dist-info/licenses/LICENSE；sympy/parsing/latex/LICENSE.txt |
| humanfriendly | 10.0 | MIT | humanfriendly-10.0.dist-info/LICENSE.txt |
| mpmath | 1.3.0 | BSD-3-Clause | mpmath-1.3.0.dist-info/LICENSE |
| pyreadline3 | 3.5.4 | 主体 BSD 3 条款，文档注明个别文件可能有其他条件 | pyreadline3-3.5.4.dist-info/LICENSE.md |
| pip | 25.3 | 主体 MIT，vendor 组件分别附许可 | pip-25.3.dist-info/licenses/LICENSE.txt 及其 src/pip/_vendor/ 子目录 |

NumPy 实际 wheel LICENSE 另列 lapack-lite、OpenBLAS、LAPACK、GCC runtime、dragon4、libdivide 等，包括 BSD-3-Clause、BSD-3-Clause-Attribution、MIT、Zlib、GPL-3.0-with-GCC-exception 等条款，不把整个 wheel 简化成只有 BSD。Pillow 实际 LICENSE 汇集 brotli、FreeType、HarfBuzz、lcms2、libavif、libjpeg-turbo、libpng、libwebp、OpenJPEG、TIFF、xz、zlib-ng 等文本；这里不凭库名猜测其单一 SPDX。pip vendor 许可也不能仅由 pip 主体 MIT 替代。

安装元数据与许可文件核对证据保存在项目 .testdata/m5-runtime/dependency-license-evidence.json；属于验收证据，不进入基础包。pip 安装保留 wheel 自带 dist-info/licenses 与组件许可文件。本项目不把这些 wheel、DLL 或 Python 安装复制进插件 ZIP。

## 分发边界

- 基础 ZIP 只包含本项目插件源码、manifest、README、GPL 全文、来源清单，以及 runtime 下载清单、锁文件和执行脚本。
- 模型权重、Python/venv、第三方 wheel/DLL、测试素材、任务缓存、日志与用户配置均不在基础 ZIP 中。
- 模型仅在用户明确准备时从固定官方 URL 下载，大小和 SHA256 通过后进入本机自有缓存；推理不上传图片、不隐式下载。
- M0–M6 的实际状态以对应验收报告、发行 ZIP SHA256 与构建允许清单为准。来源记录不代替未执行的平台测试，也不把发行候选等同于公开发布。

## R1–R5 / 0.13.1 补充

智能粘贴、套索/折线、Alpha 交集与轮廓提取、多岛/孔洞、边界距离场鼓起、Geometry Nodes 节点组与自动 AI 由本项目独立实现。约束三角化调用 Blender 内置 mathutils.geometry.delaunay_2d_cdt；代码、节点、资产与模型均为本项目独立实现或已列明的第三方依赖。

新环境用 Blender 自带 CPython 3.11（本机 3.11.15）创建外部独立 venv；依赖不会装入宿主 Python。runtime/catalog311.json 与 requirements311.lock 固定 CP311 wheel 的 URL、大小与 SHA256，旧 CP310 catalog/lock 保持兼容。12 个包版本与上表相同，ONNX Runtime、NumPy、Pillow 使用对应 cp311 wheel；原模型 revision 和 SHA256 均不变。

上表许可明细来自 CP310 实际环境的历史核对，不冒充每个 CP311 wheel 内置组件都重新审查。安装保留 wheel 附带许可；基础 ZIP 不含 Python、wheel、DLL、模型或第三方参考资产。项目 docs/来源清单.md 另有运行验证补充；两份文档并非逐字相同。

## 0.14.1 GPU、高质量与离线包补充

- Windows DirectML profile：`runtime/catalog311dml.json` / `requirements311dml.lock`，锁定 `onnxruntime-directml 1.24.4` 及完整依赖。旧 CPU profiles 保留。
- 可选深度模型 `moge-2-vitb-normal`，revision `2d247a122ada42ce700fe59273cd62e076da1f32`，419,411,850 bytes，SHA256 `bbf14e07a30f11e69d36ab861590123f5598ababcbc8946a063eb4a966f35a21`。固定来源、原权重模型卡与许可依据记录于 `runtime/extras311.json`。
- 可选 BiRefNet fp16 是由上述固定 fp32 权重按 `convert_fp16.py` 本地转换，输入/输出保持 float32；114,538,787 bytes，SHA256 `311cfd8088ee71224ba0687b00dfad1ed28fc05aae0ce64e87965cc3d4b29d6a`。它是派生转换文件，不能称为作者直接发布的 fp16 权重。
- 单独的 `ImageSceneBuilder-AI-0.14.1-DirectML-cp311-win64.zip` 包含锁定的 CP311 Windows wheel 和标准/高质量/fp16 模型；不含 venv、Python 安装、用户工程或任务数据。wheel 保留其内置许可文件。安装时逐文件核对 SHA256，用 `--no-index --find-links` 创建本机独立环境。
- 基础插件 ZIP 仍不含第三方 wheel、DLL、Python 或模型。离线依赖包是用户请求的单独交付物，不进入 Git；本次未公开发布。

## 0.15.0 交互补充

快捷绘制、模式切换与视角操作参考用户提供的 QuickShape 截图及作者公开功能说明（https://jamajurabaev.gumroad.com/l/tOWta）。工具控制、轮廓算法、界面与测试均为本项目独立实现，未使用其源码或资产。依赖、模型与 0.14.1 相同。

## 0.16.0 高清与材质补充

- 高清使用 Real‑ESRGAN `realesr-general-x4v3`（Xintao Wang，BSD-3-Clause）：[官方模型说明](https://github.com/xinntao/Real-ESRGAN/blob/v0.3.0/docs/model_zoo.md)、[原始权重](https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesr-general-x4v3.pth)。原始 SHA256 `8dc7edb9ac80ccdc30c3a5dca6616509367f05fbc184ad95b731f05bece96292`。
- ONNX 是 [Browsersnip-Upscale 的固定导出](https://github.com/ningtoba/Browsersnip-Upscale/blob/8e7094416ad91ec7477e968d348cd78742e20dc6/scripts/export_onnx.py)，不是原作者直接发布的 ONNX。revision `8e7094416ad91ec7477e968d348cd78742e20dc6`，4,945,202 bytes，SHA256 `4ca39b3a965ecab832861860f046400bdac7727e10f40cc75ab2393104346e08`。本机核对101个权重张量与原始权重完全一致，无外部数据文件；模型为opset18，RGB浮点输入、4倍输出。2倍输出由神经结果缩小，Alpha单独插值。
- 推理、分块、校验和Blender应用由本项目独立实现；没有复制导出脚本或在高清后端引入PyTorch。模型单独下载或放入离线包，插件ZIP仅含锁定清单、代码与 `runtime/RealESRGAN-LICENSE.txt`。
- 默认保留原色与Depth Limit参考用户演示行为，独立实现。深度限制是局部前表面高度上限，不宣称复现其他插件的内部算法。J的三档对应MoGe-2 S/B与独立MoGe-3 ViT-L；接入的实际验证与发行状态以本轮报告为准。

## 0.16.0 MoGe-3 Pro 接入

- MoGe-3 ViT-L 使用作者公开模型 [Ruicheng/moge-3-vitl](https://huggingface.co/Ruicheng/moge-3-vitl)，revision `184008f877d7ad1ad4c2cd2182a9bd1f63d0e5be`，`model.pt` 1,481,333,394 bytes，SHA256 `9b41b7b9f65ad80aab7ad686f5e9cc0d1fd33f1964022618dfbcd52fc1fb7925`，模型卡 MIT。
- 使用官方 v3 的完整三次 sparse refine；PyTorch/CUDA、FlexGEMM/Triton 与 Python 位于独立 Pro 环境，基础 ZIP 仅分发清单、许可与本项目执行脚本。具体代码 revision、完整依赖锁与逐文件校验由 `runtime/moge3_catalog.json`、`moge3_requirements.lock` 记录。推理过程中不下载，也不读取其他软件的 Python 环境。
- v3 输出为相机深度及法线，本项目转换为既有相对深度资产与 Blender 法线贴图；不把单视图输出宣传为完整360度模型或精确测量。MoGe-2 ONNX路径保持独立。

- 固定 `triton-windows 3.4.0.post21` + `torch 2.8.0+cu128` 的 NVIDIA 平台要求为 Ampere/SM80 及以后。上游 [GPU 支持说明](https://github.com/triton-lang/triton-windows#1-gpu) 说明 Turing/Volta 已自 Triton 3.3 移除，故本锁不能用于 RTX20/GTX16/V100；不等同于 MoGe 算法本身不支持这些硬件。

## 0.24.12 生成与材质流程

- 生成前 Texture On / Off 控制是否生成贴图，On 下选择 1K / 2K / 4K 和 Paint With 原图投射 / Paint。
- Paint 由同一次生成意图自动串行执行、应用；校验草稿、场景、撤销状态及目标网格身份。取消或失败保留已有模型。
- 新生成结果默认白模，用户用 Blender 原生材质预览切换显示；插件不再重复提供预览按钮。已有白模可单独「生成贴图」，自动应用并保留贴图历史。
- 阶段、实际步数与耗时归入一个单向进度条；无计数阶段不按时间猜测进度，不再往返滑动。
- 球体保留已验证的内球分离规则，缓存迭代中不变的三角面方向约束。额外内腔布尔清理实验未通过视觉收益与耗时验收，不打入插件。

## 0.24.16 贴图细节与生成法线修复

- 复用已有 Paint/Delight 权重和环境，未引入新模型、第三方代码或离线资源。去光照只向原参考图传递低频明暗，保留原始纹饰；单张参考仍由官方模型生成六方向纹理。
- 原图细纹理通过已有相机和可见性采样恢复，只传递受限的明暗细节；原图配准失败时，仅在源相机证据足够的可见区域保留原图，不混回旧 atlas 的推断颜色。多视角烘焙保持大范围颜色平滑，细节取可靠视角。
- `normal_quality.py` 仅修复本项目生成资产、绑定匹配的高低模烘焙法线中的反向/极斜采样；新版本保存新资源，不改几何、UV或用户原文件。不用于任意美术法线图，也不声称生成了毛发/鳞片细法线。

## 0.24.9 本地 Paint

- 本项目编写控制图、可见性投射、原 UV 回投、正面细节融合及可取消进程适配。采用固定的 Tencent-Hunyuan/Hunyuan3D-2 源码 `f8db63096c8282cb27354314d896feba5ba6ff8a` 和 tencent/Hunyuan3D-2 权重 `9cd649ba6913f7a852e3286bad86bfa9a2d83dcf`，Turbo Paint 与 delight 分开加载。
- 外部源码与模型逐文件 SHA256 见 `runtime/paint_catalog.json`；插件 ZIP 只包含本项目适配和校验清单。可选 06 模型包包含固定源码、权重、原始 LICENSE 和 NOTICE，复用已安装的 05 Hunyuan Python 环境，不向 Blender Python 安装依赖。
- 未使用的自定义 CUDA 光栅化模块不导入，两个包初始化文件为空；CPU 控制图和 UV 投射由本项目完成。官方 safetensors 严格载入，仅排除官方导出中本管线不使用的 36 个 IP-Adapter 参数；其余缺失或多余参数均拒绝。
- 输出为颜色图集，原生生成视图 512 像素；不生成新法线、粗糙度或金属度。不将 AI 侧背推测视作真实观测；Hi3D 不在本版中。

## 0.17.0 TripoSR 生成实验

- 生成使用独立 TripoSR 环境；基础与 Pro 的模型、依赖保持独立。[官方代码](https://github.com/VAST-AI-Research/TripoSR/tree/107cefdc244c39106fa830359024f6a2f1c78871) 固定 commit `107cefdc244c39106fa830359024f6a2f1c78871`，MIT；源码中的 Apache-2.0 声明原样保留。
- [官方权重](https://huggingface.co/stabilityai/TripoSR/tree/5b521936b01fbe1890f6f9baed0254ab6351c04a) 固定 revision `5b521936b01fbe1890f6f9baed0254ab6351c04a`。`model.ckpt` 1,677,246,742 bytes，SHA256 `429e2c6b22a0923967459de24d67f05962b235f79cde6b032aa7ed2ffcd970ee`；模型卡 MIT。完整身份及逐文件校验见 `runtime/gen_catalog.json`。
- [DINO ViT-B/16](https://huggingface.co/facebook/dino-vitb16/blob/f205d5d8e640a89a2b8ef0369670dfc37cc07fc2/README.md) 只取固定 revision 的 `config.json`，模型卡 Apache-2.0。学习参数已在 TripoSR checkpoint 内，不另下 DINO 权重。Transformers 4.35.0 为 Apache-2.0；完整文本归档在 `runtime/Gen-Apache-2.0.txt`。
- Windows x64 / CPython 3.11.9 / PyTorch 2.8.0+cu128 使用官方预编译文件。PyMCubes 0.1.6（BSD-3-Clause）负责 CPU 等值面提取，神经网络仍在 CUDA 执行；不安装 torchmcubes、不做本机编译。ANTLR4 4.9.3（BSD-3-Clause）只复制固定源码中的纯 Python 与原始 egg-info，不运行 setup.py。全部 wheel 与源码归档保留上游许可，完整锁为 `runtime/gen_requirements.lock`。
- 官方 utils.py 仅把未使用的 rembg/imageio 辅助依赖改成按需导入；原始与修改后 SHA256 都在清单内。PyMCubes 轴序适配、本地配置加载、前景处理及 Blender 应用由本项目编写。相关适配代码由本项目独立实现。
- `runtime/Gen-LICENSES.txt` 汇总来源及分发边界，另附 TripoSR、PyMCubes、ANTLR 与 Apache-2.0 完整许可。插件 ZIP 不含权重、Python 或第三方 wheel；独立离线包保留这些原始资源，不含现成 venv 或用户资料。
- “生成”是单图预测，不承诺背面真实或精确测量。实际入口、GPU、效果与分发验收，以 0.17.0 报告为准；来源及导入校验不代表推理或质量通过。

## 0.17.2 DirectML 设备选择

- DXGI `CreateDXGIFactory1` / `EnumAdapters1` 返回的原始枚举序号对应 ONNX Runtime DirectML EP 的 `device_id`；排除软件和 Microsoft Basic Render 后按专用显存选择。宿主和 worker 使用同一 stdlib 检测模块。
- BASIC 图优化在 EP 分区前执行，适用全部 EP；既有旁路仅保存 BASIC 图且关闭 DML graph fusion，不引入显卡相关缓存键。
- 官方依据：<https://onnxruntime.ai/docs/execution-providers/DirectML-ExecutionProvider.html>、<https://onnxruntime.ai/docs/performance/model-optimizations/graph-optimizations.html>。

## 0.17.1 Blender 新版兼容

- 节点参数及注册属性存储按官方 [5.0](https://developer.blender.org/docs/release_notes/5.0/python_api/) 和 [5.2](https://developer.blender.org/docs/release_notes/5.2/python_api/) API 变化独立适配。旧节点组签名仅规范明确的 Merge 模式迁移，不忽略其他结构变化。
- 新基础 AI 环境自带 [CPython 3.11.9 NuGet](https://www.nuget.org/packages/python/3.11.9)，PSF-2.0。版本、归档大小及 SHA256 在 `runtime/base_python.json` 锁定；完整许可位于离线包 Python 归档的 `tools/LICENSE.txt`。插件 ZIP 仅含准备代码及清单，不向 Blender Python 安装 AI 依赖。
- 已有有效基础环境保持原解释器及模型；新电脑使用含 Python 的 0.17.1 基础包。Pro／Gen 原有独立 Python 与依赖不变。


## 0.24.28 TRELLIS.2 与本地贴图增强

- TRELLIS.2： https://github.com/microsoft/TRELLIS.2 ，模型 microsoft/TRELLIS.2-4B；原生 PBR 与单图管线，固定文件清单见 runtime/trellis2_catalog.json。外部推理环境复用本机 CUDA 依赖，Blender 包内不含权重。
- FLUX.2 Klein 4B： https://huggingface.co/black-forest-labs/FLUX.2-klein-4B ，本地现有 transformer、Qwen 和 VAE 文件 SHA256 见 runtime/flux_catalog.json。
- Marigold IID Lighting： https://huggingface.co/prs-eth/marigold-iid-lighting-v1-1 ，采用其线性 albedo 输出，转换为 sRGB 后参与颜色保护与细节回投。
- 六向几何可见性渲染、独立当前视图条件、残差守卫、原 UV 回投和版本恢复为本项目集成。第三方插件仅作功能组织参考，未复制其实现文件。模型来源、真实运行和视觉质量验收分别记录。
# Paint view super-resolution

`runtime/paint_super.py` implements the fixed RRDB forward graph for the official
Real-ESRGAN x4-plus checkpoint (https://github.com/xinntao/Real-ESRGAN).
The BSD-3-Clause checkpoint license is retained in `runtime/RealESRGAN-LICENSE.txt`.
Weights are optional, separately installed local data; they are not included in
the extension ZIP. No reference-plugin code or artwork is included.

## 0.24.32 独立离线资源与 Hi3D 输入

- TRELLIS.2 和贴图增强分别封装为独立 Windows Python、依赖与模型包，内部相对路径绑定，不再要求另一份 Pixal3D 运行环境。
- Hi3D 优先使用资产缓存的原始网格与原始照片；U2Net 使用官方 RGB/ImageNet 归一化与透明合成，再由 Hi3D 自身裁切和留边。实现位于 `runtime/hi3d_inputs.py`，不包含参考插件代码。
- U2Net: https://github.com/xuebinqin/U-2-Net ，Apache-2.0；许可随 10 Hi3D v2 离线资源包保留。旧 10 v1 无 U2Net 时沿用已缓存的前景图，并在运行记录注明。

