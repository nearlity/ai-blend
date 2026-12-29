# OCTAP — OcTap Blender 插件合集

本仓库包含两个 Blender 4.5+ 插件（均为免激活构建，安装后无需联网授权）：

| 目录 | 插件 | 版本 | 用途一句话 |
|---|---|---|---|
| `OcTap-Motion-2.5.2/` | OcTap Motion | 2.5.2 | 视频转 3D 动画：白模预演 / 动作捕捉 / 镜头复刻 |
| `OcTap_Image3D-0.26.0/` | OcTap Image3D | 0.26.0 | 图片转 3D 资产：本地大模型图生 3D 与 PBR 纹理 |

两个插件的重度 AI 推理都依赖**离线大模型包**（不随插件分发），需单独下载后由插件自动安装，见文末网盘地址。

---

## 一、OcTap Motion 2.5.2（`OcTap-Motion-2.5.2/`）

### 用途

把一段普通视频（或照片）变成 Blender 里的 3D 动画：

- **白模预演（previs）**：输入实拍视频，自动还原其中的机位、运镜、走位、场景块体和人物调度，生成为 Blender 白模（blockout）预演影片，可用于分镜复刻、镜头设计验证。
- **动作捕捉**：从视频提取人体动作，直接套用到自定义角色（.blend / FBX / GLB），支持多人同框、手指识别、双人互动姿态。
- **动作库**：内置 Mixamo 风格动作/角色库，可预览后应用到角色；支持导出 UE / Unity FBX。

### 实现

插件本体为 Python 包，AI 推理运行在自带的独立 Python 环境（py311 + CUDA 12.8，torch cu128 + onnxruntime-gpu），首次安装时自动部署：

- **视频人体动作恢复**：GVHMR 1.6.1 推出 SMPL-X 参数序列，还原世界坐标系下的人体运动；
- **人体模型**：SMPL-X neutral 身体模型（`03_SMPLX.zip`）；
- **检测与跟踪**：YOLOE-11s-seg（随插件内置 `assets/yoloe-11s-seg-pf.pt`，人物/物体/车辆分割）、RTMPose-m ONNX 姿态关键点、YuNet 人脸检测、OSNet 行人重识别（人物续接/跨镜头匹配）、SAMURAI 跟踪；
- **双人互动**：closeint 互动推理 + HMR2B + ViTPose-H 姿态精修；
- **手指识别**：MediaPipe Hand Landmarker；
- **镜头预演**：DA3-base（Depth Anything 3）做相机位姿/深度估计，复刻原片运镜；
- **素材理解**：Qwen2.5-VL-7B（NF4 量化）做人物、动作、场景语义分析；
- **动作补间**：MotionBricks SOMA 动作候选生成；
- **文字生成**：kimodo-soma30 文本环境（独立于视频环境）。

### 离线资源包清单

| 包名 | 功能 | 内容 |
|---|---|---|
| `02_AI_Offline.zip` | 视频 / 照片 AI（基础必装） | GVHMR 视频动捕环境、MediaPipe 手指识别、文字生成环境（含 Python 与全部依赖，无需另装 CUDA Toolkit） |
| `03_SMPLX.zip` | 人体模型（基础必装） | SMPL-X neutral 模型 |
| `04_Mixamo_Library.zip` | 动作 / 角色库 | 预置动作与角色库 |
| `05_Setup.zip` | 系统组件 | 微软 VC++ 运行库等 |
| `06_人物续接.zip` | 人物续接 | OSNet 重识别模型 |
| `07_双人互动.zip` | 双人互动 | closeint + HMR2B + SAMURAI |
| `08_互动姿态精修.zip` | 互动姿态精修 | ViTPose-H |
| `09_镜头预演.zip` | 镜头预演 | DA3-base 相机/深度模型 |
| `10_旧版Windows视频兼容.zip` | 视频兼容补充 | onnxruntime-gpu 1.21（缺 DXCore 时补装） |
| `11_素材理解.zip` | 素材理解 | Qwen2.5-VL-7B（NF4 量化） |
| `12_动作补间.zip` | 动作补间 | MotionBricks SOMA |

安装方式：把 ZIP 放在同一文件夹，插件面板「设置 → 资源目录 → 选择资源包自动安装」选一次该文件夹即可，各组件独立显示安装状态。要求 NVIDIA CUDA 显卡（视频 AI 部分）。

---

## 二、OcTap Image3D 0.26.0（`OcTap_Image3D-0.26.0/`）

### 用途

在 Blender 内用本地大模型把**单张图片（或文字）生成 3D 资产**：几何重建、PBR 纹理、细节增强，全程本地推理、不出网。适合快速产出可编辑的 mesh + 材质供白模/场景使用。

### 实现

`generate_0250/` 内置多套可切换的图生 3D 推理引擎，由 `setup_engine.py` 按所选引擎用 uv 部署独立环境、按 `models_manifest.json`（逐文件 sha256 校验）从 HuggingFace 拉取权重：

- **TRELLIS 2**（microsoft/TRELLIS.2-4B）：结构化 3D 生成主引擎之一，配合 TRELLIS-image-large 稀疏解码器；
- **Pixal3D**（TencentARC/Pixal3D）：另一条图生 3D 主引擎路线；
- **Hunyuan3D 2.1**（tencent/Hunyuan3D-2.1）：腾讯混元 dit + VAE 几何生成，`paintpbr` 分支做 PBR 贴图；`2mv` 多视角分支增强；
- **Hi3D**（hi3d-official/Hi3Dv1.0）：细节增强（Geometry Detail）；
- **FLUX.2-klein-4B**（black-forest-labs）：纹理增强（Enhance Texture），配合 Marigold 光照估计；
- **公共组件**：BiRefNet 高精度抠图（前景提取）、MoGe-2 ViT-L / DINOv2(giant/large) / DINOv3 深度与特征、RealESRGAN x4plus 贴图超分、U²-Net、CLIP-L 语义编码。

插件本体另含 `runtime/` 自维护的基础 Python 环境（深度图、抠图、terrain 等轻量算子直接本地运行），以及 MoGe3 深度估计、RealESRGAN 等运行时依赖。

### 离线模型组（按引擎分组下载）

| 分组 | 组件 | HuggingFace 仓库 | 体积 |
|---|---|---|---|
| TRELLIS | trellis2、trellis_ssdec、dinov3、birefnet | microsoft/TRELLIS.2-4B、microsoft/TRELLIS-image-large、visualbruno/dinov3-vitl16-pretrain-lvd1689m、ZhengPeng7/BiRefNet | ≈18.0 GB |
| PIXAL3D | pixal3d、moge、dinov3、birefnet | TencentARC/Pixal3D、Ruicheng/moge-2-vitl 等 | ≈27.0 GB |
| HUNYUAN | hunyuan21、dinov2g、birefnet、realesrgan | tencent/Hunyuan3D-2.1、facebook/dinov2-giant、RealESRGAN_x4plus | ≈20.0 GB |
| HUNYUAN_MV | hunyuan2mv（需先装 HUNYUAN） | tencent/Hunyuan3D-2mv | ≈4.9 GB |
| HI3D | hi3d、dinov2l、clipl、u2net（需先装 HUNYUAN） | hi3d-official/Hi3Dv1.0、facebook/dinov2-large、openai/clip-vit-large-patch14 | ≈10.8 GB |
| KLEIN | klein、marigold | black-forest-labs/FLUX.2-klein-4B、prs-eth/marigold-iid-lighting-v1-1 | ≈18.6 GB |

全组合计约 99 GB，可只装需要的引擎组；模型落盘在 `models/<repo>` 目录，由清单逐文件校验完整性。

---

## 三、离线模型网盘下载

两个插件的全部离线资源包已打包分享（百度网盘）：

> **通过网盘分享的文件：Octap**
> 链接: https://pan.baidu.com/s/1zJ_vhuYb0LeOXGJ7e_lvYw?pwd=cagv
> 提取码: **cagv**
> --来自百度网盘超级会员v5的分享

下载后按上文各插件说明安装：OcTap Motion 用「设置 → 资源目录 → 选择资源包自动安装」；OcTap Image3D 在安装向导/设置页选择对应资源 ZIP。OcTap Motion 的官方下载页也可在 `resource_manager.py` 中查看（百度网盘 `1uAzBktvkCaZta_CZviAHRA?pwd=nyqm` / https://octap.cn/plugins/motion ）。
