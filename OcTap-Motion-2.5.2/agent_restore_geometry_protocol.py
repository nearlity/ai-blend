"""Dependency-free contract for measurements on the active shot and source plate."""
NAME = "motion_measure_scene_geometry"
ALIGN = "motion_align_scene_object"
REGISTER = "motion_register_scene_asset"
SHIFT = "motion_shift_scene_depth"
VIEWS = "motion_register_scene_views"


def array(item, low, high):
    return {"type": "array", "items": item, "minItems": low, "maxItems": high}


def record(properties, required):
    return {"type": "object", "properties": properties, "required": required, "additionalProperties": False}


xy = array({"type": "number"}, 2, 2)
ring = array(xy, 3, 256)
point = record({"xy": xy, "object": {"type": "string"}, "vertex": {"type": "integer", "minimum": 0}}, ["xy"])
region = record({"outer": ring, "holes": array(ring, 0, 16)}, ["outer"])
observation = record({
    "frame": {"type": "integer", "minimum": 1},
    "points": array(point, 1, 96),
    "regions": array(region, 1, 16),
    "source_edges": {"type": "boolean"},
}, ["frame"])
TOOLS = {
    NAME: ("在指定镜头按原片像素量取网格角点、可见几何轮廓和到原片亮度强边的距离。"
           "选定准确的网格名。points 可指定 object/vertex，省略时取选中网格最近角点。"
           "regions 是可见区域的外环与可选孔洞；可传多个不连通区域。source_edges 开启原片边缘距离。"
           "轮廓按镜头内不透明几何首交采样；覆盖率和距离不判定物体身份。",
           {"shot_id": {"type": "string"}, "objects": dict(array({"type": "string"}, 1, 48), uniqueItems=True),
            "source_size": array({"type": "integer", "minimum": 1}, 2, 2),
            "observations": array(observation, 1, 6)})
}
REQUIRED = {NAME: ["shot_id", "objects", "source_size", "observations"]}

vertex_observation = record({
    "frame": {"type": "integer", "minimum": 1},
    "points": array(record(point["properties"], ["xy", "object", "vertex"]), 1, 64),
}, ["frame", "points"])
fraction = {"type": "number", "minimum": 0, "maximum": 1}
image_depth = array({"type":"number"}, 3, 3)
view_mark = record({"source":array({"type":"number"},2,3), "anchor":image_depth}, ["source","anchor"])
registration_view = record({
    "frame":{"type":"integer","minimum":1}, "anchor_frame":{"type":"integer","minimum":1},
    "holdout_frame":{"type":"integer","minimum":1}, "holdout_anchor_frame":{"type":"integer","minimum":1},
    "fit":array(view_mark,3,64), "holdout":array(view_mark,2,64),
    "replaced_proxies":array({"type":"string"},0,32),
}, ["frame","anchor_frame","fit","holdout"])
surface = record({
    "label": {"type": "string"}, "base_color": array(fraction, 3, 3), "roughness": fraction,
    "metallic": fraction, "transmission": fraction, "ior": {"type": "number", "minimum": 1, "maximum": 3},
    "slot": {"type": "integer", "minimum": 0},
}, ["label", "base_color"])
WRITE = {
    VIEWS: ("按同一地点的固定地标，把不同镜头的相机与角色刚体配准到锚镜。"
            "anchor 为原片左上归一化 x、y 与锚镜深度。source 为接收镜头的 x、y，可选同尺度实测深度；留出地标独立复核。"
            "fixtures 填写锚镜中确实跨镜存在的静态物件名称。预览后复核各镜遮挡。", dict(
                shot_id={"type":"string"}, views=array(registration_view,1,24),
                fixtures=array({"type":"string"},1,32))),
    ALIGN: ("将已存在的一件或一组静态布景作为整体，以两帧以上的同一批顶点做三维配准。留出仅用于复核。"
            "通过后返回独立 scene_restore 预览。核对可见轮廓、角色遮挡和镜外变化再采用。",
            dict(shot_id={"type": "string"}, objects=array({"type": "string"}, 1, 32),
                 fit=array(vertex_observation, 2, 12), holdout=array(vertex_observation, 1, 12))),
    REGISTER: ("把 Blender 中已建好的自由网格登记为可编辑场地物件。"
               "保留几何，统一米制与底面原点，可提交原片判断的材质及可编辑 PBR 参数。预览类型 scene_restore。",
               dict(shot_id={"type": "string"}, object={"type": "string"}, asset_id={"type": "string"},
                    frames=array({"type": "integer", "minimum": 1}, 2, 12), surface=surface)),
    SHIFT: ("在镜头证据帧选定静态物件，沿锚帧相机到物件的视线平移。"
            "比较指定曝光的实际占幅，再复核同一组遮挡探针。通过时用 scene_restore 预览。",
            dict(shot_id={"type":"string"}, object={"type":"string"},
                 anchor_frame={"type":"integer"}, frames=array({"type":"integer"},2,12),
                 distance_m={"type":"number","minimum":-2,"maximum":2},
                 max_size_change={"type":"number","minimum":0,"maximum":.2})),
}
REQUIRED.update({ALIGN: ["shot_id", "objects", "fit", "holdout"],
                 VIEWS: ["shot_id","views","fixtures"],
                 REGISTER: ["shot_id", "object", "asset_id", "frames"],
                 SHIFT: ["shot_id","object","anchor_frame","frames","distance_m","max_size_change"]})


def dispatch(name, context, shot, data, args):
    if name == NAME:
        from .agent_restore_geometry import measure
        return measure(context, shot, data, args)
    from . import agent_scene_mesh
    if name == VIEWS:
        return agent_scene_mesh.register_views(context,shot,data,args)
    if name == ALIGN:
        return agent_scene_mesh.align(context, shot, data, args)
    if name == REGISTER:
        return agent_scene_mesh.register_asset(context, shot, data, args)
    if name == SHIFT:
        return agent_scene_mesh.shift_depth(context, shot, data, args)
    raise ValueError("未知的场景度量工具")

