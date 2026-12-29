"""Source-bounded person review and editable character recovery."""
import json
import math
from pathlib import Path
import subprocess
from functools import lru_cache

import numpy as np

PENDING = 'octap_agent_recovered_person_preview'


def _intersection(a, b):
    lo = np.maximum(a[:2], b[:2])
    hi = np.minimum(a[2:], b[2:])
    area = np.maximum(hi-lo, 0).prod()
    total = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1])-area
    return float(area/total) if total > 0 else 0.


def _box(box, data):
    if (not isinstance(box, (list,tuple)) or len(box) != 4 or
            any(type(x) not in (float,int) or not math.isfinite(x) for x in box)):
        raise ValueError('请传入有限的原片像素 xyxy')
    x,y,r,b = box
    if not (0 <= x < r <= data['width'] and 0 <= y < b <= data['height']):
        raise ValueError('提示框超出原片范围')
    return [float(v) for v in box]


def _observations(items, shot, data):
    samples = []
    for item in items:
        frame = item['frame']
        if type(frame) != int or not shot['first'] < frame <= shot['end']:
            raise ValueError('提示帧超出所选镜头')
        samples.append(dict(frame=frame, box=_box(item['box'], data), label=str(item.get('label',''))))
    return sorted(samples,key=lambda s:s['frame'])


@lru_cache(maxsize=32)
def _clock(path, stamp, probe):
    result = subprocess.run([probe,'-v','error','-select_streams','v:0','-show_entries',
                             'stream=width,height:frame=best_effort_timestamp_time','-of','json',path],
                            capture_output=True, timeout=12, check=True,
                            creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    doc = json.loads(result.stdout)
    times = np.array([float(f['best_effort_timestamp_time']) for f in doc['frames']])
    return doc['streams'][0], times-times[0]


def _detections(shot, data):
    from . import video_info
    from .storage import read_json
    folder = Path(shot.get('camera','')).parent.parent
    history = read_json(folder/'people-detections.json', [])
    if not history:
        return {}, 'no_detection_cache'
    try:
        media = [folder/'input.mp4', folder/'people-input.mp4']
        clocks = [_clock(str(p),p.stat().st_mtime_ns,video_info.ffprobe_executable()) for p in media]
        (_, src),(shape, det) = clocks
        if (len(src) != shot['end']-shot['first'] or len(det) != len(history) or
                len(det) != len(src) or not np.allclose(src,det,rtol=0,atol=0.0001)):
            return {}, 'unverified_detection_clock'
        scale = np.array([data['width']/shape['width'],data['height']/shape['height']] * 2)
        items = {}
        for i, detections in enumerate(history):
            items[i+shot['first']+1] = [
                dict(box=(np.asarray(d['box'])*scale).tolist(), track=d.get('id'), confidence=d.get('confidence'))
                for d in detections if 'box' in d]
        return items, 'matched_shot_presentation_timestamps'
    except (OSError, TypeError, ValueError, KeyError, IndexError, subprocess.SubprocessError):
        return {}, 'unverified_detection_clock'


def _drawn(context, shot, data):
    from . import agent_frame_review as review
    scene = context.scene
    owners = {rig: meshes for rig, meshes in review._owners(scene).items()
              if str(rig.get('octap_previs_shot_id')) == str(shot['id'])}
    gate = review._source_gate(data['width'],data['height'],scene.render)
    scale = np.array([data['width'],data['height']] * 2)
    return [dict(name=row['actor'], box=(scale*row['projected_bounds']).tolist(),
                 witness=row['visibility'], first_hits=row['visible_probes'])
            for row in review._drawn_actors(context,owners,gate)]


def review(context, shot, data, args):
    frames = args['frames']
    if not 1 <= len(frames) <= 12 or any(type(f) != int or not shot['first'] < f <= shot['end'] for f in frames):
        raise ValueError('请选择本镜中一至十二帧')
    samples = _observations(args.get('observations', []),shot,data)
    if any(s['frame'] not in frames for s in samples):
        raise ValueError('原片提示框须属于本次复核帧')
    detector, clock = _detections(shot,data)
    casts = data.get('scene_continuity',{}).get('performance_candidates',{}).get('shots',[])
    semantic = next((s for s in casts if str(s.get('shot')) == str(shot['id'])),{})
    subjects = [{k:s.get(k) for k in ('position','posture')} for s in semantic.get('subjects',[])]
    rows = []
    scene = context.scene
    origin = scene.frame_current, scene.frame_subframe
    try:
        for frame in frames:
            scene.frame_set(frame)
            existing = _drawn(context,shot,data)
            regions = [dict(box=s['box'], label=s['label'], sources=['assistant_source_observation'])
                       for s in samples if s['frame'] == frame]
            for detection in detector.get(frame,[]):
                matches = [(_intersection(r['box'],detection['box']),i) for i,r in enumerate(regions)]
                overlap, index = max(matches, default=(0.,-1))
                if overlap >= .5:
                    regions[index]['sources'].append('person_detector')
                    regions[index]['detector'] = detection
                else:
                    regions.append(dict(box=detection['box'],sources=['person_detector'],detector=detection))
            available = set(range(len(existing)))
            for region in regions:
                overlap, index = max(((_intersection(region['box'],existing[i]['box']),i) for i in available),
                                     default=(0.,-1))
                region['state'] = 'possible_missing'
                if overlap >= .25:
                    available.discard(index)
                    region['existing_actor'] = existing[index]['name']
                    region['state'] = ('represented' if existing[index]['first_hits'] else 'visibility_unconfirmed')
            # Semantic subjects supply a coarse shot-level count, never an inferred pixel box.
            supported = len(regions)+len(available)
            for sub in subjects[supported:]:
                regions.append(dict(box=None,sources=['qwen_shot_semantics'],region=sub['position'],
                                    posture=sub['posture'],state='possible_missing_unlocalized'))
            rows.append(dict(frame=frame,existing=existing,regions=regions,
                             missing=[r for r in regions if r['state'].startswith('possible_missing')]))
    finally:
        scene.frame_set(origin[0],subframe=origin[1])
    return dict(shot_id=str(shot['id']), source_size=[data['width'],data['height']], detector_clock=clock,
                qwen=dict(subjects=subjects, frames=semantic.get('frames',[]), scope='shot', pixel_boxes=False),
                frames=rows)


def _observe(source, size, samples, posture, checkpoint):
    """CPU-only, isolated. Match independently cropped skeletons with a local silhouette."""
    import cv2
    from rtmlib import RTMPose
    cv2.setNumThreads(2)
    cv2.setRNGSeed(1317)
    # Windows OpenCV DNN cannot open Unicode checkpoint names in this runtime.
    # Keep the packaged CPU backend and avoid RTMLib's download path for missing files.
    if not Path(checkpoint).is_file():
        raise FileNotFoundError('本地 RTMPose 模型缺失')
    backend = 'opencv' if str(checkpoint).isascii() else 'onnxruntime'
    pose = RTMPose(str(checkpoint), backend=backend, device='cpu')
    cap = cv2.VideoCapture(source)
    rows = []
    try:
        for sample in samples:
            cap.set(cv2.CAP_PROP_POS_FRAMES,sample['frame']-1)
            ok, frame = cap.read()
            if not ok or list(frame.shape[1::-1]) != size:
                raise ValueError('原片帧或分辨率与预演记录不一致')
            x,y,r,b = sample['box']
            h,w = frame.shape[:2]
            l,t = max(0, int(x)-12),max(0,int(y)-12)
            rr,bt = min(w,math.ceil(r)+12),min(h,math.ceil(b)+12)
            crop = cv2.copyMakeBorder(frame[t:bt,l:rr],8,8,8,8,cv2.BORDER_REPLICATE)
            rect = (max(1,int(x-l)+8),max(1,int(y-t)+8),
                    max(2,int(r-x)),max(2,int(b-y)))
            mask = np.zeros(crop.shape[:2],np.uint8)
            cv2.grabCut(crop,mask,rect,None,None,3,cv2.GC_INIT_WITH_RECT)
            binary = np.uint8((mask&1)>0)
            area = int(binary.sum())
            contrast = float(crop.std(axis=(0,1)).mean())
            fraction = area/max(1., (r-x)*(b-y))
            ys,xs = np.where(binary)
            silhouette_box = [int(xs.min()+l-8),int(ys.min()+t-8),int(xs.max()+l-7),int(ys.max()+t-7)] if area else None
            rects = np.array([[x,y,r,b],[x-.04*(r-x),y-.04*(b-y),r+.04*(r-x),b+.04*(b-y)]],float)
            oriented = frame
            inverse = None
            if posture.startswith('horizontal'):
                # Rotate the source raster so the human head is above the torso for the upright pose model.
                left = posture.endswith('left')
                oriented = cv2.rotate(frame,cv2.ROTATE_90_CLOCKWISE if left else cv2.ROTATE_90_COUNTERCLOCKWISE)
                rects = (np.column_stack([h-rects[:,3],rects[:,0],h-rects[:,1],rects[:,2]]) if left
                         else np.column_stack([rects[:,1],w-rects[:,2],rects[:,3],w-rects[:,0]]))
                inverse = (lambda p: np.stack([p[...,1],h-1-p[...,0]],axis=-1)) if left else (
                          lambda p: np.stack([w-1-p[...,1],p[...,0]],axis=-1))
            points,scores = pose(oriented,bboxes=rects.tolist())
            if inverse:
                points = inverse(points)
            xy = points.mean(axis=0)
            score = scores.min(axis=0)
            valid = ((score >= .45) & (np.linalg.norm(points[0]-points[1],axis=1)<max(5.,.075*math.hypot(r-x,b-y)))
                     & (xy[:,0]>=x) & (xy[:,0]<r) & (xy[:,1]>=y) & (xy[:,1]<b))
            supported = sum(bool(valid[a] and valid[b_]) for a,b_ in EDGES)
            joints = {str(i):[float(k) for k in (*xy[i],score[i])] for i in np.flatnonzero(valid)}
            rows.append(dict(frame=sample['frame'],box=sample['box'],joints=joints,connected_edges=supported,
                             silhouette_box=silhouette_box,foreground_fraction=round(fraction,4),local_contrast=round(contrast,3)))
    finally:
        cap.release()
    return rows


def _measure(data, samples, posture):
    from tempfile import TemporaryDirectory
    import os
    from . import runtime
    root = runtime.runtime_root()
    with TemporaryDirectory(prefix='octap-person-') as temp:
        folder = Path(temp)
        (folder/'in.json').write_text(json.dumps(dict(source=data['source'],size=[data['width'],data['height']],
            samples=samples,posture=posture,checkpoint=str(root/'models/checkpoints/rtmpose/rtmpose-m.onnx'))),'utf8')
        subprocess.run([str(runtime.runtime_python()),'-B','-X','utf8',str(Path(__file__).resolve()),str(folder)],
                       capture_output=True, timeout=120, check=True,
                       env=dict(os.environ,OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',HF_HUB_OFFLINE='1'),
                       creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        return json.loads((folder/'out.json').read_text('utf8'))


def _cuda_observations(spec, directory, rows):
    """Use installed video models only, under the same inference lock as ordinary jobs."""
    import cv2
    import gc
    import sys
    import torch
    import interaction_runtime
    from people_source_pose import open_extractor, measure
    from storage import file_hash
    from runtime import exclusive_runtime
    if not torch.cuda.is_available():
        return dict(state='cpu_only')
    root = Path(spec['checkpoint']).parents[3]
    with exclusive_runtime('guided_person',root=root):
        cap = cv2.VideoCapture(spec['source'])
        first,last = rows[0]['frame'],rows[-1]['frame']
        frames_dir = directory/'images'
        frames_dir.mkdir(exist_ok=True)
        try:
            cap.set(cv2.CAP_PROP_POS_FRAMES,first-1)
            samples = {}
            for f in range(first,last+1):
                ok, im = cap.read()
                if not ok:
                    raise ValueError('原片人物区间解码失败')
                if f in {r['frame'] for r in rows}:
                    samples[f] = im
                ok, encoded = cv2.imencode('.jpg', im)
                if not ok:
                    raise ValueError('人物图像采样失败')
                encoded.tofile(str(frames_dir/f'{f-first:04}.jpg'))
        finally:
            cap.release()
        mask_rows = {}
        try:
            component = interaction_runtime.locate()
            checkpoint = component/'models/sam2.pt'
            if file_hash(checkpoint) != interaction_runtime.validate_manifest(component)['files']['models/sam2.pt']['sha256']:
                raise ValueError('分割模型校验失败')
            for sub in ['sam2','deps','deps-warp']:
                sys.path.insert(0,str(component/sub))
            from sam2.build_sam import build_sam2_video_predictor
            pred = build_sam2_video_predictor('configs/sam2.1/sam2.1_hiera_b+.yaml',str(checkpoint),device='cuda',
                                               hydra_overrides_extra=['++model.fill_hole_area=0'])
            pred.fill_hole_area = 0
            with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
                state = pred.init_state(str(frames_dir),offload_video_to_cpu=True,offload_state_to_cpu=True)
                for row in rows:
                    pred.add_new_points_or_box(state,box=np.array(row['box'],np.float32),frame_idx=row['frame']-first,obj_id=1)
                for i, _, logits in pred.propagate_in_video(state,start_frame_idx=0):
                    binary = logits[0,0].cpu().numpy() > 0
                    yy,xx = np.nonzero(binary)
                    if len(xx) >= 64:
                        probes = []
                        if int(i)+first in samples:
                            inside = cv2.erode(binary.astype('uint8'),np.ones((7,7),np.uint8))
                            for yy0 in np.linspace(yy.min(),yy.max(),9,dtype=int)[1:-1]:
                                visible = np.flatnonzero(inside[yy0])
                                if len(visible)>4:
                                    probes.extend([[int(np.quantile(visible,q)),int(yy0)] for q in (.2,.5,.8)])
                        mask_rows[int(i)+first] = dict(box=[int(xx.min()),int(yy.min()),int(xx.max()+1),int(yy.max()+1)],
                                                       pixels=int(len(xx)),interior=probes)
            del state, pred
        except (FileNotFoundError,ImportError) as err:
            mask_state = type(err).__name__
        else:
            mask_state = 'sampled'
        gc.collect()
        torch.cuda.empty_cache()
        model, pose_state = open_extractor(root)
        if model is not None:
            for row in rows:
                image = samples[row['frame']]
                box = np.array(row['box'],float)
                extent = box[2:]-box[:2]
                other = box + np.r_[-.05*extent,.05*extent]
                pts, alt = (measure(model,image,q.tolist()) for q in (box,other))
                xy = (pts[:,:2]+alt[:,:2])*.5
                score = np.minimum(pts[:,2],alt[:,2])
                good = ((score >= .55) & (np.linalg.norm(pts[:,:2]-alt[:,:2],axis=1)<=max(5.,.05*np.linalg.norm(extent)))
                        & (xy>=box[:2]).all(1) & (xy<box[2:]).all(1))
                row['vitpose'] = {str(i):[float(v) for v in (*xy[i],score[i])] for i in np.flatnonzero(good)}
                row['vitpose_edges'] = sum(bool(good[a] and good[b]) for a,b in EDGES)
        return dict(state='measured',vitpose=pose_state,sam2=mask_state,masks=mask_rows)


EDGES = ((5,6),(5,7),(6,8),(7,9),(8,10),(5,11),(6,12),(11,12),(11,13),(12,14),(13,15),(14,16))


def _pose_limbs(context, rig, rotation, measured, frame):
    """Use supported COCO segments in camera space, keeping the default bone lengths."""
    from mathutils import Vector
    for name,i,j in [('left_upper_arm',5,7),('right_upper_arm',6,8),('left_forearm',7,9),
                     ('right_forearm',8,10),('left_thigh',11,13),('right_thigh',12,14),
                     ('left_shin',13,15),('right_shin',14,16)]:
        if str(i) not in measured or str(j) not in measured:
            continue
        xy = np.subtract(measured[str(j)][:2],measured[str(i)][:2])
        if np.linalg.norm(xy) < 5:
            continue
        bone = rig.pose.bones[name]
        matrix = bone.matrix.copy()
        actual = (bone.tail-bone.head).normalized()
        requested = rotation.inverted() @ Vector((float(xy[0]),float(-xy[1]),0.)).normalized()
        transform = actual.rotation_difference(requested).to_matrix().to_4x4() @ matrix
        transform.translation = matrix.translation
        bone.matrix = transform
        bone.keyframe_insert('rotation_quaternion',frame=frame)
        context.view_layer.update()


def _place(context, created, row, posture, static, data):
    from mathutils import Quaternion, Vector
    from . import agent_frame_review
    rig = created['armature']
    scene = context.scene
    camera = scene.camera.evaluated_get(context.evaluated_depsgraph_get())
    view = camera.matrix_world.normalized()
    horizontal = posture != 'upright'
    sign = 1 if posture.endswith('left') else -1
    quat = Quaternion((1,0,0),-math.pi/2)
    if horizontal:
        quat = Quaternion((0,0,1),sign*math.radians(75)) @ quat @ Quaternion((0,0,1),-sign*math.radians(65))
    if not static:
        _pose_limbs(context,rig,quat,row['pose_joints'],row['frame'])
    cloud,head = [],[]
    for mesh in created['objects']:
        if mesh.type != 'MESH':
            continue
        group = mesh.vertex_groups.get('head')
        ev = mesh.evaluated_get(context.evaluated_depsgraph_get())
        for vertex in ev.data.vertices:
            point = quat @ (mesh.matrix_local @ vertex.co)
            cloud.append(tuple(point))
            if group and any(g.group == group.index and g.weight>.7 for g in vertex.groups):
                head.append(tuple(point))
    vertices = np.asarray(cloud)
    if not head or len(vertices) < 8:
        raise ValueError('参考小人缺少可用的头部或躯干网格')
    x,y,r,b = row['box']
    sw,sh = data['width'],data['height']
    gx,gy,gw,gh = agent_frame_review._source_gate(sw,sh,scene.render)
    if horizontal:
        points = np.asarray(head)
        face = row.get('vitpose',row['joints'])
        face_xy = [p[:2] for i,p in face.items() if int(i)<5]
        anchor_px = (np.mean(face_xy,axis=0) if len(face_xy)>=3 else
                     np.array([x+.12*(r-x) if sign==1 else r-.12*(r-x), y+.26*(b-y)]))
        scale_px = .43*(b-y)/max(np.ptp(points[:,0]),1.e-6)
    else:
        points = vertices
        anchor_px = np.array([(x+r)/2,(y+b)/2])
        scale_px = (b-y)/max(np.ptp(vertices[:,1]),1.e-6)
    center = (points.max(0)+points.min(0))/2
    corners = np.array([tuple(v) for v in camera.data.view_frame(scene=scene)])
    if camera.data.type == 'PERSP':
        gates = corners[:,:2]/-corners[:,2:3]
    elif camera.data.type == 'ORTHO':
        gates = corners[:,:2]
    else:
        raise ValueError('只支持透视或正交相机')
    span = np.ptp(gates,axis=0)
    uv = (anchor_px/[sw,sh]-[gx,gy])/[gw,gh]
    target = np.min(gates,axis=0)+span*[uv[0],1.-uv[1]]
    if camera.data.type == 'PERSP':
        depth = gw*sw/(span[0]*scale_px)
        uniform = 1.
        target *= depth
    else:
        depth = max(camera.data.clip_start+1.,2.)
        uniform = scale_px*span[0]/(gw*sw)
    if not camera.data.clip_start < depth < camera.data.clip_end:
        raise ValueError('拟合人物的位置落在镜头可见深度之外')
    point = np.r_[target,-depth]-uniform*center
    rig.location = view @ Vector(point)
    rig.rotation_mode='QUATERNION'
    rotation = view.to_quaternion() @ quat
    rotation.make_compatible(rig.rotation_quaternion)
    rig.rotation_quaternion = rotation
    rig.scale = (uniform,)*3
    for prop in ('location','rotation_quaternion','scale'):
        rig.keyframe_insert(prop,frame=row['frame'])


def _remove(scene, token):
    import bpy
    owned = [o for o in scene.objects if o.get('octap_recovered_person_owner') == token]
    for obj in owned:
        bpy.data.objects.remove(obj,do_unlink=True)


def _source_visibility(context,rig,masks,frames,data,shot):
    """Use only measured source foreground rays at guide frames; preserve camera-space rays."""
    from mathutils import Vector
    from . import agent_frame_review
    scene = context.scene
    bounds = []
    counts = []
    for frame in frames:
        probes=masks.get(frame,{}).get('interior')
        if not probes:
            continue
        scene.frame_set(frame)
        dg=context.evaluated_depsgraph_get()
        pv=agent_frame_review._projection(context,frame)
        if pv['type']!='PERSP':
            continue
        eye=Vector(pv['origin'])
        axis=Vector(pv['depth_axis'])
        rays=list(map(Vector,pv['corner_rays']))
        gate=agent_frame_review._source_gate(data['width'],data['height'],scene.render)
        meshes = [o.evaluated_get(dg) for o in rig.children if o.type=='MESH']
        ratios = []
        for px,py in probes:
            u=(px/data['width']-gate[0])/gate[2]
            v=(py/data['height']-gate[1])/gate[3]
            ray=(rays[0]+u*(rays[1]-rays[0])+v*(rays[3]-rays[0])).normalized()
            depths=[]
            for mesh in meshes:
                local=mesh.matrix_world.inverted_safe()
                hit,point,_,_=mesh.ray_cast(local@eye,(local.to_3x3()@ray).normalized())
                if hit:
                    depths.append((mesh.matrix_world@point-eye).dot(axis))
            if not depths:
                continue
            hit,point,_,_,obj,_=scene.ray_cast(dg,eye,ray,distance=scene.camera.data.clip_end)
            if hit and obj.original.find_armature() not in (None,rig):
                continue  # The source order against a different actor needs its own review.
            if hit and obj.original not in rig.children:
                ratios.append((point-eye).dot(axis)/min(depths))
            elif hit:
                ratios.append(1.)
        counts.append(len(ratios))
        if len(ratios)>=3:
            bounds.append(min(ratios))
    scale=min([1.,*bounds])
    if scale<.99:
        if not len(bounds)>=2 or scale<.08 or shot.get('scale_source')!='arbitrary scene scale':
            return dict(status='unresolved_occlusion',support=counts)
        scale*=.94
        for frame in frames:
            scene.frame_set(frame)
            eye=scene.camera.evaluated_get(context.evaluated_depsgraph_get()).matrix_world.translation
            rig.location=eye+scale*(rig.location-eye)
            rig.scale=tuple(v*scale for v in rig.scale)
            for prop in ('location','scale'):
                rig.keyframe_insert(prop,frame=frame)
    return dict(status='sampled' if bounds else 'unmeasured',guide_ray_counts=counts,
                uniform_scale=float(scale),depth_units='monocular arbitrary scene scale')


def finish(context, keep, token=None):
    scene = context.scene
    state = json.loads(scene.get(PENDING,'{}'))
    if not token or state.get('id') != token:
        raise ValueError('补人预览已变化，请重新获取 preview_id')
    if not keep:
        _remove(scene,token)
    del scene[PENDING]
    return dict(status='applied' if keep else 'discarded',kind='recovered_person',preview_id=token)


def recover(context, shot, data, args):
    import uuid
    from . import previs_characters
    from .previs_cast_addition import _show_on
    scene = context.scene
    if scene.get(PENDING) or scene.octap_motion.busy:
        raise ValueError('请先处理当前预览或任务')
    samples = _observations(args['observations'],shot,data)
    frames = [s['frame'] for s in samples]
    if not 2 <= len(set(frames)) == len(frames) <= 8 or frames[-1]-frames[0]>=96:
        raise ValueError('同一镜请给两至八个不同曝光，范围最多 96 帧')
    posture = args['posture']
    if posture not in ('upright','horizontal_head_left','horizontal_head_right'):
        raise ValueError('人物姿态提示无效')
    reviewed = review(context,shot,data,dict(frames=frames,observations=samples))
    if any(any(r.get('existing_actor') for r in f['regions'] if 'assistant_source_observation' in r['sources'])
           for f in reviewed['frames']):
        return dict(status='declined',reason='matching_actor_already_in_take',shot_id=str(shot['id']))
    try:
        observations = _measure(data,samples,posture)
    except (OSError,subprocess.SubprocessError,ValueError) as exc:
        return dict(status='declined',reason='pose_runtime_unavailable',detail=str(exc)[:220],shot_id=str(shot['id']))
    rows,models = observations['samples'],observations['models']
    seen_edges = []
    for row in rows:
        use_vitpose = row.get('vitpose_edges',0)>row['connected_edges']
        row['pose_joints'] = row.get('vitpose',{}) if use_vitpose else row['joints']
        seen_edges.append({(a,b) for a,b in EDGES if str(a) in row['pose_joints'] and str(b) in row['pose_joints']})
    consistent = any(len(a&b)>=4 and bool((a&b) & {(5,6),(11,12),(5,11),(6,12)})
                     for a,b in zip(seen_edges,seen_edges[1:]))
    supported = sum(any('person_detector' in r['sources'] and 'assistant_source_observation' in r['sources']
                        for r in f['regions']) for f in reviewed['frames'])
    independent = sum(len(r.get('vitpose',r['joints']))>=3 for r in rows)
    broad_masks = sum(.08<r['foreground_fraction']<.95 and r['local_contrast']>5 for r in rows)
    prone = any(s.get('posture') in ('prone','lying') for s in reviewed['qwen']['subjects'])
    masks = {int(k):v for k,v in models.get('masks',{}).items()}
    accepted_masks = [r for r in rows if r['frame'] in masks and _intersection(r['box'],masks[r['frame']]['box'])>=.48]
    reliable = consistent and (len(accepted_masks)>=2 or supported>=2)
    coarse = (posture.startswith('horizontal') and ((prone and supported) or supported>=2)
              and (len(accepted_masks)>=2 or (broad_masks>=2 and independent>=2)))
    report = dict(shot_id=str(shot['id']),observations=rows,models=models,
                  source_detector_frames=supported,relative_depth='unmeasured',joint_reprojection_px=None)
    if not reliable and not coarse:
        return dict(report,status='declined',reason='insufficient_connected_multiframe_body_evidence')
    static = not reliable
    token = uuid.uuid4().hex
    original = scene.frame_current,scene.frame_subframe
    old_active = context.view_layer.objects.active
    old_selected = list(context.selected_objects)
    try:
        ident = 1+max([int(o.get('octap_previs_actor')) for o in scene.objects
                       if str(o.get('octap_previs_actor','')).isdigit()] or [0])
        preset = data.get('block_model') or 'REFERENCE'
        created = previs_characters.create(context,'BLOCK','BASE_1',ident,preset=preset)
        rig = created['armature']
        for obj in created['objects']:
            obj['octap_recovered_person_owner']=token
            obj['octap_previs_shot_id']=str(shot['id'])
        rig.name=f"镜头 {shot['id']} · 补回人物 {ident}"
        rig['octap_previs_actor']=rig['octap_previs_identity']=str(ident)
        rig['octap_recovered_person_state']='static_low_confidence' if static else 'guided_2d_pose'
        for row in rows:
            scene.frame_set(row['frame'])
            _place(context,created,row,posture,static,data)
        visibility = _source_visibility(context,rig,masks,frames,data,shot)
        report['guide_foreground'] = visibility
        if visibility['status']=='unresolved_occlusion':
            _remove(scene,token)
            return dict(report,status='declined',reason='source_foreground_depth_unresolved')
        visible = set(range(frames[0],frames[-1]+1))
        if masks:
            visible.intersection_update(f for f,m in masks.items() if m['pixels']>=64)
        _show_on(created['objects'],visible)
        if rig.get('octap_publish_stock_rigify'):
            from .previs_rigify_cast import publish
            rig=publish(context,rig,frames[0],frames[-1])
        scene[PENDING] = json.dumps(dict(id=token,shot_id=shot['id'],actor=rig.name))
    except Exception:
        _remove(scene,token)
        raise
    finally:
        scene.frame_set(original[0],subframe=original[1])
        for obj in list(context.selected_objects):
            obj.select_set(False)
        for obj in old_selected:
            if obj.name in context.view_layer.objects:
                obj.select_set(True)
        context.view_layer.objects.active=old_active
    return dict(report,status='preview',kind='recovered_person',preview_id=token,actor=rig.name,
                pose='static_low_confidence' if static else 'guided_2d_pose',visibility_interval=[frames[0],frames[-1]])


if __name__ == '__main__':
    import sys
    directory = Path(sys.argv[1])
    spec = json.loads((directory/'in.json').read_text('utf8'))
    observations = _observe(**spec)
    try:
        model_report = _cuda_observations(spec,directory,observations)
    except (RuntimeError,OSError,ImportError) as exc:
        model_report = dict(state='unavailable',reason=str(exc)[:300])
    (directory/'out.json').write_text(json.dumps(dict(samples=observations,models=model_report)),'utf8')
