"""Read repeatable prop silhouettes from the shot's own RGB and DA3 exposures."""
from pathlib import Path
import sys

import numpy as np

try:
    from . import previs_solid_profile
except ImportError:
    import previs_solid_profile


# COCO categories supported by the radial geometry fit.
CLASSES = (32, 39, 40, 41, 75)


def _read(capture, index):
    import cv2
    capture.set(cv2.CAP_PROP_POS_FRAMES, int(index))
    valid, image = capture.read()
    return image if valid else None


def _boxes(model, image, device):
    result = model.predict(image, classes=list(CLASSES), imgsz=768, conf=.34, device=device,
                           half=device=='cuda', verbose=False)[0].boxes
    by_class = {}
    for box, category, confidence in zip(result.xyxy.cpu().numpy(), result.cls, result.conf):
        name = model.names[int(category)]
        by_class.setdefault(name, []).append((box.tolist(),float(confidence)))
    # Simultaneous look-alike objects need independent association.
    return {name:rows[0] for name,rows in by_class.items() if len(rows)==1}


def _candidate_views(video, depth_indices, length, fps, detector, device, cancel):
    import cv2
    scan = set(map(int,depth_indices))
    scan.update(map(int,np.linspace(0, length-1, min(length, max(2,min(20,round(2*length/fps)))))))
    capture = cv2.VideoCapture(str(video))
    detections = {}
    def observe(index):
        cancel()
        image = _read(capture,index)
        return _boxes(detector,image,device) if image is not None else {}
    try:
        for index in sorted(scan):
            detections[index] = observe(index)
        categories = {name for boxes in detections.values() for name in boxes}
        wanted = {name:sorted(i for i,boxes in detections.items() if name in boxes) for name in categories}
        extra = set()
        step = max(2,round(.16*fps))
        for indices in wanted.values():
            if len(indices)<2:
                continue
            pad = max(step,round(.4*fps))
            for index in indices:
                extra.update(range(max(0,index-pad),min(length,index+pad+1),step))
            for a,b in zip(indices,indices[1:]):
                if b-a <= max(2*fps,2*length/max(2,len(scan))):
                    extra.update(range(a+step,b,step))
        for index in sorted(extra-scan):
            detections[index] = observe(index)
        return {i:{k:v for k,v in boxes.items() if len(wanted.get(k,()))>=2}
                for i,boxes in sorted(detections.items()) if boxes}
    finally:
        capture.release()


def _segment(predictor, box):
    import cv2
    box = np.asarray(box, dtype='float32')
    mask = predictor.predict(box=box[None],multimask_output=False)[0][0].astype(bool)
    y,x = np.where(mask)
    if len(x)<110:
        return None
    first = np.array(np.unravel_index(np.argmax(cv2.distanceTransform(mask.astype('uint8'),cv2.DIST_L2,5)),mask.shape))[::-1]
    inner = y<np.median(y)
    second = np.array([np.median(x),np.median(y)])
    if np.linalg.norm(first-second)<2 and inner.any():
        second = np.array([np.median(x[inner]),np.median(y[inner])])
    negative = [box[:2]-2,box[2:]+2,[box[0]-2,box[3]+2],[box[2]+2,box[1]-2]]
    points = np.vstack((first,second,negative)).astype('float32')
    masks = predictor.predict(point_coords=points,point_labels=np.array([1,1,0,0,0,0]),multimask_output=True)[0].astype(bool)
    agreement = max(np.count_nonzero(m&mask)/max(1,np.count_nonzero(m|mask)) for m in masks)
    return (mask,float(agreement)) if agreement>=.88 else None


def _depth(sample, mask, scale):
    import cv2
    reduced = cv2.resize(mask.astype('uint8'), sample.shape[::-1], interpolation=cv2.INTER_AREA)
    core = cv2.erode(reduced,np.ones((3,3),'uint8')).astype(bool)
    depths = sample[core & np.isfinite(sample) & (sample>0)]
    if len(depths)<10:
        return None
    near,mid,far = np.percentile(depths,[20,50,80])
    return float(mid*scale) if far-near<=.4*mid else None


def _continuous(previous, row, fps, size):
    gap = row['frame']-previous['frame']
    delta = np.linalg.norm(np.subtract(row['center'],previous['center']))
    return (gap <= max(4,.46*fps) and previous['clipped_bottom']==row['clipped_bottom']
            and .70 <= row['height']/previous['height'] <= 1.43
            and delta <= min(.29*size[0], 2.1*max(row['height'],previous['height'])))


def sections(rows, fps, size):
    current = []
    for row in rows:
        if current and not _continuous(current[-1],row,fps,size):
            yield from _supported(current,fps)
            current = []
        current.append(row)
    yield from _supported(current,fps)


def _supported(rows, fps):
    if len({r['image_signature'] for r in rows}) < 4 or rows[-1]['frame']-rows[0]['frame'] < .25*fps:
        return
    # Reserve interior original exposures before estimating the shape, motion
    # or metric size. Depth anchors remain available for the reconstruction.
    held = [i for i in range(1,len(rows)-1) if rows[i]['depth'] is None
            and rows[i+1]['frame']-rows[i-1]['frame'] <= max(6,round(.42*fps))]
    held = held[::3][:max(0,min(6,len(rows)-4))]
    if not held:
        return
    fitted = [r for i,r in enumerate(rows) if i not in held]
    radii = np.asarray([r['radii'] for r in fitted])
    shape = np.median(radii,axis=0)
    spread = np.linalg.norm(radii-shape,axis=1)/max(1e-6,np.linalg.norm(shape))
    consistent = np.where(spread<=.21)[0]
    if not len(consistent):
        return
    # At an occlusion boundary a segmenter may join the surface of a second
    # object to the prop. Restrict the rigid mesh to consistent end profiles.
    left,right = consistent[[0,-1]]
    fitted = fitted[left:right+1]
    if (len(fitted)<4 or np.max(spread[left:right+1])>.31
            or sum(r.get('depth') is not None for r in fitted)<2):
        return
    start,end = fitted[0]['frame'],fitted[-1]['frame']
    held = [i for i in held if start<rows[i]['frame']<end]
    if not held:
        return
    shape = np.median([r['radii'] for r in fitted],axis=0)
    checks = [dict(frame=r['frame'],grid=r['grid'],held=False) for r in fitted]
    checks.extend(dict(frame=rows[i]['frame'],grid=rows[i]['grid'],held=True) for i in held)
    yield dict(kind=rows[0]['kind'], clipped_bottom=rows[0]['clipped_bottom'], radii=shape.tolist(),
               color=np.median([r['color'] for r in fitted],axis=0).tolist(),
               views=[{k:r[k] for k in ('frame','center','height','direction','depth','agreement')} for r in fitted],
               checks=sorted(checks,key=lambda r:r['frame']))


def _grid(mask):
    y,x = np.where(mask)
    low = np.array([x.min(),y.min()])
    high = np.array([x.max()+1,y.max()+1])
    margin = np.maximum(3,np.ceil(.12*(high-low)).astype(int))
    low = np.maximum(0,low-margin)
    high = np.minimum(mask.shape[::-1],high+margin)
    gx,gy = [np.linspace(lo,hi,17,endpoint=False)+.5*(hi-lo)/17 for lo,hi in zip(low,high)]
    sampled = mask[np.ix_(gy.astype(int),gx.astype(int))]
    return dict(bounds=[*low.tolist(),*high.tolist()], bits=np.packbits(sampled).tobytes().hex())


def _shot_views(shot, source, raw, boxes, model, fps, size, cancel):
    from hashlib import blake2b
    import cv2
    capture = cv2.VideoCapture(str(source))
    by_kind = {}
    witnessed = {}
    try:
        indices = {int(f):i for i,f in enumerate(raw['indices'])}
        depth = raw['depth']
        for index, categories in boxes.items():
            if not categories:
                continue
            cancel()
            image = _read(capture,index)
            if image is None:
                continue
            model.set_image(cv2.cvtColor(image,cv2.COLOR_BGR2RGB))
            for kind,(box,confidence) in categories.items():
                found = _segment(model,box)
                if found is None:
                    continue
                mask,agreement = found
                y,x = np.where(mask)
                crop = image[y.min():y.max()+1,x.min():x.max()+1]
                signature = blake2b(crop.tobytes(),digest_size=8).hexdigest()
                witnessed.setdefault(kind,{})[index] = signature
                row = previs_solid_profile.measure(mask,kind)
                if row is None:
                    continue
                rgb = np.median(image[mask][:,::-1],axis=0)/255.
                color = np.clip(.15+.38*rgb/max(.12,rgb.max()),.15,.53)
                z = _depth(depth[indices[index]],mask,shot.get('metric_scale',1.)) if index in indices else None
                row.update(frame=index, kind=kind, agreement=agreement, confidence=confidence, depth=z, grid=_grid(mask),
                           color=color.tolist(),image_signature=signature)
                by_kind.setdefault(kind,[]).append(row)
    finally:
        capture.release()
    evidence = {kind:sorted(v) for kind,v in witnessed.items() if len(set(v.values()))>=4}
    return [section for rows in by_kind.values() for section in sections(rows,fps,size)],evidence


def collect(data, folder, cancel, *, retake=None, device=None):
    import torch
    try:
        return _collect(data,folder,cancel,retake,device)
    except torch.cuda.OutOfMemoryError:
        cancel()
        # The independent body, camera and blockout results remain usable.
        torch.cuda.empty_cache()
        return dict(state='insufficient_vram',solids=sum(len(s.get('observed_solids',())) for s in data['shots']))


def _collect(data, folder, cancel, retake, device):
    import torch
    from ultralytics import YOLO
    try:
        from . import interaction_runtime, runtime
        from .storage import file_hash
    except ImportError:
        import interaction_runtime, runtime
        from storage import file_hash
    try:
        component = interaction_runtime.locate()
    except (OSError,ValueError,IndexError):
        return {'state':'no_segmentation_resource'}
    detector_file = runtime.runtime_root()/'models/checkpoints/yolo/yolov8x.pt'
    if not detector_file.is_file():
        return {'state':'no_detector'}
    device = device or ('cuda' if torch.cuda.is_available() and torch.cuda.mem_get_info()[0]>3*1024**3 else 'cpu')
    detector = YOLO(str(detector_file))
    work = []
    try:
        for shot in data['shots']:
            if retake and int(shot['id'])!=int(retake):
                continue
            part = Path(folder)/f"shot-{int(shot['id']):02d}"
            src,raw = part/'input.mp4',part/'da3-raw.npz'
            if not src.is_file() or not raw.is_file():
                continue
            with np.load(raw,allow_pickle=False) as sample:
                if list(sample['original_hw'])!=[data['height'],data['width']]:
                    continue
                boxes = _candidate_views(src,sample['indices'],shot['end']-shot['first'],data['fps'],detector,device,cancel)
            if sum(bool(b) for b in boxes.values())>=4:
                work.append((shot,src,raw,boxes))
    finally:
        del detector
        if device=='cuda':
            torch.cuda.empty_cache()
    report = dict(candidate_shots=len(work), solids=0)
    if not work:
        return report
    checkpoint = component/'models/sam2.pt'
    if file_hash(checkpoint)!=interaction_runtime.validate_manifest(component)['files']['models/sam2.pt']['sha256']:
        return dict(report,state='invalid_segmentation_model')
    for name in ('deps','deps-warp','sam2'):
        path = str(component/name)
        if path not in sys.path:
            sys.path.insert(0,path)
    from sam2.build_sam import build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor
    predictor = SAM2ImagePredictor(build_sam2('configs/sam2.1/sam2.1_hiera_b+.yaml',str(checkpoint),device=device))
    try:
        with torch.inference_mode():
            for shot,src,raw,boxes in work:
                with np.load(raw,allow_pickle=False) as sample:
                    groups,evidence = _shot_views(shot,src,sample,boxes,predictor,data['fps'],[data['width'],data['height']],cancel)
                if evidence:
                    shot['source_prop_observations'] = evidence
                if groups:
                    shot['observed_solids'] = groups
                    report['solids'] += len(groups)
    finally:
        del predictor
        if device=='cuda':
            torch.cuda.empty_cache()
    return report
