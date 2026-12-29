"""Use screened per-performer segmentation when rebuilding source observations."""

from pathlib import Path
import gc
import time

import numpy as np


class MaskInputError(ValueError):
    pass


class MaskTrack:
    def __init__(self, spec):
        with np.load(spec['path'], allow_pickle=False) as archive:
            self.frames = archive['frames'].astype(int)
            self.masks = archive['masks']
            self.accepted = archive['trusted'].astype(bool)
            self.boxes = archive['boxes']
            self.width, self.height = int(archive['width']), int(archive['height'])
        if (self.masks.shape != (len(self.frames), (self.width*self.height+7)//8)
                or self.accepted.shape != self.frames.shape or self.boxes.shape != (len(self.frames),4)
                or min(self.width,self.height) < 2 or (np.diff(self.frames) <= 0).any()):
            raise MaskInputError('人物掩膜与镜头帧不匹配')
        self.indices = {int(frame): index for index, frame in enumerate(self.frames) if self.accepted[index]}

    def get(self, frame, size):
        import cv2
        if frame not in self.indices:
            return None
        packed = self.masks[self.indices[frame]]
        values = np.unpackbits(packed, count=self.width*self.height).reshape(self.height,self.width)
        if (self.width,self.height) != tuple(size):
            values = cv2.resize(values, tuple(size), interpolation=cv2.INTER_NEAREST)
        return values.astype(bool)


def smooth_boxes(boxes):
    """Match the upstream centred five-frame filter, applied twice."""
    filtered = np.asarray(boxes, dtype=np.float32)
    for _ in range(2):
        padded = np.pad(filtered, ((2,2),(0,0)), mode='edge')
        filtered = np.lib.stride_tricks.sliding_window_view(padded, 5, axis=0).mean(axis=-1)
    return filtered


def _geometry(image, frame, own, rivals):
    size = image.shape[1], image.shape[0]
    owner = own.get(frame,size)
    if owner is None:
        return None, None
    occupied = np.zeros_like(owner)
    for rival in rivals:
        mask = rival.get(frame,size)
        if mask is not None:
            occupied |= mask
    return owner, occupied & ~owner


def _neutral(image, rival):
    if rival is None or not rival.any():
        return image
    result = image.copy()
    result[rival] = 127
    return result


def _visible(points, owner, rival):
    import cv2
    soft = cv2.dilate(owner.astype(np.uint8), np.ones((5,5),np.uint8)).astype(bool)
    valid = np.isfinite(points).all(1) & (points[:,2] > 0)
    finite = np.where(np.isfinite(points[:,:2]), points[:,:2], -1.)
    coordinates = np.rint(finite).astype(int)
    valid &= ((coordinates >= 0) & (coordinates < owner.shape[::-1])).all(1)
    ids = np.flatnonzero(valid)
    x,y = coordinates[ids].T
    keep = np.zeros(len(points),bool)
    keep[ids] = soft[y,x] & ~rival[y,x]
    output = points.copy()
    output[~keep,2] = 0.
    return output


def rebuild(manifest, folder, runtime, cancel):
    """Re-run ViTPose only on exposures with a usable independent mask."""
    import cv2
    import torch
    from people_source_pose import measure, open_extractor
    from people_pose_sampling import MASKED, save

    participants = [row for row in manifest.get('tracks', ()) if row.get('contact_mask')]
    if not participants:
        return dict(state='no_valid_masks')
    start = time.monotonic()
    model, why = open_extractor(runtime)
    if model is None:
        return dict(state='reverted', reason=why)
    camera = cv2.VideoCapture(manifest['prepared'])
    width,height,count = (int(camera.get(key)) for key in (cv2.CAP_PROP_FRAME_WIDTH,
                                                         cv2.CAP_PROP_FRAME_HEIGHT,
                                                         cv2.CAP_PROP_FRAME_COUNT))
    selected, data, solver, origins = {}, {}, {}, {}
    reuse = manifest.get('pose_sampling',{}).get('mode','FULL') != 'FULL'
    previous, last_image, copied = {}, None, {}
    try:
        for row in participants:
            key = str(row['id'])
            mask = MaskTrack(row['contact_mask'])
            selected[key] = mask
            points = np.zeros((count,17,3),np.float32)
            kind = np.zeros(count,np.uint8)
            body = None
            if row.get('pose_observations'):
                with np.load(row['pose_observations'],allow_pickle=False) as original:
                    if original['keypoints'].shape == points.shape:
                        points = original['keypoints'].copy()
                        if 'body_input' in original and 'observation_kind' in original:
                            body = original['body_input']
                            kind = original['observation_kind']
                        else:
                            kind[(points[...,2]>0).any(1)] = 1
            data[key] = points
            solver[key] = body if body is not None else points.copy()
            origins[key] = kind
            copied[key] = []
        membership = {member:[selected[peer] for peer in group['members'] if peer in selected and peer != member]
                      for group in manifest.get('contact_groups', ()) for member in group['members']}
        crop_tracks = {}
        for row in participants:
            key = str(row['id'])
            boxes = np.full((count,4), np.nan, np.float32)
            for run in row['runs']:
                first, end = run['first'], run['end']
                boxes[first:end] = smooth_boxes(_split_boxes(selected[key], run))
            crop_tracks[key] = boxes
        measured = {key:[] for key in selected}
        for frame in range(count):
            cancel()
            ok,image = camera.read()
            if not ok:
                return dict(state='reverted',reason='masked_pose_decode_incomplete')
            duplicate = reuse and last_image is not None and np.array_equal(last_image,image)
            last_image = image
            for key,mask in selected.items():
                if frame not in mask.indices:
                    continue
                own,rivals = _geometry(image,frame,mask,membership.get(key, ()))
                box = crop_tracks[key][frame]
                if not np.isfinite(box).all() or (box[2:]-box[:2] <= 1.).any():
                    continue
                masks = tuple(item.masks[item.indices[frame]].tobytes() if frame in item.indices else None
                              for item in (mask,*membership.get(key, ())))
                last = previous.get(key)
                if duplicate and last and last[0] == frame-1 and masks == last[1] and np.array_equal(box,last[2]):
                    points = last[3]
                    copied[key].append(frame)
                else:
                    points = measure(model,_neutral(image,rivals),box)
                previous[key] = frame,masks,box,points
                if points.shape != (17,3):
                    continue
                data[key][frame] = _visible(points,own,rivals)
                solver[key][frame] = data[key][frame]
                origins[key][frame] = MASKED
                measured[key].append(frame)
        base = Path(folder)
        retained = []
        for row in participants:
            key = str(row['id'])
            if not measured[key]:
                continue
            output = base/f'contact-poses-{key}.npz'
            save(output,data[key],solver[key],origins[key],manifest.get('decoded_source_frames'),masked=measured[key])
            row['pose_observations'] = str(output)
            row['pose_source'] = 'vitpose_h_full_frame'
            row['contact_pose_rebuilt'] = True
            retained.append(key)
        return dict(state='measured' if retained else 'reverted', participants=retained,
                    exposures={key:len(frames) for key,frames in measured.items()},
                    exact_copy=copied, inferred_person_frames=sum(len(v)-len(copied[k]) for k,v in measured.items()),
                    elapsed_s=round(time.monotonic()-start,3))
    finally:
        camera.release()
        del model
        gc.collect()
        torch.cuda.empty_cache()



def _split_boxes(track, run):
    boxes = np.asarray(run['boxes'],np.float32).copy()
    for i,frame in enumerate(range(run['first'],run['end'])):
        j = track.indices.get(frame)
        if j is not None and np.isfinite(track.boxes[j]).all():
            boxes[i] = track.boxes[j]
    return boxes


def body_payload(manifest, person, run):
    """Return screened crop rectangles and the only other masks to remove."""
    own = person.get('contact_mask')
    if not (own and person.get('contact_pose_rebuilt')):
        return None
    track = MaskTrack(own)
    boxes = _split_boxes(track, run)
    if np.array_equal(boxes,np.asarray(run['boxes'],np.float32)) and not any(
            run['first'] <= frame < run['end'] for frame in track.indices):
        return None
    members = {m for group in manifest.get('contact_groups', ()) if person['id'] in group['members']
               for m in group['members'] if m != person['id']}
    others = [p['contact_mask'] for p in manifest['tracks'] if p['id'] in members and p.get('contact_mask')]
    return dict(boxes=boxes.tolist(), competing_masks=others, own_mask=own, first=int(run['first']))


def mask_prepared(path, spec, cancel):
    """Apply only rival-exclusive pixels. Keep the original on any decode failure."""
    import cv2

    try:
        from .storage import file_hash
    except ImportError:
        from storage import file_hash
    try:
        inputs = [spec['own_mask'], *spec['competing_masks']]
        if any(item.get('sha256') and file_hash(item['path']) != item['sha256'] for item in inputs):
            raise MaskInputError('人物掩膜已变化')
        own,*others = [MaskTrack(value) for value in inputs]
    except InterruptedError:
        raise
    except (OSError, ValueError, KeyError) as error:
        raise MaskInputError(str(error)) from error
    if not others:
        return 0
    source = cv2.VideoCapture(str(path))
    size = tuple(int(source.get(key)) for key in (cv2.CAP_PROP_FRAME_WIDTH,cv2.CAP_PROP_FRAME_HEIGHT))
    rate = source.get(cv2.CAP_PROP_FPS)
    frames = int(source.get(cv2.CAP_PROP_FRAME_COUNT))
    temporary = path.with_name('input-contact.partial.mp4')
    writer = cv2.VideoWriter(str(temporary),cv2.VideoWriter_fourcc(*'mp4v'),rate,size)
    changed = 0
    committed = False
    try:
        if not writer.isOpened():
            raise MaskInputError('无法准备分人物视频')
        for i in range(frames):
            cancel()
            ok,image = source.read()
            if not ok:
                raise MaskInputError('分人物视频截取不完整')
            _,rival = _geometry(image,i+spec['first'],own,others)
            if rival is not None and rival.any():
                changed += 1
            writer.write(_neutral(image,rival))
        writer.release()
        source.release()
        if changed:
            verify = cv2.VideoCapture(str(temporary))
            measured = int(verify.get(cv2.CAP_PROP_FRAME_COUNT))
            verify.release()
            if measured != frames:
                raise MaskInputError('分人物视频编码帧数不一致')
            temporary.replace(path)
            committed = True
        return changed
    except cv2.error as error:
        raise MaskInputError(str(error)) from error
    finally:
        writer.release()
        source.release()
        if not committed:
            temporary.unlink(missing_ok=True)
