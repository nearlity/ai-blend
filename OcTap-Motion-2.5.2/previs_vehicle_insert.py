"""Check whether a short, unarticulated person path is an arm disappearing into a vehicle."""
import json
from pathlib import Path

import numpy as np


def _owned(box, vehicles):
    extent = box[2:] - box[:2]
    for vehicle in vehicles:
        overlap = np.maximum(0, np.minimum(box[2:], vehicle[2:]) - np.maximum(box[:2], vehicle[:2]))
        if overlap.prod() >= .55 * extent.prod():
            return True
    return False


def _measure(views, size):
    """Rows use source pixel coordinates. A continuing passenger or bystander vetoes the cutaway."""
    width, height = size
    if len(views) < 6:
        return None
    occupied, limbs, people = [], [], []
    for frame, vehicles, persons in views:
        vehicles = [v for v in vehicles if np.prod(v[2:] - v[:2]) >= .30 * width * height]
        if vehicles:
            occupied.append(frame)
        for box, points in persons:
            span = box[2:] - box[:2]
            if min(span) <= 0:
                continue
            inside = np.all((points[:, :2] >= box[:2]) & (points[:, :2] <= box[2:]), axis=1)
            score = np.where(inside, points[:, 2], 0.)
            head = points[:5, :2][score[:5] >= .45]
            face = len(head) >= 3 and np.ptp(head[:, 0]) > .035 * span[0]
            shoulder = points[5:7, :2].mean(axis=0)
            pelvis = points[11:13, :2].mean(axis=0)
            torso = (min(score[5:7]) >= .42 and min(score[11:13]) >= .32
                     and np.linalg.norm(shoulder - pelvis) > .18 * max(span))
            if face or torso:
                if not _owned(box, vehicles):
                    return None
                people.append(frame)
            elif (span[0] >= 1.55 * span[1] and span[1] <= .24 * height
                  and _owned(box, vehicles)):
                limbs.append(frame)
    count = len(views)
    people, limbs = sorted(set(people)), sorted(set(limbs))
    limb_only = not people and len(limbs) >= .5 * count
    withdrawn = all(vehicles and not observed for _, vehicles, observed in views[-2:])
    if (len(occupied) < .75 * count or len(people) >= .36 * count or len(limbs) < 2
            or not (withdrawn or limb_only)
            or (people and max(people) >= min(limbs))):
        return None
    return dict(reason='vehicle occludes an isolated limb', vehicle_frames=occupied,
                partial_frames=limbs, body_or_face_frames=people)


def observe(video, first, count, fps, cancel=None):
    """Reusable for a saved shot with its source relinked; inputs use zero-based frames."""
    if not video or count < 8 or fps <= 0 or count / fps > 1.21 or not Path(video).is_file():
        return None
    try:
        import cv2
    except ImportError:
        return None
    try:
        from rtmlib import RTMPose
        from ultralytics import YOLO
        try:
            from .runtime import runtime_root
            from .compute_devices import predict_on_cpu
        except ImportError:
            from runtime import runtime_root
            from compute_devices import predict_on_cpu
        weights = runtime_root() / 'models/checkpoints'
        detector_path, pose_path = weights / 'yolo/yolov8x.pt', weights / 'rtmpose/rtmpose-m.onnx'
        if not (detector_path.is_file() and pose_path.is_file()):
            return None
        detector = YOLO(str(detector_path))
        pose = None
        cap = cv2.VideoCapture(str(video))
        views = []
        source_views = []
        try:
            for offset in np.unique(np.rint(np.linspace(0, count-1, min(count, 12))).astype(int)):
                if cancel:
                    cancel()
                cap.set(cv2.CAP_PROP_POS_FRAMES, first+int(offset))
                ok, image = cap.read()
                if not ok:
                    return None
                height, width = image.shape[:2]
                result = predict_on_cpu(detector, image, imgsz=640, classes=[0, 2, 5, 7],
                                        conf=.25, verbose=False)[0]
                cars, persons, vehicle_boxes = [], [], []
                for coords, cat, conf in zip(result.boxes.xyxy.tolist(), result.boxes.cls.tolist(),
                                             result.boxes.conf.tolist()):
                    box = np.asarray(coords)
                    if int(cat) == 0:
                        persons.append(box)
                    elif conf >= .45 and np.prod(box[2:]-box[:2]) >= .30*width*height:
                        cars.append(box)
                        vehicle_boxes.append(dict(label=result.names[int(cat)], box=box.round(2).tolist(),
                                                  confidence=round(conf, 3)))
                # This branch verifies an already unresolved body. Ordinary inserts
                # retain their prior behaviour without loading a second pose model.
                if not cars and not views:
                    return None
                people = []
                if persons:
                    if pose is None:
                        pose = RTMPose(str(pose_path),model_input_size=(192,256),backend='opencv',device='cpu')
                    xy, confidence = pose(image, bboxes=persons)
                    people = [(box, np.column_stack((points, scores))) for box,points,scores
                              in zip(persons,xy,confidence)]
                views.append((int(offset), cars, people))
                source_views.append(dict(frame=int(offset), vehicles=vehicle_boxes,
                                         person_boxes=[box.round(2).tolist() for box in persons]))
        finally:
            cap.release()
        evidence = _measure(views, (width, height))
        if evidence:
            evidence.update(first=int(first), frames=int(count), fps=float(fps),
                            image_size=[width,height], source_views=source_views)
        return evidence
    except InterruptedError:
        raise
    except (ImportError, OSError, ValueError, RuntimeError, cv2.error):
        return None


def refine_shot(shot, directory, fps, cancel):
    """An isolated fragment must not stand in for an entire occupant in the assembled scene."""
    count = shot['end'] - shot['first']
    actors = shot.get('actors', ())
    if count < 8 or fps <= 0 or count / fps > 1.21 or len(actors) != 1:
        return
    actor = actors[0]
    if actor.get('short_face') or actor.get('role_type') == 'anthropomorphic':
        return
    if not actor.get('schematic'):
        try:
            recorded = json.loads((directory/'people.json').read_text('utf8'))
            tracks_fps = recorded['fps']
            ids = {str(x) for x in actor.get('source_person_ids', ())}
            runs = [r for t in recorded['tracks'] if str(t['id']) in ids for r in t['runs']]
            if not runs or tracks_fps <= 0 or max(r['end'] for r in runs)/tracks_fps > .65*count/fps:
                return
        except (OSError, ValueError, KeyError, TypeError):
            return
    evidence = observe(directory/'input.mp4', 0, count, fps, cancel)
    if evidence:
        shot['vehicle_insert_review'] = dict(evidence, first=shot['first'], source_actor=actor['id'])
        shot['actors'] = []
        shot.setdefault('limitations', []).append('车辆附近仅局部人体可见，完整人物动作未解算')


def hide_unsupported(scene, shot_id, evidence):
    """Hide only unmeasured generated placeholders in a saved-shot copy, preserving their animation."""
    if not evidence or evidence.get('reason') != 'vehicle occludes an isolated limb':
        return []
    import bpy
    try:
        project = json.loads(scene.get('octap_previs_project', '{}'))
        shot = next(s for s in project.get('shots', ()) if str(s['id']) == str(shot_id))
        if evidence.get('first') != shot['first'] or evidence.get('frames') != shot['end']-shot['first']:
            return []
        review = json.loads(scene.get('octap_previs_joint_review', '{}')).get('shots', {}).get(str(shot_id), ())
    except (ValueError, TypeError, KeyError, StopIteration):
        return []
    unmeasured = {row['actor'] for row in review if row.get('status') == 'no_observations'
                  and not row.get('source_tracks') and not row.get('source_face', {}).get('observed_frames')}
    targets = [o for o in scene.objects if o.name in unmeasured and o.type == 'ARMATURE'
               and str(o.get('octap_previs_shot_id')) == str(shot_id) and o.get('octap_previs_schematic')
               and not o.get('octap_closeup_face_samples')]
    # A shared rig or mesh must keep its original collection and visibility in
    # every scene. Do not detach only part of that character's hierarchy.
    others = [s for s in bpy.data.scenes if s != scene]
    targets = [r for r in targets if not any(o.name in s.objects for o in [r, *r.children_recursive] for s in others)]
    if not targets:
        return []
    group = next((col for col in scene.collection.children
                  if col.get('octap_unresolved_vehicle_shot') == str(shot_id)), None)
    if group is None:
        group = bpy.data.collections.new('局部肢体 · 收起未解算整人')
        scene.collection.children.link(group)
        group['octap_unresolved_vehicle_shot'] = str(shot_id)
    group.hide_render = group.hide_viewport = True
    for rig in targets:
        for obj in [rig, *rig.children_recursive]:
            if obj.name in group.objects:
                continue
            previous = list(obj.users_collection)
            group.objects.link(obj)
            obj['octap_original_collections'] = json.dumps([c.name for c in previous], ensure_ascii=False)
            for owner in previous:
                owner.objects.unlink(obj)
    return [r.name for r in targets if r.name in group.objects]
