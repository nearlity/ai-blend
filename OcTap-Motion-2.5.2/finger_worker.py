"""CPU hand crops to wrist-relative finger swing, without Torch or Blender.

Output quaternions are wxyz, in Motion v1 canonical axes, with wrist rotation
removed. The body adapter left-multiplies its wrist world delta. This measures
segment direction, not unobservable twist around the finger's own long axis.
"""
from pathlib import Path
import argparse
import contextlib
import hashlib
import json
import os
import sys
import time
import traceback

import numpy as np

try:
    from .hand_runtime import (HAND_ALGORITHM, HAND_MODEL_SHA256, HAND_MODEL_URL,
                               MEDIAPIPE_VERSION, model_path)
    from .runtime import runtime_root
    from .storage import atomic_json, file_hash, read_json
except ImportError:
    from hand_runtime import (HAND_ALGORITHM, HAND_MODEL_SHA256, HAND_MODEL_URL,
                              MEDIAPIPE_VERSION, model_path)
    from runtime import runtime_root
    from storage import atomic_json, file_hash, read_json

SEGMENTS = tuple((start + part, start + part + 1)
                 for start in (1, 5, 9, 13, 17) for part in range(3))


def unit(vector):
    length = float(np.linalg.norm(vector))
    if length < 1e-8:
        raise ValueError('Degenerate hand geometry')
    return np.asarray(vector, dtype=np.float64) / length


def swing_quat(source, target):
    source, target = unit(source), unit(target)
    dot = float(np.clip(np.dot(source, target), -1, 1))
    if dot < -1 + 1e-7:
        axis = np.eye(3)[int(np.argmin(np.abs(source)))]
        return np.r_[0., unit(np.cross(source, axis))]
    quat = np.r_[1 + dot, np.cross(source, target)]
    return quat / np.linalg.norm(quat)


def landmark_rotations(world, side):
    """21 metric landmarks -> 15 absolute swings expressed in rest wrist axes.

    A rotation-invariant palm frame has u toward index from pinky and v toward
    middle MCP. In canonical T-pose v is left +X/right -X; u is -Y.
    All straight finger segments have identity swing. Target bone roll is not
    used, and no depth or twist is inferred from a 2D-only hand.
    """
    points = np.asarray(world, dtype=np.float64)
    if points.shape != (21, 3) or not np.isfinite(points).all() or side not in (0, 1):
        raise ValueError('Expected 21 finite hand world landmarks and side 0/1')
    v = unit(points[9] - points[0])
    u = points[5] - points[17]
    u = unit(u - np.dot(u, v) * v)
    n = unit(np.cross(u, v))
    observed_basis = np.column_stack((u, v, n))
    canonical_v = np.array([1. if side == 0 else -1., 0., 0.])
    canonical_u = np.array([0., -1., 0.])
    canonical_basis = np.column_stack((canonical_u, canonical_v,
                                      np.cross(canonical_u, canonical_v)))
    transform = canonical_basis @ observed_basis.T
    return np.array([swing_quat(canonical_v, transform @ (points[b] - points[a]))
                     for a, b in SEGMENTS], dtype=np.float32)


def crop_box(keypoints, side):
    wrist, elbow = ((9, 7), (10, 8))[side]
    points = np.asarray(keypoints)
    if points.shape != (17, 3) or not np.isfinite(points[[wrist, elbow]]).all():
        return None
    if min(points[wrist, 2], points[elbow, 2]) < .3:
        return None
    forearm = points[wrist, :2] - points[elbow, :2]
    length = np.linalg.norm(forearm)
    if length < 8:
        return None
    size = float(np.clip(length * 1.6, 48, 512))
    center = points[wrist, :2] + .22 * forearm
    return np.r_[center - size / 2, size]


def accept_wrist(detected, keypoints, side, box):
    """Body proximity defines left/right; classifier labels cannot swap hands."""
    if not np.isfinite(detected).all():
        return False, 0.
    wrist, other = ((9, 10), (10, 9))[side]
    distance = float(np.linalg.norm(detected - keypoints[wrist, :2]))
    limit = box[2] * .24
    if distance > limit:
        return False, 0.
    if keypoints[other, 2] >= .3:
        other_distance = np.linalg.norm(detected - keypoints[other, :2])
        if other_distance + box[2] * .03 < distance:
            return False, 0.
    # This is a body-association proxy, not a calibrated landmark probability.
    score = float(np.clip(keypoints[wrist, 2], 0, 1) * (1 - .5 * distance / limit))
    return True, score


def palm_points_outward(pixel, keypoints, side):
    """Reject a hand hallucinated on a forearm pointing back toward the elbow.

    Edge-on palms have too little projected length for this extra test and are
    judged by wrist proximity only. Flexion up to roughly 105 degrees is allowed.
    """
    if not np.isfinite(pixel).all():
        return False
    wrist, elbow = ((9, 7), (10, 8))[side]
    palm = np.mean(pixel[[5, 9, 13, 17], :2], axis=0) - pixel[0, :2]
    forearm = keypoints[wrist, :2] - keypoints[elbow, :2]
    if np.linalg.norm(palm) < 4:
        return True
    return float(np.dot(unit(palm), unit(forearm))) >= -.25


def slerp(a, b, weight):
    b = b if np.dot(a, b) >= 0 else -b
    dot = float(np.clip(np.dot(a, b), -1, 1))
    if dot > .9995:
        value = (1 - weight) * a + weight * b
        return value / np.linalg.norm(value)
    angle = np.arccos(dot)
    return (np.sin((1 - weight) * angle) * a + np.sin(weight * angle) * b) / np.sin(angle)


def complete_fingers(quats, observed, times, max_gap_s=.167):
    """Interpolate only bounded short gaps; unknown long gaps stay identity."""
    result = np.array(quats, dtype=np.float32, copy=True)
    mask = np.asarray(observed, dtype=bool)
    valid = mask.copy()
    for joint in range(result.shape[1]):
        indices = np.flatnonzero(mask[:, joint])
        for left, right in zip(indices, indices[1:]):
            if np.dot(result[left, joint], result[right, joint]) < 0:
                result[right, joint] *= -1
            if right - left > 1 and times[right] - times[left] <= max_gap_s + 1e-7:
                for frame in range(left + 1, right):
                    result[frame, joint] = slerp(result[left, joint], result[right, joint],
                        (times[frame] - times[left]) / (times[right] - times[left]))
                    valid[frame, joint] = True
        # Symmetric, light smoothing has no one-frame playback delay. Never mix
        # across a long missing interval or mark smoothing as a new observation.
        before = result[:, joint].copy()
        for frame in range(1, len(result) - 1):
            if valid[frame - 1:frame + 2, joint].all():
                center = slerp(before[frame - 1], before[frame + 1], .5)
                result[frame, joint] = slerp(before[frame], center, .15)
    result[~valid] = (1, 0, 0, 0)
    return result, valid


@contextlib.contextmanager
def offline():
    import socket
    old = socket.create_connection, socket.socket.connect, socket.socket.connect_ex
    def denied(*args, **kwargs):
        raise PermissionError('手指计算仅使用本地模型。')
    try:
        socket.create_connection = socket.socket.connect = socket.socket.connect_ex = denied
        yield
    finally:
        socket.create_connection, socket.socket.connect, socket.socket.connect_ex = old


def hand_model_buffer(model):
    """Validate the same bytes handed to MediaPipe; native file I/O loses Unicode."""
    model = Path(model)
    if not model.is_file():
        raise ValueError('手指模型缺失或校验失败，请准备环境。')
    content = model.read_bytes()
    if hashlib.sha256(content).hexdigest() != HAND_MODEL_SHA256:
        raise ValueError('手指模型缺失或校验失败，请准备环境。')
    return content


def hand_landmarker_options(mp, content):
    return mp.tasks.vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_buffer=content,
            delegate=mp.tasks.BaseOptions.Delegate.CPU),
        running_mode=mp.tasks.vision.RunningMode.IMAGE, num_hands=1,
        min_hand_detection_confidence=.4, min_hand_presence_confidence=.4)


def run(job, directory):
    start = time.monotonic()
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    root = Path(job.get('runtime_root') or runtime_root())
    temp = root / 'tmp'
    temp.mkdir(parents=True, exist_ok=True)
    os.environ.update({'TMP': str(temp), 'TEMP': str(temp), 'CUDA_VISIBLE_DEVICES': '',
        'HF_HOME': str(root / 'download-cache/huggingface'), 'TORCH_HOME': str(root / 'models/torch'),
        'YOLO_CONFIG_DIR': str(root / 'models/ultralytics'), 'OMP_NUM_THREADS': '2'})
    model = Path(job.get('model') or model_path(root))
    model_content = hand_model_buffer(model)
    source = Path(job['video'])
    with np.load(job['keypoints'], allow_pickle=False) as data:
        keypoints = data['keypoints'].astype(np.float64)
        times = data['timestamps_s'].astype(np.float64)
    if (keypoints.ndim != 3 or keypoints.shape[1:] != (17, 3)
            or times.shape != (len(keypoints),) or not len(times)
            or not np.isfinite(times).all() or np.any(np.diff(times) <= 0)):
        raise ValueError('手指输入与身体帧数不一致。')
    frames = len(times)
    quats = np.zeros((frames, 30, 4), dtype=np.float32)
    quats[..., 0] = 1
    observed = np.zeros((frames, 30), dtype=bool)
    confidence = np.zeros((frames, 30), dtype=np.float32)
    boxes = np.zeros((frames, 2, 3), dtype=np.float32)
    landmarks = np.zeros((frames, 2, 21, 3), dtype=np.float32)
    rejected = {'missing_body_wrist': 0, 'no_hand': 0, 'body_mismatch': 0, 'degenerate': 0}
    mismatch = 0
    with offline():
        import cv2
        import mediapipe as mp
        if mp.__version__ != MEDIAPIPE_VERSION:
            raise ValueError('手指组件版本不匹配，请重新准备环境。')
        cv2.setNumThreads(2)
        options = hand_landmarker_options(mp, model_content)
        is_image = source.suffix.lower() in {'.jpg', '.jpeg', '.png', '.webp', '.bmp'}
        still = cv2.imdecode(np.fromfile(source, dtype=np.uint8), cv2.IMREAD_COLOR) if is_image else None
        cap = None if is_image else cv2.VideoCapture(str(source))
        if (is_image and (still is None or frames != 1)) or (not is_image and not cap.isOpened()):
            if cap is not None:
                cap.release()
            raise ValueError('手指素材无法读取。')
        fps = 30 if is_image else cap.get(cv2.CAP_PROP_FPS)
        if fps <= 0 or abs((times[-1] - times[0]) - (frames - 1) / fps) > .05:
            if cap is not None:
                cap.release()
            raise ValueError('手指时间戳与视频不同步。')
        try:
            with mp.tasks.vision.HandLandmarker.create_from_options(options) as detector:
                for frame in range(frames):
                    if any((directory / name).exists() for name in ('cancel', 'cancel.request')):
                        raise InterruptedError('已取消手指计算。')
                    ok, image = (True, still) if is_image else cap.read()
                    if not ok:
                        raise ValueError('手指视频帧数不足。')
                    for side in (0, 1):
                        box = crop_box(keypoints[frame], side)
                        if box is None:
                            rejected['missing_body_wrist'] += 1
                            continue
                        boxes[frame, side] = box
                        scale = 256 / box[2]
                        affine = np.array([[scale, 0, -box[0] * scale],
                                           [0, scale, -box[1] * scale]], dtype=np.float32)
                        crop = cv2.warpAffine(image, affine, (256, 256), flags=cv2.INTER_CUBIC,
                                              borderMode=cv2.BORDER_CONSTANT)
                        rgb = np.ascontiguousarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
                        detected = detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
                        if not detected.hand_landmarks:
                            rejected['no_hand'] += 1
                            continue
                        pixel = np.array([[p.x * box[2] + box[0], p.y * box[2] + box[1], p.z]
                                          for p in detected.hand_landmarks[0]], dtype=np.float32)
                        accepted, score = accept_wrist(pixel[0, :2], keypoints[frame], side, box)
                        if not accepted or not palm_points_outward(pixel, keypoints[frame], side):
                            rejected['body_mismatch'] += 1
                            continue
                        world = np.array([[p.x, p.y, p.z] for p in detected.hand_world_landmarks[0]])
                        try:
                            rotation = landmark_rotations(world, side)
                        except ValueError:
                            rejected['degenerate'] += 1
                            continue
                        span = slice(side * 15, (side + 1) * 15)
                        quats[frame, span] = rotation
                        observed[frame, span] = True
                        confidence[frame, span] = score
                        landmarks[frame, side] = pixel
                        expected = 'Left' if side == 0 else 'Right'
                        mismatch += int(detected.handedness[0][0].category_name != expected)
                    if frame % 15 == 0:
                        atomic_json(directory / 'progress.json', {'state': 'running', 'stage': 'fingers',
                            'progress': (frame + 1) / frames, 'message': f'手指 {frame + 1}/{frames}'})
        finally:
            if cap is not None:
                cap.release()
    quats, valid = complete_fingers(quats, observed, times)
    output = directory / 'fingers.npz'
    temporary = directory / 'fingers.partial.npz'
    np.savez_compressed(temporary, finger_relative_quat=quats, rotation_valid=valid,
        observed=observed, confidence_valid=observed, confidence=confidence, timestamps_s=times,
        image_landmarks=landmarks, crop_boxes=boxes)
    os.replace(temporary, output)
    counts = [int(observed[:, side * 15].sum()) for side in (0, 1)]
    filled = [int((valid[:, side * 15] & ~observed[:, side * 15]).sum()) for side in (0, 1)]
    report = {'ok': True, 'state': 'completed', 'output': str(output), 'sha256': file_hash(output),
        'algorithm': HAND_ALGORITHM, 'model': {'url': HAND_MODEL_URL, 'sha256': HAND_MODEL_SHA256},
        'mediapipe': MEDIAPIPE_VERSION, 'device': 'CPU', 'offline': True, 'frames': frames,
        'source_sha256': file_hash(source), 'keypoints_sha256': file_hash(job['keypoints']),
        'observed_frames_left_right': counts, 'observed_fraction_left_right': [v / frames for v in counts],
        'interpolated_frames_left_right': filled, 'rejected': rejected,
        'classifier_body_disagreement': mismatch, 'elapsed_s': time.monotonic() - start,
        'rotation': 'canonical_wxyz_wrist_relative_world_swing',
        'confidence_kind': 'body_wrist_proximity_proxy_not_calibrated_probability',
        'completion_policy': 'short_gap_then_relaxed', 'short_gap_max_s': .167,
        'unobserved': ['finger_axial_twist'],
        'palm_basis': 'u=indexMCP-pinkyMCP -> -Y; v=middleMCP-wrist -> left +X/right -X; n=u cross v'}
    atomic_json(directory / 'fingers.json', report)
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--job', required=True)
    args = parser.parse_args()
    path = Path(args.job)
    try:
        try:
            from .version_guard import validate_file
        except ImportError:
            from version_guard import validate_file
        validate_file(path)
        result = run(read_json(path, {}) or {}, path.parent)
    except Exception as exc:
        result = {'ok': False, 'state': 'cancelled' if isinstance(exc, InterruptedError) else 'failed',
                  'message': str(exc), 'traceback': traceback.format_exc()}
    atomic_json(path.parent / 'result.json', result)
    atomic_json(path.parent / 'progress.json', {'state': result['state'],
        'stage': 'fingers', 'progress': 1 if result['ok'] else None,
        'message': '手指完成' if result['ok'] else result['message']})
    if not result['ok']:
        print(result['traceback'], file=sys.stderr)
        raise SystemExit(1)


if __name__ == '__main__':
    main()
