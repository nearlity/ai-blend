"""Source panel cropping shared by the Blender picker and the assistant CLI."""
import json
import os
from pathlib import Path
import shutil


def ffmpeg(home):
    config = Path(home) / 'runtime-config.json'
    if config.is_file():
        runtime = Path(json.loads(config.read_text('utf-8-sig'))['root']) / 'runtime'
        for folder in (runtime / 'Scripts', runtime):
            bundled = next((folder / 'Lib/site-packages/imageio_ffmpeg/binaries').glob('ffmpeg-*.exe'), None)
            if bundled:
                return str(bundled)
    binary = shutil.which('ffmpeg')
    if not binary:
        raise ValueError('未找到视频解码器，请安装本地视频资源')
    return binary


def crop_filter(region, rect=()):
    halves = {
        'TOP': 'trunc(iw/2)*2:trunc(ih/4)*2:0:0',
        'BOTTOM': 'trunc(iw/2)*2:trunc(ih/4)*2:0:ih-oh',
        'LEFT': 'trunc(iw/4)*2:trunc(ih/2)*2:0:0',
        'RIGHT': 'trunc(iw/4)*2:trunc(ih/2)*2:iw-ow:0',
    }
    if region in halves:
        return 'crop=' + halves[region]
    if region != 'RECT' or len(rect) != 4 or any(type(v) != int or v < 0 or v % 2 for v in rect):
        raise ValueError('X、Y、宽、高均须为非负偶数像素')
    x, y, width, height = rect
    if not width or not height:
        raise ValueError('裁切宽高需要大于零')
    # The crop filter would otherwise silently clamp an out-of-range rectangle.
    return f"crop=w='if(gte(iw,{x+width})*gte(ih,{y+height}),{width},0)':h={height}:x={x}:y={y}"


def command(home, source, output, region, rect=()):
    crop = crop_filter(region, rect)
    return [ffmpeg(home), '-nostdin', '-v', 'error', '-i', str(source),
            '-map', '0:v:0', '-map', '0:a:0?', '-vf', crop, '-vsync', '0',
            '-enc_time_base:v', '-1', '-c:v', 'libx264', '-qp', '0',
            '-preset', 'veryfast', '-threads', '2', '-c:a', 'aac', str(output)]


def publish(partial, target):
    # Never replace the source or a destination created during the encode.
    if os.name == 'nt':
        partial.rename(target)
    else:
        os.link(partial, target)

def detect_panel(source):
    """Return an even rectangle only for a repeated split with a smoother rendered side."""
    import cv2
    import numpy as np
    cap = cv2.VideoCapture(str(source))
    if hasattr(cv2,'CAP_PROP_ORIENTATION_AUTO'):
        cap.set(cv2.CAP_PROP_ORIENTATION_AUTO,1)
    votes = []
    footers = []
    try:
        count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if count < 7:
            return None
        for fraction in np.linspace(.08, .92, 7):
            cap.set(cv2.CAP_PROP_POS_FRAMES, round((count - 1) * fraction))
            ok, frame = cap.read()
            if not ok:
                return None
            height, width = frame.shape[:2]
            sample_votes = []
            for axis, view in enumerate((frame, frame.swapaxes(0, 1))):
                img = cv2.resize(view, (320, 132), interpolation=cv2.INTER_AREA).astype('float32')
                edges = np.abs(np.diff(img, axis=1)).mean(axis=(0, 2))
                if edges[159] < max(16, 2.8 * np.percentile(edges[130:189], 85)):
                    continue
                textures = []
                for half in (img[8:117, 5:155], img[8:117, 165:315]):
                    lap = cv2.Laplacian(half.mean(axis=2), cv2.CV_32F)
                    textures.append(np.mean(np.abs(lap) > 8))
                if max(textures) > .12 and abs(textures[0] - textures[1]) > .025:
                    sample_votes.append((axis, int(textures[1] > textures[0])))
            votes.append(sample_votes[0] if len(sample_votes) == 1 else None)
            # A shared flat label strip at the bottom occurs in comparison exports.
            rows = frame[height * 4 // 5:, ::4].astype('float32')
            tone = np.median(rows[-1], axis=0)
            flat = (np.abs(rows - tone).max(axis=2) < 8).mean(axis=1) > .8
            footers.append(int(np.logical_and.accumulate(flat[::-1]).sum()))
    finally:
        cap.release()
    for orientation in ((0, 0), (0, 1), (1, 0), (1, 1)):
        if votes.count(orientation) < 6:
            continue
        axis, side = orientation
        footer = min(footers)
        content_height = height - footer if 2 <= footer < height // 6 and max(footers)-footer <= 3 else height
        w = (width // (2 if axis == 0 else 1)) // 2 * 2
        # Vertical comparison exports commonly overlay a footer on the lower panel.
        h = (height // 2 if axis else content_height) // 2 * 2
        x = width // 2 if side and not axis else 0
        y = height // 2 if side and axis else 0
        if y:
            h = min(h, (content_height - y) // 2 * 2)
        return (x // 2 * 2, y // 2 * 2, w, h)
    return None


def _display_rotation(source):
    """Rotation advertised by the video container, never guessed from pose."""
    import cv2
    if not hasattr(cv2,'CAP_PROP_ORIENTATION_META'):
        return 0
    cap = cv2.VideoCapture(str(source))
    try:
        degrees=cap.get(cv2.CAP_PROP_ORIENTATION_META)
        return int(degrees)%360 if degrees in (-270,-180,-90,90,180,270) else 0
    finally:
        cap.release()


def recognition_source(job, folder, cancel):
    source = Path(job['input'])
    if job.get('shot_manifest'):
        return source
    if __package__:
        from .storage import data_root, read_json, atomic_json, file_hash
    else:
        from storage import data_root, read_json, atomic_json, file_hash
    import subprocess
    record = folder / 'source-plate.json'
    target = folder / 'recognition-input.mp4'
    prior = read_json(record, {})
    if (prior.get('original') == str(source) and target.is_file()
            and prior.get('original_sha256') == file_hash(source)):
        return target
    cancel()
    rotation = _display_rotation(source)
    rect = detect_panel(source) if job.get('auto_source_plate') else None
    if rect is None and not rotation:
        return source
    digest = file_hash(source)
    partial = folder / 'recognition-input.partial.mp4'
    if rect:
        cmd = command(data_root(), source, partial, 'RECT', rect)
    else:
        # FFmpeg resolves the display matrix on decode. Give all customers
        # of the plate identical upright pixels and preserve individual PTS.
        cmd = [ffmpeg(data_root()), '-nostdin', '-v', 'error', '-i', str(source),
               '-map','0:v:0','-map','0:a:0?','-fps_mode','passthrough','-enc_time_base:v','-1',
               '-c:v','libx264','-bf','0','-crf','10','-preset','veryfast','-threads','2',
               '-c:a','aac',str(partial)]
    cmd.insert(1, '-y')
    with subprocess.Popen(cmd) as proc:
        try:
            while proc.poll() is None:
                cancel()
                try:
                    proc.wait(timeout=.2)
                except subprocess.TimeoutExpired:
                    pass
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
    if proc.returncode:
        raise ValueError('提取视频画面失败')
    if _display_rotation(partial) or file_hash(source)!=digest:
        raise ValueError('视频方向未正确转换或原片已更改')
    partial.replace(target)
    atomic_json(record, dict(original=str(source), effective=str(target), rect=rect,
                             original_sha256=digest, display_rotation=rotation))
    return target

