"""Relate detector samples to actual source exposures, including older saved takes."""
from functools import lru_cache
from fractions import Fraction
from pathlib import Path
import subprocess

import numpy as np


def _thumbnails(executable, source, limit):
    command = [executable, '-v', 'error', '-threads', '1', '-i', source, '-map', '0:v:0',
               '-an', '-vf', 'scale=64:36:flags=area,format=gray', '-fps_mode', 'passthrough',
               '-frames:v', str(limit), '-threads', '1', '-f', 'rawvideo', 'pipe:1']
    result = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                            timeout=10, check=True, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
    return np.frombuffer(result.stdout, np.uint8).reshape(-1, 36*64).astype(np.int16)


@lru_cache(maxsize=12)
def _same_cfr(files, stamps, hashes, samples, rate, executable):
    # The old pipeline encoded one H.264 packet per exposure. Check PTS in
    # presentation order, including B-frames, without decoding a long shot.
    from .storage import file_hash
    for path, digest in zip(files, hashes):
        if file_hash(path)!=digest:
            return False
        command = [executable, '-v', 'error', '-copyts', '-i', path, '-map', '0:v:0',
                   '-an', '-c:v', 'copy', '-frames:v', str(samples+1), '-avoid_negative_ts',
                   'disabled', '-f', 'framecrc', 'pipe:1']
        output = subprocess.check_output(command, timeout=8, stderr=subprocess.DEVNULL,
                                         creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        lines = output.decode('ascii').splitlines()
        if '#codec_id 0: h264' not in lines:
            return False
        scale = next((line.split()[-1] for line in lines if line.startswith('#tb 0:')), None)
        if scale is None:
            return False
        pts = sorted(int(line.split(',')[2]) for line in lines if line and not line.startswith('#'))
        if len(pts)!=samples or not np.allclose(np.array(pts)*float(Fraction(scale)), np.arange(samples)/rate,
                                                rtol=0, atol=.00002):
            return False
    return True


@lru_cache(maxsize=8)
def _legacy(source, prepared, stamps, count, samples, start, fps, rate, executable):
    # Compare the two existing clips once per file revision. Identical or
    # near-identical neighbouring exposures cannot identify a unique frame.
    original = _thumbnails(executable, source, count)
    detector = _thumbnails(executable, prepared, samples)
    mapping = np.full(samples, -1, dtype=int)
    radius = max(3, int(np.ceil(fps/rate))*2)
    for j, image in enumerate(detector):
        center = round((start+j/rate)*fps)
        a, b = max(0, center-radius), min(len(original), center+radius+1)
        if b-a < 2:
            continue
        errors = np.abs(original[a:b]-image).mean(axis=1)
        best, other = np.argsort(errors)[:2]
        if errors[best] <= 4 and errors[other]-errors[best] > max(.30, .5*errors[best]):
            mapping[j] = a+int(best)
    known = np.flatnonzero(mapping>=0)
    values = mapping[known]
    inconsistent = ((values < np.maximum.accumulate(values))
                    | (values > np.minimum.accumulate(values[::-1])[::-1]))
    mapping[known[inconsistent]] = -1
    return mapping, 'matched_source_pixels'


def source_samples(people, count, fps, source_offset=0, *, verify_legacy=True):
    """Return detector-index -> zero-based shot exposure; -1 is unverified."""
    samples = int(people.get('frames', max((r['end'] for t in people.get('tracks', [])
                                            for r in t['runs']), default=0)))
    recorded = people.get('decoded_source_frames')
    if (isinstance(recorded, list) and len(recorded)==samples
            and all(type(v) is int and -1<=v<2**31 for v in recorded)):
        values = np.asarray(recorded, dtype=int)
        values = np.where(values>=0, values-source_offset, -1)
        return values, 'encoder_input_index'
    unknown = np.full(samples, -1, dtype=int)
    # Avoid decoding a feature-length plate or reading an entire recording on
    # every scene inquiry. Imported legacy shots can explicitly lack timing.
    start = float(people.get('start_seconds', 0.))
    limit = source_offset+count
    try:
        paths = [Path(people[k]) for k in ('source','prepared')]
        stamps = tuple((p.stat().st_size, p.stat().st_mtime_ns) for p in paths)
        if paths[0].resolve()==paths[1].resolve() and not start:
            return np.arange(samples)-source_offset, 'same_source_file'
        if not verify_legacy:
            return unknown, 'unavailable'
        from .source_plate import ffmpeg
        from .storage import data_root
        executable = ffmpeg(data_root())
        hashes = (people.get('source_sha256'), people.get('prepared_sha256'))
        if (not start and not source_offset and samples==count and 0<samples<=3600 and fps==people['fps']
                and all(hashes) and sum(size for size,_ in stamps)<=128*1024**2
                and _same_cfr(tuple(map(str,paths)), stamps, hashes, samples, fps, executable)):
            return np.arange(samples), 'verified_original_and_prepared_pts'
        if not 0 < limit <= 180 or not 0 < samples <= 240:
            return unknown, 'unavailable'
        values, method = _legacy(str(paths[0]), str(paths[1]), stamps, limit, samples,
                                 start, fps, float(people['fps']), executable)
        return np.where(values>=0, values-source_offset, -1), method
    except (KeyError, OSError, ValueError, subprocess.SubprocessError):
        return unknown, 'unavailable'


def frame_boxes(people, exposure_map, tracks, frames, first):
    width, height = people.get('width', 0), people.get('height', 0)
    result = [dict(frame=f, tracks=[]) for f in frames]
    if min(width, height)<=0:
        return result
    scale = np.array([width, height, width, height], dtype=float)
    actors = {t['source_track']: t['actor_ids'] for t in tracks}
    for row in result:
        indices = np.flatnonzero(exposure_map==row['frame']-first)
        for track in people['tracks']:
            samples = []
            for run in track['runs']:
                flags = run.get('observed')
                if flags is None:
                    continue
                for i in indices[(run['first']<=indices) & (indices<run['end'])]:
                    local = i-run['first']
                    if not flags[local]:
                        continue
                    box = np.asarray(run['boxes'][local], dtype=float)
                    if (box.shape!=(4,) or not np.isfinite(box).all() or (box<0).any()
                            or (box>scale).any() or (box[2:]<=box[:2]).any()):
                        continue
                    samples.append(dict(detector_frame=int(i)+1, box=(box/scale).round(7).tolist()))
            if samples:
                key = str(track['id'])
                row['tracks'].append(dict(source_track=key, actor_ids=actors[key], samples=samples))
    return result
