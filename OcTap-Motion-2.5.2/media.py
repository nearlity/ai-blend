"""Local FFmpeg composition for source comparison and source audio."""
from pathlib import Path
import math
import os
import re
import subprocess
import json
import uuid


def tempo_filters(speed):
    if not math.isfinite(speed) or not .1 <= speed <= 4:
        raise ValueError('Invalid reference speed')
    if speed == 1.:
        return ''
    values = []
    while speed < .5:
        values.append('atempo=0.5'); speed /= .5
    while speed > 2:
        values.append('atempo=2'); speed /= 2
    values.append(f'atempo={speed:.12g}')
    return ','.join(values)


def _source_audio_filter(stream, tempo):
    filters = [f'[{stream}:a]asetpts=PTS-STARTPTS']
    if tempo:
        filters.append(tempo)
    filters.append('apad[audio]')
    return ','.join(filters)


def _encode_delivery(ffmpeg, command, destination, frames):
    """Publish the MP4 after complete decoding, leaving its name free on failure."""
    temporary = destination.with_name('.octap-' + uuid.uuid4().hex + '.mp4')
    try:
        encoded=subprocess.run(command+[str(temporary)], cwd=destination.parent,stderr=subprocess.PIPE,
                               creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        if encoded.returncode:
            detail=encoded.stderr.decode('utf-8',errors='replace').strip().splitlines()
            reason=' '.join(detail[-3:]) if detail else f'退出码 {encoded.returncode}'
            raise RuntimeError(f'FFmpeg 合成失败：{reason}')
        decoded = subprocess.run([str(ffmpeg), '-v', 'error', '-i', str(temporary), '-map', '0:v:0',
            '-progress', 'pipe:1', '-f', 'null', '-'], capture_output=True, text=True,
            creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0), check=True)
        counts = re.findall(r'^frame=(\d+)', decoded.stdout, flags=re.M)
        if not counts or int(counts[-1]) != frames:
            raise RuntimeError(f'对照视频帧数不足，请检查所选原片和渲染范围（需 {frames} 帧，解码得到 {counts[-1] if counts else 0} 帧）')
        # Win32 rename fails when the final name was taken while encoding.
        if os.name == 'nt':
            temporary.rename(destination)
        else:
            os.link(temporary, destination)
        return frames
    finally:
        temporary.unlink(missing_ok=True)


def compose_reference(ffmpeg, rendered, destination, reference, *, fps, frames, height,
                      start_seconds=0., speed=1., compare=False, audio=False, layout='HORIZONTAL'):
    """Re-time source to the Action; pad video tail only by one output frame.

    A reference with no audio stream yields a silent video when source
    audio is requested. Existing scene sound is retained when it is disabled.
    """
    destination = Path(destination)
    if destination.exists():
        raise FileExistsError('Output already exists: ' + str(destination))
    if not Path(reference).is_file() or fps <= 0 or frames <= 0 or start_seconds < 0:
        raise ValueError('Invalid source comparison settings')
    tempo = tempo_filters(speed)
    duration = frames / fps
    probe = subprocess.run([str(ffmpeg), '-hide_banner', '-i', str(reference)],
                           capture_output=True, text=True, encoding='utf-8', errors='replace',
                           creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
    has_audio = 'Audio:' in probe.stderr
    command = [str(ffmpeg), '-v', 'error', '-n', '-i', str(rendered),
               '-ss', str(start_seconds), '-i', str(reference)]
    filters, video_label = [], '0:v'
    large_comparison=False
    if compare:
        # Read the encoded dimensions so render borders and percentage scaling
        # are respected. Stream copy reads one packet without decoding a frame.
        header = subprocess.check_output([str(ffmpeg), '-v', 'error', '-i', str(rendered),
            '-map', '0:v:0', '-c:v', 'copy', '-frames:v', '1', '-f', 'framecrc', '-'],
            text=True, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        dimensions = re.search(r'^#dimensions 0:\s*(\d+)x(\d+)', header, flags=re.M)
        if not dimensions:
            raise ValueError('无法读取渲染视频尺寸')
        width, height = map(int, dimensions.groups())
        large_comparison=width*height>=3840*2160
        pixel_aspect = re.search(r'^#sar 0:\s*(\d+)/(\d+)', header, flags=re.M)
        if pixel_aspect:
            num, den = map(int, pixel_aspect.groups())
            if num and den:
                width = max(2, 2 * round(width * num / den / 2))
        if layout == 'HORIZONTAL':
            scale, stack = f'w=max(2,2*round({height}*dar/2)):h={height}', 'hstack'
        elif layout == 'VERTICAL':
            scale, stack = f'w={width}:h=max(2,2*round({width}/dar/2))', 'vstack'
        else:
            raise ValueError('未知原片对照布局')
        filters += [f'[1:v]setpts=(PTS-STARTPTS)/{speed:.12g},fps={fps:.12g},'
                    f"scale='{scale}',setsar=1,tpad=stop_mode=clone:stop_duration={1/fps:.12g}[ref]",
                    f'[0:v]scale={width}:{height},setsar=1[base]',
                    f'[ref][base]{stack}=inputs=2:shortest=1[video]']
        video_label = '[video]'
    if audio and has_audio:
        filters.append(_source_audio_filter(1, tempo))
    if filters:
        if large_comparison:
            command += ['-filter_complex_threads','2']
        command += ['-filter_complex', ';'.join(filters)]
    command += ['-map', video_label]
    if audio and has_audio:
        command += ['-map', '[audio]']
    elif not audio:
        command += ['-map', '0:a?']
    command += ['-frames:v', str(frames), '-t', str(duration), '-c:v', 'libx264',
                '-crf', '18', '-pix_fmt', 'yuv420p', '-c:a', 'aac']
    if large_comparison:
        command += ['-threads:v','4','-x264-params','rc-lookahead=12']
    _encode_delivery(ffmpeg,command,destination,frames)
    return {'comparison': bool(compare), 'layout': layout if compare else None, 'source_audio': bool(audio and has_audio),
            'reference': str(reference), 'start_seconds': start_seconds, 'speed': speed,
            'expected_frames': frames, 'expected_duration': duration}


def compose_review(ffmpeg, rendered, destination, reference, review_directory, *,
                   fps, frames, height, start_seconds=0., review_start_seconds=0.,
                   speed=1., audio=False):
    """Frame-aligned source/projection/keypoints/render 2x2, without GPU work.

    Review streams and their source are already trimmed to the inference clip.
    Their offset is therefore independent from the original file's audio offset.
    A source with insufficient frames fails before replacing the final output.
    """
    destination, review_directory = Path(destination), Path(review_directory)
    if destination.exists():
        raise FileExistsError('Output already exists: ' + str(destination))
    if (not all(math.isfinite(v) for v in (fps, height, start_seconds, review_start_seconds))
            or fps <= 0 or frames < 1 or height < 32 or start_seconds < 0 or review_start_seconds < 0):
        raise ValueError('Invalid review timing')
    tempo = tempo_filters(speed)
    doc = json.loads((review_directory / 'review.json').read_text(encoding='utf-8'))
    source = Path(doc['source_video'])
    if not source.is_absolute():
        source = (review_directory / source).resolve()
    projection, keypoints = [review_directory / doc[name] for name in ('projection', 'keypoints')]
    if not all(path.is_file() for path in (source, projection, keypoints, Path(rendered), Path(reference))):
        raise ValueError('Review source or evidence is missing')
    source_fps, source_frames = float(doc['fps']), int(doc['frames'])
    if source_fps <= 0 or source_frames <= 0:
        raise ValueError('Invalid review source timing')
    last_requested = review_start_seconds + (frames - 1) / fps * speed
    if last_requested > (source_frames - 1) / source_fps + 1e-5:
        raise ValueError('Review render extends beyond the recovered motion')
    width = max(32, round(height * doc['size'][0] / doc['size'][1] / 2) * 2)
    height = round(height / 2) * 2
    duration = frames / fps
    command = [str(ffmpeg), '-v', 'error', '-n', '-i', str(rendered)]
    is_image = source.suffix.lower() in {'.jpg', '.jpeg', '.png', '.webp', '.bmp'}
    if is_image:
        command += ['-loop', '1', '-framerate', str(source_fps), '-i', str(source)]
    else:
        command += ['-ss', str(review_start_seconds), '-i', str(source)]
    for path in (projection, keypoints):
        command += ['-ss', str(review_start_seconds), '-i', str(path)]
    has_audio = False
    if audio:
        probe = subprocess.run([str(ffmpeg), '-hide_banner', '-i', str(reference)],
            capture_output=True, text=True, encoding='utf-8', errors='replace',
            creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        has_audio = 'Audio:' in probe.stderr
        if has_audio:
            command += ['-ss', str(start_seconds), '-i', str(reference)]
    font = Path(os.environ.get('WINDIR', 'C:/Windows')) / 'Fonts/arial.ttf'
    font_clause = "fontfile='" + str(font).replace('\\', '/').replace(':', '\\:') + "':" if font.is_file() else ''
    labels = ('SOURCE', 'SMPL-X PROJECTION', '2D KEYPOINTS', 'CHARACTER')
    filters = []
    for index, (stream, label) in enumerate(zip((1, 2, 3, 0), labels)):
        timing = f'setpts=(PTS-STARTPTS)/{speed:.12g},' if stream else 'setpts=PTS-STARTPTS,'
        filters.append(f'[{stream}:v]{timing}fps={fps:.12g},'
            f'scale={width}:{height}:force_original_aspect_ratio=decrease,'
            f'pad={width}:{height}:(ow-iw)/2:(oh-ih)/2:color=0x161A22,setsar=1,'
            f'tpad=stop_mode=clone:stop_duration={1/fps:.12g},'
            f'drawbox=x=0:y=0:w=iw:h={max(24, round(height*.065))}:color=black@0.65:t=fill,'
            f'drawtext={font_clause}text={label}:fontcolor=white:fontsize={max(12, round(height*.035))}:'
            f'x=10:y=7[tile{index}]')
    filters += ['[tile0][tile1]hstack=inputs=2:shortest=1[top]',
                '[tile2][tile3]hstack=inputs=2:shortest=1[bottom]',
                '[top][bottom]vstack=inputs=2:shortest=1[video]']
    if has_audio:
        filters.append(_source_audio_filter(4, tempo))
    command += ['-filter_complex', ';'.join(filters), '-map', '[video]']
    if has_audio:
        command += ['-map', '[audio]']
    elif not audio:
        command += ['-map', '0:a?']
    destination.parent.mkdir(parents=True, exist_ok=True)
    command += ['-frames:v', str(frames), '-t', str(duration), '-c:v', 'libx264',
                '-crf', '18', '-pix_fmt', 'yuv420p', '-c:a', 'aac']
    decoded_frames = _encode_delivery(ffmpeg,command,destination,frames)
    return {'review': True, 'layout': [list(labels[:2]), list(labels[2:])],
            'width': width * 2, 'height': height * 2, 'source_audio': has_audio,
            'reference': str(reference), 'review_directory': str(review_directory),
            'start_seconds': start_seconds, 'review_start_seconds': review_start_seconds,
            'speed': speed, 'expected_frames': frames, 'decoded_frames': decoded_frames,
            'expected_duration': duration, 'projection': doc.get('definition', 'recovered skeleton projection')}
