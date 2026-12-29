"""Reproduce a measured, near-black exposure cut in the generated camera output."""

import math
from pathlib import Path

import numpy as np


def _linear_luma(value):
    value = value / 255.0
    return value / 12.92 if value <= 0.04045 else ((value + 0.055) / 1.055) ** 2.4


def stops(levels):
    """The first sample is the last frame of the confirmed preceding composition."""
    a = np.asarray(levels, dtype=float)
    if len(a) < 4 or a[0, 1] < 50 or a[1, 0] > 20 or a[1, 1] > 32:
        return []
    black = (a[1:, 0] <= 3) & (a[1:, 1] <= 6)
    if not np.any(black[:-1] & black[1:]):
        return []
    # A few bright pixels on a nearly black frame do not raise the exposure
    # of the whole frame. Both percentiles use the entire original image.
    luma = 0.85 * a[:, 0] + 0.15 * a[:, 1]
    reference = _linear_luma(luma[0])
    return [
        round(min(0.0, max(-14.0, math.log2(max(_linear_luma(v), 1e-8) / reference))), 4)
        for v in luma[1:]
    ]


def measure(source, first, end, cancel):
    import cv2

    capture = cv2.VideoCapture(str(source))
    try:
        if not capture.isOpened():
            return None
        capture.set(cv2.CAP_PROP_POS_FRAMES, first - 1)
        levels = []
        for _ in range(first - 1, end):
            cancel()
            ok, image = capture.read()
            if not ok:
                return None
            h, w = image.shape[:2]
            image = cv2.resize(image, (320, max(1, round(h * 320 / w))), interpolation=cv2.INTER_AREA)
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            levels.append(np.percentile(gray, (90, 99)).tolist())
        exposure = stops(levels)
        return {"stops": exposure, "luma_p90_p99": levels} if exposure else None
    finally:
        capture.release()


def _tile_level(image):
    import cv2

    thumb = cv2.resize(image, (64, 36), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(thumb, cv2.COLOR_BGR2GRAY) if thumb.ndim == 3 else thumb
    tiles = gray.reshape(4, 9, 8, 8).transpose(0, 2, 1, 3).reshape(32, 72)
    # A subtitle or watermark can be the brightest thing left when the lights go out.
    return float(np.median(np.percentile(tiles, 90, axis=1)))


def _blackout_stops(levels, fps):
    values = np.asarray(levels, dtype=float)
    result = np.zeros(len(values))
    reach = max(4, round(fps))
    edges = np.flatnonzero(np.diff(np.r_[False, values <= 5, False]))
    for first, end in edges.reshape(-1, 2):
        if not max(3, round(.08 * fps)) <= end - first <= reach:
            continue
        before = values[max(0, first - reach):first]
        after = values[end:end + reach]
        if np.sum(before >= 45) < 2 or np.sum(after >= 45) < 2:
            continue
        reference = min(np.percentile(before[before >= 45], 75), np.percentile(after[after >= 45], 75))
        while first > 0 and values[first - 1] <= min(18, .25 * reference):
            first -= 1
        while end < len(values) and values[end] <= min(18, .25 * reference):
            end += 1
        for i in range(first, end):
            stops_down = math.log2(max(_linear_luma(values[i]), 1e-8) / _linear_luma(reference))
            result[i] = min(result[i], max(-14, stops_down))
    return result


def attach_blackouts(data, cancel, context_shots=None):
    """Measure short, bracketed blackouts near dark shot thumbnails, retaining the actors."""
    import cv2

    source = data.get('source')
    shots = data.get('shots', [])
    fps = data.get('fps', 0)
    if not source or not shots or fps <= 0:
        return
    reach = max(4, round(fps))
    wanted = [(s['first'], s['end']) for s in shots] if context_shots else []
    scope = {s['first']: s for s in context_shots or []}
    scope.update((s['first'], s) for s in shots)
    windows = []
    for first, shot in sorted(scope.items()):
        end = shot['end']
        if end - first > reach:
            continue
        margin = 2 * reach
        if wanted and not any(a < end + margin and b > first - margin for a, b in wanted):
            continue
        thumb = shot.get('thumbnail')
        if not thumb or not Path(thumb).is_file():
            continue
        cancel()
        encoded = np.fromfile(thumb, dtype=np.uint8)
        image = cv2.imdecode(encoded, cv2.IMREAD_GRAYSCALE) if encoded.size else None
        if image is None or _tile_level(image) > 18:
            continue
        left, right = max(0, first - margin), min(data['frames'], end + margin)
        if windows and left <= windows[-1][1]:
            windows[-1] = (windows[-1][0], max(windows[-1][1], right))
        else:
            windows.append((left, right))
    if not windows:
        return
    capture = cv2.VideoCapture(str(source))
    try:
        envelopes = {}
        for left, right in windows:
            capture.set(cv2.CAP_PROP_POS_FRAMES, left)
            levels = []
            for _ in range(left, right):
                cancel()
                ok, image = capture.read()
                if not ok:
                    break
                levels.append(_tile_level(image))
            measured = _blackout_stops(levels, fps)
            for s in shots:
                a, b = max(left, s['first']), min(left + len(measured), s['end'])
                if a >= b or not np.any(measured[a-left:b-left]):
                    continue
                curve = envelopes.setdefault(s['first'], np.zeros(s['end'] - s['first']))
                curve[a-s['first']:b-s['first']] = measured[a-left:b-left]
        for s in shots:
            if s['first'] in envelopes:
                s['source_exposure'] = dict(stops=envelopes[s['first']].round(4).tolist(),
                                            method='measured_bracketed_blackout')
    finally:
        capture.release()


def install(scene, shot):
    """Use one editable NLA strip per cut, local to this previs scene."""
    import bpy

    tag = "octap_source_exposure_shot"
    animation = scene.animation_data
    if animation:
        for track in list(animation.nla_tracks):
            owned = [s for s in track.strips if s.action and s.action.get(tag) == str(shot["id"])]
            for strip in owned:
                track.strips.remove(strip)
            if owned and not track.strips:
                animation.nla_tracks.remove(track)
    values = shot.get("source_exposure", {}).get("stops", [])
    if len(values) != shot["end"] - shot["first"] or not values:
        return
    name = "原片曝光 · 镜头 " + str(shot["id"])
    action = bpy.data.actions.new(name)
    action[tag] = str(shot["id"])
    slot = action.slots.new(id_type="SCENE", name=scene.name)
    bag = action.layers.new(name).strips.new(type="KEYFRAME").channelbag(slot, ensure=True)
    curve = bag.fcurves.new("view_settings.exposure", index=0)
    # Guard keys return to normal at both borders. Nothing is extrapolated.
    for frame, value in enumerate((0.0, *values, 0.0)):
        point = curve.keyframe_points.insert(frame, value, options={"FAST"})
        point.interpolation = "LINEAR"
    curve.update()
    track = scene.animation_data_create().nla_tracks.new()
    track.name = name
    strip = track.strips.new(name, shot["first"], action)
    strip.action_slot = slot
    strip.blend_type = "ADD"
    strip.extrapolation = "NOTHING"
