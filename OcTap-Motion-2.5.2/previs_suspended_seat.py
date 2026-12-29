"""Infer a suspended seat from measured wrists, cropped feet and hanging lines.

The same stock actor persists through a pan. A second seat can only be
established by a separate rim and suspension during an observed edge exit.
All image analysis runs in the worker, not in the Blender assembly.
"""
import math
from pathlib import Path
import re

import numpy as np


def _eligible(data, shot, info):
    stage = shot.get('stage_roles') or {}
    actors = shot.get('actors') or ()
    roles = stage.get('actors') or ()
    if (len(actors) != 1 or len(roles) != 1 or stage.get('kind') != 'unknown'
            or data.get('motion_profile') != 'SIMPLIFIED' or data.get('block_model') != 'REFERENCE'
            or not data.get('include_blockout') or data.get('held_prop_mode') != 'AUTO'
            or any(data.get('cast_signature') or ()) or not data.get('source')
            or any(shot.get(k) for k in ('vehicle_view', 'held_props', 'tabletop', 'hand_detail', 'detail_proxy'))
            or shot['end']-shot['first'] < max(12, data['fps'])):
        return False
    layouts = [info.get('layout') or {}, (info.get('video_check') or {}).get('layout') or {}]
    labels = [str(x) for layout in layouts for x in layout.get('landmarks', ())]
    labels.extend(str(item.get('description', '')) for item in info.get('entities', ()))
    words = ' '.join(labels).lower()
    # Verbs like "swinging a bat" cannot select the seated fixture.
    fixture = re.search(r'\b(swings?|swingset|hanging (chair|seat)|suspended (chair|seat))\b|秋千|吊椅', words)
    bodies = list(info.get('subjects') or ())
    bodies.extend(p for row in info.get('temporal_observations', ()) for p in row.get('people', ()))
    seated = any(p.get('posture') in ('seated', 'sitting') for p in bodies)
    return bool(fixture and seated)


def _filter(values, width):
    """Interpolate only a feature curve; visibility is tracked separately."""
    values = np.asarray(values, float)
    good = np.flatnonzero(np.isfinite(values))
    if not len(good):
        return np.zeros(len(values))
    dense = np.interp(np.arange(len(values)), good, values[good])
    radius = max(1, round(width*2.6))
    kernel = np.exp(-.5*(np.arange(-radius, radius+1)/max(.5, width))**2)
    return np.convolve(np.pad(dense, radius, mode='edge'), kernel/kernel.sum(), 'valid')


def _spans(mask):
    ends = np.diff(np.r_[0, mask, 0])
    return list(zip(np.flatnonzero(ends == 1), np.flatnonzero(ends == -1)))


def _depth(folder, points, reliable, span, w, h):
    path = folder/'da3-raw.npz'
    hits, focal = [], []
    if path.is_file():
        with np.load(path, allow_pickle=False) as z:
            if not all(k in z for k in ('indices', 'depth', 'intrinsics')):
                return hits, w
            for t, depth, intr in zip(z['indices'], z['depth'], z['intrinsics']):
                i = int(t)
                if not (0 <= i < len(points) and reliable[i]):
                    continue
                dh, dw = depth.shape
                x, y = np.rint(points[i]*(dw/w, dh/h)).astype(int)
                a = depth[max(0,y-5):y+6, max(0,x-5):x+6]
                a = a[(a > 0) & np.isfinite(a)]
                if len(a):
                    hits.append((i, float(np.median(a)), float(span[i])))
                    focal.append(float(intr[0, 0])*w/dw)
    if len(hits) < 4:
        return [], w
    z = np.array(hits)
    # Unregistered monocular depth can only be used as a relative prior.
    if np.std(z[:, 1]) < .001 or np.std(z[:, 2]) < 1. or np.corrcoef(z[:, 1], 1./z[:, 2])[0, 1] < .64:
        return [], w
    return hits, float(np.clip(np.median(focal), w*.83, w*1.55))


def _lines(im):
    import cv2
    gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    dark = cv2.morphologyEx((gray < 65).astype('uint8'), cv2.MORPH_CLOSE, np.ones((3, 3), 'uint8'))
    lines = cv2.HoughLinesP(cv2.Canny(dark, 0, 1), 1, np.pi/180, 25, minLineLength=50, maxLineGap=10)
    result = []
    if lines is not None:
        for x, y, u, v in lines[:, 0].astype(float):
            if abs(v-y) < 45 or abs(x-u) > .65*abs(v-y):
                continue
            slope = (x-u)/(v-y)
            result.append((x+y*slope, slope, min(y, v), max(y, v)))
    return result


def _edges_at(lines, x, y, width):
    """Test both suspension sockets above the wrist line."""
    out = []
    for base, slope, top, bottom in lines:
        if bottom < y-.95*width or top > y-.22*width or bottom > y+.54*width:
            continue
        delta = (base-slope*y-x)/width
        if .73 < abs(delta) < 1.72:
            out.append((1 if delta > 0 else -1, float(delta), float(slope)))
    return out


def _fixtures(im, lines, direction):
    """Find a ground post and a second arc, distinct from a straight chain."""
    import cv2
    h, w = im.shape[:2]
    hue, sat, value = cv2.split(cv2.cvtColor(im, cv2.COLOR_BGR2HSV))
    def regions(mask):
        mask = cv2.morphologyEx(mask.astype('uint8'), cv2.MORPH_CLOSE, np.ones((3,3), 'uint8'))
        return cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
    post = None
    for c in regions((sat > 162) & (value > 42) & (value < 176)):
        x, y, a, b = cv2.boundingRect(c)
        r, t = sorted(cv2.minAreaRect(c)[1])
        if y < .04*h and .26*h < b < .89*h and 3.7*r < t < 13*r and r > .025*w:
            post = (float(np.median(c[c[:,0,1] > y+.89*b,0,0])), float(y+b))
            break
    if not direction:
        return post, None
    # The cross-section at the top of a second rim must be wide, coloured,
    # and supported by a hanging line. Exclude the opposite edge of the pan.
    vivid = (sat > 99) & (value > 37) & (value < 186)
    reference = hue[int(h*.61):][sat[int(h*.61):] > 28]
    if not len(reference):
        return post, None
    tone = np.bincount(reference, minlength=180).argmax()
    vivid &= abs((hue.astype('int16')-tone+90) % 180-90) > 29
    for c in sorted(regions(vivid), key=cv2.contourArea, reverse=True):
        x, y, a, b = cv2.boundingRect(c)
        if (y < .5*h or a < .105*w or a > .56*w or a < 1.24*b
                or (x+.5*a-.5*w)*direction < .04*w or cv2.contourArea(c) < .0018*w*h):
            continue
        edge = x if direction > 0 else x+a
        slopes = [s for base, s, top, bottom in lines if top < y-.22*h
                  and bottom > y-.6*h and abs(base-s*y-edge) < .085*w]
        if slopes:
            return post, (float(edge), float(y), float(a), float(np.median(slopes)))
    return post, None


def _pan(visible, boxes, width, fps):
    # Two missing observations alone cannot prove a camera pan. There must
    # be a matching side crop on departure and on re-entry.
    for start, stop in sorted(_spans(~visible), key=lambda p: p[0]-p[1]):
        if start < 2 or stop >= len(visible)-1 or stop-start < .35*fps:
            continue
        b = boxes[[start-1, stop]]
        if np.all(b[:, 2] < .27*width):
            return int(start), int(stop), 1
        if np.all(b[:, 0] > .73*width):
            return int(start), int(stop), -1
    return None


def _scan(data, shot, wrist, span, ok, gap, cancel):
    import cv2
    cap = cv2.VideoCapture(str(data['source']))
    h, w, fps = data['height'], data['width'], data['fps']
    factor = 256./h
    fixtures, posts, sides = [], [], []
    try:
        if not cap.isOpened() or (shot['first'] and not cap.set(cv2.CAP_PROP_POS_FRAMES, shot['first'])):
            return
        for i in range(len(wrist)):
            if not i % 8:
                cancel()
            got, im = cap.read()
            if not got:
                return
            if im.shape[0] != 256:
                im = cv2.resize(im, (round(w*factor), 256), interpolation=cv2.INTER_AREA)
            lines = _lines(im)
            if ok[i]:
                edges = _edges_at(lines, *wrist[i]*factor, span[i]*factor)
                if edges:
                    sides.append((i, edges))
            pan = gap and gap[0]-fps*.65 < i < gap[1]+fps*.65
            post, arc = _fixtures(im, lines, gap[2] if pan else 0)
            if post and not pan:
                posts.append((i, post[0]/factor, post[1]/factor))
            if arc:
                fixtures.append((i, arc[0]/factor, arc[1]/factor, arc[2]/factor, arc[3]))
    finally:
        cap.release()
    return sides, posts, fixtures


def _scale(body, boxes, h, fps):
    shoulders = np.linalg.norm(body[:, 5, :2]-body[:, 6, :2], axis=1)
    width = abs(body[:, 9, 0]-body[:, 10, 0])
    seen = ((body[:, 9:11, 2].min(1) > .58) & (width > .075*h)
            & (body[:, 9:11, 1].mean(1) > .06*h) & (shoulders > .06*h)
            & (abs(body[:, 9, 1]-body[:, 10, 1]) < .54*width))
    if np.count_nonzero(seen) < max(.26*len(body), fps*.6):
        return
    span = _filter(np.where(seen, width*.70+shoulders*.30, np.nan), .066*fps)
    if np.percentile(span[seen], 90) < 1.28*np.percentile(span[seen], 10):
        return
    return span, seen


def _arc(depth, reliable, gap, fps):
    """Estimate the pendulum along the view direction from relative scale.

    Across an observed pan continue only the periodic seat motion. The
    secondary seat independently determines the camera during that interval.
    """
    q = np.percentile(depth[reliable], [6, 94])
    offset = np.mean(q)
    travel = _filter(np.clip(depth-offset, -1.28, 1.28), .078*fps)
    if gap:
        a, b, _ = gap
        t = np.arange(len(depth))/fps
        best = None
        for hz in np.linspace(.22, .92, 100):
            wave = np.c_[np.sin(t*2*np.pi*hz), np.cos(t*2*np.pi*hz), np.ones(len(t))]
            coeff = np.linalg.lstsq(wave[reliable], travel[reliable], rcond=None)[0]
            fit = wave@coeff
            err = np.mean((fit[reliable]-travel[reliable])**2)
            if best is None or err < best[0]:
                best = err, fit
        # At a lateral crop, two wrists clamped to the same edge would
        # artificially increase range. Blend in before the first lost wrist.
        weight = np.clip((np.minimum(t-t[a], t[b]-t)+.52)/.51, 0., 1.)
        weight *= weight*(3.-2.*weight)
        travel += (best[1]-travel)*weight
    return travel.clip(-1.28, 1.28)


def _motion(data, shot, folder, body, boxes, cancel):
    w, h, fps = data['width'], data['height'], data['fps']
    n = len(body)
    wrist = body[:, 9:11, :2].mean(1)
    visible = body[:, :, 2].max(1) > .50
    gap = _pan(visible, boxes, w, fps)
    scale = _scale(body, boxes, h, fps)
    if scale is None:
        return
    span, good = scale
    scanned = _scan(data, shot, wrist, span, good, gap, cancel)
    if scanned is None:
        return
    lines, posts, fixtures = scanned
    if len(lines) < max(6, .10*np.sum(good)):
        return
    if gap and sum(gap[0] <= row[0] < gap[1] for row in fixtures) < max(5, .2*(gap[1]-gap[0])):
        return
    depth, focal = _depth(folder, wrist, good, span, w, h)
    dist = focal*.358/span
    if depth:
        ts, zs, widths = np.array(depth).T
        prior = zs*np.median(focal*.358/(zs*widths))
        error = prior-dist[ts.astype(int)]
        dist += .24*np.interp(np.arange(n), ts, error).clip(-.28, .28)
    dist = dist.clip(1.05, 4.8)
    if gap:
        a, b, _ = gap
        reliable = good & (wrist[:, 0] > .15*w) & (wrist[:, 0] < .85*w)
        if reliable.sum() < .18*n:
            return
        travel = _arc(dist, reliable, gap, fps)
        centre = np.mean(np.percentile(dist[reliable], [6, 94]))
        pad = np.clip((np.minimum(np.arange(n)-a, b-np.arange(n))+.52*fps)/(.4*fps), 0., 1.)
        dist += (centre+travel-dist)*pad
    else:
        travel = _arc(dist, good, gap, fps)
    x = _filter(np.where(good, wrist[:, 0], np.nan), .05*fps)
    y = _filter(np.where(good, wrist[:, 1], np.nan), .05*fps)
    # If the head and wrists are above the crop, anchor the framing to the
    # shoes instead. Use the bottom edge only when it is not clipped.
    legs = visible & (boxes[:, 1] < .04*h) & (boxes[:, 3] < .65*h)
    foot_mix = _filter(np.clip((.65*h-boxes[:, 3])/(.29*h), 0., 1.)*legs, .046*fps)
    sole = _filter(np.where(legs, boxes[:, 3], np.nan), .044*fps)
    foot_x = _filter(np.where(legs, body[:, 15:17, 0].mean(1), np.nan), .067*fps)
    shoulder = body[:, 5:7, :2].mean(1)
    face = good & (body[:, 0, 2] > .57) & (body[:, 0, 1] > .035*h)
    yaw = _filter(np.where(face, (body[:, 0, 0]-shoulder[:, 0])/span, np.nan), .086*fps)
    nod = _filter(np.where(face, (shoulder[:, 1]-body[:, 0, 1])/span, np.nan), .092*fps)
    ankles = body[:, 15:17]
    feet = ((ankles[:, :, 2].min(1) > .52) & (ankles[:, :, 1].max(1) < .94*h))
    lift = _filter(np.where(feet, (ankles[:, 0, 1]-ankles[:, 1, 1])/span, 0.), .11*fps)
    blend = np.zeros(n)
    empty = np.zeros((n, 4))
    if gap:
        a, b, sign = gap
        indices = np.arange(n)
        ts, left, upper, width, slope = np.array(fixtures).T
        full = float(np.median(width[(ts >= a) & (ts < b)]))
        if full < .17*w:
            return
        for j, val in enumerate([left+sign*full*.5, upper+full*.205, width, slope]):
            empty[:, j] = _filter(np.interp(indices, ts, val), fps*.085)
        # Ignore wrist estimates clamped to the same boundary. Extrapolate
        # the actor only over the shoulders of the empty-seat camera move.
        for index, step in [(a, -1), (b, 1)]:
            around = [i for i in range(index, index+step*round(fps*.65), step)
                      if 0 <= i < n and good[i] and min(x[i], w-x[i]) > .10*w]
            if not around:
                return
            edge = around[0]
            x[edge:index-step: -step] = np.linspace(x[edge], -.10*w if sign > 0 else 1.10*w, abs(index-edge)+1)
        x[a:b] = -.10*w if sign > 0 else 1.10*w
        # Continue the incoming vertical bearing briefly through a side crop.
        before = max(0, a-round(fps*.22))
        speed = (y[before]-y[max(0, before-3)])/3
        delta_y = float(np.clip(speed*fps*.17, -.18*h, .18*h))
        y += delta_y*np.exp(-.5*((indices-a)/(.14*fps))**2)
        blend = np.clip(np.minimum(indices-a+.22*fps, b-indices+.22*fps)/(.50*fps), 0., 1.)
        blend = blend*blend*(3.-2.*blend)
    anchors = []
    valid_posts = np.full((n, 2), np.nan)
    for i, u, v in posts:
        if abs(u-x[i]) > .19*w:
            valid_posts[i] = (u, v)
    for i in range(n):
        stamp = shot['first']+1+i
        row = dict(frame=stamp, wrist=[round(x[i], 2), round(y[i], 2)], depth=round(dist[i], 4),
                   travel=round(travel[i], 4), feet=[round(foot_x[i], 1), round(sole[i], 1), round(foot_mix[i], 4)],
                   head=[round(float(np.clip(yaw[i]*170., -75., 75.)), 2),
                         round(float(np.clip(38.-nod[i]*72., 0., 38.)), 2)],
                   leg=round(float(np.clip(lift[i]*.52, -.22, .22)), 4), pan=round(float(blend[i]), 4))
        if np.isfinite(valid_posts[i]).all():
            row['post'] = valid_posts[i].round(2).tolist()
        if gap:
            row['empty'] = empty[i].round(3).tolist()
        anchors.append(row)
    review = {0, n-1, int(np.argmin(dist)), int(np.argmax(dist))}
    for a, b in _spans(legs):
        review.add(int((a+b)//2))
    if gap:
        a, b, sign = gap
        review.update([a-1, a, (a+b)//2, b, b+1])
    return dict(schema=1, actor=str(shot['actors'][0]['id']), segment=0, anchors=anchors,
                review_frames=sorted(shot['first']+1+i for i in review),
                focal=focal, direction=gap[2] if gap else 0,
                empty_width=full if gap else 0.,
                evidence=dict(wrists=int(np.sum(good)), lines=len(lines), posts=len(posts), depth=len(depth),
                              second_rim=len(fixtures), crop=int(np.sum(legs)),
                              pan=[shot['first']+gap[0]+1, shot['first']+gap[1]] if gap else []))


def prepare(data, shot, info, cancel):
    if not _eligible(data, shot, info or {}):
        return False
    if __package__:
        from .previs_frame_continuity import _observations
    else:
        from previs_frame_continuity import _observations
    actor = {k:v for k,v in shot['actors'][0].items() if k != 'presence'}
    if not actor.get('data'):
        return False
    folder = Path(actor['data']).parent.parent
    observed = _observations(folder, [actor], shot['end']-shot['first'], data['fps'])
    if not observed:
        return False
    result = _motion(data, shot, folder, observed[0]['body'], observed[0]['boxes'], cancel)
    if not result:
        return False
    result['fence'] = any(re.search(r'\bfence\b|围栏|栅栏', str(v).lower())
                          for v in (info.get('layout') or {}).get('landmarks', ()))
    shot['suspended_seat'] = result
    return True


def install(scene, shot, actors, cam, w, h, fps):
    from . import previs_suspended_seat_scene
    return previs_suspended_seat_scene.install(scene, shot, actors, cam, w, h, fps)
