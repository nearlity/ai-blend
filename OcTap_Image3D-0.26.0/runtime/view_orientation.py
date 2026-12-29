"""Detect side views supplied in the opposite left/right convention.

Slot convention (generation_ui): the Left image is seen from the main image's
left, so the subject's front faces image-right; the Right image faces
image-left. Many turnaround sheets name views by the character's own side, which
is the mirror convention. Feeding swapped sides projects the chest/belly and
buckles onto the back. The check compares each side silhouette's two halves
with the front (and back) colour distributions: the half facing the front shares
the front's palette. It is a hint with a confidence, never a geometric proof.
"""
import numpy as np


def _pixels(path, size):
    """Small RGBA array; PIL in worker Pythons, Blender's loader inside Blender."""
    try:
        from PIL import Image
    except ImportError:
        import bpy
        image = bpy.data.images.load(str(path), check_existing=False)
        try:
            width, height = image.size
            scale = min(1., size/max(width, height, 1))
            w, h = max(1, round(width*scale)), max(1, round(height*scale))
            if (w, h) != (width, height):
                image.scale(w, h)
            data = np.empty(w*h*4, np.float32)
            image.pixels.foreach_get(data)
            return data.reshape(h, w, 4)[::-1].copy()
        finally:
            bpy.data.images.remove(image)
    image = Image.open(path)
    image.thumbnail((size, size), Image.Resampling.BILINEAR)
    return np.asarray(image.convert('RGBA'), np.float32)/255


def _foreground(path, size=320):
    rgba = _pixels(path, size)
    rgb, alpha = rgba[:, :, :3], rgba[:, :, 3]
    if alpha.min() < .99:
        mask = alpha > .5
    else:
        border = np.concatenate((rgb[0], rgb[-1], rgb[:, 0], rgb[:, -1]))
        background = np.median(border, 0)
        mask = np.linalg.norm(rgb-background, axis=2) > .12
    if mask.sum() < 400:
        raise ValueError('foreground too small')
    return rgb, mask


def _histogram(rgb, mask, bins=6):
    values = np.clip((rgb[mask]*bins).astype(np.int64), 0, bins-1)
    index = values[:, 0]*bins*bins+values[:, 1]*bins+values[:, 2]
    hist = np.bincount(index, minlength=bins**3).astype(np.float64)
    return hist/max(hist.sum(), 1.)


def _similarity(a, b):
    return float(np.minimum(a, b).sum())


def facing_score(side, front, back=None):
    """Positive when the side image's front-facing half is on the image right."""
    rgb, mask = _foreground(side)
    xs = np.nonzero(mask)[1]
    split = float(np.median(xs))
    columns = np.arange(mask.shape[1])[None, :]
    left_half, right_half = mask & (columns < split), mask & (columns >= split)
    hl, hr = _histogram(rgb, left_half), _histogram(rgb, right_half)
    f_rgb, f_mask = _foreground(front)
    hf = _histogram(f_rgb, f_mask)
    score = _similarity(hr, hf)-_similarity(hl, hf)
    if back is not None:
        b_rgb, b_mask = _foreground(back)
        hb = _histogram(b_rgb, b_mask)
        score += _similarity(hl, hb)-_similarity(hr, hb)
    return score


def check(views, threshold=.04):
    """Return whether supplied left/right images appear swapped, with scores."""
    front, back = views.get('front'), views.get('back')
    if not front or not (views.get('left') or views.get('right')):
        return dict(checked=False)
    result = dict(checked=True, threshold=threshold)
    try:
        if views.get('left'):
            result['left_score'] = facing_score(views['left'], front, back)
        if views.get('right'):
            result['right_score'] = -facing_score(views['right'], front, back)
    except (OSError, ValueError) as exc:
        return dict(checked=False, reason=str(exc))
    # Each score is positive when that slot matches the convention.
    scores = [v for k, v in result.items() if k.endswith('_score')]
    agreeing_wrong = all(s < -threshold for s in scores)
    result['swapped'] = bool(agreeing_wrong)
    result['suspect'] = bool(not agreeing_wrong and sum(scores) < -threshold)
    result['confidence'] = float(-min(scores)) if agreeing_wrong else 0.
    return result


def corrected(views, report):
    """Swap/move side images when the check is confident; the front/back never move."""
    if not report.get('swapped'):
        return dict(views)
    fixed = dict(views)
    left, right = views.get('left'), views.get('right')
    fixed.pop('left', None); fixed.pop('right', None)
    if right:
        fixed['left'] = right
    if left:
        fixed['right'] = left
    return fixed
