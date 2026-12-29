"""Observe an entering forearm and two separated digits in a character insert."""
from pathlib import Path

import cv2
import numpy as np


def _foreground(reference, gray, features, image):
    """Compare to the empty shot after compensating the background motion."""
    current = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    points, valid, _ = cv2.calcOpticalFlowPyrLK(gray, current, features, None)
    if points is None:
        return None
    reverse, valid_rev, _ = cv2.calcOpticalFlowPyrLK(current, gray, points, None)
    if reverse is None:
        return None
    use = valid[:, 0].astype(bool) & valid_rev[:, 0].astype(bool)
    use &= np.linalg.norm((reverse-features)[:, 0], axis=1) < 1.7
    if use.sum() < 18:
        return None
    transform, inliers = cv2.estimateAffinePartial2D(features[use], points[use],
                            method=cv2.RANSAC, ransacReprojThreshold=2.)
    if transform is None or inliers.sum() < max(14, .48*use.sum()):
        return None
    h,w = gray.shape
    aligned = cv2.warpAffine(reference, transform, (w,h), borderMode=cv2.BORDER_REPLICATE)
    diff = cv2.absdiff(cv2.GaussianBlur(aligned,(5,5),0), cv2.GaussianBlur(image,(5,5),0))
    motion = np.uint8(diff.max(axis=2) > 40)
    motion = cv2.morphologyEx(motion, cv2.MORPH_CLOSE, np.ones((5,5),'uint8'))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(motion)
    if count == 1:
        return None
    idx = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    x,y,bw,bh,area = stats[idx]
    if area < .035*w*h or area > .48*w*h or max(bw,bh) < .29*max(w,h):
        return None
    return labels == idx


def _digits(gray, moving, bright):
    """Canonical coordinates: arm enters from right, fingers bend down."""
    h,w = moving.shape
    if moving[:,-3:].sum() < .07*h*3 or moving[:,:3].sum() > .03*h*3:
        return None
    value,_ = cv2.threshold(gray[moving], 0,255, cv2.THRESH_BINARY+cv2.THRESH_OTSU)
    mask = moving & ((gray >= value) if bright else (gray < value))
    # The fingers have the same appearance as the entering limb. In a grasp
    # the carried object's silhouette must not become the lower palm edge.
    if mask[:,-6:].sum() < .035*h*6:
        return None
    yy,xx = np.where(mask)
    left = round(np.percentile(xx,.3))
    span = w-1-left
    if not .25*w < span < .90*w:
        return None
    # Extract the lower finger ridge. A rectangular sleeve, an isolated
    # held object or an unsplit silhouette has no second tip beyond a notch.
    per_x = np.where(mask, np.arange(h)[:,None], -1).max(axis=0)
    present = np.flatnonzero(per_x >= 0)
    ridge = np.interp(np.arange(w), present, per_x[present])
    radius = max(2,round(span*.012))
    ridge = np.convolve(np.pad(ridge,(radius,radius),mode='edge'),
                        np.ones(2*radius+1)/(2*radius+1),'valid')
    outer = np.arange(left, left+max(3,round(.075*span)))
    tip = int(outer[np.argmax(ridge[outer])])
    best = None
    for second in range(tip+round(.17*span), left+round(.56*span)):
        between = ridge[tip+2:second-2]
        if not len(between):
            continue
        notch = int(np.argmin(between))+tip+2
        gap = min(ridge[tip],ridge[second])-ridge[notch]
        if min(notch-tip, second-notch) < .036*span:
            continue
        if best is None or gap > best[0]:
            best = gap,second,notch
    if best is None or best[0] < .061*span:
        return None
    gap, thumb, notch = best
    wrist = min(w-8, thumb+round(.30*(thumb-tip)))
    def center(x, silhouette):
        ys = np.where(silhouette[:,max(0,x-2):x+3])[0]
        return np.median(ys) if len(ys) else np.nan
    enter = w-5
    palm = round(.5*(notch+wrist))
    uv = np.array([[enter,center(enter,moving)], [wrist,center(wrist,moving)],
                   [palm,center(palm,mask)], [tip,ridge[tip]], [thumb,ridge[thumb]]])
    if not np.isfinite(uv).all():
        return None
    return uv, min(1.,gap/(.20*span))


def _oriented(image, quarter, flip):
    im = np.rot90(image, quarter)
    return np.flipud(im) if flip else im


def _restore(uv, quarter, flip, width, height):
    x,y = uv.T
    if flip:
        y = (width if quarter%2 else height)-1-y
    if quarter==1:
        x,y = width-1-y,x
    elif quarter==2:
        x,y = width-1-x,height-1-y
    elif quarter==3:
        x,y = y,height-1-x
    return np.column_stack((x,y))


def observe(video, output, frame_count, fps, cancel=lambda:None):
    # Short inserts are the only shots with a confirmed cropped candidate.
    # Read a modest image pyramid; no model, user annotation or network call.
    cap = cv2.VideoCapture(str(video))
    predictions = {}
    try:
        for frame in range(frame_count):
            cancel()
            ok, image = cap.read()
            if not ok:
                raise ValueError('近景手部视频解码不完整')
            h,w = image.shape[:2]
            factor = min(1.,480/max(w,h))
            image = cv2.resize(image,(round(w*factor),round(h*factor)),interpolation=cv2.INTER_AREA)
            gray = cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
            if frame==0:
                ref, original = image, gray
                features = cv2.goodFeaturesToTrack(original,400,.008,6)
                if features is None or len(features) < 18:
                    return None
                continue
            moving = _foreground(ref,original,features,image)
            if moving is None:
                continue
            for quarter in range(4):
                for flip in (False,True):
                    shape = _oriented(moving,quarter,flip)
                    if not shape[:,-1].any():
                        continue
                    g = _oriented(gray,quarter,flip)
                    for bright in (True,False):
                        found = _digits(g,shape,bright)
                        if found is not None:
                            points,score = found
                            uv = _restore(points,quarter,flip,gray.shape[1],gray.shape[0])
                            key = quarter,flip,bright
                            predictions.setdefault(key,[]).append((frame,uv*[w/gray.shape[1],h/gray.shape[0]],score))
    finally:
        cap.release()
    if not predictions:
        return None
    rows = max(predictions.values(),key=lambda series:sum(r[2] for r in series))
    sequences = np.split(np.arange(len(rows)),np.flatnonzero(np.diff([r[0] for r in rows])>1)+1)
    sequence = max(sequences,key=len)
    if len(sequence) < max(3,round(.075*fps)):
        return None
    accepted = [rows[i] for i in sequence]
    indices = np.array([r[0] for r in accepted],dtype='i4')
    uv = np.array([r[1] for r in accepted],dtype='f4')
    # Do not smear a fast entry over frames where no hand was visible.
    np.savez_compressed(output, schema='octap.visible_hand.v1', indices=indices, uv=uv,
                        confidence=np.array([r[2] for r in accepted]), size=[w,h])
    return str(Path(output))
