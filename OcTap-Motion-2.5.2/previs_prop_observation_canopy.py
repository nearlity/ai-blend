"""A hand-centred, occlusion-aware silhouette fit for an open canopy.

Hypotheses share a rigid grip, a foreshortened shaft and a curved hem.
Only the unoccluded arc votes for an edge. Letterbox bars provide no evidence.
All input/output points use original source pixels, never the tracker crop.
"""

from functools import lru_cache

import cv2
import numpy as np


@lru_cache(maxsize=1)
def _templates():
    # unit vectors along shaft (up) and the canopy diameter (across)
    angle, tilt, size, length = [p.ravel() for p in np.meshgrid(
        np.arange(-65., 66., 5.), [6., 15., 23., 31., 39., 47., 55., 64., 73.],
        [.70, .80, .90, 1., 1.10, 1.20, 1.32], [.53, .61, .69], indexing='ij')]
    a, t = np.radians(angle), np.radians(tilt)
    up = np.column_stack([np.sin(a), -np.cos(a)])
    across = np.column_stack([np.cos(a), np.sin(a)])
    rise = np.cos(t) * (length - .21) * size
    # Top of the umbrella is a dome. Its hip is visible even directly edge-on.
    phi = np.arange(32)[None, :] * np.pi / 16
    major = .486 * np.cos(phi)
    minor = .475 * np.sin(phi) * np.sin(t[:, None])
    dome = .195 * (1. - np.abs(np.cos(phi))**2) * np.cos(t[:, None])
    minor = np.where(np.sin(phi) > 0., np.maximum(minor, dome + .20 * minor), minor)
    offset = (across[:, None, :] * major[..., None] + up[:, None, :] * minor[..., None]) * size[:, None, None]
    center = up * rise[:, None]
    patches = np.concatenate([center[:, None] + k * offset for k in (.84, 1.14)], axis=1)
    prior = .19*(size-1.)**2 + .85*(length-.615)**2 + .012*(angle/50.)**2
    return angle, tilt, size, length, prior, patches.astype(np.float32)


def _colors(frame, label):
    blue, green, red = cv2.split(frame.astype(np.float32))
    light = (blue+green+red)/3.
    # Low contrast panels predominate, including under backlighting. Suppress
    # textured background between the visible spokes, without requiring a full mask.
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    peak = cv2.dilate(gray, np.ones((3,3),np.uint8)) - cv2.erode(gray, np.ones((3,3),np.uint8))
    uniform = np.clip((58.-peak)/48., .12, 1.)
    if label == 'pink':
        color = np.minimum.reduce(((red-green+11)/9., (light-75)/35., (blue-green+3)/12., (red+blue-2*green-2.)/8.))
    elif label == 'black':
        color = np.minimum.reduce(((116-light)/33., (green-red+6)/10., (light-7.)/15.))
    elif label == 'white':
        color = (light-136.)/44.
    elif label in ('red','blue','green','yellow','orange','purple'):
        match = dict(red=red-np.maximum(blue,green),blue=blue-np.maximum(red,green),
                     green=green-np.maximum(red,blue),yellow=np.minimum(red,green)-blue,
                     orange=red-blue,purple=np.minimum(red,blue)-green)
        color = (match[label]-5.)/26.
    else:
        color = np.ones_like(light)
    return cv2.blur(uniform*np.clip(color,0.,1.), (3,3))


def _panel_tilt(image, grip, diameter, face, label, alpha):
    """Measure the visible interior chord, not the whole curved silhouette.

    For a thin view of an open canopy, the upper surface alone can account
    for most of the silhouette. Rotate the candidate into shaft coordinates.
    Require a continuous fabric profile with a sustained shadow on both
    wings, excluding the shaft and any person directly underneath it.
    """
    angle = np.radians(alpha)
    up = np.array([np.sin(angle), -np.cos(angle)])
    across = np.array([np.cos(angle), np.sin(angle)])
    # Coordinates in units of one diameter, sampled at 200 pixels / diameter.
    x = (np.arange(232)-116.)/200.
    y = (.855-np.arange(169)/200.)
    points = grip + diameter*(x[:,None]*across + y[:,None,None]*up)
    strip = cv2.remap(image,points.astype(np.float32),None,cv2.INTER_LINEAR)
    mask = (_colors(strip,label)>.25)&(strip.max(axis=2)>16)
    cloth = cv2.morphologyEx(mask.astype(np.uint8),cv2.MORPH_CLOSE,np.ones((7,5),np.uint8))
    gray = cv2.GaussianBlur(cv2.cvtColor(strip,cv2.COLOR_BGR2GRAY).astype(float),(5,3),.8)
    contrast = np.zeros_like(gray)
    contrast[2:-2] = gray[:-4]-gray[4:]
    votes = []
    for column in range(41,192,3):
        if abs(x[column])<.175:
            continue
        filled = np.flatnonzero(cloth[:,column])
        if len(filled)<21:
            continue
        runs = np.split(filled,np.flatnonzero(np.diff(filled)>1)+1)
        span = max(runs,key=len)
        if not 21<=len(span)<=90:
            continue
        top,bottom = span[[0,-1]]
        rim = top+6+np.argmax(contrast[top+6:bottom-6,column])
        if contrast[rim,column]<=13 or not 7<=rim-top<=48:
            continue
        light = np.median(gray[top+2:rim-2,column])
        shade = np.median(gray[rim+2:min(bottom-1,rim+13),column])
        if light<165 or light-shade<17:
            continue
        chord = 400.*np.sqrt(.48**2-x[column]**2)
        votes.append((x[column],(bottom-rim)/chord))
    if len(votes)<18 or min(sum(sign*a>0 for a,_ in votes) for sign in (-1.,1.))<5:
        return None
    fractions = np.array([v for _,v in votes])
    if np.quantile(fractions,.8)-np.quantile(fractions,.2)>.315:
        return None
    # Correct the difference between the view ray at the hem and the ray
    # at the hand. When the shaft passes behind a visible face the carrier
    # looks back from under the rim. The hand is then on the farther side.
    overlap = np.clip(1.-abs((face-grip)@across)/(.15*diameter),0.,1.)
    estimate = np.degrees(np.arcsin(np.clip(np.median(fractions),0.,.85)))
    grazing = np.clip((17.-estimate)/8.,0.,1.)
    return max(-9.,estimate-4.-grazing*(3.+6.*overlap))


def fit(image, grip, diameter, face, occluded, label, profile=0.):
    """Suggest a shaft and visible size, or low confidence for no corroboration."""
    h,w = image.shape[:2]
    scale = min(1., 162./diameter)
    top = np.maximum(0, np.floor(grip - diameter*np.array([1.06,1.13])).astype(int))
    edge = np.minimum([w,h],np.ceil(grip + diameter*np.array([1.06,.70])).astype(int))
    if np.min(edge-top)<12:
        return None
    thumb = cv2.resize(image[top[1]:edge[1], top[0]:edge[0]], None, fx=scale,fy=scale,
                       interpolation=cv2.INTER_AREA)
    origin = (grip-top)*scale
    ref = (face-top)*scale
    size = diameter*scale
    mask = _colors(thumb,label)
    if label == 'black':
        # The upper side can reflect the sky on an umbrella seen in profile.
        b,g,r = cv2.split(thumb.astype(np.float32))
        rim = np.clip(np.minimum((b-g-9.)/12., (g-r-1.)/10.),0.,1.)
        mask = np.maximum(mask, .6*rim*np.maximum(0., cv2.blur(mask,(9,9)))**.25)
    live = (thumb.max(axis=(1,2)) > 20)
    mask[~live] = -1.
    if not occluded:
        # Head and torso may be in front. A dark coat should not pull a dark
        # canopy down, nor should missing pixels bias the tilt towards zero.
        x,y = np.ogrid[:thumb.shape[0],:thumb.shape[1]]
        behind = (((x-ref[1])/.17)**2+((y-ref[0])/.13)**2 < size**2)
        behind |= (x>ref[1]+.12*size) & (np.abs(y-ref[0])<.195*size)
        mask[behind] = -1.
    angle, tilt, ratios, lengths, penalty, patches = _templates()
    # Nearest neighbour table on a blurred mask instead of materialising
    # thousands of projected cylinders. The border value means "not observed".
    samples = cv2.remap(mask, patches*size+origin.astype(np.float32), None,
                        cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=-1.)
    inside, outside = samples[:,:32], samples[:,32:]
    vi = (inside>=0.)
    vo = (outside>=0.)
    hit = np.maximum(inside,0.).sum(1)/np.maximum(17,vi.sum(1))
    leak = np.maximum(outside,0.).sum(1)/np.maximum(11,vo.sum(1))
    contrast = ((inside-outside)*(vi & vo)).sum(1)/np.maximum(12,(vi & vo).sum(1))
    # Broad priors break ties only. A fully cropped or textureless frame
    # should not by itself justify an umbrella.
    score = .44*hit-.26*leak+.30*contrast - penalty
    if abs(profile)>.05:
        # A profiled carrier tends to trail the canopy behind the head.
        # Suppress fitting the dark coat as an implausibly full, upright disc.
        score -= abs(profile)*(.10*((angle+36*np.sign(profile))/37.)**2
                               +.11*((tilt-18.)/35.)**2)
    best = int(np.argmax(score))
    close = (score>score[best]-.055) & (np.abs(angle-angle[best])<=15)
    weight = np.exp((score[close]-score[best])*45.)
    alpha,beta,extent,axis = np.average(np.column_stack(
        [arr[close] for arr in (angle,tilt,ratios,lengths)]),axis=0,weights=weight)
    if not occluded and beta<47. and score[best]>.245:
        panel = _panel_tilt(image,grip,diameter*extent,face,label,alpha)
        if panel is not None and panel<beta:
            beta = panel
            axis = max(axis,.61)
    return alpha, (-beta if occluded else beta), diameter*extent, axis, score[best]
