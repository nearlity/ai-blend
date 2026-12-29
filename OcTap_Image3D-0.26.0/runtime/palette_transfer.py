"""Material-aware colour transfer from a generated albedo towards a reference photo.

Generated textures (Pixal3D, TRELLIS.2) keep the layout but drift in hue and
lose saturation per material: indigo scales come back slate grey while copper
plates stay right. One global 3x3 matrix cannot fix both at once, and texel
pairs never match exactly at the detail level, so a per-pixel error fit is
dominated by noise. Instead the paired texels are clustered by generated
colour (OKLab k-means); each cluster gets a robust median shift and a clamped
spread ratio towards the photographed colours of the same texels. Every texel,
including ones the photo never sees, is moved by a soft blend of the cluster
transfers, so the back inherits the corrected palette without copying pixels.
"""
import numpy as np

_M1 = np.array([[0.4122214708, 0.5363325363, 0.0514459929],
                [0.2119034982, 0.6806995451, 0.1073969566],
                [0.0883024619, 0.2817188376, 0.6299787005]])
_M2 = np.array([[0.2104542553, 0.7936177850, -0.0040720468],
                [1.9779984951, -2.4285922050, 0.4505937099],
                [0.0259040371, 0.7827717662, -0.8086757660]])
_M1I, _M2I = np.linalg.inv(_M1), np.linalg.inv(_M2)
# Spread ratios are clamped: the photo also carries baked shading, which must
# not be doubled into the albedo, and a small cluster must not explode.
LIGHTNESS_SCALE, CHROMA_SCALE = (.85, 1.35), (.7, 1.8)


def oklab(linear):
    return np.cbrt(np.maximum(np.asarray(linear, np.float64), 0)@_M1.T)@_M2.T


def linear(lab):
    return ((np.asarray(lab, np.float64)@_M2I.T)**3)@_M1I.T


def _spread(values):
    low, high = np.percentile(values, (25, 75), axis=0)
    return np.maximum((high-low)/1.349, 1e-4)


def fit(generated, target, *, clusters=10, seed=0):
    """generated/target: paired linear-RGB samples (N, 3). Returns a model or None."""
    g, t = oklab(generated), oklab(target)
    count = len(g)
    if count < 2048:
        return None
    rng = np.random.default_rng(seed)
    sample = g[rng.choice(count, min(count, 60000), replace=False)]
    centers = [sample[rng.integers(len(sample))]]
    for _ in range(1, clusters):
        distance = np.min(((sample[:, None]-np.asarray(centers)[None])**2).sum(2), 1)
        if distance.sum() <= 0:
            break
        centers.append(sample[rng.choice(len(sample), p=distance/distance.sum())])
    centers = np.asarray(centers)
    for _ in range(25):
        label = np.argmin(((sample[:, None]-centers[None])**2).sum(2), 1)
        moved = np.asarray([sample[label == i].mean(0) if np.any(label == i) else centers[i] for i in range(len(centers))])
        if np.allclose(moved, centers, atol=1e-6):
            break
        centers = moved
    distance = ((sample[:, None]-centers[None])**2).sum(2)
    tau = max(float(np.sqrt(np.median(distance.min(1))))*1.5, .015)
    label = np.concatenate([np.argmin(((g[i:i+262144, None]-centers[None])**2).sum(2), 1)
                            for i in range(0, count, 262144)])
    source, destination, scale, members = [], [], [], []
    minimum = max(400, int(.004*count))
    for index in range(len(centers)):
        chosen = label == index
        members.append(int(chosen.sum()))
        if members[-1] < minimum:
            # Too few photographed texels: leave this material as generated.
            source.append(centers[index]); destination.append(centers[index]); scale.append(np.ones(3)); continue
        gs, ts = g[chosen], t[chosen]
        ratio = _spread(ts)/_spread(gs)
        ratio[0] = np.clip(ratio[0], *LIGHTNESS_SCALE); ratio[1:] = np.clip(ratio[1:], *CHROMA_SCALE)
        source.append(np.median(gs, 0)); destination.append(np.median(ts, 0)); scale.append(ratio)
    model = dict(centers=centers, tau=tau, source=np.asarray(source), destination=np.asarray(destination),
                 scale=np.asarray(scale), members=members)
    corrected = oklab_apply(model, g)
    before = [float(np.linalg.norm(np.median(g[label == i], 0)-np.median(t[label == i], 0)))
              for i in range(len(centers)) if members[i] >= minimum]
    after = [float(np.linalg.norm(np.median(corrected[label == i], 0)-np.median(t[label == i], 0)))
             for i in range(len(centers)) if members[i] >= minimum]
    weights = np.asarray([m for m in members if m >= minimum], np.float64)
    model['report'] = dict(method='OKLab k-means palette transfer (median shift + clamped spread, soft blend)',
                           clusters=len(centers), pairs=int(count), tau=tau, members=members,
                           cluster_median_error_before=float(np.average(before, weights=weights)) if before else None,
                           cluster_median_error_after=float(np.average(after, weights=weights)) if after else None,
                           shifts=[np.round(d-s, 4).tolist() for s, d in zip(model['source'], model['destination'])])
    return model


def oklab_apply(model, lab, chunk=1 << 19):
    result = np.empty_like(lab)
    centers, tau = model['centers'], model['tau']
    for start in range(0, len(lab), chunk):
        part = lab[start:start+chunk]
        distance = ((part[:, None]-centers[None])**2).sum(2)
        weight = np.exp(-(distance-distance.min(1, keepdims=True))/(2*tau*tau))
        weight /= weight.sum(1, keepdims=True)
        moved = model['destination'][None]+(part[:, None]-model['source'][None])*model['scale'][None]
        result[start:start+chunk] = np.einsum('nk,nkc->nc', weight, moved)
    return result


def apply(model, linear_rgb):
    """Transfer linear-RGB colours (N, 3); returns linear RGB clipped to [0, 1]."""
    return np.clip(linear(oklab_apply(model, oklab(linear_rgb))), 0, 1)
