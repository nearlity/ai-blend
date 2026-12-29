"""Recognize a returning location even when reverse angles share no alignable pixels."""
from collections import defaultdict
from contextlib import contextmanager

import numpy as np


@contextmanager
def background_descriptors(model):
    """Read three feature scales during the packaged detector's ordinary forward pass."""
    descriptors = {}
    handles = []

    def capture(index):
        def on_forward(module, inputs, output):
            field = output[0].detach().float()
            _, height, width = field.shape
            upper = max(1, round(.37 * height))
            bottom = max(upper + 1, round(.83 * height))
            side = max(1, round(.20 * width))
            import torch
            samples = torch.cat([field[:, :upper].flatten(1),
                                 field[:, upper:bottom, :side].flatten(1),
                                 field[:, upper:bottom, -side:].flatten(1)], dim=1)
            descriptors[index] = torch.cat((samples.mean(1), samples.std(1, unbiased=False))).cpu().numpy()
        return on_forward

    try:
        if model is not None:
            # These are backbone scales of the hash-verified YOLOE-11s checkpoint.
            for index in (6, 8, 10):
                handles.append(model.model.model[index].register_forward_hook(capture(index)))
        yield descriptors
    finally:
        for handle in handles:
            handle.remove()


def assign(plan, signatures, cancel, shots=None, *, prior_links=()):
    """Keep location hypotheses independent of physical object identity and visibility."""
    views = plan['views']
    parents = list(range(len(views)))

    def root(i):
        while parents[i] != i:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i

    def join(left, right):
        a, b = sorted((root(left), root(right)))
        parents[b] = a

    anchors = {}
    for i, view in enumerate(views):
        join(i, anchors.setdefault(view['location'], i))
    index={str(v['shot']):i for i,v in enumerate(views)}
    for link in plan.get('boundary_links',[]):
        left,right=map(str,link['shots'])
        join(index[left],index[right])

    # Adding confirmed props to a location may collapse two of the original four
    # background witnesses. The independent matches already measured still apply.
    witnessed = list(prior_links)
    for link in witnessed:
        left,right=map(str,link['shots'])
        join(index[left],index[right])
    if signatures and all(signatures):
        vectors = []
        for scale in (6, 8, 10):
            field = np.stack([np.mean([s[scale] for s in samples], axis=0) for samples in signatures])
            vectors.append(field / np.maximum(np.linalg.norm(field, axis=1, keepdims=True), 1e-8))
        thresholds = np.array([.960, .950, .948], dtype=np.float32)
        def nearby(a, b, limit=3):
            left, right = sorted((a,b))
            return right-left <= limit and (not shots or
                   shots[right]['start_seconds'] - shots[left]['end_seconds'] <= 8)

        def corroborated(i, j):
            # A distant semantic match needs a second pair from the surrounding edit.
            # A repeated hold or another copy of the same registered view cannot vote twice.
            for a in range(max(0,i-2), min(len(views),i+3)):
                if not nearby(a,i) or views[a]['location'] == views[i]['location']:
                    continue
                for b in range(max(0,j-2), min(len(views),j+3)):
                    if abs(a-b) <= 2 or not nearby(b,j):
                        continue
                    if len({views[f]['location'] for f in (i,j,a,b)}) != 4:
                        continue
                    if all(np.dot(v[a],v[b]) >= bound for v,bound in zip(vectors,thresholds)):
                        return [views[a]['shot'],views[b]['shot']]
            return []

        for j in range(1, len(views)):
            cancel()
            scores = np.column_stack([v[:j] @ v[j] for v in vectors])
            for i in np.flatnonzero(np.all(scores >= thresholds, axis=1)):
                if root(i) == root(j):
                    continue
                adjacent = nearby(i,j)
                other_views = [] if adjacent else corroborated(i,j)
                if not adjacent and not other_views:
                    continue
                join(i,j)
                witnessed.append(dict(shots=[views[i]['shot'],views[j]['shot']],
                                       background_cosines=scores[i].round(4).tolist(),
                                       corroborating_shots=other_views))
    places = defaultdict(list)
    for i, view in enumerate(views):
        place = 'place-' + str(views[root(i)]['shot'])
        view['place'] = place
        places[place].append(view['shot'])
    plan.update(places=dict(places), place_links=witnessed)


def registered_returns(plan):
    """Only reuse a measured view when it covers the returning camera's background."""
    views = {str(v['shot']): v for v in plan.get('views', [])}
    grid = np.array([(x,y,1.) for x in np.linspace(.04,.96,9) for y in np.linspace(.06,.94,7)])
    returns = {}
    for link in plan.get('background_links', []):
        if 'homography' not in link:
            continue
        previous, current = map(str,link['shots'])
        a, b = views[previous], views[current]
        if not a.get('place') or a['place'] != b.get('place'):
            continue
        if {o['asset'] for o in b.get('visible',[])} - {o['asset'] for o in a.get('visible',[])}:
            continue
        h = np.asarray(link['homography'])
        if not np.isfinite(h).all() or np.linalg.cond(h) > 50:
            continue
        points = grid @ np.linalg.inv(h).T
        if np.min(points[:,2]) < .2:
            continue
        uv = points[:,:2] / points[:,2,None]
        coverage = np.mean(np.all((uv >= 0) & (uv <= 1),axis=1))
        if coverage >= .78 and link['background_matches'] > returns.get(current,{}).get('matches',0):
            returns[current] = dict(owner=previous, homography=link['homography'],
                                    matches=link['background_matches'], coverage=round(float(coverage),3))
    return returns
