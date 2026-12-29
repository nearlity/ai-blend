"""Check a portrait cut-in against a coat tracked on both sides of an occlusion."""
import json

import cv2
import numpy as np

try:
    from .previs_reverse_profiles import folder, _observations
except ImportError:
    from previs_reverse_profiles import folder, _observations


def _samples(shot, actor, cancel):
    ids = actor.get('source_person_ids', ())
    if len(ids) != 1:
        return None
    part = folder(shot)
    try:
        manifest = json.loads((part/'people.json').read_text('utf8'))
        track = next(t for t in manifest['tracks'] if str(t['id']) == str(ids[0]))
        run, = track['runs']
    except (OSError, KeyError, ValueError, StopIteration):
        return None
    boxes = np.asarray(run['boxes'])
    valid = np.flatnonzero(run.get('observed', np.ones(len(boxes), bool)))
    if len(valid) < 8:
        return None
    pose = _observations(shot, actor)
    samples = []
    cap = cv2.VideoCapture(str(part/'people-input.mp4'))
    try:
        for i in valid[np.linspace(.16*(len(valid)-1), .84*(len(valid)-1), 7).round().astype(int)]:
            cancel()
            frame = run['first']+int(i)
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame)
            ok, image = cap.read()
            if not ok:
                continue
            h,w = image.shape[:2]
            if pose is not None:
                moment = frame - pose[0]
                if not 0 <= moment < len(pose[1]):
                    continue
                k = pose[1][moment]
                left,right = k[5,:2],k[6,:2]
                thick = max(2, round(.035*abs(left[0]-right[0])))
                middle = (left+right)*.5
                lift = np.array([0,.12*abs(middle[1]-k[0,1])])
                centers = [.7*left+.3*right+lift,.3*left+.7*right+lift]
            else:
                x,y,r,b = boxes[i,:4]
                thick = max(2,round(.045*(r-x)))
                centers = [[x+(r-x)*frac,y+.24*(b-y)] for frac in (.35,.65)]
            scale = np.array([w/manifest['width'], h/manifest['height']])
            thick = max(2, round(thick*min(scale)))
            patches = []
            for cx,cy in np.rint(np.asarray(centers)*scale).astype(int):
                if thick <= cx < w-thick and thick <= cy < h-thick:
                    pixels = image[cy-thick:cy+thick+1, cx-thick:cx+thick+1]
                    patches.append(np.median(pixels.reshape(-1,3),axis=0)[::-1])
            if not patches:
                continue
            red,green,blue = np.mean(patches,axis=0)
            brightness = np.mean((red,green,blue))
            ambient = np.percentile(image[::8,::8].mean(2),55)
            samples.append([np.log((brightness+5)/(ambient+5)),
                            (green-red)/(brightness+10), (green-blue)/(brightness+10)])
    finally:
        cap.release()
    return np.asarray(samples) if len(samples)>=5 else None


def _original(actor):
    return str(actor.get('wardrobe_continuity',{}).get('original', actor['id']))


def _mark(actor, identity, why):
    if actor.get('id') == identity and actor.get('color_id') == identity:
        return
    actor['wardrobe_continuity'] = dict(original=_original(actor), reason=why)
    actor['id'] = actor['color_id'] = identity


def refine(data, cancel, context_shots=None):
    if any(data.get('cast_signature', [])):
        return
    current = {s['id']:s for s in data['shots']}
    shots = {s['id']:s for s in context_shots or ()}
    shots.update(current)
    sequence = sorted(shots.values(),key=lambda s:s['first'])
    for before,insert,after in zip(sequence,sequence[1:],sequence[2:]):
        if len(insert['actors']) != 1:
            continue
        portrait, = insert['actors']
        flanks = [[a for a in s['actors'] if a.get('occluded_passer')] for s in (before,after)]
        if not all(len(group)==1 for group in flanks):
            continue
        left,right = (group[0] for group in flanks)
        owner = left['id']
        if (owner != right['id'] or portrait.get('schematic') or portrait.get('seated_profile')
                or _original(portrait) == owner
                or min(a['occluded_passer'].get('match',0) for a in (left,right)) < .64):
            continue
        # A track found beside the coat is a separate person, even in similar clothing.
        if any(any(_original(a)==owner for a in s['actors'])
               and any(_original(a)==_original(portrait) for a in s['actors'] if a is not portrait)
               for s in sequence):
            continue
        pose = _observations(insert, portrait)
        if pose is None:
            continue
        k = pose[1]
        if (np.median(abs(k[:,5,0]-k[:,6,0])) < .68*data['height']
                or np.median(k[:,:5,2]) < .56):
            continue
        # Prefer the original unconcealed garment track over its recovered fragment.
        anchors = [next((a for a in s['actors'] if a['id']==owner and not a.get('schematic')), fallback)
                   for s,fallback in zip((before,after),(left,right))]
        banks = [_samples(s,actor,cancel) for s,actor in zip((before,insert,after),(anchors[0],portrait,anchors[1]))]
        if any(b is None for b in banks):
            continue
        center = np.array([np.median(b,axis=0) for b in banks])
        tones = center[:,1:]
        norm = np.linalg.norm(tones,axis=1)
        if (np.min(norm)<.045 or np.min((tones[[0,2]] @ tones[1])/(norm[[0,2]]*norm[1]))<.55
                or np.max(abs(center[[0,2],0]-center[1,0]))>.95):
            continue
        free_id = _original(portrait)
        if insert['id'] in current:
            _mark(portrait,owner,'same garment tracked on both sides of portrait')
        singles = [a for a in before['actors'] if a.get('seated_profile')]
        pair = [a for a in after['actors'] if a.get('seated_profile')]
        if len(singles)!=1 or len(pair)!=2 or not any(a['id']==_original(singles[0]) for a in pair):
            continue
        passenger, = singles
        swatches = [_samples(s,a,cancel) for s,a in [(before,passenger)]+[(after,a) for a in pair]]
        if any(b is None for b in swatches):
            continue
        # A single dark frame can be a lighting change. Require separate wardrobe
        # levels throughout both views after normalizing each against the carriage.
        bounds = [np.percentile(b[:,0],[25,50,75]) for b in swatches]
        if not all(abs(other[1]-bounds[0][1])>.40 and
                   max(other[0]-bounds[0][2], bounds[0][0]-other[2])>.19 for other in bounds[1:]):
            continue
        occupied = {_original(a) for s in sequence for a in s['actors']}
        exits = [a for a in after['actors'] if a.get('passenger_exit') and a.get('previous_cast_id')]
        fresh = str(max([int(v) for v in occupied if v.isdigit()] + [0])+1)
        # A later transient was numbered before this previously merged passenger.
        # Give the newly distinguished passengers unique IDs in appearance order.
        if (len(exits)==1 and all(_original(a)!=free_id for s in sequence for a in s['actors'] if a is not portrait)
                and (after['id'] in current or exits[0]['id']==free_id)
                and all(_original(a)!=_original(exits[0]) for s in sequence for a in s['actors'] if a is not exits[0])):
            fresh = _original(exits[0])
            if after['id'] in current:
                _mark(exits[0],free_id,'independent departing passenger')
        if before['id'] in current:
            _mark(passenger,fresh,'separate wardrobe from both established seated profiles')
