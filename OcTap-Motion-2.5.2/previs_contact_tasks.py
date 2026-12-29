"""One evidence-backed action per shot. The worker proposes, Blender solves, the client verifies."""
from importlib import import_module


_TASKS = ('tabletop', 'string_instrument', 'seated_workspace', 'racket', 'seated_ensemble', 'suspended_seat',
          'pair_space', 'track_continuity', 'view_motion')


def _module(kind):
    # Also used by the standalone worker. Never import a module named by a project.
    return import_module('.previs_' + kind, __package__) if __package__ else import_module('previs_' + kind)


def enabled(data, retake):
    return (not retake and data.get('held_prop_mode') == 'AUTO'
            and data.get('block_model') == 'REFERENCE' and data.get('motion_profile') == 'SIMPLIFIED'
            and data.get('people_focus') == 'ALL' and data.get('include_blockout', True)
            and not data.get('preserve_existing_cast') and not any(data.get('cast_signature') or ()))


def _available(shot):
    stage = shot.get('stage_roles') or {}
    if (stage.get('kind') != 'unknown' or stage.get('court') or stage.get('catwalk')
            or shot.get('held_props') or shot.get('detail_view')):
        return False
    return True


def _choices(shot):
    # Evidence from the field of view or a cropped moving silhouette may survive a lost rig.
    return _TASKS if shot.get('actors') else ('view_motion',)


def task(shot):
    for key in ('suspended_crop', 'vertical_view'):
        if isinstance(shot.get(key), dict) and shot[key]:
            return key
    if not _available(shot):
        return
    for key in _choices(shot):
        plan = shot.get(key)
        if isinstance(plan, dict) and plan and (key != 'string_instrument' or plan.get('kind') == 'seated_strings'):
            return key


def prepare(data, semantics, cancel, retake):
    if not enabled(data, retake):
        return
    if data.get('source') and data.get('shots'):
        _module('vertical_view').prepare_all(data, cancel)
    for shot in data.get('shots') or ():
        info = semantics.get(str(shot['id']))
        if shot.get('vertical_view'):
            continue
        if (data.get('source') and len(data['shots']) == 1 and data.get('fps')
                and _available(shot) and _module('suspended_crop').prepare(data,shot,info,cancel)):
            continue
        if not info or not _available(shot):
            continue
        for key in _choices(shot):
            cancel()
            if _module(key).prepare(data, shot, info, cancel):
                if key == 'view_motion' and shot.get('actors'):
                    _module('distant_tracks').observe(data, shot, cancel)
                break
        else:
            if not task(shot):
                _module('background_pan').prepare(data, shot, cancel)


def install(scene, shot, actors, cam, w, h, fps):
    key = task(shot)
    if not key or cam.parent or cam.constraints or cam.get('octap_stage_installed'):
        return
    from .previs_prop_scene import _locked
    if _locked(cam) or any(_locked(rig) for rig, _ in actors):
        return
    if key == 'view_motion' and shot[key].get('kind') == 'background_pan':
        result = _module('background_pan').install(scene, shot, actors, cam, w)
    else:
        result = _module(key).install(scene, shot, actors, cam, w, h, fps)
    if result and result.get('changed'):
        if key == 'view_motion' and shot[key].get('distant_track'):
            result['distant_actor'] = _module('distant_tracks').install(scene, shot, cam, w, h)
        return dict(result, shot=str(shot['id']), contact_task=key)


def review(shot, first, last):
    """Only bounded source cues, not a claim the grip or placement was successful."""
    key = task(shot)
    if not key:
        return
    plan = shot[key]
    actor = str(plan.get('actor', ''))
    cue = dict(kind=key, status='inferred')
    if actor and any(str(row.get('id')) == actor for row in shot.get('actors', ())):
        cue['actor'] = actor
    candidates = []
    if key == 'suspended_crop':
        cue['check_reentry'] = True
        for span in (plan.get('spans') or ())[:5]:
            start = span.get('start')
            if type(start) is int and span.get('values'):
                candidates.extend((first+start,first+start+len(span['values'])-1))
    elif key == 'vertical_view':
        if plan.get('kind') in ('tower','ledge'):
            cue['view'] = plan['kind']
        cue['check_background_motion'] = True
        cue['check_support'] = True
    elif key == 'pair_space':
        partner = str(plan.get('partner', ''))
        if partner and partner != actor and any(str(r['id']) == partner for r in shot.get('actors', ())):
            cue['partner'] = partner
        if plan.get('hold') is True:
            cue['check_reach'] = True
    elif key == 'track_continuity':
        mode = plan.get('mode')
        if mode in ('reacquire', 'split', 'stride'):
            cue['check_track'] = mode
        at = plan.get('lost_from')
        if type(at) is int and first < at <= last:
            cue['reacquired_interval'] = [at, last]
            candidates.extend((at-1, at, (at+last)//2))
    elif key == 'view_motion':
        cue['check_background_motion'] = True
        distant = plan.get('distant_track') or {}
        stamps = [r['frame'] for r in distant.get('frames', ()) if isinstance(r, dict)
                  and type(r.get('frame')) is int and first <= r['frame'] <= last]
        if stamps:
            cue['distant_interval'] = [min(stamps), max(stamps)]
            candidates.extend((min(stamps), stamps[len(stamps)//2], max(stamps)))
    elif key == 'string_instrument':
        if type(plan.get('side')) is int and plan['side'] in (0, 1):
            cue['neck_hand'] = ('left', 'right')[plan['side']]
        for span in (plan.get('reaches') or ())[:4]:
            if (isinstance(span, (list, tuple)) and len(span) == 2
                    and all(type(x) is int for x in span) and first <= span[0] <= span[1] <= last):
                cue.setdefault('reaches', []).append(list(span))
                candidates.extend(((span[0] + span[1]) // 2, span[1] + 1))
    elif key == 'racket':
        if plan.get('side') in ('left', 'right'):
            cue['grip_side'] = plan['side']
        candidates.extend(plan.get('handoffs') or ())
        peer = plan.get('return') or {}
        if peer.get('reason') == 'registered_view_garment_and_shoe':
            cue['check_occluded_partner'] = True
    elif key == 'suspended_seat':
        pan = (plan.get('evidence') or {}).get('pan')
        if (isinstance(pan, (tuple, list)) and len(pan) == 2
                and all(type(x) is int for x in pan) and first <= pan[0] <= pan[1] <= last):
            cue['check_pan'] = list(pan)
            candidates.extend((pan[0]-1, (pan[0]+pan[1])//2, pan[1]+1))
    elif key == 'seated_ensemble':
        # A reacquired background track needs an independent view inside the
        # gap. Keep a bounded list of frame ranges, never the crops or joints.
        identities = {str(row.get('id')) for row in shot['actors']}
        spans = []
        for player in plan.get('players') or ():
            identity = str(player.get('actor', ''))
            if identity not in identities:
                continue
            for pair in player.get('gaps') or ():
                if (isinstance(pair, (list, tuple)) and len(pair) == 2
                        and all(type(x) is int for x in pair)
                        and 0 <= pair[0] < pair[1] <= last-first+1):
                    spans.append((first + pair[0], first + pair[1] - 1, identity))
        for a, b, identity in sorted(spans, key=lambda x: x[0] - x[1])[:3]:
            cue.setdefault('check_visibility', []).append(dict(actor=identity, first=a, last=b))
            candidates.append((a + b) // 2)
    elif key == 'tabletop':
        for name in ('out', 'placed', 'carton_grip', 'carton_face'):
            spans = (plan.get('windows') or {}).get(name) or ()
            for a, b in spans[:2]:
                if type(a) is int and type(b) is int and first <= a <= b <= last:
                    cue.setdefault('windows', {}).setdefault(name, []).append([a, b])
                    candidates.append(a)
    events = list(dict.fromkeys(f for f in candidates if type(f) is int and first <= f <= last))[:4]
    # Cover late transitions too, even with many changes early in the shot.
    pool = {f for f in plan.get('review_frames') or () if type(f) is int and first < f < last}
    while pool and len(events) < 6:
        frame = max(pool, key=lambda f: (min(abs(f-v) for v in [first, last, *events]), -f))
        pool.remove(frame)
        if frame not in events:
            events.append(frame)
    cue['frames'] = events
    return cue
