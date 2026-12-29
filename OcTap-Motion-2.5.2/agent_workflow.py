"""Shot-level routing shared by assistant clients. No inference or edits during inspection."""
from pathlib import Path

from . import agent_default_review as default


def analyze(scene, video):
    from . import agent_api, previs_project
    if not isinstance(video, str) or not Path(video).is_absolute():
        raise ValueError('需要本机原片的绝对路径')
    path = Path(video).resolve(strict=True)
    if not path.is_file() or path.suffix.lower() not in {'.mp4','.mov','.mkv','.avi','.webm','.m4v'}:
        raise ValueError('视频路径无效')
    stat = path.stat()
    digest = agent_api._source_digest(path, stat.st_size, stat.st_mtime_ns)
    same = bool(previs_project.is_project(scene) and agent_api._same_film(scene, path))
    return dict(video=str(path), source_sha256=digest, active_match=same, busy=scene.octap_motion.busy,
                revision=agent_api.revision(scene), next='motion_generate_previs',
                policy='reuse_matching_take_first', inference_started=False)


def _viewpoint_task(shot, hints, height):
    """Choose a visual comparison, never infer a camera wearer from missing poses."""
    first, last = shot['first'] + 1, shot['end']
    stage = shot.get('stage_roles') or {}
    if (last - first < 7 or not isinstance(stage, dict) or hints.get('contact_task')
            or shot.get('detail_view') or shot.get('local_motion') or shot.get('vehicle_view')
            or stage.get('kind') not in (None, 'unknown')):
        return
    rows = [r for r in stage.get('actors') or () if isinstance(r, dict)
            and type(r.get('first')) is int and type(r.get('last')) is int
            and first <= r['first'] <= r['last'] <= last]
    if not shot.get('actors') and not rows:
        # Even a totally empty take needs a source check. Distinguish a
        # genuine establishing shot, a close insert and a wearable camera.
        n = last - first
        return dict(kind='no_body', status='unconfirmed', frames=[first+n//4, first+3*n//4],
                    inspect=['empty_or_insert', 'camera_wearer', 'edge_motion', 'equipment_axis',
                             'alternating_contacts', 'glare_or_occlusion'],
                    next='motion_compare_frames', allow_automatic_edits=False)
    if type(height) not in (int, float) or height <= 0:
        return
    def box(row):
        coords = row.get('box')
        return (isinstance(coords, (tuple, list)) and len(coords) == 4
                and all(type(x) in (float, int) for x in coords)
                and 0 <= coords[1] < coords[3] <= 1.08 * height)
    def feet(row):
        evidence = row.get('evidence')
        value = evidence.get('feet_ratio') if isinstance(evidence, dict) else None
        return value if type(value) in (float, int) and 0 <= value <= 1 else .5
    for lead in rows:
        if (lead.get('role') != 'principal' or not box(lead) or feet(lead) < .55
                or lead['box'][3] > .8 * height or not lead.get('actor')):
            continue
        for edge in rows:
            if (not box(edge) or edge['box'][3] < .93 * height or feet(edge) > .15
                    or not edge.get('actor') or str(edge['actor']) == str(lead['actor'])):
                continue
            lo, hi = max(lead['first'], edge['first']), min(lead['last'], edge['last'])
            if hi - lo < 5:
                continue
            end = max(r['last'] for r in rows if str(r.get('actor')) == str(lead['actor']))
            task = dict(kind='foreground_and_lead', status='unconfirmed',
                        foreground=str(edge['actor']), lead=str(lead['actor']), overlap=[lo, hi],
                        frames=[(lo+hi)//2, hi], next='motion_compare_frames',
                        inspect=['shadow_or_person', 'ground_motion', 'lead_reentry'],
                        allow_automatic_edits=False)
            if end < last:
                task['unobserved_tail'] = [end+1, last]
                task['frames'].insert(0, end+1)
            return task


def review(data, acceptance):
    """Bounded summary per shot. A successful check is never an editorial approval."""
    from . import previs_review_reference as reference
    props = reference.prop_index(data)
    rows = []
    for shot in data['shots']:
        sid = str(shot['id'])
        span = [int(shot['first']) + 1, int(shot['end'])]
        detail = default.detail_view(shot)
        checks = default.acceptance_checks(acceptance, sid, span)
        # The standard planner also excludes repeated source exposures.
        report = dict(shot_id=sid, frame_range=span, detail_view=detail, source_fps=data['fps'])
        repeats = shot.get('repeated_exposures') or ()
        alerts = {}
        for key, check in {**acceptance.get('checks', {}), 'intersections': acceptance.get('intersections')}.items():
            if not check:
                continue
            for field in ('failures', 'pending'):
                spans = [s for s in check.get(field, ()) if str(s.get('shot')) == sid]
                if spans:
                    s = spans[0]
                    alerts[key] = dict(status='fail' if field == 'failures' else 'pending',
                                       first=s.get('first'), last=s.get('last'), count=len(spans),
                                       reason=s.get('reason'))
                    break
        local = shot.get('local_motion') or {}
        kinds = [t.get('kind') for t in local.get('tracks', ()) if t.get('kind')]
        # These are source-side prompts, separate from the current mesh checks.
        # Recompute for legacy projects and never reuse an old timeline's ranges.
        hints = shot.get('source_review')
        if not isinstance(hints, dict) or hints.get('span') != span or hints.get('scope') != 'source_metadata':
            hints = reference.source_review(shot, props.get(sid))
        contact = hints.get('contact_task')
        if isinstance(contact, dict) and isinstance(contact.get('frames'), list):
            report['contact_frames'] = contact['frames'][:6]
        viewpoint = _viewpoint_task(shot, hints, data.get('height'))
        if viewpoint:
            hints = dict(hints, viewpoint_task=viewpoint)
            report['viewpoint_frames'] = viewpoint['frames']
        plan = default._window_plan(report, list(checks.values()), repeats)
        rows.append(dict(shot_id=sid, frame_range=span, actor_count=len(shot.get('actors') or []),
                         source_review=hints,
                         detail=default.detail_view(shot, compact=True), local_motion=kinds,
                         alerts=alerts, comparison_frames=plan['comparison_frames'],
                         holdout_frames=plan['holdout_frames'], next='motion_review_previs'))
    return dict(shots=rows, measurement_status=acceptance['status'], source_sha256=data.get('source_sha256'),
                visual_review_required=True, next='motion_compare_frames', max_rounds=3)
