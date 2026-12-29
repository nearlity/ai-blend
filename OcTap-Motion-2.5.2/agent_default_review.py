"""Source-guided review required on the first pass of every assistant take."""


# The public client imports the protocol without bpy. Keep this contract independent of Blender.
CHECKS = {
    'set_continuity': ('原片主要轮廓、同场地布景复用与切镜衔接', 'motion_compare_frames',
                       ('motion_find_set_parts','motion_place_set_part','motion_replace_set_part',
                        'motion_build_scene_meshes','motion_register_scene_asset','motion_register_scene_views')),
    'visibility': ('角色消失、错认及遮挡', 'motion_review_missing_people', ('motion_extend_actor_visibility', 'motion_recover_person')),
    'placement': ('人物、道具、机位的相对位置', 'motion_measure_depth_order', ('motion_adjust_animation_window', 'motion_align_scene_object')),
    'intersections': ('蒙皮、人物及布景穿模', 'motion_review_previs', ('motion_adjust_animation_window', 'motion_adjust_animation')),
    'ground_contact': ('鞋底和轮胎相对实际支撑面', 'motion_review_previs', ('motion_adjust_animation', 'motion_edit_scene_objects')),
    'joint_bend': ('肘膝反关节与通话持机臂', 'motion_actor_pose', ('motion_refit_phone_pose','motion_adjust_animation_window', 'motion_adjust_animation')),
    'jitter': ('原片未支持的抖动或漂移', 'motion_measure_animation_window', ('motion_adjust_animation',)),
    'identity_color': ('同一人物跨镜或镜内变色', 'motion_compare_frames', ('motion_match_cast_color',)),
}

LIMB_CHAINS = {side+end: tuple(side+part for part in parts)
               for side in ('left_', 'right_')
               for end, parts in (('hand', ('upper_arm', 'forearm', 'hand')),
                                  ('foot', ('thigh', 'shin', 'foot')))}

ISSUE_CHECKS = {
    'body_unrecovered': 'visibility', 'body_fallback': 'visibility', 'missing_actor': 'visibility',
    'crowd_faces': 'visibility', 'unresolved_identity': 'visibility', 'head_crop': 'visibility',
    'head_occlusion': 'visibility', 'merged_heads': 'visibility', 'head_unprojected': 'visibility',
    'face_position': 'placement', 'projection': 'placement', 'prop_shape': 'placement',
    'temporal': 'jitter', 'surface_motion': 'jitter',
}

AUTOMATIC_CHECKS = ('jitter', 'joint_bend', 'intersections', 'ground_contact')


def policy():
    return dict(trigger='every_video_including_no_instructions', checks=[
        dict(id=key, label=label, tool='motion_acceptance_check' if key in AUTOMATIC_CHECKS else tool,
             preview_tools=list(repairs))
        for key, (label, tool, repairs) in CHECKS.items()],
        compare='motion_compare_frames', edit='preview_then_verify_on_unused_neighbors',
        missing_evidence='unverified', keep_explicit_scope=True,
        character=dict(simplified='keep_native_reference_rig_mesh_scale_and_block_limbs',
                       preserve_selected_custom_cast=True, extra_body_parts='explicit_request_only'),
        background=dict(default_scope='major_masses_support_and_occlusion',
                        order=['inspect_same_place_assets','search_builtin_library','place_or_reuse_matching_part',
                               'fill_required_silhouettes','register_shared_geometry','verify_source_and_return_view'],
                        reuse='one_physical_asset_across_visible_views',
                        acceptance='compare_source_default_and_edited_background_on_holdout'))


def visibility_and_grip(scene, shot_id):
    """Read only the active take, including portable projects with no worker cache."""
    import json
    result = dict(passage=[], reclined_arms=[], paired_grip=[], foreground_support=[])
    for obj in scene.objects:
        if obj.get('octap_foreground_support') and str(obj.get('octap_blockout_shot')) == str(shot_id):
            result['foreground_support'].append(obj.name)
        if str(obj.get('octap_previs_shot_id')) != str(shot_id):
            continue
        if obj.get('octap_paired_grip'):
            result['paired_grip'].append(dict(object=obj.name, actor=str(obj.get('octap_previs_actor_id',''))))
        if obj.type != 'ARMATURE':
            continue
        if obj.get('octap_reclined_arms'):
            result['reclined_arms'].append(dict(rig=obj.name,sides=str(obj['octap_reclined_arms']).split(',')))
        if obj.get('octap_reveal_fit'):
            try:
                mark=json.loads(obj['octap_reveal_fit'])
                result['passage'].append(dict(rig=obj.name, **{k:int(mark[k]) for k in ('first','face_return','last')}))
            except (TypeError,ValueError,KeyError):
                pass
    return result


def hand_contacts(shot, rig, first, last, *, start=1):
    """Restrict only the measured holder's arm and the actual overlapping scene interval."""
    import json
    if str(shot.get('id')) != str(rig.get('octap_previs_shot_id')):
        return []
    ident = str(rig.get('octap_previs_actor', ''))
    origin, end = start+shot['first'], start+shot['end']-1
    segment = rig.get('octap_previs_actor_segment')
    try:
        runs = {i:(a+start-1,b+start-1) for i,a,b in json.loads(rig.get('octap_previs_actor_segments', '[]'))
                if all(type(v) is int for v in (i,a,b))}
    except (ValueError, TypeError):
        runs = {}
    actors = shot.get('actors', ())
    owned = {i:a for i,a in enumerate(actors) if
             (i in runs if runs else str(a['id']) == ident and (segment is None or i == segment))}
    result = []
    def protect(source, index, side, a, b):
        if side not in ('left', 'right') or not origin <= a <= b <= end:
            return
        lo, hi = runs.get(index, (origin,end))
        if max(first, a, lo) <= min(last, b, hi):
            result.append(dict(target=side+'_hand', first=max(a,lo), last=min(b,hi), source=source))

    pair = rig.get('octap_paired_grip_span')
    if pair is not None and hasattr(pair,'__len__') and len(pair)==2 and all(type(x) is int for x in pair):
        for hand in ('left','right'):
            protect('paired_grip', segment, hand, pair[0]+start-1, pair[1]+start-1)
    for row in shot.get('held_props', ()):
        if row.get('status','accepted') != 'accepted' or row.get('ownership') == 'unresolved':
            continue
        index = row.get('segment')
        if index is not None:
            if actors and index not in owned:
                continue
            if not actors and (index not in runs if runs else segment is not None and index != segment):
                continue
        if str(row.get('actor')) != str(owned[index]['id'] if index in owned else ident):
            continue
        a, b = row.get('first'), row.get('last')
        if type(a) is int and type(b) is int:
            for side in row.get('hands', ()):
                # held_props stores one-based global frame numbers, not shot offsets.
                protect('held_props', index, side, start+a-1, start+b-1)
    # Preserve the assembled handle even if a portable shot retained only controller tags.
    if getattr(rig, 'pose', None):
        for side in ('left','right'):
            bone = rig.pose.bones.get(side+'_forearm')
            if bone is None:
                continue
            for con in bone.constraints:
                target = getattr(con, 'target', None)
                if (con.type != 'IK' or con.mute or target is None or
                        str(target.get('octap_prop_actor')) != ident or target.get('octap_prop_side') != side):
                    continue
                a, b = target.get('octap_prop_first'), target.get('octap_prop_last')
                if type(a) is int and type(b) is int and not any(
                        r['target'] == side+'_hand' and r['first']<=a and r['last']>=b for r in result):
                    protect('prop_target', None, side, a, b)
    for i, actor in owned.items():
        tracks = set(map(str,actor.get('source_person_ids', ())))
        for part in (*shot.get('grasp_segments', ()), *shot.get('grasp_paths', ())):
            if str(part.get('track')) not in tracks or part.get('joint') not in (9,10):
                continue
            views = [v['frame'] for v in part.get('views', ()) if type(v.get('frame')) is int]
            if not views and len(part.get('anchors', ())) >= 4:
                views = [v for v in part['anchors'] if type(v) is int]
            if views:
                protect('grasp_segments' if part.get('views') else 'grasp_paths',
                        i, 'left' if part['joint']==9 else 'right',
                        origin+min(views), origin+max(views))
        for mark in actor.get('hand_supports', ()):
            stamps = [t for t in mark.get('contact_frames', ()) if type(t) is int]
            if not stamps:
                continue
            # The paired rim support stores two unordered wrist pixels, no handedness.
            sides = (mark['side'],) if mark.get('side') else (
                ('left','right') if len(mark.get('pixels', ())) == 2 else ())
            for side in sides:
                protect('hand_supports', i, side, origin+min(stamps), origin+max(stamps))
    return result


def insert_timing(shot):
    """Filter cropped observations to timing and object class, never worker paths."""
    begin, end = shot.get('first',0), shot.get('end')
    def offset(t):
        return (type(t) is int and t >= 0 and (end is None or
                (type(begin) is int and type(end) is int and 0 <= begin < end and t < end-begin)))
    def span(pair):
        return (isinstance(pair,(tuple,list)) and len(pair)==2
                and all(offset(t) for t in pair) and pair[0]<=pair[1])
    saved = shot.get('insert_timing')
    if not isinstance(saved,dict):
        saved = {}
    mode = shot.get('foot_contact_mode',saved.get('support'))
    if mode in ('paired_jump','stair_descent'):
        events = shot.get('foot_contact_events',saved.get('support_events'))
        if not isinstance(events,(tuple,list)):
            events = ()
        return dict(kind='foot', support=mode, read_only=True,
                    support_events=[list(pair) for pair in events if span(pair)])
    local = shot.get('local_motion') or {}
    if isinstance(local,dict) and local.get('tracks'):
        ranges = [[t['start'],t['start']+len(t['points'])-1] for t in local['tracks']]
        mode = 'block' if local['tracks'][0]['kind']=='block' else 'sweep'
    else:
        ranges = saved.get('local_ranges',())
        mode = saved.get('local_mode')
    if mode in ('block','sweep') and isinstance(ranges,(list,tuple)) and any(span(r) for r in ranges):
        return dict(kind='insert',local_mode=mode,local_ranges=[list(r) for r in ranges if span(r)],read_only=True)
    hand = shot.get('hand_detail')
    raw = hand.get('prop_insert') if isinstance(hand,dict) else None
    prop = raw if isinstance(raw,dict) else saved
    kind = prop.get('kind') if prop is raw else prop.get('prop')
    if kind not in ('umbrella','luggage','vehicle_door','sheet'):
        return
    view = dict(kind='grip', prop=kind, read_only=True)
    for field in ('prop_transition','closure_onset','release_frame'):
        t = prop.get('open_frame') if field=='prop_transition' and prop is raw else prop.get(field)
        if offset(t):
            view[field] = t
    if span(prop.get('contact_range')):
        view['contact_range'] = list(prop['contact_range'])
        if kind=='umbrella' and prop.get('contact_part')=='runner':
            view['contact_part'] = 'runner'
    return view


def reviewed_insert(shot, data, embedded):
    """Use the assembled timeline when available, never mix takes or cuts."""
    if (not embedded or data.get('embedded_only') or not data.get('source_sha256')
            or data['source_sha256']!=embedded.get('source_sha256') or shot.get('detail_view')):
        return shot
    for candidate in embedded.get('shots',()):
        if (str(candidate.get('id'))==str(shot.get('id'))
                and candidate.get('insert_timing')
                and all(shot.get(k)==candidate.get(k) for k in ('first','end'))):
            actual=insert_timing(candidate)
            raw=insert_timing(shot)
            if actual and raw and all(actual.get(k)==raw.get(k) for k in ('kind','prop','support')):
                return candidate
    return shot


def insert_events(project, shot_id=None):
    """Separate observed contact from editable IK targets, with one-based project frames."""
    result = []
    for shot in project.get('shots',()):
        sid = str(shot.get('id',''))
        if not sid or (shot_id is not None and str(shot_id)!=sid):
            continue
        a,b = shot.get('first'),shot.get('end')
        if shot.get('detail_view') or type(a) is not int or type(b) is not int or not 0<=a<b:
            continue
        view = insert_timing(shot)
        if not view or view['kind']!='grip':
            continue
        row = dict(shot=sid,kind=view['prop'],first=a+1,last=b,read_only=True,refine_grip=False)
        if 'contact_range' in view:
            row['contact_range'] = [a+1+t for t in view['contact_range']]
            if 'contact_part' in view:
                row['contact_part'] = view['contact_part']
        for key in ('prop_transition','closure_onset','release_frame'):
            if key in view:
                row[key] = a+1+view[key]
        result.append(row)
    return result


def detail_view(shot, *, compact=False):
    """Read only the current shot's observations. A label is not a verdict."""
    view = (shot or {}).get('detail_view')
    if not isinstance(view, dict) or view.get('kind') not in ('approach', 'foot', 'grip'):
        # A cropped forearm/leg may have no full-body actor. Expose timing,
        # never the detector cache path or a fictitious editable wrist.
        view = insert_timing(shot or {})
        if not view:
            return None
    if compact:
        return {key: view[key] for key in ('kind', 'side', 'prop') if key in view}
    return view.copy()


def contact_objects(scene, project, shot_id=None):
    """Source inference and the current mesh inventory are separate evidence."""
    tasks = {}
    for shot in project.get('shots', ()):
        sid = str(shot['id'])
        if shot_id is not None and sid != str(shot_id):
            continue
        review = shot.get('source_review') or {}
        cue = review.get('contact_task')
        if (not isinstance(cue, dict) or review.get('span') != [shot['first']+1, shot['end']]
                or cue.get('kind') not in ('string_instrument', 'racket', 'tabletop', 'seated_workspace', 'seated_ensemble', 'suspended_seat',
                                           'pair_space', 'track_continuity', 'view_motion', 'vertical_view', 'suspended_crop')):
            continue
        tasks[sid] = dict(shot=sid, source=cue, parts=[], read_only=True,
                          contact='needs_visual_review')
    if tasks:
        for obj in scene.objects:
            sid = str(obj.get('octap_previs_shot_id', obj.get('octap_blockout_shot', '')))
            if (sid in tasks and obj.type == 'ARMATURE' and obj.get('octap_distant_track')
                    and tasks[sid]['source']['kind'] == 'view_motion'):
                tasks[sid].setdefault('distant_actors', []).append(str(obj.get('octap_previs_actor', '')))
            if (sid in tasks and obj.type == 'ARMATURE' and obj.get('octap_vertical_support')
                    and tasks[sid]['source']['kind'] == 'vertical_view' and obj.get('octap_previs_actor')):
                tasks[sid].setdefault('supporting_cast', []).append(str(obj['octap_previs_actor']))
            if obj.type != 'MESH' or sid not in tasks:
                continue
            kind = tasks[sid]['source']['kind']
            part = obj.get('octap_stage_part')
            if kind in ('string_instrument', 'seated_ensemble') and obj.get('octap_string_instrument'):
                part = 'instrument'
            elif not (kind == 'racket' and part in ('tennis_racket', 'tennis_ball')
                      or kind == 'vertical_view' and part in ('ledge', 'tower') and part == tasks[sid]['source'].get('view')
                      or kind == 'tabletop' and part in ('pack', 'carton', 'device')
                      or kind == 'seated_workspace' and part in ('workspace_top', 'workspace_control', 'workspace_key', 'lap_rail')
                      or kind == 'seated_ensemble' and part in ('seat', 'seat_support', 'instrument', 'bow')
                      or kind in ('suspended_seat','suspended_crop') and part in ('swing_seat', 'suspension', 'front_rail', 'back_rail', 'seat_rail')):
                continue
            if part not in tasks[sid]['parts']:
                tasks[sid]['parts'].append(part)
    return list(tasks.values())


def detail_grips(scene, project, shot_id=None):
    """Report verified bone attachments separately from refittable prop tracks."""
    targets = {}
    for shot in project.get('shots', ()):
        sid = str(shot['id'])
        if shot_id is not None and sid != str(shot_id):
            continue
        view = detail_view(shot)
        if (not view or view.get('applied') is not True or not view.get('actor')
                or not view.get('prop') or view.get('side') not in ('left', 'right')):
            continue
        targets[sid] = dict(shot=sid, actor=str(view['actor']), side=view['side'], kind=view['prop'],
                            first=shot['first']+1, last=shot['end'], read_only=True, refine_grip=False)
    if not targets:
        return []
    # The object name can change. Do not infer a grip from the detector, a
    # nearby mesh, or an unrelated Empty attached to the same limb.
    matches = {}
    for obj in scene.objects:
        if obj.get('octap_detail_grip') is not True or obj.parent_type != 'BONE':
            continue
        sid = str(obj.get('octap_previs_shot_id', ''))
        target = targets.get(sid)
        rig = obj.parent
        if (not target or not rig or rig.type != 'ARMATURE' or rig.name not in scene.objects
                or str(rig.get('octap_previs_shot_id', '')) != sid
                or str(rig.get('octap_previs_actor', '')) != target['actor']
                or obj.parent_bone != target['side']+'_forearm' or obj.parent_bone not in rig.data.bones):
            continue
        matches.setdefault(sid, []).append(dict(target, object=obj.name, rig=rig.name, bone=obj.parent_bone))
    return [matches[sid][0] for sid in targets if len(matches.get(sid, ())) == 1]


def opposite_bend(row, chain, tolerance):
    """Two visible, non-collinear projections of the same elbow or knee disagree."""
    if not all(name in row for name in chain):
        return False
    sides = []
    for field in ('source_px', 'current_px'):
        a, b, c = (row[name][field] for name in chain)
        dx, dy = c[0]-a[0], c[1]-a[1]
        sides.append((dx*(b[1]-a[1]) - dy*(b[0]-a[0])) / max(1., (dx*dx + dy*dy)**.5))
    return min(map(abs, sides)) > tolerance and sides[0]*sides[1] < 0


def shared_assets(plan, shot_id):
    views = (plan or {}).get('views', ())
    current = next((v for v in views if str(v.get('shot')) == str(shot_id)), {})
    if not current.get('place'):
        return {}
    other_ids = {o['asset'] for v in views if v is not current and v.get('place') == current['place']
                 for o in v.get('visible', ()) if o.get('asset')}
    return {o['asset']: sorted({s['frame'] for s in o.get('samples', ()) if type(s.get('frame')) is int})
            for o in current.get('visible', ()) if o.get('asset') in other_ids}


def acceptance_checks(acceptance, shot_id, frame_range):
    """Project whole-take acceptance onto one confirmed shot range."""
    if not acceptance or acceptance.get('schema') != 1:
        return {}
    shot_id = str(shot_id)
    first, last = frame_range
    if not any(str(row.get('shot')) == shot_id and (row.get('first'), row.get('last')) == (first, last)
               for row in acceptance.get('frame_ranges', ())):
        return {}
    result = {}
    for key in AUTOMATIC_CHECKS:
        row = acceptance.get('intersections') if key == 'intersections' else acceptance.get('checks', {}).get(key)
        if not row or row.get('status') not in {'pass','fail','pending','skip'}:
            continue
        current = {}
        for kind in ('failures', 'pending'):
            current[kind] = []
            for span in row.get(kind, ()):
                if str(span.get('shot')) != shot_id:
                    continue
                a, b = span.get('first'), span.get('last')
                if type(a) is int and type(b) is int and max(first, a) <= min(last, b):
                    current[kind].append(dict(span, first=max(first, a), last=min(last, b)))
        status = ('fail' if current['failures'] else 'pending' if current['pending'] else
                  'skip' if row['status'] == 'skip' else 'pass')
        frames = {span[k] for span in current['failures'] for k in ('first', 'last')}
        result[key] = dict(id=key, state=status, status=status, frames=sorted(frames), **current)
    return result


def independent_frames(first, last, repeats):
    """A held frame shares its source with the preceding exposure."""
    repeated = {first+i for i in repeats if type(i) is int and 0 < i <= last-first}
    return [f for f in range(first, last+1) if f not in repeated and f+1 not in repeated]


def _window_plan(report, checks, repeats=()):
    """Propose read-only source comparisons in original shot time, not prepared detector time."""
    first, last = report['frame_range']
    priorities = []
    def focus(frame, reason):
        if type(frame) is int and first <= frame <= last and frame not in {f for f, _ in priorities}:
            priorities.append((frame, reason))
    view = report.get('detail_view') or {}
    for frame in report.get('contact_frames', ()):
        focus(frame, 'prop_contact')
    for frame in report.get('viewpoint_frames', ()):
        focus(frame, 'viewpoint_check')
    if type(view.get('prop_transition')) is int:
        focus(first + view['prop_transition'], 'prop_transition')
    for key in ('closure_onset','release_frame'):
        if type(view.get(key)) is int:
            focus(first + view[key], key)
    events = view.get('support_events') or []
    if events:
        for span in (events[len(events)//2], events[0], events[-1]):
            if isinstance(span,(tuple,list)) and len(span)==2:
                for offset in span:
                    if type(offset) is int:
                        focus(first + offset, 'support_transition')
    for offset in view.get('contact_range') or ():
        if type(offset) is int:
            focus(first + offset, 'contact_transition')
    closing = view.get('grip_closing')
    if view.get('kind') == 'grip' and isinstance(closing, (list, tuple)) and len(closing) == 2:
        for offset in closing:
            if type(offset) is int:
                focus(first + offset, 'grip_transition')
    for row in sorted(checks, key=lambda c: c['id'] in ('visibility','set_continuity')):
        if row['state'] == 'fail':
            for span in row.get('failures', ())[:2]:
                focus((span['first'] + span['last']) // 2, row['id'])
    for event in report.get('events', ()):
        focus(event.get('peak_frame'), event['kind'])
    for row in checks:
        for frame in row['frames'][:2]:
            focus(frame, row['id'])
    for actor in report.get('actors', ()):
        focus((actor.get('max_joint_step_deg') or {}).get('frame'), 'motion_change')
    repeated = {first+i for i in repeats if type(i) is int and 0 < i <= last-first}
    def source(frame):
        while frame in repeated:
            frame -= 1
        return frame
    anchors = {first, source((first+last)//2), source(last)}
    # The comparison tool accepts at most six frames. Keep two other source
    # exposures for verification, including in shots shorter than eight frames.
    limit = min(6, max(3, last-first-1))
    for frame, reason in priorities:
        if len(anchors) < limit:
            anchors.add(source(frame))
    center = source(priorities[0][0] if priorities else (first+last)//2)
    width = min(60, last-first+1, max(9, min(25, round(report.get('source_fps', 30)*.6))))
    a = max(first, min(center-width//2, last-width+1))
    b = a+width-1
    # An overlap, an absent person, or a missing surface alone is not
    # evidence that a character curve should be changed.
    physical = {'intersections', 'placement', 'joint_bend', 'jitter', 'ground_contact', 'motion_change'}
    held = set()
    unused = {f for f in independent_frames(first, last, repeats) if a <= f <= b} - anchors
    for sign in (-1, 1):
        for offset in range(1, width):
            f = center + sign*offset
            if f in unused:
                held.add(f)
                break
    for f in sorted(range(a,b+1), key=lambda f: abs(f-center)):
        if len(held) >= 2:
            break
        if f in unused:
            held.add(f)
    reason = priorities[0][1] if priorities else 'shot_overview'
    can_preview = (width >= 6 and len(held) == 2 and reason in physical
                   and bool(report.get('actors')) and not view
                   and 'source_observations_missing' not in report.get('unavailable', ()))
    return dict(comparison_frames=sorted(anchors), holdout_frames=sorted(held),
                review_window=dict(first=a, last=b, focus=center, reason=reason,
                                   preview_if_confirmed='motion_adjust_animation_window' if can_preview else None,
                                   managed_first='motion_inspect_action' if can_preview and width>=7 else None,
                                   managed_preview='motion_preview_action_edit' if can_preview and width>=7 else None,
                                   use_original_camera=True, verify_other_actors=True,
                                   require_visible_source_joints=can_preview))


def shot_review(report, surface=None, continuity=None, *, acceptance=None, repeats=()):
    """Attach frame locators, without treating generated warnings as current defects."""
    first, last = report['frame_range']
    saved = acceptance_checks(acceptance, report['shot_id'], (first, last))
    leads = {key: set() for key in CHECKS if key not in saved}
    for issue in report['source_quality'].get('issues', ()):
        key = ISSUE_CHECKS.get(issue.get('code'))
        if key in leads and type(issue.get('frame')) is int:
            leads[key].add(issue['frame'])
    for event in report.get('events', ()):
        key = {'short_observation_gap': 'visibility', 'observed_box_overlap': 'placement'}.get(event['kind'])
        if key:
            leads[key].update(event['frames'])
    live = report.get('current_joint_review', {})
    for row in live.get('samples', ()):
        if 'jitter' in leads and row.get('unsupported_reversals_px'):
            leads['jitter'].add(row['frame'])
        if any(p['over_tolerance'] for p in row.get('joints', {}).values()):
            leads['placement'].add(row['frame'])
        if 'joint_bend' in leads and any(opposite_bend(row['joints'], chain, live['tolerance_px'])
                                        for chain in LIMB_CHAINS.values()):
            leads['joint_bend'].add(row['frame'])
    for row in (surface or {}).get('findings', ()):
        if row['check'] in leads:
            leads[row['check']].add(row['frame'])
    checks = []
    for key in CHECKS:
        if key in saved:
            checks.append(saved[key])
        else:
            frames = sorted(f for f in leads[key] if first <= f <= last)
            checks.append(dict(id=key, state='investigate' if frames else 'compare_source', frames=frames))
    plan = continuity or {}
    shot_id = str(report['shot_id'])
    views = plan.get('views', ())
    place = next((v.get('place') for v in views if str(v.get('shot')) == shot_id), None)
    peers = [str(v['shot']) for v in views if place and v.get('place') == place and str(v['shot']) != shot_id]
    registration = (plan.get('registered_returns') or {}).get(shot_id)
    return dict(shot_id=shot_id, frame_range=[first, last], checks=checks,
                **_window_plan(report, checks, repeats),
                place=place, same_place_shots=peers, shared_asset_source_frames=shared_assets(plan,shot_id),
                registration=registration,
                adjacent_cuts=report.get('adjacent_cuts', []), physical_samples=surface)
