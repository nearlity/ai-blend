"""Customer-facing source comparison of the generated take, shared by UI and agent."""
import json
from functools import lru_cache
from pathlib import Path

from .storage import read_json
from .previs_presence_clock import source_samples

KEY = 'octap_previs_generation_quality'
# Independently marked, held-out original exposures and the corresponding
# reference renders. Values remain in the reference viewing resolution.
REFERENCE_MEASUREMENTS = (
    dict(example='双人首镜', size=[480,201],
         head=dict(samples=15,median_px=10.503,p90_px=22.298),
         wrist_ankle=dict(samples=8,median_px=16.710,p90_px=30.524)),
    dict(example='泳池', size=[480,272],
         head=dict(samples=14,median_px=7.105,p90_px=30.264)),
)
LABELS = {
    'prop_shape': '可见道具的轮廓或遮挡待核',
    'missing_actor': '检测到的人物未生成',
    'unlocated_actor': '镜内检测到未生成的人物，原片曝光待定位',
    'body_fallback': '人物动作使用二维估计',
    'body_unrecovered': '人物动作未恢复',
    'crowd_faces': '原片可辨脸部多于已生成人物，复核背景人群',
    'unresolved_identity': '人物身份待核',
    'no_person_evidence': '缺少人物证据',
    'coverage': '原片关节观测不足',
    'projection': '关节位置超差',
    'temporal': '动作出现原片未支持的往返晃动',
    'no_temporal_evidence': '连续动作观测不足',
    'no_binding': '角色投影未测',
    'partial_body': '遮挡部位待核',
    'head_crop': '画内人脸在预演中出画',
    'merged_heads': '两人头部轮廓重叠',
    'head_unprojected': '画内人脸未能投影',
    'head_occlusion': '原片可见人脸在预演中受到遮挡',
    'face_position': '原片脸点偏离预演头部范围',
    'surface_motion': '肢体速度偏离原片可见纹理',
}


def _issues(shot, rows, fps, source=None):
    start, end = int(shot['first'])+1, int(shot['end'])
    issues = []
    def add(code, frame=None, track=None, **extra):
        item = dict(code=code, frame=int(frame if frame is not None else start))
        if track is not None:
            item['track'] = str(track)
        issues.append(dict(item, **extra))

    actors = shot.get('actors', ())
    recovery = shot.get('body_recovery') or {}
    for code, field in [('body_unrecovered', 'skipped_runs'), ('body_fallback', 'fallback_runs')]:
        segments = {(str(item['person_id']), item['run']) for item in recovery.get(field, ())}
        if segments:
            add(code, segment_count=len(segments), tracks=sorted({person for person, _ in segments}))
    crowd = shot.get('crowd_face_evidence')
    if crowd:
        add('crowd_faces', crowd['frame'], source_faces=crowd['source_faces'],
            generated_segments=crowd['generated_segments'], regions=crowd['regions'])
    if not actors:
        add('partial_body' if shot.get('hand_detail') or shot.get('partials') else 'no_person_evidence')
    folder = Path(shot['camera']).parent.parent if shot.get('camera') else None
    people = (read_json(folder/'people.json', {}) or {}) if folder else {}
    focus = read_json(folder/'people-focus.json', {}) if folder else {}
    used = {str(x) for a in actors for x in a.get('source_person_ids', [a['id']])}
    suppressed = set(map(str, (focus or {}).get('suppressed_ids', ())))
    whole_source = source and people.get('source') and Path(people['source']) == Path(source)
    # The panel builds on Blender's main thread. Older takes can verify their
    # missing time map separately through the offline source-review command.
    mapping, _ = source_samples(people, end-start+1, fps, start-1 if whole_source else 0, verify_legacy=False)
    for t in (people or {}).get('tracks', ()):
        track = str(t['id'])
        if (track in used or track in suppressed
                or not t.get('runs') or not people.get('fps')):
            continue
        # Describe a missed detected track at an actual observed exposure.
        # An automatically completed box cannot establish a missing performer.
        detected = [int(run['first'])+i for run in t['runs']
                    for i, observed in enumerate(run.get('observed', ())) if observed]
        frame = next((start+int(mapping[i]) for i in detected
                      if 0 <= i < len(mapping) and 0 <= mapping[i] <= end-start), None)
        if frame is not None:
            add('missing_actor', frame, track)
        elif detected:
            add('unlocated_actor', track=track)
    for a in actors:
        if a.get('schematic') or a.get('complete_partial'):
            add('partial_body', track=a['id'])
    if len(rows) < len(actors):
        add('no_binding')
    for row in rows:
        track = row.get('track')
        face = row.get('source_face', {})
        for key,code in (('cropped_ranges','head_crop'),('unprojected_ranges','head_unprojected'),('blocked_probe_ranges','head_occlusion')):
            ranges = face.get(key, [])
            if ranges:
                add(code,ranges[0][0],track,ranges=ranges[:8])
        for pair in face.get('merged_pairs', []):
            add('merged_heads',pair['ranges'][0][0],track,other_tracks=pair['other_tracks'],ranges=pair['ranges'][:8])
        position = face.get('outside_envelope')
        if position:
            add('face_position',position['worst_frame'],track,error_px=position['max_px'],ranges=position['ranges'][:8])
        if row.get('overlapping_identity_segments'):
            add('unresolved_identity', track=track)
        if not row.get('measured_points'):
            add('coverage', track=track)
            continue
        if row.get('unprojected_points') or row.get('unobserved_ranges'):
            gaps = row.get('unobserved_ranges') or []
            add('coverage', gaps[0][0] if gaps else start, track, ranges=gaps[:8])
        if row.get('over_tolerance'):
            joints = [(name,j) for name,j in row.get('joints',{}).items() if 'max_px' in j]
            if joints:
                name, j = max(joints, key=lambda item:item[1]['max_px'])
                add('projection', j['worst_frame'], track, joint=name, error_px=j['max_px'])
            else:
                add('projection', track=track)
        surface = row.get('surface_motion', {})
        if surface.get('over_tolerance') and surface.get('examples'):
            point = surface['examples'][0]
            add('surface_motion',point['frame'],track,previous_frame=point['previous_frame'],
                joint=point['joint'],error_px=point['error_px'],measured_pairs=surface['measured_pairs'])
        temporal = row.get('temporal', {})
        if not temporal.get('measured_triplets'):
            add('no_temporal_evidence', track=track)
        elif temporal['flagged_frames']:
            e = temporal['examples'][0]
            add('temporal', e['frame'], track, excursion_px=e['excursion_px'],
                flagged_frames=temporal['flagged_frames'])
    return issues


def store(scene, data, rows, retake=None):
    prior = load(scene)
    reuse = (retake is not None and prior.get('source_sha256') == data.get('source_sha256'))
    shots = dict(prior.get('shots', {})) if reuse else {}
    frame_limit = round(max(3., .02*data['height']),3)
    reversal_limit = round(max(1.5, .005*data['height']),3)
    # Store the standard with each measured shot. A later partial rebuild
    # must preserve the criteria used for the customer's other shots.
    criteria = dict(version=2, units='source_pixels', joint_tolerance_px=frame_limit,
                    face_envelope_tolerance_px=frame_limit, reversal_tolerance_px=reversal_limit,
                    surface_velocity_tolerance_px=reversal_limit,
                    original_height=data['height'], reference_examples=list(REFERENCE_MEASUREMENTS),
                    visual_checks=['actor_identity_and_visibility','camera_framing',
                                   'support_and_occlusion_order','untuned_adjacent_frames'])
    for shot in data['shots']:
        ident = str(shot['id'])
        if reuse and ident != str(retake):
            continue
        measured_rows = rows.get(ident, [])
        issues = _issues(shot, measured_rows, float(data['fps']), data.get('source'))
        codes = {i['code'] for i in issues}
        state = ('needs_review' if codes & {'body_unrecovered','body_fallback','missing_actor','unlocated_actor','crowd_faces', 'unresolved_identity','projection','temporal','head_crop','merged_heads','head_occlusion','face_position','surface_motion'}
                 else 'insufficient_evidence' if issues else 'visual_review')
        priority = ('body_unrecovered','body_fallback','missing_actor','unlocated_actor','merged_heads','head_occlusion','head_crop','crowd_faces','face_position','surface_motion','temporal','projection','unresolved_identity')
        issues.sort(key=lambda i:(priority.index(i['code']) if i['code'] in priority else len(priority),i['frame']))
        measurements = [dict(track=str(row['track']), head=row.get('source_face', {}).get('center_error'),
                             wrist_ankle=row.get('wrist_ankle_error')) for row in measured_rows if 'track' in row]
        model_report = [dict(track=str(row['track']), windows=row['motionbricks'])
                        for row in measured_rows if row.get('motionbricks')]
        shots[ident] = dict(state=state, issues=issues, visual_review_required=True, criteria=criteria,
                            motionbricks=model_report,
                            actor_errors=measurements,
                            frame_range=[int(shot['first'])+1, int(shot['end'])])
    report = dict(schema=1, source_sha256=data.get('source_sha256'), shots=shots,
                  frame_tolerance_px=frame_limit, reversal_tolerance_px=reversal_limit)
    scene[KEY] = json.dumps(report, ensure_ascii=False, separators=(',',':'))
    return report


@lru_cache(maxsize=4)
def _decode(value):
    try:
        report = json.loads(value)
        return report if isinstance(report,dict) and report.get('schema') == 1 else {}
    except (TypeError,ValueError):
        return {}


def load(scene):
    return _decode(scene.get(KEY, ''))


def shot_report(scene, ident):
    return load(scene).get('shots', {}).get(str(ident), {})


def store_adaptation_review(scene, measurements):
    report = json.loads(scene[KEY])
    for ident, rows in measurements.items():
        if ident in report['shots']:
            report['shots'][ident]['arm_adaptation_review'] = rows
    scene[KEY] = json.dumps(report, ensure_ascii=False, separators=(',', ':'))
    return report


def store_solids(scene, measurements):
    if not measurements:
        return
    # Decode a fresh copy. The cached reports under old scene snapshots are immutable.
    report = json.loads(scene[KEY])
    for ident,rows in measurements.items():
        shot = report['shots'].get(ident)
        if shot is None:
            continue
        shot['observed_props'] = rows
        for item in rows:
            failed = next((r for r in item['checks'] if r['visible_iou']<.65 or r['visible_recall']<.70),None)
            if item['emitted'] and failed is None:
                continue
            shot['issues'].append(dict(code='prop_shape',frame=failed['frame'] if failed else item['first'],
                                       kind=item['kind']))
            if shot['state']=='visual_review':
                shot['state']='needs_review'
    scene[KEY] = json.dumps(report,ensure_ascii=False,separators=(',',':'))


def label(report):
    first = next(iter(report.get('issues', [])), None)
    if first:
        if first['code'] in ('body_unrecovered','body_fallback'):
            return f"初稿 · {first['segment_count']} 段{LABELS[first['code']]}"
        if first['code'] == 'unlocated_actor':
            return '初稿 · '+LABELS[first['code']]
        if first['code'] == 'crowd_faces':
            return f"初稿 F{first['frame']} · 原片持续可见 {first['source_faces']} 张脸，已生成 {first['generated_segments']} 个人物片段"
        return f"初稿 F{first['frame']} · {LABELS[first['code']]}"
    return '初稿实测完成 · 待同帧画面复核' if report else '初稿缺少质量记录'
